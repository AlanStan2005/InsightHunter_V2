from __future__ import annotations

from collections import defaultdict, deque

from .config import now
from .evidence import (
    REGISTRY,
    annotate,
    counts,
    deduplicate,
    from_result,
    group_origins,
    norm,
    passages,
    valid_evidence,
)
from .retrieval import SearchProvider, canonical_url
from .schemas import Batch, Plan, Reconciliation, Source, statement
from .services import Calls, LLMClient, ServiceFailure
from .storage import digest


def dumps(models):
    return [m.model_dump(mode="json") for m in models]


class PoolBuilder:
    def __init__(self, calls: Calls, llm: LLMClient, search: SearchProvider):
        self.calls, self.llm, self.search = calls, llm, search
        self.store, self.config = calls.store, calls.config
        self.queries: list[dict] = []
        self.disabled: dict[str, str] = {}
        self.rejects: list[dict] = []
        self.duplicate_log: list[dict] = []

    def plan(self) -> Plan:
        data = self.store.get("plan")
        if data:
            return Plan.model_validate(data["plan"])
        plan = self.llm.ask(
            "planner",
            dict(
                since=str(self.config.since),
                cutoff=str(self.config.cutoff),
                category_targets=self.config.targets,
                source_registry=REGISTRY,
            ),
            Plan,
        )
        self.store.put(
            "plan",
            dict(
                research_question=self.config.research_question,
                plan=plan.model_dump(mode="json"),
                since=str(self.config.since),
                cutoff=str(self.config.cutoff),
                targets=self.config.targets,
            ),
        )
        self.store.event("planner", "已保存中英文检索式及从属问题", count=len(plan.subquestions))
        return plan

    def fetch(
        self,
        provider: str,
        text: str,
        bucket: str,
        subquestion: str,
        *,
        pool="B0",
        domains=(),
        limit=10,
        classic=False,
        reserve=0,
    ) -> list[Source]:
        qid = "Q-" + digest([provider, text, list(domains), str(self.config.cutoff), classic, pool], 10)
        record = dict(
            id=qid,
            provider=provider,
            query=text,
            intended_bucket=bucket,
            pool=pool,
            subquestion_id=subquestion,
            domains=list(domains),
            cutoff=str(self.config.cutoff),
            since=None if classic else str(self.config.since),
            started=now(),
        )
        try:
            if provider in self.disabled:
                raise ServiceFailure(provider, self.disabled[provider])
            hits = self.search.search(
                provider,
                text,
                since=None if classic else self.config.since,
                domains=domains,
                limit=limit,
                reserve=reserve,
                purpose=pool if pool.endswith("-critic") else "",
            )
            rows = [
                s
                for r in hits
                if (
                    s := from_result(
                        r, provider, qid, self.config, self.config.research_question + " " + text, pool
                    )
                )
            ]
            record.update(status="ok", returned=len(hits), usable_urls=len(rows))
        except ServiceFailure as exc:
            rows = []
            record.update(status="failed", reason=exc.reason, returned=0, usable_urls=0)
            if any(tag in exc.reason for tag in ("401", "402", "403", "432", "433", "已禁用")) or (
                provider in ("openalex", "arxiv") and exc.retryable
            ):
                self.disabled[provider] = exc.reason
        self.queries.append(record)
        self.store.event("retrieval", provider + " " + record["status"], **record)
        return rows

    def enrich(self, sources: list[Source], maximum: int) -> list[dict]:
        chosen = [s for s in sources if s.text_level in ("search_snippet", "metadata_only")][:maximum]
        failures = []
        for i in range(0, len(chosen), 10):
            batch = chosen[i : i + 10]
            urls = [s.canonical_url for s in batch]
            try:
                response = self.search.extract(urls, self.config.research_question)
            except ServiceFailure as error:
                failures.extend(dict(source_id=s.source_id, reason=error.reason) for s in batch)
                continue
            by_url = {canonical_url(row["url"]): row for row in response["results"] if row["text"].strip()}
            for source in batch:
                row = by_url.get(source.canonical_url)
                if row:
                    source.passages = passages(
                        row["text"], self.config.research_question + " " + source.title
                    )
                    source.text_level = "full_text"
                    if row.get("title") and source.title == source.canonical_url:
                        source.title = norm(row["title"])
                    source.metadata_basis.append("Tavily Extract 已取得正文片段；保存节选")
                else:
                    failures.append(dict(source_id=source.source_id, reason="Extract 未返回正文；保留原层次"))
        return failures

    def extract_claims(self, sources: list[Source], plan: Plan, *, reserve=0):
        evidence, claims = {}, {}
        ids = {s.id for s in plan.subquestions}
        by_id = {s.source_id: s for s in sources}
        batches, batch, size = [], [], 0
        for source in sources:
            if source.text_level == "metadata_only":
                continue
            n = sum(map(len, source.passages))
            if batch and (len(batch) >= 8 or n + size > 14500):
                batches.append(batch)
                batch, size = [], 0
            batch.append(source)
            size += n
        if batch:
            batches.append(batch)
        for idx, items in enumerate(batches, 1):
            documents = [
                s.model_dump(
                    include={
                        "source_id",
                        "title",
                        "canonical_url",
                        "providers",
                        "text_level",
                        "publisher_type",
                        "document_type",
                        "passages",
                    }
                )
                for s in items
            ]
            response = self.llm.ask(
                "extractor",
                dict(subquestions=dumps(plan.subquestions), documents=documents),
                Batch,
                reserve=reserve,
                max_tokens=8500,
            )
            available = {s.source_id for s in items}
            seen = set()
            for ann in response.documents:
                if ann.source_id not in available or ann.source_id in seen:
                    self.rejects.append(dict(reason="返回了错误或重复的本批文档 ID", id=ann.source_id))
                    continue
                seen.add(ann.source_id)
                ev, cs, bad = annotate(by_id[ann.source_id], ann, self.config, ids)
                evidence.update({e.evidence_id: e for e in ev})
                claims.update({c.claim_id: c for c in cs})
                self.rejects.extend(dict(id=ann.source_id, reason=r) for r in bad)
            self.rejects.extend(dict(id=sid, reason="模型缺少该文档标注") for sid in sorted(available - seen))
            self.store.event(
                "extract",
                "已核对本批原文和 ID",
                pool=items[0].pool,
                batch=idx,
                documents=len(items),
                annotated=len(seen),
                cumulative_evidence=len(evidence),
            )
        return list(evidence.values()), list(claims.values())

    def breadth(self, plan: Plan):
        sources = []
        for i, url in enumerate(self.config.manual_urls):
            s = from_result(
                dict(url=url, title=url, text="", text_level="metadata_only"),
                "manual",
                f"manual-{i + 1}",
                self.config,
                self.config.research_question,
            )
            if s:
                sources.append(s)
        reserve = max(0, self.config.max_search - self.config.base_searches)
        for lang in ("zh", "en"):
            sources += self.fetch(
                "tavily", getattr(plan.broad, lang), "broad", plan.broad.subquestion_id, reserve=reserve
            )
        order = ["deployment", "company", "media", "industry", "community", "academic"]
        targeted_count = max(0, self.config.base_searches - (3 if self.config.mode == "quick" else 4))
        for i in range(targeted_count):
            bucket = order[i % len(order)]
            line = plan.targeted[bucket]
            lang = ("en", "zh")[(i + i // len(order)) % 2]
            sources += self.fetch(
                "tavily",
                getattr(line, lang),
                bucket,
                line.subquestion_id,
                domains=line.domains,
                reserve=reserve,
            )
        n = 2 if self.config.mode == "quick" else 4
        for provider in ("openalex", "arxiv"):
            for i, terms in enumerate(plan.academic_terms[:n]):
                if provider in self.disabled:
                    break
                sources += self.fetch(
                    provider, terms, "academic", plan.targeted["academic"].subquestion_id, classic=(i == 1)
                )
        return sources

    def spread(self, sources: list[Source], limit: int) -> list[Source]:
        # Interleave query lanes so higher-volume channels do not occupy every slot.
        lanes = defaultdict(deque)
        for s in sources:
            lanes[s.query_ids[0]].append(s)
        result = []
        while len(result) < limit and any(lanes.values()):
            for lane in lanes.values():
                if lane and len(result) < limit:
                    result.append(lane.popleft())
        return result

    def build(self) -> dict:
        existing = self.store.get("B0")
        if existing:
            if existing["fingerprint"] != digest(
                {k: v for k, v in existing.items() if k != "fingerprint"}, 40
            ):
                raise ValueError("冻结 B0 校验失败")
            return existing
        plan = self.plan()
        rows = self.breadth(plan)
        unique, self.duplicate_log = deduplicate(rows)
        raw_count, unique_count = len(rows), len(unique)
        selected = self.spread(unique, self.config.target_max + 5)
        initial_docs = max(0, self.config.max_extract * 2 // 5)
        extract_failures = self.enrich(selected, initial_docs)
        evidence, claims = self.extract_claims(selected, plan)
        # One gap pass, using actual classified representation and prior query languages.
        gaps = counts(selected)["by_bucket"]
        missing = sorted(self.config.targets, key=lambda b: gaps.get(b, 0) / self.config.targets[b])
        attempts_left = max(
            0, self.config.base_searches - sum(q["provider"] == "tavily" for q in self.queries)
        )
        extra = []
        for bucket in missing[:attempts_left]:
            line = plan.targeted[bucket]
            used = {q["query"] for q in self.queries}
            query = line.zh if line.zh not in used else line.en
            domains = line.domains
            if query in used:
                terms = {
                    "deployment": "客户 现场使用 验收记录",
                    "community": "开发者 实践反馈",
                    "academic": "实证研究",
                    "company": "技术发布 适用条件",
                    "media": "采访 现场",
                    "industry": "统计 原始报告",
                }
                query, domains = (line.zh + " " + terms[bucket])[:400], []
            extra += self.fetch(
                "tavily",
                query,
                bucket,
                line.subquestion_id,
                domains=domains,
                reserve=max(0, self.config.max_search - self.config.base_searches),
            )
        if extra:
            raw_count += len(extra)
            all_unique, log = deduplicate([*unique, *extra])
            self.duplicate_log += log
            unique_count = len(all_unique)
            original_ids = {s.source_id for s in unique}
            # Existing citation offsets refer to the frozen excerpts already selected.
            for prior in selected:
                combined = next(s for s in all_unique if s.source_id == prior.source_id)
                prior.query_ids, prior.providers, prior.aliases = (
                    combined.query_ids,
                    combined.providers,
                    combined.aliases,
                )
            new = self.spread([s for s in all_unique if s.source_id not in original_ids], 12)
            extract_failures += self.enrich(new, min(3, self.config.max_extract - initial_docs))
            ev, cs = self.extract_claims(new, plan)
            selected.extend(new)
            evidence.extend(ev)
            claims.extend(cs)
        by_id = {s.source_id: s for s in selected}
        if not evidence or not claims:
            raise ServiceFailure("B0", "未得到可定位的证据和观点；可恢复本次运行检查检索与抽取")
        claim_rows = [(c.claim_id, c.normalized_statement, c.scope) for c in claims]
        origins = [(s.source_id, s.title, s.origin_quote) for s in selected if s.passages]
        if len(claims) <= 90:
            summary = self.llm.ask(
                "reconcile", dict(claims=claim_rows, origins=origins), Reconciliation, max_tokens=5200
            )
        else:
            # Keep all independent observations, including every unmerged singleton.
            summary = self.llm.ask(
                "reconcile", dict(claims=[], origins=origins), Reconciliation, max_tokens=6000
            )
            for sub in plan.subquestions:
                rows = [r for c, r in zip(claims, claim_rows) if c.subquestion_id == sub.id]
                for start in range(0, len(rows), 36):
                    part = self.llm.ask(
                        "reconcile",
                        dict(claims=rows[start : start + 36], origins=[]),
                        Reconciliation,
                        max_tokens=5200,
                    )
                    summary.clusters.extend(part.clusters)
        links = group_origins(selected, summary.shared_origins)
        claim_map = {c.claim_id: c for c in claims}
        assigned, clusters = set(), []
        for cluster in summary.clusters:
            ids = list(dict.fromkeys(cluster.claim_ids))
            if len(ids) >= 2 and all(i in claim_map and i not in assigned for i in ids):
                try:
                    statement(cluster.statement)
                except ValueError:
                    continue
                clusters.append(cluster.model_dump())
                assigned.update(ids)
        clusters += [
            dict(statement=c.normalized_statement, claim_ids=[c.claim_id], scope=c.scope)
            for c in claims
            if c.claim_id not in assigned
        ]
        if not all(valid_evidence(e, by_id) for e in evidence):
            raise ValueError("快照引文定位校验失败")
        stats = counts(selected)
        stats.update(
            raw_hits=raw_count,
            unique_urls_or_works=unique_count,
            processed=len(selected),
            target=[self.config.target_min, self.config.target_max],
            targets=self.config.targets,
            gaps={k: max(0, v - stats["by_bucket"].get(k, 0)) for k, v in self.config.targets.items()},
        )
        data = dict(
            research_question=self.config.research_question,
            frozen_at=now(),
            pool="B0",
            plan=plan.model_dump(mode="json"),
            sources=dumps(selected),
            evidence=dumps(evidence),
            claims=dumps(claims),
            clusters=clusters,
            queries=self.queries,
            stats=stats,
            rejected=self.rejects,
            deduplication=self.duplicate_log,
            group_links=links,
            extract_failures=extract_failures,
            disabled=self.disabled,
        )
        data["fingerprint"] = digest(data, 40)
        self.store.put("B0", data)
        self.store.event(
            "freeze",
            "初始语料已冻结",
            documents=stats["effective"],
            evidence=len(evidence),
            claims=len(claims),
            fingerprint=data["fingerprint"],
        )
        return data
