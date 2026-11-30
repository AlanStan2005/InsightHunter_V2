from __future__ import annotations

import re
from collections import Counter
from datetime import date
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from urllib.parse import unquote, urlsplit

from pydantic import ValidationError

from .config import ROOT, RunConfig, now
from .retrieval import canonical_url
from .schemas import Annotation, Claim, Evidence, Source, statement
from .storage import digest, read_json

REGISTRY = read_json(ROOT / "config" / "source_registry.json")
LEVEL_RANK = {"metadata_only": 0, "search_snippet": 1, "abstract": 2, "full_text": 3}
ARXIV = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|html)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?", re.I
)
DOI = re.compile(r"10\.\d{4,9}/[^\s?#]+", re.I)


def norm(s: str) -> str:
    return " ".join(s.split())


def parse_date(value) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        try:
            return parsedate_to_datetime(str(value)).date()
        except (ValueError, TypeError, OverflowError):
            return None


def passages(text: str, terms: str, limit: int = 3000) -> list[str]:
    # Every passage is contiguous in the whitespace-normalized original.
    body = norm(text)
    if not body:
        return []
    if len(body) <= limit:
        return [body]
    words = set(re.findall(r"[a-zA-Z]{3,}", terms.casefold()))
    chinese = re.findall(r"[\u3400-\u9fff]+", terms)
    words.update(p[i : i + 2] for p in chinese for i in range(len(p) - 1))
    windows = []
    for i in range(0, len(body), 720):
        snippet = body[i : i + 850]
        if snippet:
            score = sum(min(3, snippet.casefold().count(w)) for w in words)
            windows.append((score, i, snippet))
    winners = sorted(windows, key=lambda x: (-x[0], x[1]))[: max(1, limit // 850)]
    return [s for _, _, s in sorted(winners, key=lambda x: x[1])]


def is_policy_page(title: str, url: str) -> bool:
    label = re.split(r"[|｜]", title, maxsplit=1)[0].strip()
    if re.search(r"(隐私声明|隐私政策|隐私通知|网站使用条款|cookie政策)$", label, re.I):
        return True
    if re.fullmatch(r"(?:(?:recruitment|website|global) )?(?:privacy (?:notice|policy|statement)|cookie policy|terms of (?:use|service))", label, re.I):
        return True
    parts = urlsplit(url).path.lower().strip("/").split("/")
    if re.fullmatch(r"[a-z]{2}(?:-[a-z]{2})?", parts[-1]) and len(parts) > 1:
        parts.pop()
    return bool(re.fullmatch(r"(?:[a-z0-9]+-)*(?:privacy-(?:notice|policy|statement)|cookie-policy|terms-of-(?:use|service))(?:\.html?)?", parts[-1]))


def from_result(
    row: dict, provider: str, qid: str, config: RunConfig, terms: str, pool: str = "B0"
) -> Source | None:
    url = canonical_url(row.get("url", ""))
    published = parse_date(row.get("publication_date"))
    if not url or (published and published > config.cutoff):
        return None
    title = norm(row.get("title") or url)
    if is_policy_page(title, url):
        return None
    parts = passages(row.get("text") or "", terms)
    doi = DOI.search(unquote(row.get("doi") or (url if "doi.org/" in url else "")))
    ax = ARXIV.search(url) or ARXIV.search(row.get("doi") or "")
    source = Source(
        source_id="D-" + digest(url, 12),
        canonical_url=url,
        title=title,
        retrieved_at=now(),
        authors=row.get("authors") or [],
        publisher=row.get("publisher"),
        publication_date=published,
        language=row.get("language") or "unknown",
        providers=[provider],
        query_ids=[qid],
        passages=parts,
        text_level=row["text_level"] if parts else "metadata_only",
        search_score=row.get("search_score"),
        doi=doi.group(0).casefold().rstrip("./") if doi else None,
        arxiv_id=ax.group(1).casefold() if ax else None,
        pool=pool,
        metadata_basis=[f"{provider} 返回的链接、可用题录及文本层次"],
    )
    if parts and source.language == "unknown":
        sample = title + parts[0][:220]
        if len(re.findall(r"[\u3400-\u9fff]", sample)) >= 8:
            source.language = "zh"
        elif len(re.findall(r"\b[A-Za-z]{2,}\b", sample)) > 8:
            source.language = "en"
    if provider in ("openalex", "arxiv"):
        source.bucket, source.publisher_type, source.document_type = "academic", "academic", "paper"
        source.primary_status = "primary"
        source.metadata_basis.append("学术接口题录；" + (row.get("work_type") or "文类细分未知"))
    else:
        host = urlsplit(url).hostname or ""
        for reg in REGISTRY:
            if any(host == d or host.endswith("." + d) for d in reg["domains"]):
                source.publisher_type = reg["publisher_type"]
                source.metadata_basis.append("域名提示发布者类型；页面原始性待核实")
                break
    source.independence_group_id = "G-" + digest(source.source_id, 10)
    if source.doi or source.arxiv_id or provider in ("openalex", "arxiv"):
        source.independence_group_id = "G-" + digest(source.arxiv_id or source.doi or url, 10)
        source.grouping_basis, source.grouping_confidence = "可识别的具体学术工作/题录", "confirmed"
    return source


def paper_same(a: Source, b: Source) -> bool:
    if a.doi and a.doi == b.doi or a.arxiv_id and a.arxiv_id == b.arxiv_id:
        return True
    if (a.doi and b.doi and a.doi != b.doi) or (a.arxiv_id and b.arxiv_id and a.arxiv_id != b.arxiv_id):
        return False
    if not (
        a.document_type == b.document_type == "paper"
        or (a.arxiv_id or a.doi or a.document_type == "paper")
        and (b.arxiv_id or b.doi or b.document_type == "paper")
    ):
        return False
    left, right = [re.sub(r"[^\w]", "", s.title.casefold()) for s in (a, b)]
    return min(len(left), len(right)) >= 18 and SequenceMatcher(None, left, right).ratio() >= 0.95


def same_page(a: Source, b: Source) -> bool:
    if b.canonical_url in [a.canonical_url, *a.aliases]:
        return True
    if len(a.title) < 14 or a.title.casefold() != b.title.casefold():
        return False
    left, right = urlsplit(a.canonical_url), urlsplit(b.canonical_url)
    return (left.netloc.removeprefix("www."), left.path, left.query) == (
        right.netloc.removeprefix("www."), right.path, right.query)


def deduplicate(rows: list[Source]) -> tuple[list[Source], list[dict]]:
    kept, audit = [], []
    for item in rows:
        match = next(
            (s for s in kept if same_page(s, item) or paper_same(s, item)),
            None,
        )
        if not match:
            kept.append(item.model_copy(deep=True))
            continue
        for attr in ("providers", "query_ids", "authors", "metadata_basis"):
            setattr(match, attr, list(dict.fromkeys(getattr(match, attr) + getattr(item, attr))))
        match.aliases = [
            u
            for u in dict.fromkeys(match.aliases + [item.canonical_url, *item.aliases])
            if u != match.canonical_url
        ]
        match.doi = match.doi or item.doi
        match.arxiv_id = match.arxiv_id or item.arxiv_id
        match.publication_date = match.publication_date or item.publication_date
        match.publisher = match.publisher or item.publisher
        if item.document_type == "paper" and match.document_type == "unknown":
            for attr in ("bucket", "document_type", "publisher_type", "primary_status"):
                setattr(match, attr, getattr(item, attr))
        if item.grouping_confidence == "confirmed" and match.grouping_confidence == "uncertain":
            match.grouping_confidence, match.grouping_basis = item.grouping_confidence, item.grouping_basis
            match.independence_group_id = item.independence_group_id
        if LEVEL_RANK[item.text_level] > LEVEL_RANK[match.text_level] or (
            item.text_level == match.text_level
            and sum(map(len, item.passages)) > sum(map(len, match.passages))
        ):
            match.text_level, match.passages = item.text_level, item.passages
        audit.append(
            dict(kept=match.source_id, url=item.canonical_url, reason="规范 URL / 论文标识或近似论文标题")
        )
    return kept, audit


def locate(quote: str, source: Source) -> tuple[int, int, int] | None:
    quote = norm(quote)
    if source.text_level == "metadata_only" or not 6 <= len(quote) <= 360:
        return None
    for i, text in enumerate(source.passages):
        start = text.find(quote)
        if start >= 0:
            return i, start, start + len(quote)
    return None


def annotate(source: Source, ann: Annotation, config: RunConfig, question_ids: set[str]):
    evidence, claims, rejected = [], [], []
    if ann.source_id != source.source_id:
        return evidence, claims, ["未知文档 ID"]
    source.relevance = ann.relevance
    source.subquestion_ids = [s for s in ann.subquestion_ids if s in question_ids]
    if source.document_type != "paper":
        source.bucket, source.document_type, source.primary_status = (
            ann.bucket,
            ann.document_type,
            ann.primary_status,
        )
        if ann.publisher_type != "unknown":
            source.publisher_type = ann.publisher_type
    source.metadata_basis.append("批量语义标注：" + ann.basis[:300])
    if ann.origin_quote and any(norm(ann.origin_quote) in p for p in source.passages):
        source.origin_quote = norm(ann.origin_quote)
    if (
        source.primary_status == "primary"
        and source.text_level in ("abstract", "full_text")
        and source.origin_quote
    ):
        source.grouping_confidence, source.grouping_basis = (
            "confirmed",
            "原始材料具备可定位起源：" + source.origin_quote,
        )
    if ann.relevance in ("unrelated", "unknown"):
        return evidence, claims, rejected
    for draft in ann.atoms:
        pos = locate(draft.exact_quote, source)
        if not pos or draft.subquestion_id not in question_ids:
            rejected.append("原文未匹配或子问题 ID 无效")
            continue
        try:
            declarative = statement(draft.claim)
            quote = norm(draft.exact_quote)
            eid = "E-" + digest([source.source_id, quote], 12)
            quality = min(1 if source.text_level == "search_snippet" else 2, draft.source_quality)
            ev = Evidence(
                evidence_id=eid,
                source_id=source.source_id,
                exact_quote=quote,
                passage=pos[0],
                start=pos[1],
                end=pos[2],
                evidence_kind=draft.evidence_kind,
                source_quality=quality,
                scope=draft.scope,
                quality_reason=draft.quality_reason,
                pool=source.pool,
            )
            claim = Claim(
                claim_id="C-" + digest([eid, declarative], 12),
                normalized_statement=declarative,
                evidence_ids=[eid],
                scope=draft.scope,
                research_question=config.research_question,
                subquestion_id=draft.subquestion_id,
                answer_relevance=draft.answer_relevance,
                answer_explanation=draft.answer_explanation,
                type=draft.type,
                notes=draft.notes,
            )
        except (ValueError, ValidationError):
            rejected.append("无效陈述或必填字段")
            continue
        evidence.append(ev)
        claims.append(claim)
        if eid not in source.evidence_ids:
            source.evidence_ids.append(eid)
    return evidence, claims, rejected


def group_origins(sources: list[Source], relations=()) -> list[dict]:
    # Union is transitive. A group needs a recognizable origin to count as independent.
    parent = {s.source_id: s.source_id for s in sources}
    by_id = {s.source_id: s for s in sources}
    links = []

    def root(sid):
        while parent[sid] != sid:
            sid = parent[sid]
        return sid

    def join(ids, why):
        ids = list(dict.fromkeys(ids))
        if len(ids) < 2 or any(sid not in by_id for sid in ids):
            return
        first = root(ids[0])
        for sid in ids[1:]:
            parent[root(sid)] = first
        links.append(dict(source_ids=ids, reason=why))

    content, titles, origins = {}, {}, {}
    for s in sources:
        body = " ".join(s.passages).casefold()
        name = norm(s.title.casefold())
        for table, key, reason in [
            (content, digest(body) if len(body) >= 100 else "", "保存文本相同"),
            (titles, name if len(name) >= 22 else "", "相同完整标题，保守归组"),
            (
                origins,
                s.origin_quote.casefold() if len(s.origin_quote) >= 22 else "",
                "指认同一原始材料的原文相同",
            ),
        ]:
            if key in table:
                join([table[key], s.source_id], reason)
            elif key:
                table[key] = s.source_id
    for rel in relations:
        if rel.basis.strip() and rel.shared_origin.strip():
            join(rel.source_ids, rel.shared_origin + "：" + rel.basis)
    groups = {}
    for s in sources:
        groups.setdefault(root(s.source_id), []).append(s)
    for members in groups.values():
        confirmed = next((s for s in members if s.grouping_confidence == "confirmed"), None)
        origin = confirmed or members[0]
        ids = {s.source_id for s in members}
        reasons = [link["reason"] for link in links if ids.intersection(link["source_ids"])]
        for s in members:
            s.independence_group_id = origin.independence_group_id
            s.original_origin_id = origin.source_id if confirmed else None
            s.grouping_confidence = "confirmed" if confirmed else "uncertain"
            if reasons:
                s.grouping_basis = "；".join(dict.fromkeys(reasons))[:800]
                if s is not origin and "保存文本相同" in reasons and s.primary_status == "unknown":
                    s.primary_status = "repost"
    return links


def valid_evidence(e: Evidence, sources: dict[str, Source]) -> bool:
    source = sources.get(e.source_id)
    return bool(
        source
        and source.text_level != "metadata_only"
        and 0 <= e.passage < len(source.passages)
        and 0 <= e.start < e.end <= len(source.passages[e.passage])
        and source.passages[e.passage][e.start : e.end] == e.exact_quote
    )


def effective(s: Source) -> bool:
    return (
        s.text_level != "metadata_only"
        and s.relevance in ("direct", "partial", "background")
        and bool(s.subquestion_ids)
    )


def counts(sources: list[Source]) -> dict:
    pool = [s for s in sources if effective(s)]
    return dict(
        effective=len(pool),
        by_bucket=dict(Counter(s.bucket for s in pool)),
        by_channel=dict(Counter(p for s in pool for p in s.providers)),
        groups=len({s.independence_group_id for s in pool}),
        confirmed_groups=len({s.independence_group_id for s in pool if s.grouping_confidence == "confirmed"}),
        uncertain_documents=sum(s.grouping_confidence == "uncertain" for s in pool),
    )
