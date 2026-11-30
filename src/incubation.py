from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from .discovery import ValidationPlan
from .evidence import deduplicate, group_origins, paper_same, valid_evidence
from .pool import dumps
from .schemas import Evidence, Plan, Source, statement
from .storage import digest


class TargetQuery(BaseModel):
    text: str = Field(min_length=3, max_length=400)
    provider: Literal["tavily", "openalex", "arxiv"] = "tavily"
    intent: Literal["neutral", "alternative", "support"]
    bucket: str = "broad"
    domains: list[str] = Field(default_factory=list, max_length=10)


class GapPlan(BaseModel):
    restatement: str
    answers_question: bool
    answer_explanation: str
    key_relation: str
    comparative: bool
    existing_evidence_ids: list[str]
    gap: str
    alternative: str
    needs_search: bool
    queries: list[TargetQuery] = Field(max_length=2)
    counter_and_prior_art_query: str = Field(min_length=3, max_length=400)
    validation_plan: ValidationPlan


class LedgerRow(BaseModel):
    evidence_id: str
    role: Literal["direct", "indirect", "against", "background", "irrelevant"]
    same_scope: bool
    key_relation: bool
    compares_alternatives: bool
    reason: str
    shared_origin_with: str | None = None
    decisive: bool = False


class Assessment(BaseModel):
    answers_question: bool
    answer_explanation: str
    ledger: list[LedgerRow]
    validation_plan: ValidationPlan
    observable: bool
    feasible: bool
    mechanism: str
    limitations: str
    alternative_explanation: str
    alternative_addressed: bool
    fatal_logic_error: bool
    remaining_gap: str
    further_search_informative: bool
    mutation_hint: str = ""
    reason: str


class Mutation(BaseModel):
    propose: bool
    claim: str = ""
    change: Literal["scope", "core", "none"] = "none"
    new_evidence_ids: list[str] = Field(default_factory=list)
    answers_question: bool = False
    answer_explanation: str = ""
    answer_relevance: Literal["direct", "partial", "background"] = "background"
    reason: str = ""
    mechanism: str = ""
    scope: str = ""
    contrast: str = ""
    strategic_implication: str = ""
    validation_plan: ValidationPlan = Field(default_factory=ValidationPlan)


def corpus(store, b0):
    pools = [b0, *store.get("supplements", {}).values()]
    sources = {s["source_id"]: Source.model_validate(s) for p in pools for s in p["sources"]}
    evidence = {e["evidence_id"]: Evidence.model_validate(e) for p in pools for e in p["evidence"]}
    return sources, evidence


def cards(sources, evidence):
    return {
        eid: dict(
            id=eid,
            doc=e.source_id,
            quote=e.exact_quote,
            scope=e.scope,
            quality=e.source_quality,
            quality_reason=e.quality_reason,
            level=sources[e.source_id].text_level,
            pool=e.pool,
            title=sources[e.source_id].title,
            group=sources[e.source_id].independence_group_id,
            group_status=sources[e.source_id].grouping_confidence,
        )
        for eid, e in evidence.items()
        if valid_evidence(e, sources)
    }


def keywords(text: str) -> set[str]:
    value = text.casefold()
    han = re.findall(r"[\u3400-\u9fff]+", value)
    return set(re.findall(r"[a-z0-9]{3,}", value)) | {p[i : i + 2] for p in han for i in range(len(p) - 1)}


def select_cards(all_cards, text, priority=(), limit=36):
    tokens = keywords(text)
    priority = list(dict.fromkeys(i for i in priority if i in all_cards))

    def rank(item):
        words = keywords(item["scope"] + " " + item["quote"] + " " + item["title"])
        return (len(words & tokens), item["quality"], item["level"] != "search_snippet")

    ordered = sorted(all_cards.values(), key=rank, reverse=True)
    ids = list(dict.fromkeys([*priority, *(r["id"] for r in ordered)]))
    return [all_cards[i] for i in ids[:limit]]


def supplement(
    builder,
    b0,
    candidate: dict,
    label: str,
    queries: list[TargetQuery],
    *,
    force_search=False,
    reserve_search=0,
    reserve_llm=0,
):
    store, cfg = builder.store, builder.config
    saved = store.get("supplements", {})
    if label in saved:
        return saved[label]
    sources, old_evidence = corpus(store, b0)
    sqid = (
        b0["plan"]["subquestions"][0]["id"]
        if not candidate["seed_evidence_ids"]
        else next(
            (
                c["subquestion_id"]
                for c in b0["claims"]
                if set(c["evidence_ids"]).intersection(candidate["seed_evidence_ids"])
            ),
            b0["plan"]["subquestions"][0]["id"],
        )
    )
    raw = []
    start_idx = len(builder.queries)
    for query in queries:
        provider = "tavily" if force_search else query.provider
        raw += builder.fetch(
            provider,
            query.text,
            query.bucket,
            sqid,
            pool=label,
            domains=query.domains,
            limit=8,
            reserve=reserve_search,
        )
        if provider in ("openalex", "arxiv") and not raw:
            raw += builder.fetch(
                "tavily",
                query.text,
                "academic",
                sqid,
                pool=label,
                domains=query.domains,
                limit=8,
                reserve=reserve_search,
            )
    queries_run = builder.queries[start_idx:]
    unique, duplicates = deduplicate(raw)
    items, reused, original_groups = [], [], {}

    def add(s, prior=None):
        s = s.model_copy(deep=True)
        s.source_id = "D-" + digest([label, s.canonical_url], 12)
        s.pool, s.evidence_ids = label, []
        if prior:
            original_groups[s.source_id] = prior
        items.append(s)

    for item in unique:
        prior = next(
            (
                s
                for s in sources.values()
                if (
                    s.canonical_url == item.canonical_url
                    or item.canonical_url in s.aliases
                    or paper_same(s, item)
                )
            ),
            None,
        )
        if prior:
            reused += prior.evidence_ids
            if prior.text_level in ("abstract", "full_text") and prior.evidence_ids:
                continue
        add(item, prior)
        if len(items) >= (4 if cfg.mode == "quick" else 6):
            break
    # Try full text for search-snippet anchors as well as newly retrieved pages.
    anchor_docs = [
        sources[old_evidence[e].source_id] for e in candidate["seed_evidence_ids"] if e in old_evidence
    ]
    for anchor in [] if force_search else anchor_docs:
        if anchor.text_level == "search_snippet" and not any(
            s.canonical_url == anchor.canonical_url for s in items
        ):
            upgraded = next(
                (
                    s
                    for s in sources.values()
                    if s.canonical_url == anchor.canonical_url and s.text_level == "full_text"
                ),
                None,
            )
            if upgraded:
                reused += upgraded.evidence_ids
            else:
                add(anchor, anchor)
                items.insert(0, items.pop())
    limits = store.get("round_extract_limits", {})
    if label not in limits:
        limits[label] = min(builder.calls.remaining("extract"), 3 if cfg.mode == "quick" else 5)
        store.put("round_extract_limits", limits)
    extraction_limit = limits[label]
    extract_failures = builder.enrich(items, extraction_limit)
    extract_gaps = [s.source_id for s in items if s.text_level in ("metadata_only", "search_snippet")]
    items = [
        s
        for s in items
        if not (
            s.source_id in original_groups
            and s.passages == original_groups[s.source_id].passages
            and original_groups[s.source_id].evidence_ids
        )
    ]
    new_ev, new_claims = (
        builder.extract_claims(items, Plan.model_validate(b0["plan"]), reserve=reserve_llm)
        if items
        else ([], [])
    )
    group_origins(items)
    for s in items:
        prev = original_groups.get(s.source_id) or next(
            (
                p
                for p in sources.values()
                if (s.origin_quote and len(s.origin_quote) >= 22 and s.origin_quote == p.origin_quote)
                or (len(" ".join(s.passages)) >= 100 and s.passages == p.passages)
            ),
            None,
        )
        if prev:
            s.independence_group_id = prev.independence_group_id
            s.original_origin_id = prev.original_origin_id or prev.source_id
            if prev.grouping_confidence == "confirmed":
                s.grouping_confidence = "confirmed"
            s.grouping_basis = "既有材料或同一原始起源：" + prev.source_id
    prior_keys = {(sources[e.source_id].independence_group_id, e.exact_quote) for e in old_evidence.values()}
    index = {s.source_id: s for s in items}
    novel = [
        e.evidence_id
        for e in new_ev
        if (index[e.source_id].independence_group_id, e.exact_quote) not in prior_keys
    ]
    result = dict(
        pool=label,
        research_question=cfg.research_question,
        sources=dumps(items),
        evidence=dumps(new_ev),
        claims=dumps(new_claims),
        new_ids=novel,
        reused_ids=sorted(set(reused)),
        queries=queries_run,
        duplicates=duplicates,
        extract_failures=extract_failures,
        remaining_snippets=extract_gaps,
        targeted_search_completed=any(q["status"] == "ok" for q in queries_run),
        search_had_hits=any(q.get("usable_urls", 0) > 0 for q in queries_run),
    )
    store.put("supplements", saved | {label: result})
    return result


def meaningful(s: str) -> bool:
    return s.strip().casefold() not in {
        "",
        "无",
        "暂无",
        "未知",
        "待定",
        "n/a",
        "none",
        "unknown",
        "tbd",
        "不详",
        "待补充",
    }


def is_comparative(candidate, plan) -> bool:
    return bool(
        plan.get("comparative")
        or re.search(
            r"更难|最难|最不易|相较|相比|比.{1,30}更|harder|hardest|more .* than|most difficult",
            candidate["claim"],
            re.I,
        )
    )


def grade(candidate, plan, review: Assessment, sources, evidence, allowed) -> dict:
    valid, invalid = [], []
    comparative = is_comparative(candidate, plan)
    for row in review.ledger:
        eid = row.evidence_id
        if eid not in allowed or eid not in evidence or not valid_evidence(evidence[eid], sources):
            invalid.append(eid)
            continue
        e, s = evidence[eid], sources[evidence[eid].source_id]
        role = row.role
        if role == "direct" and (
            not row.same_scope or not row.key_relation or comparative and not row.compares_alternatives
        ):
            role = "indirect" if row.same_scope else "background"
        valid.append(
            row.model_dump()
            | dict(
                role=role,
                group=s.independence_group_id,
                group_status=s.grouping_confidence,
                level=s.text_level,
                quality=e.source_quality,
                doc=s.source_id,
                quote=e.exact_quote,
                scope=e.scope,
            )
        )
    # Explicit shared-data dependencies reduce the effective number of independent groups.
    groups = {r["evidence_id"]: r["group"] for r in valid}
    parent = {g: g for g in groups.values()}

    def root(g):
        while g != parent[g]:
            g = parent[g]
        return g

    for row in valid:
        other = row.get("shared_origin_with")
        if other in groups:
            parent[root(row["group"])] = root(groups[other])
    for r in valid:
        r["counted_group"] = root(r["group"])
    support = [r for r in valid if r["role"] in ("direct", "indirect") and r["same_scope"]]
    eligible = [
        r for r in support if r["group_status"] == "confirmed" and r["key_relation"] and r["quality"] >= 1
    ]
    direct = [
        r
        for r in eligible
        if r["role"] == "direct"
        and r["level"] in ("abstract", "full_text")
        and (not comparative or r["compares_alternatives"])
    ]
    e_score = 2 if direct and len({r["counted_group"] for r in eligible}) >= 2 else int(bool(support))
    design = review.validation_plan.model_dump()
    f_score = int(
        review.observable and meaningful(design["metric"]) and meaningful(design["direction_or_comparator"])
    )
    if f_score and review.feasible and all(meaningful(x) for x in design.values()):
        f_score = 2
    l_score = int(
        not review.fatal_logic_error and meaningful(review.mechanism) and meaningful(review.limitations)
    )
    if l_score and review.alternative_addressed and meaningful(review.alternative_explanation):
        l_score = 2
    decisive = any(
        r["role"] == "against"
        and r["decisive"]
        and r["same_scope"]
        and r["key_relation"]
        and r["quality"] >= 1
        and r["level"] in ("abstract", "full_text")
        for r in valid
    )
    permissible = (
        review.answers_question
        and e_score == 2
        and f_score == 2
        and l_score >= 1
        and not decisive
        and not invalid
    )
    return dict(
        E=e_score,
        F=f_score,
        L=l_score,
        S_inc=round((e_score + f_score + l_score) / 6 * 100, 2),
        ledger=valid,
        invalid_ids=invalid,
        decisive_against=decisive,
        eligible=permissible,
        answers_question=review.answers_question,
        answer_explanation=review.answer_explanation,
        validation_plan=design,
        reason=review.reason,
        remaining_gap=review.remaining_gap,
        informative=review.further_search_informative,
        mutation_hint=review.mutation_hint,
        mechanism=review.mechanism,
        limitations=review.limitations,
        alternative=review.alternative_explanation,
    )


def route_score(score, *, round_no, max_rounds, new_ids, can_mutate, has_budget):
    if score["eligible"]:
        return "provisional"
    if not score["answers_question"]:
        return "rejected"
    if not has_budget:
        return "watchlist"
    if (
        not score["decisive_against"]
        and round_no < max_rounds
        and meaningful(score["remaining_gap"])
        and score["informative"]
    ):
        return "continue"
    if new_ids and can_mutate and meaningful(score["mutation_hint"]):
        return "mutate"
    return "rejected" if score["decisive_against"] else "watchlist"


def apply_mutation(candidate, change: Mutation, new_ids) -> dict | None:
    if (
        not change.propose
        or change.change == "none"
        or not change.answers_question
        or change.answer_relevance == "background"
        or not change.new_evidence_ids
        or not set(change.new_evidence_ids) <= set(new_ids)
        or not all(
            meaningful(s)
            for s in (change.reason, change.answer_explanation, change.contrast, change.strategic_implication)
        )
    ):
        return None
    try:
        claim = statement(change.claim)
    except ValueError:
        return None
    if claim == candidate["claim"]:
        return None
    child = candidate | dict(
        claim=claim,
        version=candidate["version"] + 1,
        status="queued",
        seed_evidence_ids=list(dict.fromkeys(candidate["seed_evidence_ids"] + change.new_evidence_ids)),
    )
    for field in (
        "answer_relevance",
        "answer_explanation",
        "mechanism",
        "scope",
        "contrast",
        "strategic_implication",
        "validation_plan",
    ):
        child[field] = change.model_dump()[field]
    if change.change == "core":
        child.update(
            candidate_id=candidate["lineage_id"] + "-M1", parent_id=candidate["candidate_id"], version=1
        )
    return child
