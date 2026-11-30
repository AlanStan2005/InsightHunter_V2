"""An online, same-B0 initial-candidate comparison with raw denominators."""

from __future__ import annotations

import argparse
import time

from pydantic import BaseModel, Field

from src.config import RunConfig, Settings
from src.discovery import ValidationPlan, evidence_rows
from src.evidence import valid_evidence
from src.incubation import meaningful
from src.review import Pair
from src.schemas import Evidence, Source, statement
from src.services import Calls, LLMClient, ServiceFailure
from src.storage import Store


class BaselineCandidate(BaseModel):
    claim: str
    answer_relevance: str
    answer_explanation: str
    seed_evidence_ids: list[str]
    scope: str
    mechanism: str
    strategic_implication: str
    validation_plan: ValidationPlan


class Baseline(BaseModel):
    candidates: list[BaselineCandidate] = Field(max_length=8)


class Duplicates(BaseModel):
    baseline: list[Pair]
    v2: list[Pair]


def metrics(items, allowed, pairs):
    n = len(items)
    citations = [eid for h in items for eid in h["seed_evidence_ids"]]
    complete = [sum(meaningful(v) for v in h["validation_plan"].values()) for h in items]
    ids = {h["candidate_id"] for h in items}
    known = {
        frozenset((p.first, p.second)): p for p in pairs if p.first != p.second and {p.first, p.second} <= ids
    }
    return dict(
        candidate_count=n,
        anchored_candidates={
            "numerator": sum(bool(set(h["seed_evidence_ids"]) & allowed) for h in items),
            "denominator": n,
        },
        locatable_citations={
            "numerator": sum(i in allowed for i in citations),
            "denominator": len(citations),
        },
        filled_validation_fields={"numerator": sum(complete), "denominator": 6 * n},
        complete_designs={"numerator": complete.count(6), "denominator": n},
        duplicate_pairs={
            "numerator": sum(p.overlap == 2 for p in known.values()),
            "reviewed": len(known),
            "possible": n * (n - 1) // 2,
        },
        pair_reasons=[p.model_dump() for p in known.values()],
    )


def compare(store):
    if store.get("comparison"):
        return store.get("comparison")
    cfg = RunConfig.model_validate(store.get("config"))
    b0 = store.get("B0")
    graph = store.get("graph")
    if not graph or graph["next_node"] != "done":
        raise ValueError("研究尚未完成")
    calls = Calls(store, cfg, Settings.local())
    llm = LLMClient(calls)
    v2 = store.get("candidates")
    rows = evidence_rows(b0)
    before = calls.usage["attempts"].copy()
    start = time.monotonic()
    raw = llm.ask(
        "baseline",
        dict(
            materials=rows,
            limit=len(v2),
            subquestions=b0["plan"]["subquestions"],
            claims=[(c["normalized_statement"], c["evidence_ids"]) for c in b0["claims"]],
        ),
        Baseline,
    )
    bl = []
    for i, h in enumerate(raw.candidates[: len(v2)], 1):
        try:
            statement(h.claim)
        except ValueError:
            continue
        bl.append(h.model_dump() | {"candidate_id": f"B{i:02}", "research_question": cfg.research_question})
    payload = lambda items: [(h["candidate_id"], h["claim"], h["scope"], h["mechanism"]) for h in items]
    pairs = (
        llm.ask("paircheck", dict(baseline=payload(bl), v2=payload(v2)), Duplicates)
        if max(len(bl), len(v2)) >= 2
        else Duplicates(baseline=[], v2=[])
    )
    sources = {s.source_id: s for s in map(Source.model_validate, b0["sources"])}
    allowed = {
        e.evidence_id for e in map(Evidence.model_validate, b0["evidence"]) if valid_evidence(e, sources)
    }
    histories = graph["candidate_histories"]
    after = [
        dict(
            candidate_id=r["candidate"]["candidate_id"],
            E=(r["score"] or {}).get("E"),
            F=(r["score"] or {}).get("F"),
            L=(r["score"] or {}).get("L"),
            status=r["status"],
        )
        for r in histories.values()
    ]
    result = dict(
        research_question=cfg.research_question,
        B0=b0["fingerprint"],
        model=llm.model,
        baseline_candidates=bl,
        baseline_raw_count=len(raw.candidates),
        baseline=metrics(bl, allowed, pairs.baseline),
        v2_initial=metrics(v2, allowed, pairs.v2),
        v2_after_incubation=after,
        v2_result_counts={
            s: sum(r["status"] == s for r in graph["results"])
            for s in sorted({r["status"] for r in graph["results"]})
        },
        v2_extra_searches=sum(len(p["queries"]) for p in store.get("supplements", {}).values()),
        pre_comparison_calls=before,
        comparison_calls={k: n - before.get(k, 0) for k, n in calls.usage["attempts"].items()},
        comparison_seconds=round(time.monotonic() - start, 2),
        baseline_additional_retrieval=0,
        scope_note="指标比较初始候选。引用有效率指 ID 与原文可定位；语义支持仍需核读。基线未接受额外补证或终审，未比较两种流程的通过率。",
    )
    store.put("comparison", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    store = Store(p.parse_args().run_id)
    try:
        with store.exclusive():
            r = compare(store)
        print(
            "Baseline",
            r["baseline"]["candidate_count"],
            "V2",
            r["v2_initial"]["candidate_count"],
            "seconds",
            r["comparison_seconds"],
        )
    except ServiceFailure as error:
        print(str(error))
        raise SystemExit(1)
