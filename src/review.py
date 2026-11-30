from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .incubation import cards, corpus


class Critique(BaseModel):
    answers_question: bool
    completes_evidence_check: bool
    strength: Literal["0", "1", "2", "unknown"]
    counter_evidence_ids: list[str]
    checked_evidence_ids: list[str]
    reason: str
    critical_citations_valid: bool
    support_still_holds: bool
    validation_still_feasible: bool
    prior_art_ids: list[str]
    limitations: str


class Increment(BaseModel):
    candidate_id: str
    answers_question: bool
    I: int = Field(ge=0, le=2)
    consensus_ids: list[str]
    known_evidence_ids: list[str]
    reason: str
    already_common: bool


class Pair(BaseModel):
    first: str
    second: str
    overlap: int = Field(ge=0, le=2)
    reason: str


class Portfolio(BaseModel):
    increments: list[Increment]
    pairs: list[Pair]


def verify_critic(critique: Critique, added: dict, allowed: dict) -> dict:
    result = critique.model_dump()
    returned = set(critique.counter_evidence_ids + critique.prior_art_ids + critique.checked_evidence_ids)
    material = set(added["reused_ids"]) | {e["evidence_id"] for e in added["evidence"]}
    reviewed_retrieval = material.intersection(critique.checked_evidence_ids)
    if (
        not added["targeted_search_completed"]
        or not added["search_had_hits"]
        or not returned <= allowed.keys()
        or not reviewed_retrieval
        or not critique.completes_evidence_check
    ):
        result["strength"] = "unknown"
    elif critique.strength in ("1", "2") and not critique.counter_evidence_ids:
        result["strength"] = "unknown"
    elif critique.strength == "2" and not any(
        allowed[i]["quality"] >= 1 and allowed[i]["level"] in ("full_text", "abstract")
        for i in critique.counter_evidence_ids
    ):
        result["strength"] = "unknown"
    return result | dict(
        search_completed=added["targeted_search_completed"],
        queries=added["queries"],
        pool=added["pool"],
        reviewer="同一 DeepSeek 模型的另一次调用",
    )


def finalise(provisional, critics, portfolio: Portfolio, consensus, cfg, allowed_ids):
    increments = {i.candidate_id: i for i in portfolio.increments}
    refs = {c["consensus_id"]: c for c in consensus}
    ids = [p["candidate"]["candidate_id"] for p in provisional]
    pairs = {}
    for pair in portfolio.pairs:
        key = tuple(sorted((pair.first, pair.second)))
        if pair.first in ids and pair.second in ids and pair.first != pair.second and key not in pairs:
            pairs[key] = pair
    matrix = {
        a: {
            b: (
                2
                if a == b
                else (pairs[tuple(sorted((a, b)))].overlap if tuple(sorted((a, b))) in pairs else None)
            )
            for b in ids
        }
        for a in ids
    }
    items = []
    for p in provisional:
        h, score = p["candidate"], p["score"]
        cid = h["candidate_id"]
        critic, inc = critics.get(cid, {}), increments.get(cid)
        strength = critic.get("strength", "unknown")
        status, reason, final_score = "watchlist", "终审检索或必需语义判断未完成", None
        increment = inc.I if inc else None
        valid_inc = (
            inc and set(inc.consensus_ids) <= refs.keys() and set(inc.known_evidence_ids) <= allowed_ids
        )
        if valid_inc and inc.already_common:
            increment = 0
        if valid_inc and strength in ("0", "1", "2"):
            r = {"0": 100, "1": 50, "2": 0}[strength]
            dims = [score["E"] * 50, score["F"] * 50, score["L"] * 50, increment * 50, r]
            final_score = round(sum(w * v for w, v in zip(cfg.final_weights, dims)), 2)
            if strength == "2":
                status, reason = "disputed", "终审发现可信的决定性反证"
            elif not (critic["answers_question"] and inc.answers_question):
                status, reason = "rejected", "终审判断偏离原始问题"
            elif not (
                critic["search_completed"]
                and critic["critical_citations_valid"]
                and critic["support_still_holds"]
                and critic["validation_still_feasible"]
                and score["eligible"]
            ):
                reason = "关键引用、支撑关系、验证设计或检索未通过复核"
            elif increment < 1 or final_score < cfg.final_threshold:
                reason = "共识增量不足或总分未达预设门槛"
            elif cfg.review_profile == "exploratory" and inc.consensus_ids:
                status, reason = "exploratory", "相对本次语料中的常见回答有增量，仍需独立比较资料验证"
            elif cfg.review_profile == "exploratory":
                reason = "缺少可定位的语料内常见回答参照"
            elif not any(refs[i]["qualified"] for i in inc.consensus_ids):
                status, reason = "emerging", "有证据的新兴假设，共识参照不足"
            else:
                status, reason = "final", "满足预设规则，待未来验证"
        items.append(
            dict(
                candidate=h,
                score=score,
                critic=critic,
                increment=inc.model_dump() if inc else None,
                I=increment,
                S_final=final_score,
                status=status,
                reason=reason,
            )
        )
    keep = []
    for item in sorted(
        items,
        key=lambda x: (
            x["S_final"] or 0,
            sum(r["quality"] for r in x["score"]["ledger"] if r["role"] == "direct"),
            x["score"]["S_inc"],
        ),
        reverse=True,
    ):
        if item["status"] not in ("final", "emerging", "exploratory"):
            continue
        cid = item["candidate"]["candidate_id"]
        overlap = next((ref for ref in keep if matrix[cid][ref] == 2), None)
        if overlap:
            item.update(
                status="duplicate", reason="核心判断重复，保留证据更强的 " + overlap, representative=overlap
            )
        elif any(matrix[cid][ref] is None for ref in keep):
            item.update(status="watchlist", reason="与另一暂存项的语义去冗余尚未完成")
        else:
            keep.append(cid)
    return items, dict(matrix=matrix, pairs=[p.model_dump() for p in pairs.values()])


def portfolio_review(builder, b0, provisional, critics, consensus):
    if not provisional:
        return [], {"matrix": {}, "pairs": []}
    sources, evidence = corpus(builder.store, b0)
    all_cards = cards(sources, evidence)
    candidates = [
        dict(
            id=p["candidate"]["candidate_id"],
            claim=p["candidate"]["claim"],
            scope=p["candidate"]["scope"],
            mechanism=p["candidate"]["mechanism"],
            contrast=p["candidate"]["contrast"],
            prediction=p["score"]["validation_plan"],
            decision=p["candidate"]["strategic_implication"],
        )
        for p in provisional
    ]
    prior = {i for c in critics.values() for i in c.get("prior_art_ids", [])}
    data = dict(
        candidates=candidates,
        critics=critics,
        prior_art=[all_cards[i] for i in prior if i in all_cards],
        common_answers=[
            {k: c[k] for k in ("consensus_id", "statement", "scope", "label", "N", "S")} for c in consensus
        ],
    )
    response = builder.llm.ask("portfolio", data, Portfolio)
    return finalise(provisional, critics, response, consensus, builder.config, set(all_cards))
