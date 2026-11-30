from __future__ import annotations

from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field

from .config import RunConfig
from .evidence import effective
from .schemas import Source, statement

Answer = Literal["direct", "partial", "background"]


class Frame(BaseModel):
    statement: str
    answer_relevance: Answer
    answer_explanation: str
    scope: str
    subquestion_ids: list[str]
    anchor_claim_ids: list[str]
    comparable_source_ids: list[str]


class Frames(BaseModel):
    frames: list[Frame] = Field(max_length=8)


class Vote(BaseModel):
    consensus_id: str
    evidence_id: str
    stance: Literal["S", "O", "M"]
    reason: str


class Votes(BaseModel):
    votes: list[Vote]


class SignalDraft(BaseModel):
    kind: Literal["minority", "anomaly", "cross_source", "overlooked_condition"]
    evidence_ids: list[str]
    observed_fact: str
    reference_consensus_ids: list[str]
    common_answer: str = ""
    why_interesting: str
    answer_relevance: Answer
    caveats: str


class Signals(BaseModel):
    signals: list[SignalDraft] = Field(max_length=12)


class ValidationPlan(BaseModel):
    scope: str = ""
    metric: str = ""
    direction_or_comparator: str = ""
    time_window: str = ""
    data_method: str = ""
    failure_condition: str = ""


class Seed(BaseModel):
    claim: str
    seed_signal_ids: list[str]
    seed_evidence_ids: list[str]
    answers_question: bool
    answer_relevance: Answer
    answer_explanation: str
    entity: str
    scope: str
    time: str
    contrast: str
    mechanism: str
    strategic_implication: str
    validation_plan: ValidationPlan
    search_gaps: list[str]


class Seeds(BaseModel):
    candidates: list[Seed] = Field(max_length=8)


def question_docs(b0):
    return {s["source_id"]: s for s in b0["sources"] if effective(Source.model_validate(s))}


def evidence_rows(b0):
    sources = {s["source_id"]: s for s in b0["sources"]}
    return [
        dict(
            id=e["evidence_id"],
            doc=e["source_id"],
            quote=e["exact_quote"],
            scope=e["scope"],
            group=sources[e["source_id"]]["independence_group_id"],
            quality=e["source_quality"],
            level=sources[e["source_id"]]["text_level"],
        )
        for e in b0["evidence"]
    ]


def freeze_frames(frames: Frames, b0: dict) -> list[dict]:
    docs = question_docs(b0)
    claims = {c["claim_id"]: c for c in b0["claims"]}
    sq = {sub["id"] for sub in b0["plan"]["subquestions"]}
    output, known = [], set()
    for frame in frames.frames:
        try:
            text = statement(frame.statement)
        except ValueError:
            continue
        if text in known or frame.answer_relevance == "background" or not frame.answer_explanation.strip():
            continue
        if not frame.anchor_claim_ids or not set(frame.anchor_claim_ids) <= claims.keys():
            continue
        if all(claims[c]["answer_relevance"] == "background" for c in frame.anchor_claim_ids):
            continue
        sub = set(frame.subquestion_ids) & sq
        candidates = [
            docs[sid]
            for sid in dict.fromkeys(frame.comparable_source_ids)
            if sid in docs and sub.intersection(docs[sid]["subquestion_ids"])
        ]
        groups = sorted(
            {s["independence_group_id"] for s in candidates if s["grouping_confidence"] == "confirmed"}
        )
        output.append(
            frame.model_dump()
            | dict(
                consensus_id=f"A{len(output) + 1:02}",
                research_question=b0["research_question"],
                related_source_ids=[s["source_id"] for s in candidates],
                related_groups=groups,
                uncertain_sources=[
                    s["source_id"] for s in candidates if s["grouping_confidence"] == "uncertain"
                ],
                global_effective=len(docs),
                class_distribution=dict(Counter(s["bucket"] for s in candidates)),
            )
        )
        known.add(text)
    return output


def tally(frame: dict, votes: list[Vote], b0: dict, config: RunConfig) -> dict:
    ev = {e["evidence_id"]: e for e in b0["evidence"]}
    sources = {s["source_id"]: s for s in b0["sources"]}
    groups = {g: [] for g in frame["related_groups"]}
    for vote in votes:
        entry = ev.get(vote.evidence_id)
        if (
            vote.consensus_id != frame["consensus_id"]
            or not entry
            or entry["source_id"] not in frame["related_source_ids"]
        ):
            continue
        s = sources[entry["source_id"]]
        if s["grouping_confidence"] == "confirmed" and s["independence_group_id"] in groups:
            groups[s["independence_group_id"]].append(vote.model_dump() | {"source_id": s["source_id"]})
    decisions = {}
    support_categories = set()
    for gid, records in groups.items():
        stance = {v["stance"] for v in records}
        label = "U" if not stance else (next(iter(stance)) if len(stance) == 1 else "M")
        decisions[gid] = dict(stance=label, evidence=records)
        if label == "S":
            support_categories.update(sources[v["source_id"]]["bucket"] for v in records)
    counts = Counter(v["stance"] for v in decisions.values())
    s, o, m, u = (counts[k] for k in "SOMU")
    n = len(groups)
    ratio, share = s / (s + o) if s + o else None, s / n if n else None
    qualified = bool(
        n >= config.consensus_min_n
        and s >= config.consensus_min_s
        and ratio is not None
        and ratio >= config.consensus_stance
        and share >= config.consensus_share
    )
    broad = len(support_categories - {"unknown"}) >= 2
    return frame | dict(
        N=n,
        S=s,
        O=o,
        M=m,
        U=u,
        stance_rate=ratio,
        support_share=share,
        coverage=(s + o + m) / n if n else None,
        qualified=qualified,
        label=("较广泛支持" if broad else "局部/单类共识") if qualified else "共识线索/证据不足",
        group_votes=decisions,
    )


def grounded_signals(drafts: Signals, b0: dict, consensus: list[dict]) -> list[dict]:
    rows = {e["id"]: e for e in evidence_rows(b0)}
    sources = {s["source_id"]: s for s in b0["sources"]}
    refs = {a["consensus_id"]: a for a in consensus}
    result = []
    for draft in drafts.signals:
        ids = list(dict.fromkeys(draft.evidence_ids))
        if (
            not ids
            or not set(ids) <= rows.keys()
            or draft.answer_relevance == "background"
            or not set(draft.reference_consensus_ids) <= refs.keys()
        ):
            continue
        if not draft.reference_consensus_ids and not draft.common_answer.strip():
            continue
        groups = {
            rows[i]["group"] for i in ids if sources[rows[i]["doc"]]["grouping_confidence"] == "confirmed"
        }
        if draft.kind == "cross_source" and len(groups) < 2:
            continue
        frequency = None
        # An exact B0 stance tally is meaningful only when the signal itself is the counted answer.
        if draft.kind == "minority":
            matches = [
                a
                for a in consensus
                if any(
                    v["evidence_id"] in ids and v["stance"] == "S"
                    for g in a["group_votes"].values()
                    for v in g["evidence"]
                )
            ]
            if any(a["qualified"] for a in matches):
                continue
            if len(matches) == 1 and matches[0]["S"] and matches[0]["N"]:
                a = matches[0]
                if a["S"] > 3 and a["support_share"] >= 0.20:
                    continue
                frequency = dict(
                    supporting_groups=a["S"], related_groups=a["N"], consensus_id=a["consensus_id"]
                )
        result.append(
            draft.model_dump()
            | dict(
                signal_id=f"W{len(result) + 1:02}",
                evidence_ids=ids,
                research_question=b0["research_question"],
                frequency_in_B0=frequency,
                confirmed_anchor_groups=len(groups),
            )
        )
    return result


def admit_seeds(seeds: Seeds, signals: list[dict], b0: dict, limit: int) -> list[dict]:
    by_id = {s["signal_id"]: s for s in signals}
    evidence = {e["evidence_id"]: e for e in b0["evidence"]}
    result, known = [], set()
    for seed in seeds.candidates:
        try:
            text = statement(seed.claim)
        except ValueError:
            continue
        if (
            not seed.answers_question
            or seed.answer_relevance == "background"
            or not seed.answer_explanation.strip()
        ):
            continue
        if not seed.seed_signal_ids or not set(seed.seed_signal_ids) <= by_id.keys():
            continue
        anchors = set().union(*(by_id[i]["evidence_ids"] for i in seed.seed_signal_ids))
        if not seed.seed_evidence_ids or not set(seed.seed_evidence_ids) <= (anchors & evidence.keys()):
            continue
        key = "".join(text.casefold().split()).rstrip("。.")
        if key in known:
            continue
        known.add(key)
        result.append(
            seed.model_dump()
            | dict(
                research_question=b0["research_question"],
                version=1,
                parent_id=None,
                status="queued",
                answer_relevance=seed.answer_relevance,
            )
        )
    result.sort(
        key=lambda h: (
            max(evidence[e]["source_quality"] for e in h["seed_evidence_ids"]),
            h["answer_relevance"] == "direct",
            bool(h["strategic_implication"].strip()),
        ),
        reverse=True,
    )
    for n, h in enumerate(result, 1):
        h["candidate_id"] = h["lineage_id"] = f"H{n:02}"
    return result[:limit]


def discover(builder, b0: dict) -> tuple[list, list, list]:
    store, llm, config = builder.store, builder.llm, builder.config
    docs = question_docs(b0)
    materials = [
        dict(
            doc=s["source_id"],
            title=s["title"],
            sub=s["subquestion_ids"],
            bucket=s["bucket"],
            group=s["independence_group_id"],
        )
        for s in docs.values()
    ]
    claims = [
        dict(
            id=c["claim_id"],
            text=c["normalized_statement"],
            sub=c["subquestion_id"],
            scope=c["scope"],
            relevance=c["answer_relevance"],
        )
        for c in b0["claims"]
    ]
    frames = store.get("denominators")
    if frames is None:
        draft = llm.ask(
            "consensus",
            dict(
                claims=claims,
                documents=materials,
                subquestions=b0["plan"]["subquestions"],
                clusters=[c for c in b0["clusters"] if len(c["claim_ids"]) > 1],
            ),
            Frames,
        )
        frames = freeze_frames(draft, b0)
        store.put("denominators", frames)
    rows = evidence_rows(b0)
    votes = (
        llm.ask(
            "stances",
            dict(
                frames=[
                    {k: f[k] for k in ("consensus_id", "statement", "scope", "related_source_ids")}
                    for f in frames
                ],
                evidence=rows,
            ),
            Votes,
        )
        if frames
        else Votes(votes=[])
    )
    consensus = [tally(f, votes.votes, b0, config) for f in frames]
    store.put("consensus", consensus)
    references = [
        {k: c[k] for k in ("consensus_id", "statement", "scope", "label", "S", "O", "M", "U", "N")}
        for c in consensus
    ]
    proposed = llm.ask("signals", dict(common_answers=references, evidence=rows), Signals)
    signals = grounded_signals(proposed, b0, consensus)
    store.put("signals", signals)
    limit = min(config.candidate_limit, max(0, (builder.calls.remaining("llm") - 1) // 4))
    seed = (
        llm.ask(
            "seed",
            dict(
                signals=signals,
                common_answers=references,
                limit=limit,
                evidence=[r for r in rows if any(r["id"] in s["evidence_ids"] for s in signals)],
            ),
            Seeds,
        )
        if signals and limit
        else Seeds(candidates=[])
    )
    candidates = admit_seeds(seed, signals, b0, limit)
    store.put(
        "discovery_audit",
        dict(
            frames=len(frames),
            proposed_signals=len(proposed.signals),
            admitted_signals=len(signals),
            proposed_seeds=len(seed.candidates),
            admitted_seeds=len(candidates),
            budget_limit=limit,
        ),
    )
    store.put("candidates", candidates)
    return consensus, signals, candidates
