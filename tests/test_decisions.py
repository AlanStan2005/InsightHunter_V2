"""规则验收用合成证据，与在线案例分开。"""

import pytest

from src.config import DEFAULT_QUESTION, RunConfig, normalize_question
from src.discovery import (
    Frame,
    Frames,
    Seed,
    Seeds,
    SignalDraft,
    Signals,
    ValidationPlan,
    Vote,
    admit_seeds,
    freeze_frames,
    grounded_signals,
    tally,
)
from src.evidence import from_result
from src.incubation import Assessment, LedgerRow, Mutation, apply_mutation, grade, route_score
from src.review import Critique, Increment, Pair, Portfolio, finalise, verify_critic
from src.schemas import Evidence, statement

CFG = RunConfig.create(DEFAULT_QUESTION)
CLAIM = "在合成测试范围内，获得甲资源比建立乙资源更耗时。"
PLAN = dict(
    scope="甲乙两次测试",
    metric="重建工作日",
    direction_or_comparator="甲比乙耗时更长",
    time_window="测试发起后一年",
    data_method="独立核验两组工单",
    failure_condition="甲耗时不高于乙",
)


def sample():
    ss, ee = {}, {}
    for i in range(1, 11):
        s = from_result(
            dict(
                url=f"https://example.org/p/{i}",
                title=f"Independent study {i}",
                text=f"Group {i} took more time for A than B.",
                text_level="abstract",
            ),
            "openalex",
            "Q01",
            CFG,
            "A B",
        )
        s.relevance, s.subquestion_ids = "partial", (["q"] if i <= 9 else ["other"])
        if i == 9:
            s.grouping_confidence = "uncertain"
        e = Evidence(
            evidence_id=f"e{i}",
            source_id=s.source_id,
            exact_quote=s.passages[0],
            passage=0,
            start=0,
            end=len(s.passages[0]),
            evidence_kind="experiment",
            scope="模拟",
            source_quality=2,
            quality_reason="fixture",
            pool="B0",
        )
        s.evidence_ids = [e.evidence_id]
        ss[s.source_id], ee[e.evidence_id] = s, e
    b0 = dict(
        research_question=DEFAULT_QUESTION,
        plan={"subquestions": [{"id": "q"}, {"id": "other"}]},
        sources=[s.model_dump(mode="json") for s in ss.values()],
        evidence=[e.model_dump() for e in ee.values()],
        claims=[dict(claim_id="c", answer_relevance="partial")],
    )
    return ss, ee, b0


def seed():
    return Seed(
        claim=CLAIM,
        seed_signal_ids=["w"],
        seed_evidence_ids=["e1"],
        answers_question=True,
        answer_relevance="partial",
        answer_explanation="比较两种资源",
        entity="甲乙",
        scope="合成试验",
        time="一年",
        contrast="补充重建耗时",
        mechanism="迁移需另行试验",
        strategic_implication="评估复制周期",
        validation_plan=ValidationPlan(**PLAN),
        search_gaps=["独立重建记录"],
    )


def h():
    return seed().model_dump() | dict(
        candidate_id="H01", lineage_id="H01", parent_id=None, version=1, research_question=DEFAULT_QUESTION
    )


def assessment(**overrides):
    rows = [
        LedgerRow(
            evidence_id=e,
            role="direct",
            same_scope=True,
            key_relation=True,
            compares_alternatives=True,
            reason="合成的配对比较",
        )
        for e in ("e1", "e2")
    ]
    values = dict(
        answers_question=True,
        answer_explanation="同范围",
        ledger=rows,
        validation_plan=PLAN,
        observable=True,
        feasible=True,
        mechanism="过程机制",
        limitations="仅样本内",
        alternative_explanation="规模不同",
        alternative_addressed=False,
        fatal_logic_error=False,
        remaining_gap="范围迁移",
        further_search_informative=True,
        reason="规则测试",
    )
    return Assessment(**(values | overrides))


def test_question_and_declarative_contract():
    for raw in ("具身智能大脑", "具身智能大脑？", ""):
        with pytest.raises(ValueError):
            normalize_question(raw)
    original = "仓储机器人部署要多久"
    cfg = RunConfig.create(original)
    assert cfg.original_input == original and cfg.research_question == original + "？"
    assert normalize_question("Which deployment costs recur?") == "Which deployment costs recur?"
    with pytest.raises(ValueError):
        RunConfig(original_input=original, research_question="哪个渠道更好？")
    with pytest.raises(ValueError):
        statement(DEFAULT_QUESTION)
    with pytest.raises(ValueError):
        statement("部署成本")
    with pytest.raises(ValueError):
        statement("具身智能行业的产业格局")


def test_prefixed_denominator_mixed_and_unstated():
    ss, ee, b = sample()
    frames = Frames(
        frames=[
            Frame(
                statement=CLAIM,
                scope="合成范围",
                subquestion_ids=["q"],
                answer_relevance="partial",
                answer_explanation="合成",
                anchor_claim_ids=["c"],
                comparable_source_ids=list(ss),
            )
        ]
    )
    f = freeze_frames(frames, b)[0]
    votes = [
        Vote(consensus_id="A01", evidence_id=f"e{i}", stance=s, reason="fixture")
        for i, s in [(1, "S"), (1, "S"), (2, "S"), (3, "S"), (4, "O"), (5, "M"), (9, "S"), (10, "S")]
    ]
    a = tally(f, votes, b, CFG)
    assert (a["N"], a["S"], a["O"], a["M"], a["U"]) == (8, 3, 1, 1, 3)
    assert a["coverage"] == 5 / 8 and a["support_share"] == 3 / 8 and a["stance_rate"] == 0.75
    assert a["qualified"] and a["global_effective"] == 10 and len(a["uncertain_sources"]) == 1
    assert tally(f, [], b, CFG)["stance_rate"] is None
    votes.append(Vote(consensus_id="A01", evidence_id="e1", stance="O", reason="冲突"))
    assert tally(f, votes, b, CFG)["M"] == 2


def test_grounded_signals_and_seed_filters():
    ss, ee, b = sample()

    def sig(kind, ids):
        return SignalDraft(
            kind=kind,
            evidence_ids=ids,
            observed_fact="实际给定的模拟片段",
            reference_consensus_ids=[],
            common_answer="材料中另一种判断",
            why_interesting="适用边界",
            answer_relevance="partial",
            caveats="测试",
        )

    drafts = Signals(
        signals=[
            sig("cross_source", ["e1"]),
            sig("cross_source", ["e1", "e2"]),
            sig("anomaly", []),
            sig("anomaly", ["invented"]),
        ]
    )
    result = grounded_signals(drafts, b, [])
    assert len(result) == 1 and result[0]["frequency_in_B0"] is None
    good = seed()
    signal = [dict(signal_id="w", evidence_ids=["e1"])]
    bad = [
        good.model_copy(update=v)
        for v in (
            dict(answers_question=False),
            dict(answer_relevance="background"),
            dict(seed_evidence_ids=["e8"]),
            dict(seed_signal_ids=[]),
            dict(claim=DEFAULT_QUESTION),
        )
    ]
    out = admit_seeds(Seeds(candidates=[good, *bad]), signal, b, 4)
    assert len(out) == 1 and out[0]["research_question"] == DEFAULT_QUESTION


def test_scores_and_comparative_support():
    ss, ee, _ = sample()

    def score(a):
        return grade(h(), {"comparative": True}, a, ss, ee, {"e1", "e2"})

    a = assessment()
    s = score(a)
    assert (s["E"], s["F"], s["L"], s["S_inc"], s["eligible"]) == (2, 2, 1, 83.33, True)
    a.ledger[0].compares_alternatives = a.ledger[1].compares_alternatives = False
    assert score(a)["E"] == 1
    a = assessment()
    a.ledger[0].shared_origin_with = "e2"
    assert score(a)["E"] == 1
    a = assessment(validation_plan=PLAN | {"failure_condition": "待定"})
    assert score(a)["F"] == 1
    a.ledger[1].evidence_id = "invalid"
    assert score(a)["invalid_ids"] == ["invalid"] and not score(a)["eligible"]
    a = assessment()
    for e in list(ee.values())[:2]:
        ss[e.source_id].text_level = "search_snippet"
    assert score(a)["E"] == 1


def test_continue_stop_mutate_and_budget():
    ss, ee, _ = sample()
    s = grade(h(), {}, assessment(), ss, ee, set(ee))
    opts = dict(round_no=1, max_rounds=2, new_ids=["e2"], can_mutate=True, has_budget=True)
    assert route_score(s, **opts) == "provisional"
    s.update(eligible=False, mutation_hint="新证据支持范围限定")
    assert route_score(s, **opts) == "continue"
    assert route_score(s, **(opts | dict(round_no=2))) == "mutate"
    assert route_score(s, **(opts | dict(has_budget=False))) == "watchlist"
    assert route_score(s | {"answers_question": False}, **opts) == "rejected"
    assert route_score(s | {"decisive_against": True}, **(opts | dict(new_ids=[]))) == "rejected"


def test_mutation_lineage_and_new_evidence():
    values = dict(
        propose=True,
        claim="在小批量场景，甲资源所需的重建时间超过乙。",
        change="core",
        new_evidence_ids=["new"],
        answers_question=True,
        answer_relevance="partial",
        answer_explanation="解释同一比较",
        reason="出现新的工单",
        mechanism="场景差异",
        scope="小批量",
        contrast="补充边界",
        strategic_implication="改变选型",
    )
    assert apply_mutation(h(), Mutation(**values), []) is None
    core = apply_mutation(h(), Mutation(**values), ["new"])
    assert (
        core["parent_id"] == "H01"
        and core["candidate_id"] == "H01-M1"
        and core["research_question"] == DEFAULT_QUESTION
    )
    scoped = apply_mutation(h(), Mutation(**(values | {"change": "scope"})), ["new"])
    assert scoped["candidate_id"] == "H01" and scoped["version"] == 2 and "score" not in scoped


def test_critic_must_read_actual_dedicated_material():
    value = dict(
        answers_question=True,
        completes_evidence_check=True,
        strength="0",
        counter_evidence_ids=[],
        checked_evidence_ids=["e1"],
        reason="已核对",
        critical_citations_valid=True,
        support_still_holds=True,
        validation_still_feasible=True,
        prior_art_ids=[],
        limitations="样本范围",
    )
    added = dict(
        reused_ids=["e2"],
        evidence=[],
        targeted_search_completed=True,
        search_had_hits=True,
        queries=[],
        pool="critic",
    )
    allowed = {"e1": {"quality": 2, "level": "abstract"}, "e2": {"quality": 1, "level": "search_snippet"}}
    assert verify_critic(Critique(**value), added, allowed)["strength"] == "unknown"
    assert (
        verify_critic(Critique(**(value | {"checked_evidence_ids": ["e2"]})), added, allowed)["strength"]
        == "0"
    )
    assert (
        verify_critic(
            Critique(
                **(value | dict(strength="2", checked_evidence_ids=["e2"], counter_evidence_ids=["e2"]))
            ),
            added,
            allowed,
        )["strength"]
        == "unknown"
    )


def test_final_rejection_increment_emerging_and_greedy_redundancy():
    ss, ee, _ = sample()
    score = grade(h(), {}, assessment(), ss, ee, set(ee))
    items = [dict(candidate=h() | {"candidate_id": cid}, score=score) for cid in ("H01", "H02")]
    critic = dict(
        strength="0",
        search_completed=True,
        answers_question=True,
        critical_citations_valid=True,
        support_still_holds=True,
        validation_still_feasible=True,
    )
    inc = Increment(
        candidate_id="H01",
        answers_question=True,
        I=1,
        consensus_ids=["A"],
        known_evidence_ids=[],
        reason="边界",
        already_common=False,
    )

    def final(strength="0", i=1, qualified=True):
        p = Portfolio(
            increments=[
                inc.model_copy(update={"I": i}),
                inc.model_copy(update={"candidate_id": "H02", "I": i}),
            ],
            pairs=[Pair(first="H01", second="H02", overlap=2, reason="核心判断相同")],
        )
        return finalise(
            items,
            {h["candidate"]["candidate_id"]: critic | {"strength": strength} for h in items},
            p,
            [dict(consensus_id="A", qualified=qualified)],
            CFG,
            set(ee),
        )

    rows, matrix = final()
    assert rows[0]["S_final"] == 82.5 and [r["status"] for r in rows] == ["final", "duplicate"]
    assert matrix["matrix"]["H01"]["H02"] == matrix["matrix"]["H02"]["H01"] == 2
    assert final(strength="2")[0][0]["status"] == "disputed"
    assert final(strength="unknown")[0][0]["S_final"] is None
    assert final(i=0)[0][0]["status"] == "watchlist"
    assert final(qualified=False)[0][0]["status"] == "emerging"


@pytest.mark.parametrize("strength,reference,already_common,expected", [
    ("1", ["A"], False, "exploratory"),
    ("2", ["A"], False, "disputed"),
    ("unknown", ["A"], False, "watchlist"),
    ("1", [], False, "watchlist"),
    ("1", ["A"], True, "watchlist"),
])
def test_exploration_requires_checked_counter_and_reference(strength,reference,already_common,expected):
    cfg = RunConfig.create(DEFAULT_QUESTION, review_profile="exploratory")
    assert cfg.final_threshold == 50 and CFG.final_threshold == 70
    score = dict(E=1, F=2, L=1, eligible=True, ledger=[], S_inc=66.67)
    critic = dict(strength=strength, search_completed=True, answers_question=True,
                  critical_citations_valid=True, support_still_holds=True, validation_still_feasible=True)
    inc = Increment(candidate_id="H01", answers_question=True, I=1, consensus_ids=reference,
                    known_evidence_ids=["e1"], reason="合成测试", already_common=already_common)
    rows, _ = finalise([dict(candidate=h(), score=score)], {"H01": critic},
                       Portfolio(increments=[inc], pairs=[]), [dict(consensus_id="A",qualified=False)],
                       cfg, {"e1"})
    assert rows[0]["status"] == expected
