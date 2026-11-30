"""Use scripted semantic judgments to force graph branches that real online runs need not take."""

from types import SimpleNamespace

from src import workflow
from src.discovery import ValidationPlan
from src.incubation import GapPlan, Mutation
from src.review import Critique, Increment, Portfolio
from src.storage import Store
from test_decisions import CFG, PLAN, assessment, h, sample


def test_langgraph_branches_and_zero_call_replay(tmp_path, monkeypatch):
    ss, ee, b0 = sample()
    b0.update(
        fingerprint="fixture", stats={"effective": 10, "target": [8, 12], "by_bucket": {"academic": 10}}
    )
    s = Store("mock-graph", tmp_path)
    cfg = CFG.model_copy(update={"rounds": 2})
    b0["claims"][0]["evidence_ids"] = ["e1"]
    calls = SimpleNamespace(remaining=lambda kind: 90, usage={"units": {}})
    fake = SimpleNamespace(store=s, config=cfg, build=lambda: b0, calls=calls, queries=[])
    seeds = [h() | dict(candidate_id=i, lineage_id=i) for i in ("H01", "H02", "H03")]
    monkeypatch.setattr(workflow, "discover", lambda *_: ([], [], seeds))
    gaps = []

    def ask(prompt, data, schema, **kwargs):
        if prompt == "gaps":
            cid = data["candidate"]["candidate_id"]
            gaps.append(cid)
            return GapPlan(
                restatement=data["candidate"]["claim"],
                answers_question=cid != "H03",
                answer_explanation="合成范围",
                key_relation="A 比 B 更耗时",
                comparative=True,
                existing_evidence_ids=["e1", "e2"],
                gap="追加一项实测",
                alternative="规模差异",
                needs_search=cid == "H02",
                queries=[],
                counter_and_prior_art_query="A B counterexamples",
                validation_plan=ValidationPlan(**PLAN),
            )
        if prompt == "assess":
            cid = data["candidate"]["candidate_id"]
            if cid == "H01":
                return assessment()
            return assessment(ledger=assessment().ledger[:1], mutation_hint="合成新证据指向相邻范围")
        if prompt == "mutation":
            return Mutation(
                propose=True,
                claim="在小批量模拟范围，甲资源的复制比乙需要更久。",
                change="core",
                new_evidence_ids=["e2"],
                answers_question=True,
                answer_explanation="仍比较复制周期",
                answer_relevance="partial",
                reason="模拟数据改变解释变量",
                mechanism="批量差异",
                scope="小批量",
                contrast="增加适用条件",
                strategic_implication="影响工期",
                validation_plan=ValidationPlan(**PLAN),
            )
        if prompt == "critic":
            return Critique(
                answers_question=True,
                completes_evidence_check=True,
                strength="2",
                counter_evidence_ids=["e2"],
                checked_evidence_ids=["e2"],
                reason="同范围的模拟反证",
                critical_citations_valid=True,
                support_still_holds=False,
                validation_still_feasible=True,
                prior_art_ids=[],
                limitations="合成数据",
            )
        if prompt == "portfolio":
            return Portfolio(
                increments=[
                    Increment(
                        candidate_id="H01",
                        answers_question=True,
                        I=1,
                        consensus_ids=[],
                        known_evidence_ids=[],
                        reason="有增量",
                        already_common=False,
                    )
                ],
                pairs=[],
            )
        raise AssertionError(prompt)

    fake.llm = SimpleNamespace(ask=ask)

    def supplement(builder, b0, candidate, label, queries, **opts):
        return dict(
            pool=label,
            new_ids=["e2"],
            reused_ids=["e2"],
            evidence=[],
            queries=[{"status": "ok", "query": "模拟"}],
            targeted_search_completed=True,
            search_had_hits=True,
        )

    monkeypatch.setattr(workflow, "supplement", supplement)
    final = workflow.run_graph(fake)
    assert final["next_node"] == "done" and final["research_question"] == CFG.research_question
    assert gaps == ["H01", "H02", "H02", "H02-M1", "H03"]
    assert list(final["candidate_histories"]) == ["H01", "H02", "H03"]
    assert [r["status"] for r in final["results"]] == ["disputed", "watchlist", "rejected"]
    assert sum(ev["node"] == "mutate" for ev in final["events"]) == 1
    assert len(final["final_reviews"]) == 1 and len(final["provisional_pool"]) == 1
    fake.build = lambda: (_ for _ in ()).throw(AssertionError("replay invoked retrieval"))
    fake.llm = None
    assert workflow.run_graph(fake) == s.get("graph") and (s.path / "report.md").is_file()
