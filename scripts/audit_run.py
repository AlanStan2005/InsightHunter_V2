"""Offline integrity check for an online run's frozen sources and citations."""

import argparse
from collections import Counter

from src.config import RunConfig
from src.evidence import counts, valid_evidence
from src.schemas import Claim, Evidence, Source
from src.storage import Store, digest


def audit(store: Store) -> dict:
    replay = store.get("replay", {})
    config = RunConfig.model_validate(store.get("config", replay.get("config")))
    snapshot = store.get("B0", replay.get("B0"))
    if not snapshot:
        raise ValueError("B0 尚未冻结")
    key = "excerpt_fingerprint" if "excerpt_fingerprint" in snapshot else "fingerprint"
    original = snapshot.get("original_fingerprint", snapshot[key])
    assert snapshot[key] == digest({k: v for k, v in snapshot.items() if k != key}, 40), (
        "B0 校验和"
    )
    assert snapshot["research_question"] == config.research_question, "原问题"
    sources = {s.source_id: s for s in map(Source.model_validate, snapshot["sources"])}
    evidence = {e.evidence_id: e for e in map(Evidence.model_validate, snapshot["evidence"])}
    claims = list(map(Claim.model_validate, snapshot["claims"]))
    assert all(valid_evidence(e, sources) for e in evidence.values()), "引文或偏移"
    assert all(e.evidence_id in sources[e.source_id].evidence_ids for e in evidence.values()), "引文反向链接"
    assert all(s.publication_date is None or s.publication_date <= config.cutoff for s in sources.values()), (
        "未来材料"
    )
    assert all(
        c.research_question == config.research_question and set(c.evidence_ids) <= evidence.keys()
        for c in claims
    ), "原问题或观点引用"
    assert Counter(cid for group in snapshot["clusters"] for cid in group["claim_ids"]) == Counter(
        c.claim_id for c in claims
    ), "归并遗漏"
    assert counts(list(sources.values()))["effective"] == snapshot["stats"]["effective"], "有效文档口径"
    result = {
        "run_id": store.run_id,
        "effective": snapshot["stats"]["effective"],
        "quotes_checked": len(evidence),
        "claims_checked": len(claims),
        "clusters": len(snapshot["clusters"]),
        "fingerprint": original,
    }
    graph = store.get("graph", replay.get("graph"))
    if graph and graph["next_node"] == "done":
        for pool in store.get("supplements", replay.get("supplements", {})).values():
            assert pool["research_question"] == config.research_question, "追加检索漂移"
            sources.update({s.source_id: s for s in map(Source.model_validate, pool["sources"])})
            evidence.update({e.evidence_id: e for e in map(Evidence.model_validate, pool["evidence"])})
            assert all(c["research_question"] == config.research_question for c in pool["claims"]), (
                "新增观点漂移"
            )
        assert all(valid_evidence(e, sources) for e in evidence.values()), "补证引用定位"
        assert (
            graph["research_question"] == config.research_question and graph["B0"] == original
        )
        for c in graph["consensus"]:
            assert c["N"] == sum(c[k] for k in "SOMU") and c["N"] == len(c["related_groups"]), "共识分母"
        for signal in graph["signals"]:
            assert set(signal["evidence_ids"]) <= evidence.keys() and signal["evidence_ids"], "信号锚点"
        for record in graph["candidate_histories"].values():
            for h in (record["original"], record["candidate"]):
                assert h["research_question"] == config.research_question and h["seed_evidence_ids"], (
                    "候选漂移"
                )
                assert set(h["seed_evidence_ids"]) <= evidence.keys()
            assert sum(ev["event"] == "mutation" for ev in record["history"]) <= config.mutations, "变异次数"
            for ev in record["history"]:
                if ev["event"] == "evaluation":
                    assert all(row["evidence_id"] in evidence for row in ev["score"]["ledger"]), "账本引用"
        assert len(graph["results"]) == len(graph["candidate_histories"]), "候选未退出"
        assert len(graph["final_reviews"]) == len(graph["provisional_pool"]), "终审记录"
        result.update(
            total_quotes=len(evidence),
            status_counts=dict(Counter(r["status"] for r in graph["results"])),
            signals=len(graph["signals"]),
            provisional=len(graph["provisional_pool"]),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    print(audit(Store(p.parse_args().run_id)))
