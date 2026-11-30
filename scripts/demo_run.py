"""Start a separate online hypothesis review from a frozen, real discovery pool."""
import argparse
import time

from src.config import RunConfig, Settings, now
from src.discovery import Seeds, admit_seeds, evidence_rows
from src.pool import PoolBuilder
from src.replay import load_view
from src.retrieval import SearchProvider
from src.services import Calls, LLMClient
from src.storage import Store
from src.workflow import run_graph


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",default="embodied-standard")
    p.add_argument("--run-id",default="embodied-demo")
    args=p.parse_args()
    parent,store=Store(args.source),Store(args.run_id)
    if parent.run_id==store.run_id:
        p.error("请为新实验使用不同编号")
    with store.exclusive():
        if (store.path / "replay.json").exists():
            p.error("此编号用于回放，请为新实验使用不同编号")
        view=load_view(parent)
        b0,old=view["B0"],view["graph"]
        if not b0 or "fingerprint" not in b0:
            p.error("需要完整冻结语料；精简包可用 scripts.research --exploratory 从头启动")
        cfg=RunConfig.create(b0["research_question"],mode="quick",review_profile="exploratory",
                             cutoff=view["config"]["cutoff"],candidate_limit=4)
        origin=dict(source=args.source,fingerprint=b0["fingerprint"],profile="exploratory",final_threshold=cfg.final_threshold)
        if store.get("config") and store.get("experiment")!=origin:
            p.error("此编号属于其他实验")
        if not store.get("experiment"):
            store.put("experiment",origin)
            store.put("config",cfg.model_dump(mode="json"))
            store.put("B0",b0)
        calls=Calls(store,cfg,Settings.local())
        llm=LLMClient(calls)
        begin=time.monotonic()
        if not store.get("graph"):
            signals,common=old["signals"],old["consensus"]
            ids={i for s in signals for i in s["evidence_ids"]}
            rows=[r for r in evidence_rows(b0) if r["id"] in ids]
            drafts=llm.ask("demo_seed",dict(signals=signals,evidence=rows,limit=cfg.candidate_limit,
                       common_answers=[(f["consensus_id"],f["statement"]) for f in common]),Seeds)
            seeds=admit_seeds(drafts,signals,b0,cfg.candidate_limit)
            store.put("candidates",seeds)
            store.put("signals",signals)
            store.put("consensus",common)
            store.put("graph",dict(run_id=store.run_id,research_question=cfg.research_question,config=cfg.model_dump(mode="json"),
                B0=b0["fingerprint"],subquestions=b0["plan"]["subquestions"],claims=[c["claim_id"] for c in b0["claims"]],
                consensus=common,signals=signals,candidate_queue=seeds,active_candidate=None,candidate_histories={},
                provisional_pool=[],final_reviews={},results=[],events=[],next_node="choose"))
            store.event("seed","已复用冻结资料并在线生成独立候选",count=len(seeds))
        result=run_graph(PoolBuilder(calls,llm,SearchProvider(calls)))
        store.event("cli","探索档实验结束",seconds=round(time.monotonic()-begin,2))
        print([r["status"] for r in result["results"]])


if __name__=="__main__":
    main()
