"""Replay a technically interrupted, unscored candidate in isolation against its original B0 and budget."""
import argparse
import time

from src.config import RunConfig, Settings, now
from src.pool import PoolBuilder
from src.retrieval import SearchProvider
from src.services import Calls, LLMClient
from src.storage import Store
from src.workflow import run_graph


def retest(store: Store, lineage: str):
    g=store.get("graph")
    record=g["candidate_histories"][lineage]
    event=record["history"][-1]
    if record["score"] is not None or event["event"]!="pending" or event["node"]!="supplement":
        raise ValueError("该入口复测在第一次补证中断且尚未评分的候选")
    cfg=RunConfig.model_validate(store.get("config"))
    diag=Store("retest-"+lineage,store.path/"private")
    calls=Calls(store,cfg,Settings.local())
    report=store.get("repair_check",{})
    if report.get("online_retest"):
        return report["online_retest"]
    with diag.exclusive():
        if not diag.get("graph"):
            before=list(g["candidate_histories"])
            previous=set(before[:before.index(lineage)])
            pools={k:v for k,v in store.get("supplements",{}).items() if k.split("-")[0] in previous}
            diag.put("B0",store.get("B0"))
            diag.put("config",g["config"])
            diag.put("supplements",pools)
            h=record["candidate"]|{"status":"queued"}
            plan=next(e for e in record["history"] if e["event"]=="plan")
            active=dict(candidate=h,original=record["original"],round_no=plan["round"],mutations=0,
                        history=[plan],new_ids=[],status="incubating",plan=plan["plan"],
                        counter_query=plan["plan"]["counter_and_prior_art_query"])
            # A matching, previously-paid extraction batch can still be read at zero remaining units.
            label=f'{h["candidate_id"]}-v{h["version"]}-r{active["round_no"]}'
            diag.put("round_extract_limits",{label:3 if cfg.mode=="quick" else 5})
            diag.put("graph",g|dict(run_id=diag.run_id,next_node="supplement",active_candidate=active,
                     candidate_queue=[],candidate_histories={},provisional_pool=[],final_reviews={},
                     results=[],redundancy={},events=[]))
            diag.put("start_usage",dict(attempts=calls.usage["attempts"].copy(),tokens=calls.usage["provider_usage"].copy(),
                                        cache_hits=calls.usage["cache_hits"]))
        start=diag.get("start_usage")
        builder=PoolBuilder(calls,LLMClient(calls),SearchProvider(calls))
        # All requests still use the parent's content-addressed cache and remaining global budget.
        builder.store=diag
        begin=time.monotonic()
        result=run_graph(builder)["results"][0]
        score=result.get("score") or {}
        evidence=[e for p in diag.get("supplements").values() if p["pool"].startswith(lineage+"-") for e in p["evidence"]]
        summary=dict(time=now(),parent_run=store.run_id,original_status=record["status"],original_reason=record["reason"],
              B0=g["B0"],status=result["status"],reason=result["reason"],
              scores={k:score.get(k) for k in ("E","F","L","S_inc")},checked_quotes=len(evidence),
              extra_attempts={k:v-start["attempts"].get(k,0) for k,v in calls.usage["attempts"].items()},
              additional_usage={k:v-start["tokens"].get(k,0) for k,v in calls.usage["provider_usage"].items()},
              cache_hits=calls.usage["cache_hits"]-start["cache_hits"],seconds=round(time.monotonic()-begin,2),
              note="同一 B0 与运行总预算下的故障复测，独立记录谱系结果。")
        store.put("repair_check",report|{"online_retest":summary})
        return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("lineage")
    args=p.parse_args()
    s=Store(args.run_id)
    with s.exclusive():
        output=retest(s,args.lineage)
    print(output)
