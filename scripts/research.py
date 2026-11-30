import argparse
import sys
import time

from src.config import DEFAULT_QUESTION, RunConfig, Settings
from src.pool import PoolBuilder
from src.retrieval import SearchProvider, canonical_url
from src.services import Calls, LLMClient, ServiceFailure
from src.storage import Store


def main():
    parser = argparse.ArgumentParser(description="InsightHunter V2 在线研究及零调用回放")
    parser.add_argument("--question", default=None)
    parser.add_argument("--mode", choices=["quick", "standard"], default=None)
    parser.add_argument("--run-id")
    parser.add_argument("--exploratory", action="store_true", help="采用事先声明的探索档门槛")
    parser.add_argument("--stage", choices=["plan", "pool", "full"], default="full")
    parser.add_argument(
        "--minimal", action="store_true", help="小额在线联调：缩小材料目标、检索预算和候选上限"
    )
    parser.add_argument("--url", action="append", default=[])
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    store = Store(args.run_id or Store.fresh_id())
    if args.replay:
        report = store.path / "report.md"
        if report.is_file():
            print(report.read_text(encoding="utf-8"))
            return 0
        public = store.get("replay")
        if public and public.get("report"):
            print(public["report"])
            return 0
        b0 = store.get("B0")
        if b0:
            print(b0["research_question"], b0["stats"])
            return 0
        print("此编号尚无可回放结果")
        return 1
    with store.exclusive():
        if (store.path / "replay.json").exists() and not (store.path / "B0.json").exists():
            parser.error("该编号是精简历史回放。在线研究请使用新的运行编号。")
        saved = store.get("config")
        if saved:
            config = RunConfig.model_validate(saved)
            if (args.question and args.question != config.original_input) or (
                args.mode and args.mode != config.mode
            ):
                parser.error("该编号已有配置，请使用新编号启动不同研究")
        else:
            if any(not canonical_url(url) for url in args.url):
                parser.error("手工 URL 需为不含凭据的公开网页")
            limits = (
                dict(
                    target_min=3,
                    target_max=6,
                    base_searches=3,
                    candidate_limit=1,
                    rounds=1,
                    mutations=0,
                    max_search=6,
                    max_extract=4,
                    max_academic=2,
                    max_llm=17,
                )
                if args.minimal
                else {}
            )
            config = RunConfig.create(
                args.question or DEFAULT_QUESTION, args.mode or "quick", manual_urls=tuple(args.url),
                review_profile="exploratory" if args.exploratory else "strict", **limits
            )
        calls = Calls(store, config, Settings.local())
        calls.public(config.model_dump(mode="json"))
        store.put("config", config.model_dump(mode="json"))
        start = time.monotonic()
        print(store.run_id, config.research_question, flush=True)
        try:
            builder = PoolBuilder(calls, LLMClient(calls), SearchProvider(calls))
            if args.stage == "plan":
                builder.plan()
            elif args.stage == "pool":
                print(builder.build()["stats"], flush=True)
            else:
                from src.workflow import run_graph

                run_graph(builder)
        except (ServiceFailure, ValueError, RuntimeError) as exc:
            reason = str(exc) if isinstance(exc, ServiceFailure) else type(exc).__name__
            store.event("stop", "运行暂停", reason=reason)
            print("运行暂停", reason, flush=True)
            return 1
        finally:
            store.event("cli", "本次执行结束", seconds=round(time.monotonic() - start, 2), stage=args.stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
