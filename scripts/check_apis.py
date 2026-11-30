"""Real API probes. Only sanitized statuses and numeric usage are printed."""

import argparse
import sys
import time

from pydantic import BaseModel

from src.config import DEFAULT_QUESTION, RunConfig, Settings, now
from src.retrieval import SearchProvider
from src.services import Calls, LLMClient, failure
from src.storage import Store


class Probe(BaseModel):
    ok: bool


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=None, help="复用指定检查的已成功请求")
    parser.add_argument("--only", nargs="+", choices=["deepseek", "search", "extract", "openalex", "arxiv"])
    args = parser.parse_args()
    store = Store(args.run_id or "smoke-" + Store.fresh_id())
    status = store.get("api_status", {})
    with store.exclusive():
        calls = Calls(store, RunConfig.create(DEFAULT_QUESTION, timeout=30), Settings.local())
        provider = SearchProvider(calls)

        def probe(name):
            if name == "deepseek":
                llm = LLMClient(calls)
                result = llm.ask("smoke", {}, Probe, max_tokens=96)
                return result.ok, {"model": llm.model}
            if name == "extract":
                raw = provider.extract(["https://arxiv.org/abs/2307.15818"], DEFAULT_QUESTION)
                count = sum(bool(row["text"].strip()) for row in raw["results"])
                return bool(count), {"documents_with_text": count}
            channel = "tavily" if name == "search" else name
            data = provider.search(channel, "robot learning", limit=3)
            return bool(data), {"results": len(data)}

        for name in args.only or ["deepseek", "search", "extract", "openalex", "arxiv"]:
            if name in ("arxiv", "openalex") and not getattr(calls.settings, name):
                status[name] = {"ok": False, "detail": "配置禁用", "time": now()}
            else:
                start = time.monotonic()
                try:
                    ok, details = probe(name)
                    status[name] = dict(ok=ok, **details)
                    if not ok:
                        status[name]["detail"] = "接口可达，但未返回有效材料"
                except Exception as exc:
                    status[name] = dict(ok=False, detail=str(failure(name, exc)))
                status[name].update(time=now(), seconds=round(time.monotonic() - start, 2))
            store.put("api_status", status)
            print(store.run_id, name, status[name], flush=True)
    return int(any(not status[k]["ok"] for k in ("deepseek", "search", "extract") if k in status))


if __name__ == "__main__":
    sys.exit(main())
