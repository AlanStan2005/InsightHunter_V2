"""Optional local browser acceptance. Requires playwright and an installed Chromium browser."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from scripts.scan_secrets import contains_key, local_credentials
from src.replay import load_view
from src.storage import Store


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="embodied-quick")
    ap.add_argument("--url", default="http://127.0.0.1:8512")
    ap.add_argument("--browser")
    ap.add_argument("--screenshot", action="store_true")
    args = ap.parse_args()
    store = Store(args.run_id)
    keys = local_credentials()
    options = [
        args.browser,
        os.environ.get("PROGRAMFILES", "") + "/Google/Chrome/Application/chrome.exe",
        os.environ.get("PROGRAMFILES(X86)", "") + "/Microsoft/Edge/Application/msedge.exe",
    ]
    executable = next((x for x in options if x and Path(x).is_file()), None)
    record = {"run_id": args.run_id, "tabs": [], "downloads": [], "external_requests": []}
    before = hashlib.sha256((store.path / "usage.json").read_bytes()).hexdigest()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=executable, headless=True)
        ctx = browser.new_context(
            locale="zh-CN", accept_downloads=True, viewport={"width": 1536, "height": 1060}
        )

        def route(r):
            if urlsplit(r.request.url).hostname in ("127.0.0.1", "localhost"):
                r.continue_()
            else:
                record["external_requests"].append(urlsplit(r.request.url).hostname)
                r.abort()

        ctx.route("**/*", route)
        page = ctx.new_page()
        page.set_default_timeout(20000)
        page.goto(args.url)
        page.get_by_role("tab", name="总览与流程").wait_for()
        select = page.get_by_role("combobox", name="运行记录")
        select.click()
        page.get_by_role("option", name=args.run_id, exact=True).click()
        page.get_by_text(args.run_id, exact=False).first.wait_for()
        page.get_by_role("tab", name="总览与流程").click()
        page.get_by_role("heading", name="检索覆盖").wait_for()
        if args.screenshot:
            out = store.path / "screenshots"
            out.mkdir(exist_ok=True)
            def screenshot(name):
                assert not contains_key(page.locator("body").inner_text().encode(), keys), "截图文本命中凭据"
                data = page.screenshot(path=str(out / name), animations="disabled")
                record.setdefault("screenshots", {})[name] = hashlib.sha256(data).hexdigest()
            screenshot("overview.png")
        for name in ["总览与流程", "信源与证据", "共识与弱信号", "洞察孵化", "最终洞察"]:
            page.get_by_role("tab", name=name).click()
            record["tabs"].append(name)
            if name == "信源与证据":
                category = page.get_by_role("combobox", name="来源类别")
                category.click()
                page.get_by_role("option", name="学术研究", exact=True).click()
                page.keyboard.press("Escape")
                page.get_by_text("份匹配材料", exact=False).first.wait_for()
                record["filter"] = "来源类别/学术研究"
            if name == "洞察孵化" and args.screenshot:
                tab = page.get_by_role("tabpanel", name=name)
                entry = tab.locator("details summary").first
                if entry.count():
                    entry.click()
                screenshot("incubation.png")
            if name == "最终洞察":
                graph = load_view(store)["graph"]
                counts = [
                    len(graph["signals"]), len(graph["candidate_histories"]),
                    len(graph["provisional_pool"]),
                    sum(r["status"] in ("exploratory", "final") for r in graph["results"]),
                ]
                expect(page.locator(".ih-funnel-band strong")).to_have_text([str(n) for n in counts])
                page.get_by_text("按暂存项看三重检验", exact=True).click()
                if graph["provisional_pool"]:
                    expect(page.get_by_role("table").filter(has_text="反证检查")).to_be_visible()
                else:
                    expect(page.get_by_text("暂存池为空", exact=False)).to_be_visible()
                expect(page.locator('[data-testid="stException"]')).to_have_count(0)
                record["funnel_counts"] = counts
        for label, extension in [("下载 Markdown 报告", "md"), ("下载 JSON 证据记录", "json")]:
            with page.expect_download() as received:
                page.get_by_role("button", name=label).click()
            download = received.value
            content = Path(download.path()).read_bytes()
            if extension == "json":
                data = json.loads(content)
                assert data["run_id"] == args.run_id and data["format"] == "quote-replay-v1"
            else:
                assert Store(args.run_id).get("config")["research_question"] in content.decode("utf-8")
            record["downloads"].append(dict(file=download.suggested_filename, bytes=len(content)))
        page.get_by_text("在线研究", exact=True).first.click()
        page.get_by_role("textbox", name="研究问题").fill("具身智能大脑")
        page.get_by_role("button", name="开始在线研究").click()
        page.get_by_text("请填写有研究对象的具体问句", exact=False).wait_for()
        record["invalid_input_stopped"] = True
        browser.close()
    after = hashlib.sha256((store.path / "usage.json").read_bytes()).hexdigest()
    assert before == after, "回放或输入校验产生了额外调用"
    record["usage_unchanged"] = True
    store.put("browser_qa", record)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
