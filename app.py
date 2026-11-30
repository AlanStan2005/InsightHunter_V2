from __future__ import annotations

import json
from collections import Counter
import time

import streamlit as st

from src.config import BUCKET_NAMES, DEFAULT_QUESTION, ROOT, RunConfig, now
from src.replay import load_view, public_view, review_items, tables
from src.report import STATUS
from src.retrieval import canonical_url
from src.evidence import is_policy_page
from src.funnel import render_funnel
from src.storage import Store

st.set_page_config(
    page_title="InsightHunter V2 · 研究工作台", layout="wide", initial_sidebar_state="expanded"
)
st.markdown(
    """<style>
.block-container{max-width:1500px;padding-top:2.1rem;padding-bottom:3.5rem}
h1,h2,h3{letter-spacing:-.025em} [data-testid="stSidebar"]{border-right:1px solid #dce3e8}
[data-testid="stMetric"]{border-bottom:2px solid #c4dedb;padding:.4rem .2rem .7rem}
[data-testid="stMetricValue"]{font-variant-numeric:tabular-nums}
.stTabs [data-baseweb=tab]{padding-left:1rem;padding-right:1rem}
</style>""",
    unsafe_allow_html=True,
)

SNS = {
    "academic": "学术",
    "enterprise": "企业",
    "customer": "客户",
    "media": "媒体",
    "research_investment": "研究投资",
    "individual": "个人",
    "unknown": "未知",
    "primary": "一手",
    "secondary": "二手",
    "repost": "转载",
    "full_text": "正文节选",
    "abstract": "摘要",
    "search_snippet": "搜索片段",
    "metadata_only": "仅题录",
}
NODES = {
    "base": "冻结初始语料",
    "discover": "归纳共识及弱信号",
    "choose": "选择候选",
    "gap": "分析证据缺口",
    "supplement": "补充证据",
    "grade": "孵化评价",
    "mutate": "有限变异",
    "close": "候选归档",
    "critic": "最终反证",
    "portfolio": "去冗余与增量筛选",
    "report": "输出报告",
    "done": "完成",
}
SIGNAL_NAMES = {
    "minority": "少数观点",
    "anomaly": "异常或冲突",
    "cross_source": "跨来源连接",
    "overlooked_condition": "被忽略的条件",
}


def available():
    root = ROOT / "outputs"
    if not root.exists():
        return []
    return sorted(
        [
            p.name
            for p in root.iterdir()
            if p.is_dir()
            and ((p / "config.json").is_file() or (p / "replay.json").is_file())
            and not p.name.startswith("smoke-")
        ],
        key=lambda x: (
            x == "embodied-demo" and (root / x / "report.md").is_file(),
            x == "embodied-standard"
            and ((root / x / "report.md").is_file() or (root / x / "replay.json").is_file()),
            x == "embodied-quick",
            x,
        ),
        reverse=True,
    )


def online(store, cfg):
    from src.pool import PoolBuilder
    from src.retrieval import SearchProvider
    from src.services import Calls, LLMClient, ServiceFailure
    from src.config import Settings
    from src.workflow import run_graph

    try:
        with store.exclusive():
            start_time = time.monotonic()
            calls = Calls(store, cfg, Settings.local())
            calls.public(cfg.model_dump(mode="json"))
            store.put("config", cfg.model_dump(mode="json"))
            with st.status("研究进行中，可从历史记录查看已保存节点", expanded=True) as status:
                st.write("正在读取已成功的请求，按剩余预算执行。")

                def progress(event):
                    st.write(NODES.get(event["node"], event["node"]) + "　" + (event["candidate_id"] or ""))

                run_graph(PoolBuilder(calls, LLMClient(calls), SearchProvider(calls)), progress)
                store.event("ui_run", "交互研究已结束", seconds=round(time.monotonic() - start_time, 2))
                status.update(label="研究完成", state="complete", expanded=False)
    except (RuntimeError, ValueError) as exc:
        reason = (
            str(exc)
            if isinstance(exc, ServiceFailure) or str(exc).startswith("此运行")
            else type(exc).__name__
        )
        store.event("ui_stop", "在线运行暂停", reason=reason)
        st.error("在线运行暂停 · " + reason + "。检查本地接口状态后可继续此运行。")


def show_quote(eid, sources, evidence):
    if eid not in evidence:
        return
    e = evidence[eid]
    s = sources[e["source_id"]]
    st.text(e["exact_quote"])
    st.caption(
        f"{eid} · {SNS.get(s['text_level'], s['text_level'])} · 质量 {e['source_quality']}/2 · {e['quality_reason']}"
    )
    st.markdown(f"[查看原文](<{s['canonical_url']}>) · {s['source_id']} · {s['independence_group_id']}")


def human_check(view, store):
    items = review_items(view)
    if not items:
        return
    with st.expander("原文抽查与人工核读"):
        st.caption("打开原文，用连续短语定位。分别判断引文是否支持所引事实，再判断推断能走多远。")
        prior = view.get("human_review", {}).get("items", {})
        labels = ["未核读", "原文支持所引事实", "原文仅部分支持", "原文未支持", "无法定位或访问"]
        choices = {}
        with st.form("human-" + store.run_id):
            for item in items:
                key = item["kind"] + "-" + item["id"]
                st.markdown("**" + item["kind"] + " " + item["id"] + "**")
                st.write(item["claim"])
                st.text(item["quote"])
                st.markdown(f"[打开原始材料]({item['url']}) · {item['evidence_id']}")
                default = prior.get(key, {}).get("choice", "未核读")
                choices[key] = st.radio(
                    key + " 核读结果",
                    labels,
                    index=labels.index(default) if default in labels else 0,
                    horizontal=True,
                    key=store.run_id + key,
                )
            note = st.text_input("核读备注", value=view.get("human_review", {}).get("note", ""))
            save = st.form_submit_button("保存人工核读")
        if save:
            rows = {
                item["kind"] + "-" + item["id"]: item | {"choice": choices[item["kind"] + "-" + item["id"]]}
                for item in items
            }
            store.put("human_review", dict(time=now(), items=rows, note=note))
            st.success("核读记录已保存。")


runs = available()
with st.sidebar:
    st.title("InsightHunter V2")
    route = st.radio("研究模式", ["历史回放", "在线研究"], horizontal=True)
    if route == "历史回放":
        if not runs:
            st.info("暂无运行记录。选择在线研究可开始采集。")
            st.stop()
        rid = st.selectbox("运行记录", runs)
        st.button("刷新记录")
    else:
        mode = st.radio("采集规模", ["quick", "standard"], horizontal=True)
        profile=st.radio("证据门槛",["严格档","探索档"],horizontal=True)
        base = RunConfig.create(DEFAULT_QUESTION, mode)
        with st.form("new-study-" + mode):
            question = st.text_area("研究问题", DEFAULT_QUESTION, height=90)
            urls = st.text_area("手工公开 URL（每行一条，可留空）", height=75)
            with st.expander("预算与孵化轮次"):
                max_search = st.number_input("Tavily 搜索次数上限", 0, base.max_search, base.max_search)
                max_llm = st.number_input("模型调用上限", 0, base.max_llm, base.max_llm)
                max_extract = st.number_input("Extract 文档数上限", 0, base.max_extract, base.max_extract)
                limit = st.number_input("候选数上限", 0, 8, base.candidate_limit)
                rounds = st.number_input("原命题轮次", 1, 2, base.rounds)
                mutations = st.number_input("每条谱系变异上限", 0, 1, base.mutations)
            start = st.form_submit_button("开始在线研究", type="primary")
        if start:
            try:
                manual = tuple(line.strip() for line in urls.splitlines() if line.strip())
                if any(not canonical_url(u) for u in manual):
                    raise ValueError("请输入有效的公开 URL。")
                cfg = RunConfig.create(
                    question,
                    mode,
                    review_profile="exploratory" if profile=="探索档" else "strict",
                    manual_urls=manual,
                    max_search=max_search,
                    max_llm=max_llm,
                    max_extract=max_extract,
                    candidate_limit=limit,
                    rounds=rounds,
                    mutations=mutations,
                )
            except ValueError:
                st.error("请填写有研究对象的具体问句，并检查公开 URL。")
                st.stop()
            rid = Store.fresh_id()
            st.session_state.online_id = rid
        else:
            rid = st.session_state.get("online_id")
        pending = [
            r
            for r in runs
            if (ROOT / "outputs" / r / "config.json").exists()
            and not (ROOT / "outputs" / r / "report.md").exists()
        ]
        resume = False
        if pending:
            resume_id = st.selectbox("未完成的运行", pending)
            resume = st.button("继续所选运行")
            if resume:
                rid = st.session_state.online_id = resume_id
                cfg = RunConfig.model_validate(Store(rid).get("config"))
if route == "在线研究" and (start or resume):
    online(Store(rid), cfg)
if not rid:
    st.title("从一个具体问题开始研究")
    st.write("在侧栏填写研究问题，再启动在线采集。")
    st.stop()

store = Store(rid)
view = load_view(store)
b0, graph, cfg = view["B0"], view["graph"], view["config"]
st.title(cfg.get("research_question", DEFAULT_QUESTION))
if cfg.get("review_profile") == "exploratory":
    st.caption("探索档 · 允许有间接证据的观点参加终审。通过表示值得继续验证，仍缺独立的成本和工期对照。")
else:
    st.caption("严格档 · 关键关系至少需要两个独立来源组支持，其中一个须有直接证据。")
st.caption(
    f"{rid}　·　{cfg.get('mode', '')}　·　截止 {cfg.get('cutoff', '')}　·　"
    + ("已完成" if graph.get("next_node") == "done" else NODES.get(graph.get("next_node"), "采集或抽取中"))
)
if not b0:
    st.info("初始语料尚未冻结。已完成的查询与异常显示在下方。")
    st.dataframe(view["events"][-30:], width="stretch")
    st.stop()
sources, evidence = tables(view)
gstats = b0["stats"]
results = graph.get("results", [])
consensus = graph.get("consensus", [])
signals = graph.get("signals", [])
hist = graph.get("candidate_histories", {})
tabs = st.tabs(["总览与流程", "信源与证据", "共识与弱信号", "洞察孵化", "最终洞察"])

with tabs[0]:
    metrics = [
        ("有效信源", gstats["effective"]),
        ("弱信号", len(signals)),
        (
            "初始候选",
            len(hist) + len(graph.get("candidate_queue", [])) + int(bool(graph.get("active_candidate"))),
        ),
        ("进入终审", len(graph.get("provisional_pool", []))),
        ("语料内非共识候选" if cfg.get("review_profile")=="exploratory" else "最终非共识",
         sum(r["status"] in ("final","exploratory") for r in results)),
        ("待验证", sum(r["status"] == "watchlist" for r in results)),
    ]
    for c, (label, n) in zip(st.columns(6), metrics):
        c.metric(label, n)
    st.subheader("检索覆盖")
    st.caption(
        f"有效目标 {gstats['target'][0]}–{gstats['target'][1]} 份，原始结果 {gstats['raw_hits']} 条，"
        f"去重后 {gstats['unique_urls_or_works']} 份，实际标注 {gstats['processed']} 份。"
    )
    st.dataframe(
        [
            {
                "类别": BUCKET_NAMES[k],
                "目标": v,
                "有效文档": gstats["by_bucket"].get(k, 0),
                "缺口": gstats["gaps"][k],
            }
            for k, v in gstats["targets"].items()
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("渠道分布　" + "　".join(f"{k} {v}" for k, v in gstats["by_channel"].items()))
    with st.expander("查看子问题与执行步骤"):
        st.write(b0["plan"]["comparison_or_focus"])
        for sub in b0["plan"]["subquestions"]:
            st.write(sub["id"] + "　" + sub["question"])
        stages = Counter(e["node"] for e in graph.get("events", []))
        st.caption("　→　".join(NODES.get(k, k) + f" ×{n}" for k, n in stages.items()))
    with st.expander("用量、耗时与运行日志"):
        seconds = sum(e.get("seconds", 0) for e in view["events"] if e["node"] in ("cli", "ui_run"))
        st.write(f"执行累计 {seconds:.1f} 秒。" if seconds else "运行时间可由各节点起止记录核对。")
        st.json({k: v for k, v in view["usage"].items() if k != "calls"}, expanded=True)
        st.dataframe(view["events"], hide_index=True, width="stretch")
    if view["comparison"]:
        with st.expander("同语料基线对照"):
            st.json(view["comparison"], expanded=False)
with tabs[1]:
    listed = [
        s for s in sources.values()
        if s["evidence_ids"] and s["relevance"] in ("direct", "partial", "background")
        and not is_policy_page(s["title"], s["canonical_url"])
    ]
    scopes = st.multiselect(
        "材料池", list(dict.fromkeys(["B0", *(s["pool"] for s in listed)])), default=["B0"]
    )
    filters = [
        ("bucket", "来源类别", BUCKET_NAMES | {"unknown": "未知"}),
        ("publisher_type", "发布者", SNS),
        ("primary_status", "原始性", SNS),
        ("text_level", "文本层次", SNS),
        ("language", "语言", {}),
    ]
    selected = listed
    cols = st.columns(5)
    for col, (field, label, mapping) in zip(cols, filters):
        opts = sorted({s[field] for s in listed})
        chosen = col.multiselect(label, opts, format_func=lambda x, m=mapping: m.get(x, x))
        if chosen:
            selected = [s for s in selected if s[field] in chosen]
    selected = [s for s in selected if s["pool"] in scopes]
    st.caption(
        f"{len(selected)} 份匹配材料。B0 中 {gstats['confirmed_groups']} 个可确认独立组，"
        f"{gstats['uncertain_documents']} 份有效文档独立性待定。"
    )
    st.dataframe(
        [
            {
                "标题": s["title"],
                "链接": s["canonical_url"],
                "类别": BUCKET_NAMES.get(s["bucket"], "未知"),
                "发布日": s["publication_date"],
                "文本": SNS[s["text_level"]],
                "独立组": s["independence_group_id"],
                "证据数": len(s["evidence_ids"]),
                "材料池": s["pool"],
            }
            for s in selected
        ],
        column_config={"链接": st.column_config.LinkColumn(display_text="原文")},
        hide_index=True,
        width="stretch",
    )
    if selected:
        selected_id = st.selectbox(
            "查看文档与证据", [s["source_id"] for s in selected], format_func=lambda i: sources[i]["title"]
        )
        s = sources[selected_id]
        st.write(s["grouping_basis"])
        st.caption(
            f"发布者 {s['publisher'] or '未知'}　作者/机构 {', '.join(s['authors']) or '未知'}　"
            f"发布日期 {s['publication_date'] or '未知'}　采集时间 {s['retrieved_at']}"
        )
        st.caption("　".join(s["metadata_basis"]))
        for i in s["evidence_ids"]:
            show_quote(i, sources, evidence)
    with st.expander("查询、去重、降级与未通过的抽取"):
        st.json(
            dict(
                queries=b0["queries"],
                deduplication=b0["deduplication"],
                group_links=b0["group_links"],
                disabled=b0["disabled"],
                extract_failures=b0["extract_failures"],
                rejected=b0["rejected"],
            ),
            expanded=False,
        )
    human_check(view, store)
with tabs[2]:
    st.subheader("共识答案与线索")
    if not consensus:
        st.write("本次运行尚无可展示的共识答案。")
    for a in consensus:
        with st.expander(a["consensus_id"] + "　" + a["statement"]):
            st.write(a["label"] + " · " + a["answer_explanation"])
            st.write("适用范围　" + a["scope"])
            st.write(f"相关独立组 {a['N']}，支持 {a['S']}、反对 {a['O']}、混合 {a['M']}、未表态 {a['U']}。")
            pct = lambda x: "N/A" if x is None else f"{x:.0%}"
            st.caption(
                f"样本表态支持率 {pct(a['stance_rate'])}　覆盖率 {pct(a['coverage'])}　支持占比 {pct(a['support_share'])}"
            )
            st.json(
                {
                    "组内证据": a["group_votes"],
                    "未确认起源": a["uncertain_sources"],
                    "分母范围": a["related_source_ids"],
                },
                expanded=False,
            )
    st.subheader("弱信号")
    for sig in signals:
        with st.expander(sig["signal_id"] + "　" + sig["observed_fact"]):
            st.write(SIGNAL_NAMES.get(sig["kind"], sig["kind"]) + " · " + sig["why_interesting"])
            st.write(sig["caveats"])
            st.caption(
                "B0 频率　" + (str(sig["frequency_in_B0"]) if sig["frequency_in_B0"] else "无法可靠估计")
            )
            for eid in sig["evidence_ids"]:
                show_quote(eid, sources, evidence)
with tabs[3]:
    if not hist:
        st.write("此记录尚无完成孵化的候选。")
    for key, record in hist.items():
        with st.expander(key + "　" + record["original"]["claim"]):
            st.write("出生锚点　" + ", ".join(record["original"]["seed_signal_ids"]))
            for eid in record["original"]["seed_evidence_ids"]:
                show_quote(eid, sources, evidence)
            for event in record["history"]:
                kind = event["event"]
                if kind == "plan":
                    st.markdown(f"**第 {event['round']} 轮 · {event['candidate_id']} v{event['version']}**")
                    st.write("证据缺口　" + event["plan"]["gap"])
                elif kind == "supplement":
                    st.write(
                        "补证　" + " / ".join(q["query"] for q in event["queries"])
                        if event["queries"]
                        else "复用已有证据"
                    )
                    st.caption("新增证据　" + (", ".join(event["new_ids"]) or "0"))
                elif kind == "evaluation":
                    score = event["score"]
                    st.write(
                        f"E {score['E']} · F {score['F']} · L {score['L']} · {score['S_inc']} 分 · {event['route']}"
                    )
                    st.write(score["reason"])
                    st.json(score["ledger"], expanded=False)
                elif kind == "mutation":
                    st.write("变异依据　" + event["decision"]["reason"])
                    if event["after"]:
                        st.write(event["after"]["candidate_id"] + "　" + event["after"]["claim"])
                        st.caption("新锚点　" + ", ".join(event["decision"]["new_evidence_ids"]))
                else:
                    st.write(event.get("reason", ""))
            st.write(STATUS.get(record["status"], "暂存") + " · " + record["reason"])
with tabs[4]:
    render_funnel(view, lambda eid: show_quote(eid, sources, evidence))
    st.divider()
    if view["report"]:
        c1, c2 = st.columns(2)
        c1.download_button(
            "下载 Markdown 报告",
            view["report"],
            file_name=rid + "-report.md",
            mime="text/markdown",
            on_click="ignore",
        )
        c2.download_button(
            "下载 JSON 证据记录",
            json.dumps(public_view(view), ensure_ascii=False).encode("utf-8"),
            file_name=rid + "-evidence.json",
            mime="application/json",
            on_click="ignore",
        )
