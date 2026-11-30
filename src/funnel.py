"""Read-only presentation of the recorded research funnel."""
import streamlit as st


OUTCOMES = {
    "final": "最终入选", "exploratory": "探索档入选", "emerging": "新兴假设",
    "watchlist": "待验证", "disputed": "存在决定性反证", "rejected": "退出",
    "duplicate": "重复归档", "provisional": "已暂存", "incubating": "孵化中", "queued": "排队中",
}
ROUTES = {"continue": "继续补证", "mutate": "检查能否改写", **OUTCOMES}


def lineages(graph):
    records = dict(graph.get("candidate_histories", {}))
    active = graph.get("active_candidate")
    if active:
        records[active["original"]["lineage_id"]] = active
    for h in graph.get("candidate_queue", []):
        records.setdefault(h["lineage_id"], dict(original=h, candidate=h, history=[], status="queued"))
    return records


def draw_stages(numbers):
    labels = ("弱信号", "孵化候选", "通过孵化 · 暂存", "最终非共识候选")
    bands = "".join(
        f'<div class="ih-funnel-band"><strong>{count}</strong><span>{label}</span></div>'
        for count, label in zip(numbers, labels)
    )
    st.html("""
    <style>
    .ih-funnel{display:grid;justify-items:center;gap:5px;margin:.4rem 0 1rem}
    .ih-funnel-band{display:flex;align-items:center;justify-content:center;gap:.7rem;
      box-sizing:border-box;width:100%;min-height:46px;background:#e0eeea;color:#193f39;
      clip-path:polygon(0 0,100% 0,96% 100%,4% 100%);font-weight:600}
    .ih-funnel-band strong{font-size:1.5rem;font-variant-numeric:tabular-nums}
    .ih-funnel-band:nth-child(2){width:91%;background:#c2dfd7}
    .ih-funnel-band:nth-child(3){width:83%;background:#78b7a9;color:#102f29}
    .ih-funnel-band:nth-child(4){width:76%;background:#176959;color:white}
    </style><div class="ih-funnel">""" + bands + "</div>")


def signal_path(signals, records, results, quote):
    if not signals:
        st.caption("尚无已记录的弱信号。")
        return
    by_id = {s["signal_id"]: s for s in signals}
    sid = st.selectbox("追踪弱信号", list(by_id),
                       format_func=lambda i: f"{i} · {by_id[i]['observed_fact'][:32]}")
    signal = by_id[sid]
    st.write(signal["observed_fact"])
    with st.expander("查看信号的原文依据"):
        for eid in signal["evidence_ids"]:
            quote(eid)
    linked = {key: r for key, r in records.items() if sid in r["original"]["seed_signal_ids"]}
    if not linked:
        st.caption("这条信号尚未产生候选。")
        return
    key = st.selectbox("由这条信号产生的候选", list(linked),
                       format_func=lambda k: f"{k} · {linked[k]['original']['entity']}")
    rec = linked[key]
    cid = rec["candidate"]["candidate_id"]
    result = results.get(cid)
    st.markdown("**起初的判断**")
    st.write(rec["original"]["claim"])
    stages = []
    for event in rec["history"]:
        kind = event["event"]
        if kind == "plan":
            stages.append({"plan": event})
        elif kind in ("supplement", "evaluation", "mutation") and stages:
            stages[-1][kind] = event
        elif event.get("reason"):
            st.caption(event["reason"])
    for stage in stages:
        plan = stage["plan"]
        check = stage.get("evaluation", {})
        label = ROUTES.get(check.get("route"), "尚无本轮评分")
        st.markdown(f"**{plan['candidate_id']} · 第 {plan['round']} 轮**　{label}")
        added = stage.get("supplement")
        if added is not None:
            st.caption(f"发起 {len(added['queries'])} 条查询 · 新增 {len(added['new_ids'])} 条引文 · "
                       f"复用 {len(added['reused_ids'])} 条引文")
        with st.expander(f"查看 {plan['candidate_id']} 第 {plan['round']} 轮的证据缺口与评分"):
            st.write(plan["plan"]["gap"])
            if check:
                score = check["score"]
                st.write(f"证据 {score['E']}/2　验证方案 {score['F']}/2　逻辑 {score['L']}/2")
                st.write(score["reason"])
            if added:
                for eid in added["new_ids"]:
                    quote(eid)
        mutation = stage.get("mutation")
        if mutation:
            st.write("改写判断的依据　" + mutation["decision"]["reason"])
            if mutation.get("after"):
                child = mutation["after"]
                st.write(child["candidate_id"] + "　" + child["claim"])
    state = (result or rec)["status"]
    st.markdown("**这条路径的去向**　" + OUTCOMES.get(state, state))
    reason = (result or rec).get("reason")
    if reason:
        st.write(reason)


def checks_for(cid, review, item, matrix):
    strength = review.get("strength", "unknown")
    if strength == "unknown" or not review.get("search_completed"):
        counter = "尚未核实"
    elif strength == "2":
        counter = "有决定性反证"
    elif all(review.get(k) for k in ("answers_question", "critical_citations_valid",
                                     "support_still_holds", "validation_still_feasible")):
        counter = "有局部反例，仍可保留" if strength == "1" else "本轮未见决定性反证"
    else:
        counter = "支撑或验证未通过"
    peers = {k: v for k, v in matrix.get(cid, {}).items() if k != cid}
    if item.get("representative"):
        overlap = "与 " + item["representative"] + " 重复"
    elif not matrix or cid not in matrix or None in peers.values():
        overlap = "比较待完成"
    elif not peers:
        overlap = "仅一条暂存项"
    elif 2 in peers.values():
        overlap = "发现核心重复"
    else:
        overlap = "无核心重复"
    inc = item.get("I")
    return {"反证检查": counter, "去重检查": overlap, "增量检查": "待核实" if inc is None else f"{inc}/2"}


def final_checks(graph, provisional, results, quote):
    if not provisional:
        st.caption("暂存池为空，本轮尚无候选进入三重检验。")
        return
    reviews = graph.get("final_reviews", {})
    comparison = graph.get("redundancy") or {}
    matrix = comparison.get("matrix", {})
    rows = []
    for cid in provisional:
        item = results.get(cid, {})
        checks = checks_for(cid, reviews.get(cid, {}), item, matrix)
        rows.append({"候选": cid, **checks, "终审去向": OUTCOMES.get(item.get("status"), "待终审")})
    st.table(rows)
    cid = st.selectbox("查看暂存候选的终审依据", list(provisional),
                       format_func=lambda i: i + " · " + provisional[i]["candidate"]["entity"])
    rec = provisional[cid]
    st.write(rec["candidate"]["claim"])
    score = rec["score"]
    st.caption(f"通过孵化时　证据 {score['E']}/2　验证方案 {score['F']}/2　逻辑 {score['L']}/2")
    item = results.get(cid, {})
    review = reviews.get(cid, {})
    with st.expander("反证 · 哪些材料可能推翻它？"):
        st.write(review.get("reason") or "尚无反证记录。")
        for eid in review.get("counter_evidence_ids", []):
            quote(eid)
    with st.expander("去重 · 和哪些候选比较过？"):
        pairs = [p for p in comparison.get("pairs", []) if cid in (p["first"], p["second"])]
        for pair in pairs:
            st.write(f"{pair['first']} 与 {pair['second']}　" + pair["reason"])
        if not pairs:
            st.write("本轮只有一条暂存项。" if len(provisional) == 1 else "尚无已保存的两两比较。")
    with st.expander("增量 · 比已有说法多解释了什么？"):
        inc = item.get("increment") or {}
        st.write(inc.get("reason") or "尚无增量判断。")
        refs = set(inc.get("consensus_ids", []))
        for frame in graph.get("consensus", []):
            if frame["consensus_id"] in refs:
                st.caption(frame["consensus_id"] + "　" + frame["statement"])
    if item:
        st.write("终审决定　" + item["reason"])
        if item.get("S_final") is not None:
            st.caption(f"终审总分 {item['S_final']:g}/100")
        st.write("未来怎样推翻它　" + score["validation_plan"]["failure_condition"])


def render_funnel(view, quote):
    graph = view["graph"]
    signals = graph.get("signals", [])
    records = lineages(graph)
    provisional = {p["candidate"]["candidate_id"]: p for p in graph.get("provisional_pool", [])}
    results = {r["candidate"]["candidate_id"]: r for r in graph.get("results", [])}
    winners = [r for r in results.values() if r["status"] in ("final", "exploratory")]
    funnel, answers = st.columns([4, 6], gap="large")
    with funnel:
        st.subheader("研究漏斗")
        draw_stages([len(signals), len(records), len(provisional), len(winners)])
        st.caption("一条信号可以产生多个候选，多条信号也可以共同支持一个候选。改写沿用同一条孵化路径。")
    with answers:
        st.subheader("最终输出")
        if winners:
            exploratory = view["config"].get("review_profile") == "exploratory"
            scope = "探索档 · 相对本次语料有新意，仍待外部验证。" if exploratory else "严格档 · 待未来验证。"
            st.caption("已通过反证、去重和增量检查。" + scope)
            for item in winners:
                candidate = item["candidate"]
                st.markdown("**" + candidate["candidate_id"] + " · " + candidate["entity"] + "**")
                st.write(candidate["claim"])
        elif graph.get("next_node") != "done":
            st.write("研究进行中，完成终审后在这里显示入选判断。")
        elif not provisional:
            st.write("本轮没有候选达到暂存标准。可在下方查看每条信号停在哪一步。")
        else:
            st.write("本轮没有最终入选的非共识候选。可在下方查看暂存项各自的终审去向。")
    st.divider()
    mode = st.radio("追踪研究过程", ["按弱信号看孵化", "按暂存项看三重检验"],
                    horizontal=True, key="funnel-mode-" + view["run_id"])
    if mode == "按弱信号看孵化":
        signal_path(signals, records, results, quote)
    else:
        if provisional:
            if view["config"].get("review_profile") == "exploratory":
                st.caption("探索档暂存要求：证据、验证方案、逻辑各至少 1 分，并有同范围的原文支持。")
            else:
                st.caption("严格档暂存要求：证据和验证方案各 2 分，逻辑至少 1 分，关键关系有独立来源支持。")
        final_checks(graph, provisional, results, quote)
