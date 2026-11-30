from __future__ import annotations


from .config import BUCKET_NAMES, ROOT
from .incubation import corpus
from .storage import read_json

REPORTER = read_json(ROOT / "prompts" / "reporter.json")
STATUS = REPORTER["statuses"]
NAMES = {
    "direct": "直接支持",
    "indirect": "间接支持",
    "against": "反对",
    "background": "背景",
    "irrelevant": "无关",
}


def render_report(state, b0, store):
    sources, evidence = corpus(store, b0)

    def cite(i):
        if i not in evidence:
            return ""
        e = evidence[i]
        s = sources[e.source_id]
        return f"- {i} · “{e.exact_quote}” [{s.title}]({s.canonical_url})（{s.text_level}，第 {e.passage + 1} 段，偏移 {e.start}–{e.end}）。"

    stats = b0["stats"]
    result = state["results"]
    lines = [
        "# " + state["research_question"],
        "",
        f"在线运行 {store.run_id}。冻结语料有效文档 {stats['effective']} 份，目标 {stats['target'][0]}–{stats['target'][1]} 份。"
        + "、".join(f"{BUCKET_NAMES.get(k, '未知')} {v}" for k, v in stats["by_bucket"].items())
        + "。",
        "",
        "## 共识答案与共识线索",
        "",
    ]
    for a in state["consensus"]:
        lines += [
            f"### {a['statement']}",
            "",
            f"{a['label']}。{a['answer_explanation']} 范围为{a['scope']}。",
            f"同范围可确认起源组 {a['N']}，支持 {a['S']}、反对 {a['O']}、混合 {a['M']}、未表态 {a['U']}。",
        ]
        quotes = [v["evidence_id"] for g in a["group_votes"].values() for v in g["evidence"]]
        if not quotes:
            quotes = [
                eid
                for c in b0["claims"]
                if c["claim_id"] in a["anchor_claim_ids"]
                for eid in c["evidence_ids"]
            ]
        lines += ["", *(cite(i) for i in dict.fromkeys(quotes[:3])), ""]
    if not state["consensus"]:
        lines += ["本次语料不足以提炼可溯源的共识答案。", ""]
    for status, title in STATUS.items():
        rows = [r for r in result if r["status"] == status]
        lines += [f"## {title}（{len(rows)}）", ""]
        for item in rows:
            h = item["candidate"]
            lines += [
                f"### {h['candidate_id']}　{h['claim']}",
                "",
                h["answer_explanation"],
                "",
                "与常见判断的差异　" + h["contrast"],
                "",
                "最初线索　" + "、".join(h["seed_signal_ids"]),
                "",
                *(cite(i) for i in h["seed_evidence_ids"]),
                "",
                "研究推断　" + h["mechanism"],
                "",
                "决策含义　" + h["strategic_implication"],
                "",
                "退出或保留理由　" + item["reason"],
                "",
            ]
            sc = item.get("score") or {}
            if sc:
                lines += [f"孵化评价 E={sc['E']}，F={sc['F']}，L={sc['L']}，S_inc={sc['S_inc']}。", ""]
                for row in sc["ledger"]:
                    if row["role"] in ("direct", "indirect", "against"):
                        lines += [
                            NAMES[row["role"]] + " · " + row["reason"],
                            "",
                            cite(row["evidence_id"]),
                            "",
                        ]
            if critic := item.get("critic"):
                lines += [
                    "终审反证　" + str(critic["strength"]) + "。" + critic["reason"],
                    "",
                    *(cite(i) for i in critic.get("counter_evidence_ids", [])),
                    "",
                ]
            if item.get("increment"):
                lines += ["共识增量　" + item["increment"]["reason"], ""]
            if item.get("S_final") is not None:
                lines += [f"预设规则终分 {item['S_final']}。", ""]
            design = sc.get("validation_plan", h["validation_plan"])
            lines += [
                "未来验证（尚未执行）",
                "",
                *(
                    f"- {k}　{design.get(key, '待补充')}"
                    for key, k in REPORTER["validation_fields"].items()
                ),
                "",
            ]
    lines += [
        "## 解读边界",
        "",
        REPORTER["interpretation"],
    ]
    return "\n".join(lines) + "\n"
