from __future__ import annotations

import copy
import json

from .evidence import valid_evidence
from .schemas import Source, Evidence
from .storage import Store, digest, read_json


def load_view(store: Store) -> dict:
    public = store.path / "replay.json"
    if public.exists() and not (store.path / "B0.json").exists():
        view = read_json(public)
        return view | {"human_review": store.get("human_review", view.get("human_review", {}))}
    events = []
    log = store.path / "events.jsonl"
    if log.is_file():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    report = store.path / "report.md"
    return dict(
        run_id=store.run_id,
        config=store.get("config", {}),
        B0=store.get("B0", {}),
        plan=store.get("plan", {}),
        supplements=store.get("supplements", {}),
        graph=store.get("graph", {}),
        usage=store.get("usage", {}),
        events=events,
        report=report.read_text(encoding="utf-8") if report.is_file() else "",
        comparison=store.get("comparison", {}),
        human_review=store.get("human_review", {}),
        source_checks=store.get("source_checks", {}),
        repair_check=store.get("repair_check", {}),
        api_status=store.get("api_status", {}),
        model_config=store.get("model_config", {}),
        discovery_audit=store.get("discovery_audit", {}),
        experiment=store.get("experiment", {}),
    )


def public_view(view: dict) -> dict:
    if view.get("format") == "quote-replay-v1":
        return view
    data = copy.deepcopy(view)
    for pool in [data["B0"], *data["supplements"].values()]:
        if not pool:
            continue
        sources = {s["source_id"]: Source.model_validate(s) for s in pool["sources"]}
        excerpts = {sid: [] for sid in sources}
        for row in pool["evidence"]:
            e = Evidence.model_validate(row)
            if not valid_evidence(e, sources):
                raise ValueError("导出前引文校验失败")
            quotes = excerpts[e.source_id]
            if e.exact_quote not in quotes:
                quotes.append(e.exact_quote)
            row["original_location"] = dict(passage=e.passage, start=e.start, end=e.end)
            row.update(passage=quotes.index(e.exact_quote), start=0, end=len(e.exact_quote))
        for s in pool["sources"]:
            s["passages"] = excerpts[s["source_id"]]
        if "fingerprint" in pool:
            pool["original_fingerprint"] = pool.pop("fingerprint")
            pool["excerpt_fingerprint"] = digest(pool, 40)
    return data | {"format": "quote-replay-v1"}


def tables(view):
    pools = [p for p in [view["B0"], *view["supplements"].values()] if p]
    sources = {s["source_id"]: s for p in pools for s in p["sources"]}
    ev = {e["evidence_id"]: e for p in pools for e in p["evidence"]}
    return sources, ev


def review_items(view) -> list[dict]:
    g = view["graph"]
    sources, evidence = tables(view)

    def best(ids, exclude=None):
        valid = [evidence[i] for i in dict.fromkeys(ids) if i in evidence]

        def rank(e):
            s = sources[e["source_id"]]
            return (
                bool(view.get("source_checks", {}).get(e["evidence_id"], {}).get("exact_match")),
                s["text_level"] in ("abstract", "full_text"),
                s["canonical_url"] != exclude,
                e["source_quality"],
                s["primary_status"] == "primary",
                min(len(e["exact_quote"]), 100),
            )

        return max(valid, key=rank) if valid else None

    def card(kind, ident, claim, e):
        s = sources[e["source_id"]]
        return dict(
            kind=kind,
            id=ident,
            claim=claim,
            evidence_id=e["evidence_id"],
            quote=e["exact_quote"],
            url=s["canonical_url"],
            title=s["title"],
            level=s["text_level"],
            source_id=s["source_id"],
            quality=e["source_quality"],
        )

    items = []
    signals = g.get("signals", [])
    signal_ids = [i for sig in signals for i in sig["evidence_ids"]]
    if e := best(signal_ids):
        sig = next(s for s in signals if e["evidence_id"] in s["evidence_ids"])
        items.append(card("信号", sig["signal_id"], sig["observed_fact"], e))
    results = sorted(
        g.get("results", []),
        key=lambda r: (
            r["status"] in ("final", "exploratory"),
            r["status"] == "emerging",
            r["status"] == "watchlist",
            (r.get("score") or {}).get("S_inc", -1),
        ),
        reverse=True,
    )
    for r in results:
        h = r["candidate"]
        ledger = (r.get("score") or {}).get("ledger", [])
        ids = [a["evidence_id"] for a in ledger if a["role"] in ("direct", "indirect")] or h[
            "seed_evidence_ids"
        ]
        e = best(ids, items[0]["url"] if items else None)
        if e:
            items.append(card("候选", h["candidate_id"], h["claim"], e))
            break
    return items
