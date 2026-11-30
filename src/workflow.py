from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .config import now
from .discovery import discover
from .incubation import (
    Assessment,
    GapPlan,
    Mutation,
    TargetQuery,
    apply_mutation,
    cards,
    corpus,
    grade,
    route_score,
    select_cards,
    supplement,
)
from .review import Critique, portfolio_review, verify_critic
from .services import ServiceFailure


class State(TypedDict, total=False):
    research_question: str
    run_id: str
    config: dict
    B0: str
    subquestions: list
    claims: list
    consensus: list
    signals: list
    candidate_queue: list
    active_candidate: dict | None
    candidate_histories: dict
    provisional_pool: list
    final_reviews: dict
    results: list
    redundancy: dict
    budget: dict
    events: list
    next_node: str


def run_graph(builder, on_event=None) -> State:
    store, cfg, llm = builder.store, builder.config, builder.llm
    initial = store.get("graph") or State(
        research_question=cfg.research_question,
        run_id=store.run_id,
        config=cfg.model_dump(mode="json"),
        candidate_queue=[],
        active_candidate=None,
        candidate_histories={},
        provisional_pool=[],
        final_reviews={},
        results=[],
        events=[],
        next_node="base",
    )
    if initial["research_question"] != cfg.research_question or type(cfg).model_validate(initial["config"]) != cfg:
        raise ValueError("恢复时原问题或运行配置发生变化")
    if initial["next_node"] == "done":
        return initial
    b0 = builder.build()
    if initial.get("B0") and b0["fingerprint"] != initial["B0"]:
        raise ValueError("冻结语料指纹不一致")

    def base(st):
        return dict(
            B0=b0["fingerprint"],
            subquestions=b0["plan"]["subquestions"],
            claims=[c["claim_id"] for c in b0["claims"]],
            next_node="discover",
        )

    def discovery(st):
        consensus, signals, seeds = discover(builder, b0)
        return dict(consensus=consensus, signals=signals, candidate_queue=seeds, next_node="choose")

    def choose(st):
        queue = st["candidate_queue"]
        if not queue:
            return dict(active_candidate=None, next_node="critic")
        h = queue[0]
        active = dict(
            candidate=h, original=h, round_no=1, mutations=0, history=[], new_ids=[], status="incubating"
        )
        return dict(active_candidate=active, candidate_queue=queue[1:], next_node="gap")

    def reserve_llm(st):
        # Keep two LLM calls per provisional (extraction + Critic), plus the joint comparison.
        return 2 * len(st["provisional_pool"]) + 1

    def gap(st):
        a = st["active_candidate"].copy()
        h = a["candidate"]
        all_cards = cards(*corpus(store, b0))
        prior = select_cards(
            all_cards, h["claim"] + " " + h["scope"], h["seed_evidence_ids"] + a["new_ids"], limit=40
        )
        p = llm.ask(
            "gaps",
            dict(
                candidate=h,
                existing=prior,
                previous=a["history"][-1:],
                query_limit=1 if cfg.mode == "quick" else 2,
            ),
            GapPlan,
            reserve=reserve_llm(st) + 2,
        )
        plan = p.model_dump()
        plan["existing_evidence_ids"] = [i for i in p.existing_evidence_ids if i in {r["id"] for r in prior}]
        a["plan"] = plan
        a["counter_query"] = p.counter_and_prior_art_query
        a["history"] = a["history"] + [
            dict(
                event="plan",
                round=a["round_no"],
                version=h["version"],
                candidate_id=h["candidate_id"],
                claim=h["claim"],
                plan=plan,
            )
        ]
        if not p.answers_question:
            a.update(status="rejected", reason=p.answer_explanation)
            return dict(active_candidate=a, next_node="close")
        return dict(active_candidate=a, next_node="supplement")

    def enrich(st):
        a = st["active_candidate"].copy()
        h, plan = a["candidate"], a["plan"]
        label = f"{h['candidate_id']}-v{h['version']}-r{a['round_no']}"
        queries = sorted(
            [TargetQuery.model_validate(q) for q in plan["queries"]], key=lambda q: q.intent == "support"
        )
        if plan["needs_search"] and not any(q.intent in ("neutral", "alternative") for q in queries):
            queries.insert(0, TargetQuery(text=plan["counter_and_prior_art_query"], intent="alternative"))
        if plan["needs_search"]:
            queries = queries[: (1 if cfg.mode == "quick" else 2)]
            result = supplement(
                builder,
                b0,
                h,
                label,
                queries,
                reserve_search=len(st["provisional_pool"]) + 1,
                reserve_llm=reserve_llm(st) + 2,
            )
        else:
            result = dict(
                pool=label,
                new_ids=[],
                reused_ids=plan["existing_evidence_ids"],
                queries=[],
                evidence=[],
                targeted_search_completed=False,
            )
        a.update(
            pool=label,
            round_ids=[e["evidence_id"] for e in result["evidence"]] + result["reused_ids"],
            new_ids=list(dict.fromkeys(a["new_ids"] + result["new_ids"])),
        )
        a["history"] = a["history"] + [
            dict(
                event="supplement",
                round=a["round_no"],
                pool=label,
                queries=result["queries"],
                new_ids=result["new_ids"],
                reused_ids=result["reused_ids"],
            )
        ]
        return dict(active_candidate=a, next_node="grade")

    def evaluate(st):
        a = st["active_candidate"].copy()
        h, plan = a["candidate"], a["plan"]
        sources, evidence = corpus(store, b0)
        all_cards = cards(sources, evidence)
        relevant = select_cards(
            all_cards,
            h["claim"] + " " + plan["key_relation"],
            h["seed_evidence_ids"] + a["round_ids"] + a["new_ids"] + plan["existing_evidence_ids"],
            limit=35,
        )
        assessment = llm.ask(
            "assess",
            dict(candidate=h, plan=plan, evidence=relevant, new_ids=a["new_ids"], previous_gap=plan["gap"]),
            Assessment,
            reserve=reserve_llm(st) + 1,
            max_tokens=6000,
        )
        score = grade(h, plan, assessment, sources, evidence, {r["id"] for r in relevant})
        score["strict_eligible"] = score["eligible"]
        if cfg.review_profile == "exploratory":
            score["eligible"] = (min(score["E"], score["F"], score["L"]) >= 1 and score["answers_question"]
                                 and not score["invalid_ids"] and not score["decisive_against"]
                                 and any(r["role"] in ("direct","indirect") and r["quality"]>=1
                                         and r["same_scope"] for r in score["ledger"]))
        route = route_score(
            score,
            round_no=a["round_no"],
            max_rounds=1 if a["mutations"] else cfg.rounds,
            new_ids=a["new_ids"],
            can_mutate=a["mutations"] < cfg.mutations,
            has_budget=builder.calls.remaining("llm") > reserve_llm(st) + 2,
        )
        a["score"] = score
        a["history"] = a["history"] + [
            dict(
                event="evaluation",
                round=a["round_no"],
                version=h["version"],
                candidate_id=h["candidate_id"],
                claim=h["claim"],
                score=score,
                route=route,
            )
        ]
        if route == "continue":
            a["round_no"] += 1
            return dict(active_candidate=a, next_node="gap")
        if route == "mutate":
            return dict(active_candidate=a, next_node="mutate")
        a.update(status=route, reason=score["reason"] + " " + score["remaining_gap"])
        return dict(active_candidate=a, next_node="close")

    def mutate(st):
        a = st["active_candidate"].copy()
        h = a["candidate"]
        all_cards = cards(*corpus(store, b0))
        change = llm.ask(
            "mutation",
            dict(
                candidate=h,
                assessment=a["score"],
                new_evidence=[all_cards[i] for i in a["new_ids"]],
                new_evidence_ids=a["new_ids"],
                common_answers=[c["statement"] for c in st["consensus"]],
            ),
            Mutation,
            reserve=reserve_llm(st) + 2,
        )
        child = apply_mutation(h, change, a["new_ids"])
        a["history"] = a["history"] + [
            dict(
                event="mutation",
                before=h,
                after=child,
                decision=change.model_dump(),
                old_status=("replaced" if child else "watchlist"),
            )
        ]
        if child:
            a.update(
                candidate=child,
                mutations=a["mutations"] + 1,
                round_no=1,
                score=None,
                new_ids=[],
                round_ids=[],
            )
            return dict(active_candidate=a, next_node="gap")
        a.update(
            status="rejected" if a["score"]["decisive_against"] else "watchlist",
            reason=change.reason or "新增证据未指向可检验的邻近主张",
        )
        return dict(active_candidate=a, next_node="close")

    def close(st):
        a = st["active_candidate"]
        h = a["candidate"] | {"status": a["status"]}
        record = dict(
            candidate=h,
            original=a["original"],
            history=a["history"],
            score=a.get("score"),
            status=a["status"],
            reason=a["reason"],
            counter_query=a.get("counter_query"),
        )
        histories = st["candidate_histories"] | {h["lineage_id"]: record}
        provisional = list(st["provisional_pool"])
        if a["status"] == "provisional":
            provisional.append(record)
        store.put("incubation_history", histories)
        store.put("provisional", provisional)
        return dict(
            active_candidate=None,
            candidate_histories=histories,
            provisional_pool=provisional,
            next_node="choose",
        )

    def critic(st):
        prior = st["final_reviews"]
        p = next((p for p in st["provisional_pool"] if p["candidate"]["candidate_id"] not in prior), None)
        if not p:
            return dict(next_node="portfolio")
        h, score = p["candidate"], p["score"]
        cid = h["candidate_id"]
        remaining = len(st["provisional_pool"]) - len(prior) - 1
        try:
            added = supplement(
                builder,
                b0,
                h,
                cid + "-critic",
                [TargetQuery(text=p["counter_query"], intent="alternative")],
                force_search=True,
                reserve_search=remaining,
                reserve_llm=2 * remaining + 2,
            )
            if not added["targeted_search_completed"] or not added["search_had_hits"]:
                result = dict(
                    strength="unknown",
                    search_completed=added["targeted_search_completed"],
                    queries=added["queries"],
                    reason="未取得可核查的终审检索结果",
                )
            else:
                all_cards = cards(*corpus(store, b0))
                current = added["reused_ids"] + [e["evidence_id"] for e in added["evidence"]]
                relevant = select_cards(
                    all_cards, h["claim"], current + [r["evidence_id"] for r in score["ledger"]], 45
                )
                result = verify_critic(
                    llm.ask(
                        "critic",
                        dict(
                            review_profile=cfg.review_profile,
                            candidate=h,
                            score=score,
                            evidence=relevant,
                            dedicated_query=p["counter_query"],
                            retrieved_evidence_ids=current,
                        ),
                        Critique,
                        reserve=2 * remaining + 1,
                    ),
                    added,
                    {r["id"]: r for r in relevant},
                )
        except ServiceFailure as e:
            result = dict(
                strength="unknown",
                search_completed=False,
                reason=str(e),
                queries=[q for q in builder.queries if q["pool"] == cid + "-critic"],
            )
        reviews = prior | {cid: result}
        store.put("final_reviews", reviews)
        return dict(final_reviews=reviews, next_node="critic")

    def portfolio(st):
        try:
            results, matrix = portfolio_review(
                builder, b0, st["provisional_pool"], st["final_reviews"], st["consensus"]
            )
        except ServiceFailure as e:
            results = [
                dict(
                    candidate=p["candidate"],
                    score=p["score"],
                    critic=st["final_reviews"].get(p["candidate"]["candidate_id"]),
                    status="watchlist",
                    reason=str(e),
                    S_final=None,
                )
                for p in st["provisional_pool"]
            ]
            matrix = dict(matrix={}, pairs=[], incomplete=str(e))
        for p in st["candidate_histories"].values():
            if p["status"] != "provisional":
                results.append(
                    dict(
                        candidate=p["candidate"],
                        score=p["score"],
                        status=p["status"],
                        reason=p["reason"],
                        S_final=None,
                    )
                )
        store.put("results", results)
        store.put("redundancy", matrix)
        return dict(results=results, redundancy=matrix, next_node="report")

    def report(st):
        from .report import render_report

        content = render_report(st, b0, store)
        path = store.path / "report.md"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
        return dict(next_node="done")

    nodes = dict(
        base=base,
        discover=discovery,
        choose=choose,
        gap=gap,
        supplement=enrich,
        grade=evaluate,
        mutate=mutate,
        close=close,
        critic=critic,
        portfolio=portfolio,
        report=report,
    )
    edges = dict(
        base=["discover"],
        discover=["choose"],
        choose=["gap", "critic"],
        gap=["supplement", "close"],
        supplement=["grade", "close"],
        grade=["gap", "mutate", "close"],
        mutate=["gap", "close"],
        close=["choose"],
        critic=["critic", "portfolio"],
        portfolio=["report"],
        report=["done"],
    )

    def checkpoint(name, func):
        def invoke(state):
            try:
                update = func(state)
            except ServiceFailure as error:
                if name not in ("gap", "supplement", "grade", "mutate"):
                    raise
                a = state["active_candidate"].copy()
                a.update(
                    status="watchlist",
                    reason="本次孵化未完成：" + str(error),
                    history=a["history"] + [dict(event="pending", node=name, reason=str(error))],
                )
                update = dict(active_candidate=a, next_node="close")
            active = update.get("active_candidate") or state.get("active_candidate") or {}
            event = dict(
                time=now(),
                node=name,
                next_node=update["next_node"],
                candidate_id=active.get("candidate", {}).get("candidate_id"),
            )
            update.update(events=[*state["events"], event], budget=builder.calls.usage["units"].copy())
            store.put("graph", dict(state) | update)
            store.event("graph", name, route=update["next_node"], candidate_id=event["candidate_id"])
            if on_event:
                on_event(event)
            return update

        return invoke

    graph = StateGraph(State)
    for name, func in nodes.items():
        graph.add_node(name, checkpoint(name, func))
    route = lambda s: s["next_node"]
    graph.add_conditional_edges(START, route, {n: n for n in nodes})
    for name, options in edges.items():
        graph.add_conditional_edges(name, route, {n: (END if n == "done" else n) for n in options})
    with tracing_context(enabled=False):
        return graph.compile().invoke(initial, config={"recursion_limit": cfg.recursion_limit})
