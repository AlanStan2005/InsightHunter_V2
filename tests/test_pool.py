"""合成材料只用于单元测试。生产运行与回放不读取这些样本。"""

from types import SimpleNamespace

import pytest

from src.config import DEFAULT_QUESTION, RunConfig, Settings
from src.evidence import annotate, deduplicate, from_result, group_origins, locate, valid_evidence
from src.pool import PoolBuilder
from src.retrieval import abstract_text, canonical_url
from src.schemas import Annotation, OriginLink
from src.services import Calls, ServiceFailure, failure
from src.storage import Store


@pytest.fixture
def cfg():
    return RunConfig.create(DEFAULT_QUESTION)


def source(
    cfg,
    url,
    title="Synthetic study on handover cost",
    body="The observed handover took nine days.",
    provider="arxiv",
    **overrides,
):
    row = dict(url=url, title=title, text=body, text_level="abstract")
    return from_result(row | overrides, provider, "Q1", cfg, "handover")


def test_duplicate_papers_and_provenance(cfg):
    a = source(cfg, "https://arxiv.org/abs/2601.01234v1")
    b = source(cfg, "https://doi.org/10.48550/arXiv.2601.01234", provider="openalex")
    b.query_ids = ["Q2"]
    result, log = deduplicate([a, b])
    assert len(result) == len(log) == 1
    assert result[0].providers == ["arxiv", "openalex"]
    assert result[0].query_ids == ["Q1", "Q2"]


def test_different_research_same_domain(cfg):
    docs = [
        source(cfg, "https://arxiv.org/abs/2601.00001", title="Task A under cold conditions"),
        source(cfg, "https://arxiv.org/abs/2601.00002", title="Task B under cold conditions"),
    ]
    docs, log = deduplicate(docs)
    assert not log
    group_origins(docs)
    assert len({s.independence_group_id for s in docs}) == 2


def test_repost_and_shared_experiment(cfg):
    text = "This simulated acquisition process has three documented steps. " * 3
    a = source(cfg, "https://example.org/a", body=text, provider="tavily", text_level="full_text")
    b = source(cfg, "https://example.com/a", body=text, provider="tavily", text_level="full_text")
    c = source(cfg, "https://example.net/c", title="A different interview about the same test")
    group_origins(
        [a, b, c],
        [
            OriginLink(
                source_ids=[b.source_id, c.source_id],
                shared_origin="合成实验 A",
                basis="两篇材料明确复述同一数据集",
            )
        ],
    )
    assert len({s.independence_group_id for s in [a, b, c]}) == 1


def test_unknown_metadata_future_and_tracking(cfg):
    a = source(
        cfg, "https://example.com/read?id=5&utm_source=abc", provider="tavily", text_level="search_snippet"
    )
    assert (a.bucket, a.primary_status, a.publisher_type) == ("unknown", "unknown", "unknown")
    assert a.canonical_url == "https://example.com/read?id=5"
    assert canonical_url("https://example.com/read?id=6") != a.canonical_url
    assert a.authors == [] and a.publication_date is None and a.grouping_confidence == "uncertain"
    assert source(cfg, a.canonical_url, publication_date="2999-01-01") is None
    assert not canonical_url("http://127.0.0.1/test")
    assert not canonical_url("https://example.org/?api_key=sample")


def test_grounding_at_original_passage(cfg):
    a = source(cfg, "https://example.org/p", provider="tavily", text_level="search_snippet")
    draft = dict(
        exact_quote="handover   took nine days.",
        evidence_kind="data",
        source_quality=2,
        quality_reason="测试片段",
        claim="该次交接所需的时间为九天。",
        scope="测试场景",
        subquestion_id="Q1",
        answer_relevance="partial",
        answer_explanation="衡量交接时间",
        type="fact",
    )
    ann = Annotation(
        source_id=a.source_id,
        relevance="partial",
        subquestion_ids=["Q1"],
        bucket="deployment",
        publisher_type="unknown",
        document_type="unknown",
        primary_status="unknown",
        basis="测试摘要",
        atoms=[draft, draft | {"exact_quote": "imaginary text"}],
    )
    ev, claims, bad = annotate(a, ann, cfg, {"Q1"})
    assert len(ev) == len(claims) == len(bad) == 1
    assert valid_evidence(ev[0], {a.source_id: a}) and ev[0].source_quality == 1
    assert claims[0].research_question == cfg.research_question and ev[0].evidence_id in a.evidence_ids
    a.text_level = "metadata_only"
    assert locate("handover took nine days.", a) is None


def test_abstract_word_positions():
    assert abstract_text({"B": [1], "A": [0, 2]}) == "A B A"


def test_www_alias_requires_matching_title_path_and_document_id(cfg):
    a = source(cfg, "https://www.example.org/view?id=1", provider="tavily")
    b = source(cfg, "https://example.org/view?id=1", provider="tavily")
    c = source(cfg, "https://example.org/view?id=2", provider="tavily")
    kept, audit = deduplicate([a,b,c])
    assert len(kept)==2 and len(audit)==1 and b.canonical_url in kept[0].aliases


def test_unknown_provider_category_preserves_batch():
    ann = Annotation.model_validate(dict(source_id="D1", relevance="partial", subquestion_ids=["q"],
                  bucket="other", publisher_type="unknown", document_type="unknown", primary_status="unknown",
                  basis="提供方返回新标签", atoms=[]))
    assert ann.bucket=="unknown" and "保留为未知" in ann.basis


def test_optional_outage_keeps_fallback(cfg, tmp_path):
    def run(name, query, **kwargs):
        if name == "openalex":
            raise ServiceFailure("openalex", "HTTP 403 访问被拒绝")
        return [
            dict(
                url="https://example.org/p",
                text="mock search snippet",
                title="Fixture",
                text_level="search_snippet",
            )
        ]

    builder = PoolBuilder(
        SimpleNamespace(store=Store("unit", tmp_path), config=cfg), None, SimpleNamespace(search=run)
    )
    assert builder.fetch("openalex", "test", "academic", "Q1") == []
    assert "openalex" in builder.disabled
    assert len(builder.fetch("tavily", "test", "academic", "Q1")) == 1
    assert [q["status"] for q in builder.queries] == ["failed", "ok"]


def test_budget_and_durable_cache(cfg, tmp_path):
    cfg = RunConfig.create(DEFAULT_QUESTION, max_search=1)
    store = Store("unit", tmp_path)
    settings = Settings(
        deepseek_key="",
        tavily_key="",
        openalex_key="",
        model="",
        base_url="https://api.deepseek.com",
        openalex=False,
        arxiv=False,
    )
    calls = Calls(store, cfg, settings)
    assert calls.call("search", "mock", {"q": "a"}, lambda: (["fixture"], {})) == ["fixture"]
    resumed = Calls(store, cfg, settings)
    assert resumed.call("search", "mock", {"q": "a"}, lambda: pytest.fail("cache miss")) == ["fixture"]
    with pytest.raises(ServiceFailure, match="预算不足"):
        resumed.call("search", "mock", {"q": "b"}, lambda: pytest.fail("over budget"))
    assert resumed.usage["attempts"] == {"search": 1}
    assert "private-detail" not in str(failure("test", RuntimeError("private-detail")))
