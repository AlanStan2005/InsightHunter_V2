from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .config import BUCKETS, normalize_question

Bucket = Literal["academic", "company", "media", "industry", "deployment", "community", "unknown"]
Publisher = Literal[
    "academic", "enterprise", "customer", "media", "research_investment", "individual", "unknown"
]
DocType = Literal[
    "paper",
    "technical_report",
    "announcement",
    "customer_case",
    "procurement",
    "news",
    "commentary",
    "community",
    "unknown",
]
Level = Literal["full_text", "abstract", "search_snippet", "metadata_only"]
Relevance = Literal["direct", "partial", "background"]
Primary = Literal["primary", "secondary", "repost", "unknown"]


def statement(value: str) -> str:
    s = value.strip()
    if (
        len(s) < 8
        or any(c in s for c in "?？")
        or re.match(
            r"^(请|建议(?:去|关注|研究|企业|加大)|应当关注|研究方向[：:]|何种|哪些|如何|为何|"
            r"how (?:to|can|does)|what (?:is|are)|which\b)",
            s,
            re.I,
        )
    ):
        raise ValueError("答案应为有实质判断的陈述句")
    if re.search(
        r"(?:研究方向|产业格局|行业趋势|技术与应用|部署成本|竞争壁垒|竞争优势|产业生态)[。.]?$", s
    ) and not re.search(
        r"是|为|(?<!智)能|会|更|最|需|有|构成|形成|提高|降低|削弱|增强|决定|取决|阻碍|影响", s
    ):
        raise ValueError("主题标签需补充可核查的判断")
    return s


class Subquestion(BaseModel):
    id: str
    question: str
    zh_terms: list[str] = Field(min_length=1)
    en_terms: list[str] = Field(min_length=1)
    _question = field_validator("question")(normalize_question)


class SearchLine(BaseModel):
    subquestion_id: str
    zh: str = Field(min_length=2, max_length=400)
    en: str = Field(min_length=2, max_length=400)
    domains: list[str] = Field(default_factory=list, max_length=10)


class Plan(BaseModel):
    subquestions: list[Subquestion] = Field(min_length=3, max_length=5)
    comparison_or_focus: str
    broad: SearchLine
    targeted: dict[str, SearchLine]
    academic_terms: list[str] = Field(min_length=2, max_length=4)

    @model_validator(mode="after")
    def references(self):
        ids = {s.id for s in self.subquestions}
        if len(ids) != len(self.subquestions) or set(self.targeted) != set(BUCKETS):
            raise ValueError("子问题 ID 或六类查询不完整")
        if any(line.subquestion_id not in ids for line in [self.broad, *self.targeted.values()]):
            raise ValueError("查询引用不存在的子问题")
        return self


class Source(BaseModel):
    source_id: str
    canonical_url: str
    aliases: list[str] = Field(default_factory=list)
    title: str
    publisher: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_date: date | None = None
    retrieved_at: str
    language: str = "unknown"
    providers: list[str]
    query_ids: list[str]
    publisher_type: Publisher = "unknown"
    document_type: DocType = "unknown"
    bucket: Bucket = "unknown"
    primary_status: Primary = "unknown"
    original_origin_id: str | None = None
    independence_group_id: str = ""
    grouping_basis: str = "未核实独立起源"
    grouping_confidence: Literal["confirmed", "uncertain"] = "uncertain"
    origin_quote: str = ""
    text_level: Level = "metadata_only"
    passages: list[str] = Field(default_factory=list)
    relevance: Literal["direct", "partial", "background", "unrelated", "unknown"] = "unknown"
    metadata_basis: list[str] = Field(default_factory=list)
    subquestion_ids: list[str] = Field(default_factory=list)
    doi: str | None = None
    arxiv_id: str | None = None
    search_score: float | None = None
    pool: str = "B0"
    evidence_ids: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    evidence_id: str
    source_id: str
    exact_quote: str
    passage: int
    start: int
    end: int
    evidence_kind: Literal["experiment", "data", "fact", "opinion", "prediction"]
    scope: str
    source_quality: int = Field(ge=0, le=2)
    quality_reason: str
    pool: str


class Claim(BaseModel):
    claim_id: str
    normalized_statement: str
    evidence_ids: list[str] = Field(min_length=1)
    scope: str
    research_question: str
    subquestion_id: str
    answer_relevance: Relevance
    answer_explanation: str = Field(min_length=2)
    type: Literal["fact", "opinion", "prediction"]
    entity: str | None = None
    metric: str | None = None
    notes: str = ""
    _statement = field_validator("normalized_statement")(statement)


class QuoteDraft(BaseModel):
    exact_quote: str
    evidence_kind: Literal["experiment", "data", "fact", "opinion", "prediction"]
    source_quality: int = Field(ge=0, le=2)
    quality_reason: str
    claim: str
    scope: str
    subquestion_id: str
    answer_relevance: Relevance
    answer_explanation: str
    type: Literal["fact", "opinion", "prediction"]
    notes: str = ""


class Annotation(BaseModel):
    source_id: str
    relevance: Literal["direct", "partial", "background", "unrelated", "unknown"]
    subquestion_ids: list[str]
    bucket: Bucket
    publisher_type: Publisher
    document_type: DocType
    primary_status: Primary
    basis: str
    origin_quote: str = ""
    atoms: list[QuoteDraft] = Field(default_factory=list, max_length=4)

    @model_validator(mode="before")
    @classmethod
    def retain_unclassified_document(cls, value):
        if isinstance(value, dict) and isinstance(value.get("bucket"), str):
            if value["bucket"] not in (*BUCKETS, "unknown"):
                return value | {"bucket": "unknown", "basis": str(value.get("basis", "")) +
                                "；类别未映射到注册表，保留为未知"}
        return value


class Batch(BaseModel):
    documents: list[Annotation]


class ClaimCluster(BaseModel):
    statement: str
    claim_ids: list[str]
    scope: str


class OriginLink(BaseModel):
    source_ids: list[str] = Field(min_length=2)
    shared_origin: str
    basis: str


class Reconciliation(BaseModel):
    clusters: list[ClaimCluster]
    shared_origins: list[OriginLink]
