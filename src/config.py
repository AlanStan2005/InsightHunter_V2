from __future__ import annotations

import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, Self

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

ROOT = Path(__file__).resolve().parents[1]
BEIJING = timezone(timedelta(hours=8))
DEFAULT_QUESTION = "具身智能大脑产业中，何种竞争优势最难被复制？"
BUCKETS = ("academic", "company", "media", "industry", "deployment", "community")
BUCKET_NAMES = dict(
    zip(
        BUCKETS,
        ("学术研究", "企业技术与产品", "专业科技媒体", "产业与投资研究", "客户与部署", "开发者与社区"),
    )
)
QUESTION_WORDS = re.compile(
    r"何[种时处以者谓如]|为何|如何|几[个种年]|哪|什么|怎么|怎样|多[少久大高远]|"
    r"是否|有无|能否|可否|谁|吗|么|[是否有能可值难会]不[是否有能可值难会]|有没有|"
    r"\b(what|why|how|which|who|when|where|can|could|does|do|is|are|will|should|would|did|to what extent)\b",
    re.I,
)


def now() -> str:
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def normalize_question(raw: str) -> str:
    value = raw.strip()
    if len(value) < 5 or len(value) > 600 or not QUESTION_WORDS.search(value):
        raise ValueError("请补充具体的研究对象和想了解的问题，例如“具身智能大脑的产业竞争壁垒是什么？”")
    if value.endswith(("?", "？")):
        return value
    return value.rstrip("。.!！") + ("？" if re.search(r"[\u3400-\u9fff]", value) else "?")


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)
    deepseek_key: SecretStr
    tavily_key: SecretStr
    openalex_key: SecretStr
    model: str
    base_url: Literal["https://api.deepseek.com", "https://api.deepseek.com/v1"]
    openalex: bool
    arxiv: bool

    @classmethod
    def local(cls) -> Self:
        values = dotenv_values(ROOT / ".env", interpolate=False)

        def get(name: str, default: str = "") -> str:
            return (values.get(name) or os.getenv(name) or default).strip()

        return cls(
            deepseek_key=get("DEEPSEEK_API_KEY"),
            tavily_key=get("TAVILY_API_KEY"),
            openalex_key=get("OPENALEX_API_KEY"),
            model=get("DEEPSEEK_MODEL"),
            base_url=get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            openalex=get("ENABLE_OPENALEX", "true").lower() == "true",
            arxiv=get("ENABLE_ARXIV", "true").lower() == "true",
        )


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    original_input: str
    research_question: str
    mode: Literal["quick", "standard"] = "quick"
    cutoff: date = Field(default_factory=lambda: datetime.now(BEIJING).date())
    lookback_months: int = Field(default=24, ge=1, le=120)
    base_searches: int = Field(default=8, ge=2, le=16)
    target_min: int = Field(default=35, ge=1)
    target_max: int = Field(default=50, ge=1)
    candidate_limit: int = Field(default=4, ge=0, le=8)
    rounds: int = Field(default=1, ge=1, le=2)
    mutations: int = Field(default=1, ge=0, le=1)
    max_search: int = Field(default=24, ge=0, le=65)
    max_extract: int = Field(default=25, ge=0, le=80)
    max_academic: int = Field(default=6, ge=0, le=12)
    max_llm: int = Field(default=45, ge=0, le=100)
    timeout: float = Field(default=45, gt=0, le=120)
    llm_timeout: float = Field(default=120, gt=0, le=240)
    recursion_limit: int = Field(default=200, ge=8, le=500)
    manual_urls: tuple[str, ...] = ()
    consensus_min_n: int = 8
    consensus_min_s: int = 3
    consensus_stance: float = 0.60
    consensus_share: float = 0.20
    final_threshold: float = 70
    review_profile: Literal["strict", "exploratory"] = "strict"
    final_weights: tuple[float, float, float, float, float] = (0.30, 0.25, 0.15, 0.20, 0.10)

    @model_validator(mode="after")
    def invariant(self) -> Self:
        if self.research_question != normalize_question(self.original_input):
            raise ValueError("原始研究问题不一致")
        if self.cutoff > datetime.now(BEIJING).date() or self.target_min > self.target_max:
            raise ValueError("截止日期或目标区间无效")
        return self

    @classmethod
    def create(cls, question: str, mode: str = "quick", **overrides) -> Self:
        if overrides.get("review_profile") == "exploratory":
            overrides.setdefault("final_threshold", 50)
        defaults = (
            dict(
                base_searches=16,
                target_min=80,
                target_max=120,
                candidate_limit=6,
                rounds=2,
                max_search=65,
                max_extract=80,
                max_academic=12,
                max_llm=100,
            )
            if mode == "standard"
            else {}
        )
        return cls(
            original_input=question,
            research_question=normalize_question(question),
            mode=mode,
            **(defaults | overrides),
        )

    @property
    def targets(self) -> dict[str, int]:
        return dict(
            zip(BUCKETS, (25, 20, 15, 10, 20, 10) if self.mode == "standard" else (10, 8, 6, 4, 8, 4))
        )

    @property
    def since(self) -> date:
        import calendar

        month_index = self.cutoff.year * 12 + self.cutoff.month - 1 - self.lookback_months
        year, month = divmod(month_index, 12)
        return date(year, month + 1, min(self.cutoff.day, calendar.monthrange(year, month + 1)[1]))
