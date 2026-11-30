import json
import socket
from unittest.mock import patch

import pytest

from src.config import Settings
from src.evidence import valid_evidence
from src.replay import load_view, public_view
from src.schemas import Evidence, Source
from src.services import Calls, ServiceFailure
from src.storage import Store, digest
from test_decisions import CFG, sample


def test_distributable_replay_keeps_citation_offsets_and_frozen_origin(tmp_path):
    ss, ee, b0 = sample()
    for e in ee.values():
        source = ss[e.source_id]
        source.passages = ["Context before. " + e.exact_quote + " Additional unrelated source text."]
        e.start = len("Context before. ")
        e.end = e.start + len(e.exact_quote)
    b0.update(sources=[s.model_dump(mode="json") for s in ss.values()], evidence=[e.model_dump() for e in ee.values()])
    b0["fingerprint"] = digest(b0,40)
    s=Store("test-replay",tmp_path)
    s.put("B0",b0)
    s.put("config",CFG.model_dump(mode="json"))
    with patch.object(socket.socket,"connect",side_effect=AssertionError("network")):
        view=load_view(s)
        public=public_view(view)
    assert public["B0"]["original_fingerprint"]==b0["fingerprint"] and view["B0"]==b0
    sanitized=json.dumps(public)
    assert "Additional unrelated source text" not in sanitized and "Context before" not in sanitized
    sources={s.source_id:s for s in map(Source.model_validate,public["B0"]["sources"])}
    for row in public["B0"]["evidence"]:
        assert valid_evidence(Evidence.model_validate(row),sources)
        assert row["original_location"]["start"]==len("Context before. ")
    packed=Store("packed",tmp_path)
    packed.put("replay",public)
    assert load_view(packed)==public


def test_auth_denial_does_not_retry_or_leak(tmp_path):
    cfg=CFG.model_copy(update={"max_search":5})
    settings=Settings(deepseek_key="local-test-only",tavily_key="",openalex_key="",model="",
                      base_url="https://api.deepseek.com",openalex=False,arxiv=False)
    calls=Calls(Store("auth",tmp_path),cfg,settings)
    def reject():
        raise ServiceFailure("tavily","HTTP 401 鉴权失败")
    for query in ("a","b"):
        with pytest.raises(ServiceFailure,match="401"):
            calls.call("search","tavily",{"q":query},reject)
    assert calls.usage["attempts"]["search"]==1
    with pytest.raises(ServiceFailure,match="本地凭据"):
        calls.call("search","tavily",{"q":"local-test-only"},lambda: pytest.fail("secret sent"))
    assert "local-test-only" not in (calls.store.path/"usage.json").read_text(encoding="utf-8")
