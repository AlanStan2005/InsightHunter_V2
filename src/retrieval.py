from __future__ import annotations

import ipaddress
import re
import time
from datetime import date
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree as ET

import requests
from tavily import TavilyClient

from .services import Calls, ServiceFailure

TRACKING = {"gclid", "fbclid", "msclkid", "mc_cid", "mc_eid", "spm"}
SECRET_PARAMS = {
    "api_key",
    "apikey",
    "key",
    "auth",
    "signature",
    "sig",
    "access_token",
    "token",
    "x-amz-signature",
}
PROVIDERS = Literal["tavily", "openalex", "arxiv"]


def canonical_url(raw: str) -> str:
    try:
        u = urlsplit(raw.strip())
        host = (u.hostname or "").lower().rstrip(".")
        if u.scheme not in {"http", "https"} or not host or u.username or u.password or "." not in host:
            return ""
        if host == "localhost" or host.endswith((".local", ".localhost", ".internal")):
            return ""
        try:
            if not ipaddress.ip_address(host).is_global:
                return ""
        except ValueError:
            pass
        pairs = parse_qsl(u.query, keep_blank_values=True)
        if any(k.lower() in SECRET_PARAMS for k, _ in pairs):
            return ""
        clean = sorted(
            (k, v) for k, v in pairs if not k.lower().startswith("utm_") and k.lower() not in TRACKING
        )
        port = u.port
        netloc = host if not port or (u.scheme, port) in {("http", 80), ("https", 443)} else f"{host}:{port}"
        return urlunsplit((u.scheme, netloc, u.path.rstrip("/") or "/", urlencode(clean), ""))
    except (ValueError, AttributeError):
        return ""


def actual_credits(response: dict) -> dict:
    credits = (response.get("usage") or {}).get("credits")
    return {"credits": credits} if isinstance(credits, (float, int)) else {}


def abstract_text(index: dict | None) -> str:
    words = [(position, word) for word, positions in (index or {}).items() for position in positions]
    return " ".join(word for _, word in sorted(words))


class SearchProvider:
    def __init__(self, calls: Calls):
        self.calls = calls
        self._arxiv_last = 0.0
        key = calls.settings.tavily_key.get_secret_value()
        self.tavily = TavilyClient(api_key=key, api_base_url="https://api.tavily.com") if key else None

    def search(
        self,
        provider: PROVIDERS,
        query: str,
        *,
        since: date | None = None,
        domains=(),
        limit: int = 10,
        reserve: int = 0,
        purpose: str = "",
    ) -> list[dict]:
        cutoff = self.calls.config.cutoff.isoformat()
        args = dict(
            query=query,
            since=str(since) if since else None,
            cutoff=cutoff,
            limit=limit,
            domains=list(domains),
        )
        if purpose:
            args["purpose"] = purpose
        timeout = self.calls.config.timeout
        if provider == "tavily":
            if not self.tavily:
                raise ServiceFailure(provider, "本地缺少鉴权配置")

            def request():
                data = self.tavily.search(
                    query,
                    search_depth="basic",
                    include_answer=False,
                    max_results=limit,
                    include_raw_content=False,
                    include_domains=list(domains) or None,
                    start_date=args["since"],
                    end_date=cutoff,
                    include_published_date=True,
                    include_usage=True,
                    timeout=timeout,
                )
                return [
                    dict(
                        url=r.get("url", ""),
                        title=r.get("title", ""),
                        text=r.get("content") or "",
                        text_level="search_snippet",
                        publication_date=r.get("published_date"),
                        search_score=r.get("score"),
                    )
                    for r in data["results"]
                ], actual_credits(data)

            return self.calls.call("search", provider, args, request, reserve=reserve)
        if provider == "openalex" and self.calls.settings.openalex:

            def request():
                filters = ["to_publication_date:" + cutoff]
                if since:
                    filters.append("from_publication_date:" + since.isoformat())
                params = {
                    "search": query,
                    "per_page": limit,
                    "filter": ",".join(filters),
                    "select": "id,doi,title,publication_date,language,authorships,primary_location,abstract_inverted_index,type",
                }
                key = self.calls.settings.openalex_key.get_secret_value()
                if key:
                    params["api_key"] = key
                response = requests.get(
                    "https://api.openalex.org/works", params=params, timeout=timeout, allow_redirects=False
                )
                response.raise_for_status()
                rows = []
                for item in response.json()["results"]:
                    loc = item.get("primary_location") or {}
                    text = abstract_text(item.get("abstract_inverted_index"))
                    rows.append(
                        dict(
                            url=item.get("doi") or loc.get("landing_page_url") or item["id"],
                            title=item.get("title") or "",
                            doi=item.get("doi"),
                            text=text,
                            text_level="abstract" if text else "metadata_only",
                            publication_date=item.get("publication_date"),
                            language=item.get("language"),
                            publisher=(loc.get("source") or {}).get("display_name"),
                            authors=[
                                a["author"].get("display_name")
                                for a in item.get("authorships", [])
                                if (a.get("author") or {}).get("display_name")
                            ],
                            work_type=item.get("type"),
                        )
                    )
                return rows, {}

            return self.calls.call("academic", provider, args, request)
        if provider == "arxiv" and self.calls.settings.arxiv:

            def request():
                wait = 3.1 - (time.monotonic() - self._arxiv_last)
                if wait > 0:
                    time.sleep(wait)
                terms = re.findall(r"[\w-]+", query)[:8]
                expr = " AND ".join(f'all:"{term}"' for term in terms)
                if since:
                    expr += (
                        " AND submittedDate:["
                        + since.strftime("%Y%m%d")
                        + "0000 TO "
                        + cutoff.replace("-", "")
                        + "2359]"
                    )
                self._arxiv_last = time.monotonic()
                r = requests.get(
                    "https://export.arxiv.org/api/query",
                    params=dict(search_query=expr, max_results=limit, sortBy="relevance"),
                    timeout=timeout,
                )
                r.raise_for_status()
                ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
                rows = []
                for item in ET.fromstring(r.content).findall("a:entry", ns):

                    def field(path):
                        return (item.findtext(path, default="", namespaces=ns) or "").strip()

                    if field("a:title").lower() == "error":
                        raise ServiceFailure("arxiv", "Atom 返回查询错误")
                    text = field("a:summary")
                    rows.append(
                        dict(
                            url=field("a:id").replace("http://arxiv.org/", "https://arxiv.org/"),
                            title=field("a:title"),
                            doi=field("x:doi"),
                            text=text,
                            text_level="abstract" if text else "metadata_only",
                            publication_date=field("a:published")[:10],
                            publisher="arXiv",
                            work_type="preprint",
                            authors=[node.text for node in item.findall("a:author/a:name", ns) if node.text],
                        )
                    )
                return rows, {}

            return self.calls.call("academic", provider, args, request)
        raise ServiceFailure(provider, "渠道已禁用")

    def extract(self, urls: list[str], question: str) -> dict:
        if not self.tavily:
            raise ServiceFailure("tavily", "本地缺少鉴权配置")
        public_urls = list(dict.fromkeys(filter(None, (canonical_url(u) for u in urls))))
        if not public_urls:
            return {"results": [], "failed": []}

        def request():
            data = self.tavily.extract(
                public_urls,
                extract_depth="basic",
                format="text",
                query=question,
                chunks_per_source=4,
                include_usage=True,
                timeout=min(60, self.calls.config.timeout),
            )
            return {
                "results": [
                    {"url": r["url"], "text": r.get("raw_content") or "", "title": r.get("title")}
                    for r in data["results"]
                ],
                "failed": [r.get("url") for r in data.get("failed_results", [])],
            }, actual_credits(data)

        return self.calls.call(
            "extract", "tavily", dict(urls=public_urls, query=question), request, units=len(public_urls)
        )
