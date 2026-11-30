"""Re-open a small set of public source pages and check saved quotations. This is an automated check."""
from __future__ import annotations

import argparse
import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from src.config import now
from src.replay import load_view, tables
from src.retrieval import canonical_url
from src.storage import Store


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden=0
        self.blocks=[]

    def handle_starttag(self,tag,attrs):
        if tag in {"script","style","noscript"}:
            self.hidden+=1

    def handle_endtag(self,tag):
        if tag in {"script","style","noscript"}:
            self.hidden=max(0,self.hidden-1)

    def handle_data(self,data):
        if not self.hidden:
            self.blocks.append(data)


def fetch_visible(url):
    for _ in range(4):
        if not canonical_url(url):
            return "非公开链接",""
        with requests.get(url,timeout=12,stream=True,allow_redirects=False,
                          headers={"User-Agent":"InsightHunter/2.0 (public source citation check)"}) as r:
            if r.is_redirect:
                url=urljoin(url,r.headers["Location"])
                continue
            if r.status_code!=200:
                return f"HTTP {r.status_code}",""
            if "html" not in r.headers.get("Content-Type","").lower():
                return "该链接未返回 HTML",""
            data=bytearray()
            for chunk in r.iter_content(16384):
                data.extend(chunk)
                if len(data)>2_500_000:
                    break
            parser=VisibleText()
            enc=r.encoding if r.encoding and r.encoding.lower()!="iso-8859-1" else "utf-8"
            parser.feed(data.decode(enc,errors="replace"))
            return "HTTP 200"," ".join(" ".join(parser.blocks).split())
    return "跳转次数达到上限",""


def verify(store):
    view=load_view(store)
    sources,evidence=tables(view)
    g=view["graph"]
    results=sorted(g.get("results",[]),key=lambda r:(r["status"] in ("final","exploratory"),r["status"]=="emerging",
                   r["status"]=="watchlist",(r.get("score") or {}).get("S_inc",-1)),reverse=True)
    lists=[[i for s in g.get("signals",[]) for i in s["evidence_ids"]]]
    if results:
        record=results[0]
        lists.append([r["evidence_id"] for r in (record.get("score") or {}).get("ledger",[])
                     if r["role"] in ("direct","indirect")]+record["candidate"]["seed_evidence_ids"])
    previous=store.get("source_checks",{})
    checks=dict(previous)
    blocked_hosts={urlsplit(v["url"]).hostname.removeprefix("www.") for v in checks.values() if v["response"]=="HTTP 403"}
    for ids in lists:
        ordered=sorted(set(ids),key=lambda i:(sources[evidence[i]["source_id"]]["text_level"] in ("abstract","full_text"),
                       evidence[i]["source_quality"],sources[evidence[i]["source_id"]]["language"]=="zh",i),reverse=True)
        tries=0
        for eid in ordered:
            if checks.get(eid,{}).get("exact_match"):
                break
            if eid in checks or tries>=6:
                continue
            e=evidence[eid]; url=sources[e["source_id"]]["canonical_url"]
            host=urlsplit(url).hostname.removeprefix("www.")
            if host in blocked_hosts:
                continue
            tries+=1
            try:
                status,text=fetch_visible(url)
            except requests.RequestException as ex:
                status,text=type(ex).__name__,""
            if status=="HTTP 403":
                blocked_hosts.add(host)
            normalized=re.sub(r"\s+","",text)
            for i,row in evidence.items():
                if sources[row["source_id"]]["canonical_url"]==url:
                    quote=re.sub(r"\s+","",row["exact_quote"])
                    checks[i]=dict(url=url,response=status,exact_match=bool(quote and quote in normalized),time=now(),
                                   method="直接读取公开 HTML 可见文本，忽略空白",human_confirmed=False)
            store.put("source_checks",checks)
            if checks[eid]["exact_match"]:
                break
    print("checked quotes",len(checks),"matched",sum(v["exact_match"] for v in checks.values()))
    return checks


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run_id")
    verify(Store(p.parse_args().run_id))
