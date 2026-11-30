"""Local-only credential scan. Report filenames only. Inspect compressed archive members recursively."""
import argparse
import io
import os
import re
import zipfile
from pathlib import Path

from src.config import ROOT, Settings

FORMATS=re.compile(rb"(?<![A-Za-z0-9_])(?:sk-[A-Za-z0-9_-]{18,}|tvly-(?:(?:dev|prod)-)?[A-Za-z0-9_-]{16,}|"
                   rb"(?i:openalex_api_key)[ \t]*[=:][ \t]*[\"']?[a-fA-F0-9-]{24,})")
SKIP={".git",".venv","__pycache__",".pytest_cache",".ruff_cache"}


def local_credentials():
    s=Settings.local()
    return [v.get_secret_value().encode() for v in (s.deepseek_key,s.tavily_key,s.openalex_key) if v.get_secret_value()]


def contains_key(data,keys):
    return any(k in data for k in keys) or bool(FORMATS.search(data))


def inspect(data,name,keys,hits):
    if contains_key(data,keys):
        hits.add(name)
    if name.lower().endswith((".zip",".pptx",".docx",".xlsx")) and zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for member in z.infolist():
                n=member.filename
                parts=Path(n).parts
                if (any(p in SKIP|{"private","cache","logs"} for p in parts) or
                    any((p==".env" or p.startswith(".env.")) and p!=".env.example" for p in parts) or
                    "PROJECT_PLAN_V2.md" in parts):
                    hits.add(name+"!"+n)
                if not member.is_dir():
                    inspect(z.read(member), name+"!"+n, keys,hits)


def scan(path:Path,keys,workspace=False):
    hits=set()
    count=0
    if path.is_file():
        inspect(path.read_bytes(),path.name,keys,hits)
        return 1,sorted(hits)
    for folder,dirs,files in os.walk(path):
        dirs[:]=[d for d in dirs if d not in SKIP]
        for name in files:
            if name==".run.lock" or (workspace and name in (".env","PROJECT_PLAN_V2.md")):
                continue
            file=Path(folder)/name
            relative=file.relative_to(path).as_posix()
            if name in (".env","PROJECT_PLAN_V2.md") or name.startswith(".env.") and name!=".env.example":
                hits.add(relative)
            inspect(file.read_bytes(),relative,keys,hits)
            count+=1
    return count,sorted(hits)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",nargs="?",type=Path,default=ROOT)
    p.add_argument("--workspace",action="store_true",help="仅跳过本地已知的两份私人输入文件")
    args=p.parse_args()
    count,hits=scan(args.path,local_credentials(),args.workspace)
    print("scanned",count,"flagged_files",hits)
    raise SystemExit(int(bool(hits)))
