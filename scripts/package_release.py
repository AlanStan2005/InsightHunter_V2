"""Build a portable source package containing code and excerpt-only, audited real runs."""
import argparse
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

from scripts.audit_run import audit
from scripts.scan_secrets import inspect, local_credentials
from src.config import ROOT
from src.replay import load_view, public_view
from src.storage import Store

RUNS = ("embodied-standard", "embodied-demo", "embodied-quick", "warehouse-transfer", "release-live")
GLOBS = ("README.md", "PROGRESS.md", ".gitignore", ".env.example", ".streamlit/config.toml",
         "requirements.txt", "pytest.ini", "app.py", "src/*.py", "prompts/*.txt", "prompts/*.json", "config/*.json",
         "tests/*.py", "scripts/*.py", "docs/*.md")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def paths_in(data, patterns):
    lower = data.lower()
    return any(pattern in lower for pattern in patterns)


def build(destination):
    files = {}
    for pattern in GLOBS:
        matches = sorted(ROOT.glob(pattern))
        if not matches:
            raise ValueError("源码缺失 " + pattern)
        for path in matches:
            files[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    for run_id in RUNS:
        store = Store(run_id)
        audit(store)
        view = public_view(load_view(store))
        if view["graph"]["next_node"] != "done":
            raise ValueError("记录尚未完成 " + run_id)
        prefix = "outputs/" + run_id + "/"
        files[prefix + "replay.json"] = json_bytes(view)
        files[prefix + "report.md"] = view["report"].encode("utf-8")
        for key in ("config", "usage"):
            files[prefix + key + ".json"] = json_bytes(view[key])
        for name in ("browser_qa.json", "experiment.json", "human_review.json", "repair_check.json",
                     "screenshots/overview.png", "screenshots/incubation.png"):
            path = store.path / name
            if path.is_file():
                files[prefix + name] = path.read_bytes()
    for name in ("api_status.json", "usage.json"):
        key = "outputs/smoke-phase1/" + name
        files[key] = (ROOT / key).read_bytes()

    keys, hits = local_credentials(), set()
    patterns = set()
    for folder in (ROOT, Path.home()):
        for variant in (str(folder), folder.as_posix(), json.dumps(str(folder), ensure_ascii=False)[1:-1]):
            if len(variant) > 3:
                patterns.add(variant.lower().encode("utf-8"))
    for name, data in files.items():
        inspect(data, name, keys, hits)
        if paths_in(data, patterns):
            hits.add(name)
    if hits:
        raise ValueError("打包前扫描命中 " + repr(sorted(hits)))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=7) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)
    blob = buffer.getvalue()
    inspect(blob, destination.name, keys, hits)
    if hits:
        raise ValueError("打包后扫描命中 " + repr(sorted(hits)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".tmp") as out:
        temp_path = Path(out.name)
        out.write(blob)
    os.replace(temp_path, destination)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    target = parser.parse_args().destination
    print("已核查并打包", build(target), "个文件")
