from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .config import ROOT, now


def digest(value, length: int = 20) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as tmp:
        try:
            json.dump(value, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.flush()
        except BaseException:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


class Store:
    def __init__(self, run_id: str, root: Path | None = None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
            raise ValueError("运行编号格式错误")
        self.run_id = run_id
        self.path = (root or ROOT / "outputs") / run_id
        self.cache = self.path / "cache"

    @staticmethod
    def fresh_id() -> str:
        return now()[:19].replace("-", "").replace(":", "").replace("T", "-") + "-" + uuid4().hex[:6]

    def put(self, name: str, value) -> None:
        atomic_json(self.path / (name + ".json"), value)

    def get(self, name: str, default=None):
        path = self.path / (name + ".json")
        return read_json(path) if path.is_file() else default

    def event(self, node: str, detail: str, **fields) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(dict(time=now(), node=node, detail=detail, **fields), ensure_ascii=False) + "\n"
            )

    @contextmanager
    def exclusive(self):
        # OS unlocks even when the process is interrupted. The file itself may remain.
        self.path.mkdir(parents=True, exist_ok=True)
        with (self.path / ".run.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError("此运行已有执行进程，请查看当前进度。") from None
            try:
                yield
            finally:
                lock.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock, fcntl.LOCK_UN)
