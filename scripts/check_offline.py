"""Render the actual saved research UI and CLI with outbound sockets denied."""

import argparse
import io
import json
import socket
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from scripts import research
from src.config import ROOT, Settings
from src.replay import load_view, public_view
from src.storage import Store


def check(run_id: str):
    store = Store(run_id)
    original = socket.socket.connect
    attempts = []

    def guarded(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            attempts.append(address[0])
            raise AssertionError("离线回放尝试外连")
        return original(sock, address)

    with (
        patch.object(socket.socket, "connect", guarded),
        patch.object(socket.socket, "connect_ex", guarded),
        patch.object(Settings, "local", side_effect=AssertionError("回放读取了在线配置")),
    ):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        selector = next(e for e in app.selectbox if e.label == "运行记录")
        app = selector.select(run_id).run()
        assert not app.exception, "回放渲染抛出异常"
        assert len(app.tabs) == 5
        view = load_view(store)
        assert view["config"]["research_question"] in app.title[-1].value or any(
            view["config"]["research_question"] == t.value for t in app.title
        )
        with (
            patch.object(sys, "argv", ["research", "--run-id", run_id, "--replay"]),
            redirect_stdout(io.StringIO()) as text,
        ):
            assert research.main() == 0
        assert view["config"]["research_question"] in text.getvalue()
        exported = public_view(view)
        assert exported["graph"]["next_node"] == "done" and not attempts
    return dict(
        run_id=run_id,
        tabs=5,
        external_connects=len(attempts),
        online_config_reads=0,
        markdown_chars=len(text.getvalue()),
        downloadable_records=len(exported["graph"]["results"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    result = check(parser.parse_args().run_id)
    print(json.dumps(result, ensure_ascii=False))
