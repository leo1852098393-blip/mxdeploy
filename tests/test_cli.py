"""CLI 层测试：命令注册、doctor --list、service 子命令行为。"""

from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from mxdeploy.cli import app
from mxdeploy.deploy.state import ServiceRecord, record_service

runner = CliRunner()


class TestCliSurface:
    def test_help_lists_all_commands(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        for cmd in ("init", "deploy", "bench", "doctor", "status", "stop", "logs", "version"):
            assert cmd in result.stdout

    def test_version_reports_semver(self):
        result = runner.invoke(app, ["version"])
        assert result.exit_code == 0
        assert "mxdeploy" in result.stdout
        # 不应再出现历史的占位版本号
        assert "0.1.0 (dev)" not in result.stdout


class TestDoctorList:
    def test_list_shows_rules(self):
        result = runner.invoke(app, ["doctor", "--list"])
        assert result.exit_code == 0
        assert "ENV-001" in result.stdout
        assert "MISC-007" in result.stdout

    def test_list_json_is_valid(self):
        result = runner.invoke(app, ["doctor", "--list", "--format", "json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert isinstance(payload, list)
        assert len(payload) >= 14
        assert {"id", "title", "severity"} <= set(payload[0])

    def test_list_does_not_read_stdin(self):
        # --list 应直接输出，不阻塞等待 stdin
        result = runner.invoke(app, ["doctor", "--list", "--format", "json"], input="")
        assert result.exit_code == 0


class TestServiceCommands:
    def test_status_with_no_services(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["status"])
        assert result.exit_code == 0
        assert "没有" in result.stdout

    def test_status_json_lists_running_service(self, tmp_path, monkeypatch):
        import os

        state = str(tmp_path / "state.json")
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", state)
        record_service(
            ServiceRecord(model="Qwen/Qwen2.5-3B", port=8000, pid=os.getpid()),
            state,
        )
        result = runner.invoke(app, ["status", "--format", "json"])
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload[0]["model"] == "Qwen/Qwen2.5-3B"
        assert payload[0]["alive"] is True

    def test_stop_unknown_service_exits_nonzero(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["stop", "--port", "9999"])
        assert result.exit_code == 1

    def test_stop_without_target_exits_nonzero(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["stop"])
        assert result.exit_code == 1

    def test_stop_terminates_live_process(self, tmp_path, monkeypatch):
        import os
        import signal
        import subprocess
        import sys
        import time

        state = str(tmp_path / "state.json")
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", state)

        # 起一个可被信号终止的子进程
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            record_service(
                ServiceRecord(model="dummy", port=8123, pid=proc.pid), state
            )
            result = runner.invoke(app, ["stop", "--port", "8123", "--timeout", "10"])
            assert result.exit_code == 0
            assert "已停止" in result.stdout

            # 等待进程真正退出
            deadline = time.time() + 10
            while time.time() < deadline and proc.poll() is None:
                time.sleep(0.2)
            assert proc.poll() is not None
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGKILL)
                proc.wait(timeout=5)

    def test_logs_missing_service_exits_nonzero(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["logs", "--port", "9999"])
        assert result.exit_code == 1

    def test_logs_prints_file_content(self, tmp_path, monkeypatch):
        state = str(tmp_path / "state.json")
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", state)

        log = tmp_path / "vllm.log"
        log.write_text("line one\nline two\nline three\n", encoding="utf-8")

        record_service(
            ServiceRecord(model="dummy", port=8124, pid=None, logfile=str(log)), state
        )
        result = runner.invoke(app, ["logs", "--port", "8124", "--lines", "2"])
        assert result.exit_code == 0
        assert "line two" in result.stdout
        assert "line three" in result.stdout
        assert "line one" not in result.stdout
