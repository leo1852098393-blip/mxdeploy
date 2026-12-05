"""CLI 层测试：命令注册、doctor --list、service 子命令行为。"""

from __future__ import annotations

import json
from unittest import mock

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


class TestJsonOutput:
    """deploy / stop / logs 的 --format json：stdout 必须是可直接解析的纯 JSON。"""

    def test_stop_json_empty(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["stop", "--format", "json"])
        assert result.exit_code == 1
        assert json.loads(result.stdout) == []

    def test_stop_json_reports_stopped(self, tmp_path, monkeypatch):
        import os
        import signal
        import subprocess
        import sys
        import time

        state = str(tmp_path / "state.json")
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", state)

        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            record_service(
                ServiceRecord(model="dummy", port=8125, pid=proc.pid), state
            )
            result = runner.invoke(
                app, ["stop", "--port", "8125", "--timeout", "10", "--format", "json"]
            )
            assert result.exit_code == 0
            payload = json.loads(result.stdout)
            assert len(payload) == 1
            assert payload[0]["stopped"] is True
            assert payload[0]["port"] == 8125

            deadline = time.time() + 10
            while time.time() < deadline and proc.poll() is None:
                time.sleep(0.2)
            assert proc.poll() is not None
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGKILL)
                proc.wait(timeout=5)

    def test_logs_json(self, tmp_path, monkeypatch):
        state = str(tmp_path / "state.json")
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", state)

        log = tmp_path / "vllm.log"
        log.write_text("line one\nline two\nline three\n", encoding="utf-8")
        record_service(
            ServiceRecord(model="dummy", port=8126, pid=None, logfile=str(log)), state
        )

        result = runner.invoke(
            app, ["logs", "--port", "8126", "--lines", "2", "--format", "json"]
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["port"] == 8126
        assert payload["lines"] == ["line two", "line three"]

    def test_logs_json_missing_service(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["logs", "--port", "9999", "--format", "json"])
        assert result.exit_code == 1
        assert "error" in json.loads(result.stdout)

    def test_logs_json_rejects_follow(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", str(tmp_path / "state.json"))
        result = runner.invoke(app, ["logs", "--format", "json", "--follow"])
        assert result.exit_code == 1
        assert "不兼容" in json.loads(result.stdout)["error"]

    def test_deploy_json_stdout_is_pure_json(self):
        """deploy --format json：进度提示走 stderr，stdout 只有可直接解析的 JSON。"""
        with mock.patch("mxdeploy.deploy.config.build_config") as mock_cfg, mock.patch(
            "mxdeploy.deploy.runner._ensure_model_local_with_progress",
            return_value="Qwen/Qwen2.5-0.5B-Instruct",
        ), mock.patch("mxdeploy.deploy.runner.VLLMDeployer") as mock_dep:
            mock_cfg.return_value.warnings = []
            mock_cfg.return_value.quantization = None
            mock_cfg.return_value.to_command.return_value = ["python", "-m", "vllm"]
            # 端口被占用 → 提前返回，不会真的拉起服务
            mock_dep.return_value._port_in_use.return_value = True

            result = runner.invoke(
                app,
                ["deploy", "Qwen/Qwen2.5-0.5B-Instruct", "--format", "json"],
            )

        assert result.exit_code == 1
        payload = json.loads(result.stdout)  # 若 stderr 混入 stdout，这里会直接抛错
        assert payload["success"] is False
        assert "被占用" in payload["message"]
        # 人类可读进度确实产生了，但只在 stderr
        assert "部署模型" in result.stderr

    def test_deploy_result_to_dict(self):
        from mxdeploy.deploy.runner import DeployResult

        d = DeployResult(success=True, model="m", port=8000, pid=42, message="ok")
        assert d.to_dict() == {
            "success": True,
            "model": "m",
            "port": 8000,
            "pid": 42,
            "logfile": None,
            "health": None,
            "message": "ok",
        }


class TestDoctorExitCode:
    """doctor 的退出码语义：命中 critical 必须非零，JSON 模式也不例外。"""

    def test_json_critical_exits_nonzero(self, tmp_path):
        log = tmp_path / "deploy.log"
        log.write_text(
            "TypeError: expected str, bytes or os.PathLike object, not NoneType\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["doctor", str(log), "--format", "json"])
        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert any(r["id"] == "ENV-001" for r in payload)

    def test_json_no_match_exits_zero(self, tmp_path):
        log = tmp_path / "clean.log"
        log.write_text("INFO: application startup complete\n", encoding="utf-8")
        result = runner.invoke(app, ["doctor", str(log), "--format", "json"])
        assert result.exit_code == 0
        assert json.loads(result.stdout) == []

    def test_table_critical_exits_nonzero(self, tmp_path):
        log = tmp_path / "deploy.log"
        log.write_text(
            "TypeError: expected str, bytes or os.PathLike object, not NoneType\n",
            encoding="utf-8",
        )
        result = runner.invoke(app, ["doctor", str(log)])
        assert result.exit_code == 1
