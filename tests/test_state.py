"""服务状态持久化与服务管理命令单元测试。"""

from __future__ import annotations

import json
import os

import pytest

from mxdeploy.deploy.state import (
    ServiceRecord,
    find_service,
    forget_service,
    list_services,
    load_state,
    record_service,
    save_state,
    state_file_path,
)


@pytest.fixture()
def state_file(tmp_path):
    """每个测试独立的临时状态文件路径。"""
    return str(tmp_path / "state.json")


class TestServiceRecord:
    def test_to_dict_roundtrip(self):
        rec = ServiceRecord(
            model="Qwen/Qwen2.5-3B-Instruct",
            port=8000,
            pid=1234,
            logfile="/tmp/mxdeploy_vllm.log",
            started_at=1000.0,
            command=["python", "-m", "vllm"],
        )
        data = rec.to_dict()
        assert data["model"] == "Qwen/Qwen2.5-3B-Instruct"
        assert data["port"] == 8000
        assert data["pid"] == 1234

        restored = ServiceRecord.from_dict(data)
        assert restored.model == rec.model
        assert restored.port == rec.port
        assert restored.command == rec.command

    def test_alive_without_pid(self):
        assert ServiceRecord(model="m", port=1).is_alive() is False

    def test_alive_with_current_pid(self):
        rec = ServiceRecord(model="m", port=1, pid=os.getpid())
        assert rec.is_alive() is True

    def test_not_alive_with_dead_pid(self):
        # PID 1 之外的极大 PID 通常不存在
        rec = ServiceRecord(model="m", port=1, pid=999999)
        assert rec.is_alive() is False

    def test_started_at_str_empty(self):
        assert ServiceRecord(model="m", port=1).started_at_str == "-"


class TestStateIO:
    def test_load_missing_file(self, state_file):
        assert load_state(state_file) == {}

    def test_load_corrupt_file(self, state_file):
        with open(state_file, "w", encoding="utf-8") as f:
            f.write("{not valid json")
        assert load_state(state_file) == {}

    def test_load_non_dict_payload(self, state_file):
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump([1, 2, 3], f)
        assert load_state(state_file) == {}

    def test_save_and_load(self, state_file):
        rec = ServiceRecord(model="Qwen/Qwen2.5-7B", port=8001, pid=os.getpid())
        save_state({8001: rec}, state_file)

        loaded = load_state(state_file)
        assert 8001 in loaded
        assert loaded[8001].model == "Qwen/Qwen2.5-7B"

    def test_record_service_upserts_by_port(self, state_file):
        record_service(ServiceRecord(model="a", port=8000, pid=os.getpid()), state_file)
        record_service(ServiceRecord(model="b", port=8000, pid=os.getpid()), state_file)

        records = load_state(state_file)
        assert len(records) == 1
        assert records[8000].model == "b"

    def test_forget_service(self, state_file):
        record_service(ServiceRecord(model="a", port=8000, pid=os.getpid()), state_file)
        assert forget_service(8000, state_file) is True
        assert forget_service(8000, state_file) is False
        assert load_state(state_file) == {}

    def test_state_file_path_env_override(self, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", "/tmp/custom-state.json")
        assert state_file_path() == "/tmp/custom-state.json"

    def test_state_file_path_explicit_wins(self, monkeypatch):
        monkeypatch.setenv("MXDEPLOY_STATE_FILE", "/tmp/custom-state.json")
        assert state_file_path("/tmp/explicit.json") == "/tmp/explicit.json"


class TestListServices:
    def test_prunes_dead_records(self, state_file):
        # 有 PID 且存活 + 有 PID 但进程已退出（极大 PID）
        record_service(ServiceRecord(model="alive", port=8000, pid=os.getpid()), state_file)
        record_service(ServiceRecord(model="dead", port=8001, pid=999999), state_file)

        services = list_services(state_file)
        assert [s.model for s in services] == ["alive"]

        # 陈旧记录已被清理回写
        assert 8001 not in load_state(state_file)

    def test_keeps_records_without_pid(self, state_file):
        # 无 PID 的记录（日志仍可查）不应被清理
        record_service(ServiceRecord(model="nolog", port=8002, pid=None), state_file)

        services = list_services(state_file)
        assert [s.model for s in services] == ["nolog"]
        assert 8002 in load_state(state_file)

    def test_sorted_by_port(self, state_file):
        record_service(ServiceRecord(model="b", port=8002, pid=os.getpid()), state_file)
        record_service(ServiceRecord(model="a", port=8001, pid=os.getpid()), state_file)

        services = list_services(state_file)
        assert [s.port for s in services] == [8001, 8002]


class TestFindService:
    def test_find_by_port(self, state_file):
        record_service(ServiceRecord(model="m1", port=8000, pid=os.getpid()), state_file)
        record_service(ServiceRecord(model="m2", port=8001, pid=os.getpid()), state_file)

        found = find_service(port=8001, path=state_file)
        assert found is not None
        assert found.model == "m2"

    def test_find_by_model_exact(self, state_file):
        record_service(ServiceRecord(model="Qwen/Qwen2.5-3B", port=8000, pid=os.getpid()), state_file)
        found = find_service(model="Qwen/Qwen2.5-3B", path=state_file)
        assert found is not None

    def test_find_by_model_partial(self, state_file):
        record_service(
            ServiceRecord(model="/root/.cache/mxdeploy/models/Qwen--Qwen2.5-3B", port=8000, pid=os.getpid()),
            state_file,
        )
        found = find_service(model="Qwen/Qwen2.5-3B", path=state_file)
        assert found is not None

    def test_find_missing_returns_none(self, state_file):
        assert find_service(port=9999, path=state_file) is None
        assert find_service(model="nope", path=state_file) is None
