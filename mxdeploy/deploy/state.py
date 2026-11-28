"""部署状态持久化：记录本机 mxdeploy 拉起的服务，供 status/stop 查询。

状态文件默认位于 ~/.mxdeploy/state.json，采用「端口 → 部署记录」的映射。
设计目标：
- 纯函数式读写，测试友好（路径可注入）
- 进程已退出时自动清理陈旧记录
- 损坏的状态文件不应导致命令崩溃（降级为空状态）
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Optional

DEFAULT_STATE_DIR = os.path.join(os.path.expanduser("~"), ".mxdeploy")
DEFAULT_STATE_FILE = os.path.join(DEFAULT_STATE_DIR, "state.json")

# Windows 上 GetExitCodeProcess 返回的「仍在运行」标志位
_STILL_ACTIVE = 259


def _is_alive_windows(pid: int) -> bool:
    """Windows 进程存活探测：只读退出码，不发送任何信号。"""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


@dataclass
class ServiceRecord:
    """一条部署服务记录。"""

    model: str
    port: int
    pid: Optional[int] = None
    logfile: Optional[str] = None
    started_at: float = 0.0
    command: list[str] = field(default_factory=list)

    @property
    def started_at_str(self) -> str:
        if not self.started_at:
            return "-"
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.started_at))

    def is_alive(self) -> bool:
        """进程是否仍在运行。

        注意：Windows 上 os.kill(pid, 0) 会直接 TerminateProcess 目标进程
        （并非 POSIX 的「探测」语义），因此这里在 Windows 走 ctypes 分支，
        只读退出码，不对目标进程发任何信号。
        """
        if not self.pid:
            return False
        if os.name == "nt":
            return _is_alive_windows(self.pid)
        try:
            os.kill(self.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            # 进程存在但属主不同（权限不足），视为存活
            return True
        except OSError:
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "port": self.port,
            "pid": self.pid,
            "logfile": self.logfile,
            "started_at": self.started_at,
            "command": list(self.command),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ServiceRecord":
        return cls(
            model=str(data.get("model", "")),
            port=int(data.get("port", 0)),
            pid=data.get("pid"),
            logfile=data.get("logfile"),
            started_at=float(data.get("started_at", 0.0) or 0.0),
            command=list(data.get("command", []) or []),
        )


def state_file_path(path: Optional[str] = None) -> str:
    """返回状态文件路径（可用环境变量 MXDEPLOY_STATE_FILE 覆盖）。"""
    if path:
        return path
    env = os.environ.get("MXDEPLOY_STATE_FILE")
    if env:
        return env
    return DEFAULT_STATE_FILE


def load_state(path: Optional[str] = None) -> dict[int, ServiceRecord]:
    """读取状态文件；文件不存在或损坏时返回空字典。"""
    target = state_file_path(path)
    try:
        with open(target, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}

    if not isinstance(raw, dict):
        return {}

    records: dict[int, ServiceRecord] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        try:
            record = ServiceRecord.from_dict(value)
        except (TypeError, ValueError):
            continue
        if record.port:
            records[record.port] = record
    return records


def save_state(records: dict[int, ServiceRecord], path: Optional[str] = None) -> None:
    """写入状态文件；失败不抛异常（状态记录不应阻断主流程）。"""
    target = state_file_path(path)
    try:
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        payload = {str(port): rec.to_dict() for port, rec in records.items()}
        tmp = f"{target}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, target)
    except OSError:
        pass


def record_service(
    record: ServiceRecord, path: Optional[str] = None
) -> None:
    """记录一条部署服务（按端口去重）。"""
    records = load_state(path)
    records[record.port] = record
    save_state(records, path)


def forget_service(port: int, path: Optional[str] = None) -> bool:
    """移除指定端口的记录，返回是否确实移除。"""
    records = load_state(path)
    if port in records:
        del records[port]
        save_state(records, path)
        return True
    return False


def list_services(path: Optional[str] = None, prune: bool = True) -> list[ServiceRecord]:
    """列出本机记录的部署服务。

    prune=True 时会顺带清理「有 PID 但进程已退出」的陈旧记录并回写文件。
    没有 PID 的记录（如外部托管启动的服务）予以保留——它的日志仍可查看。
    """
    records = load_state(path)
    if not records:
        return []

    alive = {
        port: rec
        for port, rec in records.items()
        if not rec.pid or rec.is_alive()
    }
    if prune and len(alive) != len(records):
        save_state(alive, path)

    return sorted(alive.values(), key=lambda r: r.port)


def find_service(
    port: Optional[int] = None, model: Optional[str] = None, path: Optional[str] = None
) -> Optional[ServiceRecord]:
    """按端口或模型名查找服务记录（优先精确匹配模型）。"""
    records = list_services(path)
    if port is not None:
        for rec in records:
            if rec.port == port:
                return rec
    if model:
        for rec in records:
            if rec.model == model:
                return rec
        # 模型名可能是 HF 全名而记录里是本地路径，做包含匹配兜底
        for rec in records:
            if model in rec.model or rec.model in model:
                return rec
        # 本地缓存目录用 "--" 替换了仓库名里的 "/"，再做一次归一化匹配
        normalized = model.replace("/", "--")
        for rec in records:
            rec_norm = rec.model.replace("/", "--")
            if normalized in rec_norm or rec_norm in normalized:
                return rec
    return None
