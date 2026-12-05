"""mxdeploy service — 服务生命周期管理（status / stop / logs）。

补齐部署闭环的最后一块：deploy 拉起了服务，此前只能靠手工 kill；
本模块让服务状态可见、可停、可查日志。
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from mxdeploy.deploy.state import (
    ServiceRecord,
    find_service,
    list_services,
    load_state,
    forget_service,
)

console = Console()

# POSIX 用 SIGKILL 强制结束；Windows 无 SIGKILL 语义，退回 SIGTERM
_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)


def _say(fmt: str, message: str) -> None:
    """人类可读提示：JSON 模式下静默，保证 stdout 只有纯 JSON。"""
    if fmt != "json":
        console.print(message)


def _probe_health(port: int, timeout: float = 3.0) -> Optional[dict]:
    """探测服务 /health；不可用返回 None。"""
    import urllib.request

    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=timeout
        ) as resp:
            if resp.status == 200:
                return {"status": resp.status}
    except Exception:
        pass
    return None


def _fmt_uptime(record: ServiceRecord) -> str:
    if not record.started_at:
        return "-"
    delta = int(time.time() - record.started_at)
    if delta < 0:
        return "-"
    h, rem = divmod(delta, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def status(
    port: Optional[int] = typer.Option(None, "--port", "-p", help="仅查看指定端口的服务"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="仅查看指定模型的服务"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """查看本机由 mxdeploy 拉起的服务状态。"""
    if port is not None or model is not None:
        record = find_service(port=port, model=model)
        records = [record] if record else []
    else:
        records = list_services()

    if format == "json":
        from mxdeploy.output import print_json

        print_json([r.to_dict() | {"alive": r.is_alive()} for r in records])
        if not records:
            raise typer.Exit(1)
        return

    if not records:
        console.print("[yellow]! 没有正在运行的 mxdeploy 服务[/]")
        console.print("[dim]提示: 用 mxdeploy deploy <model> 部署，或用 mxdeploy status 查看历史记录[/]")
        return

    table = Table(title="mxdeploy 服务状态")
    table.add_column("模型", style="cyan")
    table.add_column("端口", justify="right")
    table.add_column("PID", justify="right")
    table.add_column("进程", justify="center")
    table.add_column("HTTP 健康", justify="center")
    table.add_column("运行时长", justify="right")
    table.add_column("启动时间")

    for r in records:
        alive = r.is_alive()
        health = _probe_health(r.port) if alive else None
        table.add_row(
            r.model or "-",
            str(r.port),
            str(r.pid or "-"),
            "[green]运行中[/]" if alive else "[red]已退出[/]",
            "[green]OK[/]" if health else "[yellow]无响应[/]",
            _fmt_uptime(r),
            r.started_at_str,
        )

    console.print(table)


def stop(
    port: Optional[int] = typer.Option(None, "--port", "-p", help="停止指定端口的服务"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="停止指定模型的服务"),
    all_services: bool = typer.Option(False, "--all", "-a", help="停止全部记录的服务"),
    timeout: int = typer.Option(30, "--timeout", help="等待优雅退出的秒数"),
    force: bool = typer.Option(False, "--force", help="立即强制结束，不等待优雅退出"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """停止 mxdeploy 拉起的服务。"""
    if all_services:
        targets = list_services()
    else:
        record = find_service(port=port, model=model)
        targets = [record] if record else []

    if not targets:
        if format == "json":
            from mxdeploy.output import print_json

            print_json([])
        elif port is not None or model is not None:
            console.print(f"[bold red]✗ 未找到匹配的服务[/] (port={port}, model={model})")
        else:
            console.print("[yellow]! 没有可停止的服务[/]")
        raise typer.Exit(1)

    stopped = 0
    results: list[dict] = []
    for rec in targets:
        entry = {
            "model": rec.model,
            "port": rec.port,
            "pid": rec.pid,
            "stopped": False,
            "forced": False,
            "reason": "",
        }
        results.append(entry)

        if not rec.pid:
            entry["reason"] = "没有 PID 记录，跳过"
            _say(format, f"[yellow]! {rec.model} (port {rec.port}) 没有 PID 记录，跳过[/]")
            continue

        if not rec.is_alive():
            entry["reason"] = "进程已退出，清理记录"
            _say(format, f"[dim]· {rec.model} (port {rec.port}) 进程已退出，清理记录[/]")
            forget_service(rec.port)
            continue

        try:
            os.kill(rec.pid, signal.SIGTERM)
        except OSError as e:
            entry["reason"] = f"停止失败: {e}"
            _say(format, f"[bold red]✗ 停止 {rec.model} 失败: {e}[/]")
            continue

        if not force:
            deadline = time.time() + timeout
            while time.time() < deadline:
                if not rec.is_alive():
                    break
                time.sleep(0.5)

        forced = False
        if rec.is_alive():
            forced = True
            if not force:
                _say(
                    format,
                    f"[yellow]! {rec.model} 未在 {timeout}s 内退出，强制结束[/]",
                )
            try:
                # POSIX 下用 SIGKILL 真正强制结束（此前统一用 SIGTERM，--force 实际并不强制）
                os.kill(rec.pid, _KILL_SIGNAL)
            except OSError:
                pass
            time.sleep(0.5)

        forget_service(rec.port)
        stopped += 1
        entry["stopped"] = True
        entry["forced"] = forced
        _say(
            format,
            f"[green]✓ 已停止 {rec.model}[/] (port {rec.port}, pid {rec.pid})",
        )

    if format == "json":
        from mxdeploy.output import print_json

        print_json(results)
    elif stopped:
        console.print(f"[bold green]✓ 共停止 {stopped} 个服务[/]")


def logs(
    port: Optional[int] = typer.Option(None, "--port", "-p", help="查看指定端口的服务日志"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="查看指定模型的服务日志"),
    lines: int = typer.Option(50, "--lines", "-n", help="显示末尾行数"),
    follow: bool = typer.Option(False, "--follow", "-f", help="持续跟踪输出"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """查看部署服务的日志文件。"""
    json_mode = format == "json"

    def _fail(message: str) -> None:
        """错误出口：JSON 模式输出错误对象，表格模式打印提示；均以非零码退出。"""
        if json_mode:
            from mxdeploy.output import print_json

            print_json({"error": message})
        else:
            console.print(f"[bold red]✗ {message}[/]")
        raise typer.Exit(1)

    if json_mode and follow:
        _fail("--format json 与 --follow 不兼容（JSON 需一次性输出完整结构）")

    if port is not None or model is not None:
        record = find_service(port=port, model=model)
    else:
        records = list_services()
        record = records[0] if records else None

    if record is None:
        _fail("未找到服务记录 — 请先部署或用 --port/--model 指定")

    if not record.logfile:
        _fail("该服务没有日志文件记录")

    path = Path(record.logfile)
    if not path.exists():
        _fail(f"日志文件不存在: {record.logfile}")

    def _tail(n: int) -> list[str]:
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            _fail(f"读取日志失败: {e}")
            return []  # 不会走到（_fail 已退出）
        return content[-n:]

    tail = _tail(lines)

    if json_mode:
        from mxdeploy.output import print_json

        print_json(
            {
                "model": record.model,
                "port": record.port,
                "logfile": record.logfile,
                "lines": tail,
            }
        )
        return

    for line in tail:
        console.print(line, markup=False, highlight=False)

    if follow:
        console.print("[cyan]⏳ 跟踪日志中（Ctrl+C 退出）…[/]")
        try:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                f.seek(0, os.SEEK_END)
                while True:
                    line = f.readline()
                    if not line:
                        time.sleep(0.3)
                        continue
                    console.print(line.rstrip("\n"), markup=False, highlight=False)
        except KeyboardInterrupt:
            console.print("\n[dim]已退出跟踪[/]")
        except OSError as e:
            console.print(f"[bold red]✗ 跟踪失败: {e}[/]")
            raise typer.Exit(1)


__all__ = ["status", "stop", "logs"]
