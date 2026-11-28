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
    force: bool = typer.Option(False, "--force", help="立即 SIGKILL，不等待优雅退出"),
) -> None:
    """停止 mxdeploy 拉起的服务。"""
    if all_services:
        targets = list_services()
    else:
        record = find_service(port=port, model=model)
        targets = [record] if record else []

    if not targets:
        if port is not None or model is not None:
            console.print(f"[bold red]✗ 未找到匹配的服务[/] (port={port}, model={model})")
        else:
            console.print("[yellow]! 没有可停止的服务[/]")
        raise typer.Exit(1)

    stopped = 0
    for rec in targets:
        if not rec.pid:
            console.print(f"[yellow]! {rec.model} (port {rec.port}) 没有 PID 记录，跳过[/]")
            continue

        if not rec.is_alive():
            console.print(f"[dim]· {rec.model} (port {rec.port}) 进程已退出，清理记录[/]")
            forget_service(rec.port)
            continue

        try:
            os.kill(rec.pid, signal.SIGTERM)
        except OSError as e:
            console.print(f"[bold red]✗ 停止 {rec.model} 失败: {e}[/]")
            continue

        if not force:
            deadline = time.time() + timeout
            while time.time() < deadline:
                if not rec.is_alive():
                    break
                time.sleep(0.5)

        if rec.is_alive():
            if not force:
                console.print(
                    f"[yellow]! {rec.model} 未在 {timeout}s 内退出，强制结束[/]"
                )
            try:
                # Windows 无 SIGKILL 语义，统一用 SIGTERM 强杀
                os.kill(rec.pid, signal.SIGTERM)
            except OSError:
                pass
            time.sleep(0.5)

        forget_service(rec.port)
        stopped += 1
        console.print(f"[green]✓ 已停止 {rec.model}[/] (port {rec.port}, pid {rec.pid})")

    if stopped:
        console.print(f"[bold green]✓ 共停止 {stopped} 个服务[/]")


def logs(
    port: Optional[int] = typer.Option(None, "--port", "-p", help="查看指定端口的服务日志"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="查看指定模型的服务日志"),
    lines: int = typer.Option(50, "--lines", "-n", help="显示末尾行数"),
    follow: bool = typer.Option(False, "--follow", "-f", help="持续跟踪输出"),
) -> None:
    """查看部署服务的日志文件。"""
    if port is not None or model is not None:
        record = find_service(port=port, model=model)
    else:
        records = list_services()
        record = records[0] if records else None

    if record is None:
        console.print("[bold red]✗ 未找到服务记录[/] — 请先部署或用 --port/--model 指定")
        raise typer.Exit(1)

    if not record.logfile:
        console.print("[bold red]✗ 该服务没有日志文件记录[/]")
        raise typer.Exit(1)

    path = Path(record.logfile)
    if not path.exists():
        console.print(f"[bold red]✗ 日志文件不存在: {record.logfile}[/]")
        raise typer.Exit(1)

    def _tail(n: int) -> list[str]:
        try:
            content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as e:
            console.print(f"[bold red]✗ 读取日志失败: {e}[/]")
            raise typer.Exit(1)
        return content[-n:]

    for line in _tail(lines):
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
