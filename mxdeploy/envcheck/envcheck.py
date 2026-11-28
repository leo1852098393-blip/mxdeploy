"""mxdeploy init — 环境体检命令。"""

from __future__ import annotations

import json
import sys
import threading
import time

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from mxdeploy.envcheck.detector import STATUS_ERROR, STATUS_WARN, EnvReport, run_all
from mxdeploy.tips import INIT_TIPS, tip

console = Console()
# 进度提示走 stderr，保证 --format json 时 stdout 只有纯 JSON
err_console = Console(stderr=True)

_STATUS_STYLE = {
    "ok": "green",
    "warn": "yellow",
    "error": "red",
}


def _run_with_progress() -> EnvReport:
    """执行检测：终端模式显示轮换话术进度条，非终端退化为一行提示。"""
    holder: dict = {"report": None, "error": None}

    def work() -> None:
        try:
            holder["report"] = run_all()
        except Exception as e:  # pragma: no cover
            holder["error"] = e

    if console.is_terminal:
        start = time.time()
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/]"),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task(tip(INIT_TIPS, 0), total=None)
            t = threading.Thread(target=work, daemon=True)
            t.start()
            while t.is_alive():
                progress.update(
                    task,
                    description=tip(INIT_TIPS, int(time.time() - start) // 2),
                )
                time.sleep(0.15)
        if holder["error"]:
            raise holder["error"]
        return holder["report"]

    # 非终端：每 1.5 秒打印一条轮换话术
    start = time.time()
    last_print = 0.0
    idx = 0
    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive():
        now = time.time()
        if now - last_print >= 1.5:
            err_console.print(f"[cyan]⏳ {tip(INIT_TIPS, idx)}[/]")
            idx += 1
            last_print = now
        time.sleep(0.2)
    if holder["error"]:
        raise holder["error"]
    return holder["report"]


def run(
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
    exit_code: bool = typer.Option(False, "--exit-code", help="存在 error 项时以非零码退出（便于 CI）"),
) -> None:
    """环境体检：检测 mx-smi / torch / vLLM / 系统信息。"""
    report = _run_with_progress()

    if format == "json":
        from mxdeploy.output import print_json

        print_json(report.summary())
    else:
        _render_table(report)

    # 汇总判定
    errors = [c for c in report.checks if c.status == STATUS_ERROR]
    warns = [c for c in report.checks if c.status == STATUS_WARN]
    if errors:
        console.print(f"\n[bold red]✗ {len(errors)} 项异常[/] — 环境不可用，先处理后再继续")
    elif warns:
        console.print(f"\n[bold yellow]! {len(warns)} 项警告[/] — 可以继续，但建议核对")
    else:
        console.print("\n[bold green]✓ 环境正常[/] — 可以开始部署")

    if exit_code and errors:
        raise typer.Exit(1)


def _render_table(report: EnvReport) -> None:
    table = Table(title="mxdeploy 环境体检报告")
    table.add_column("检查项", style="cyan", no_wrap=True)
    table.add_column("状态", no_wrap=True)
    table.add_column("详情")
    table.add_column("提示")

    for c in report.checks:
        style = _STATUS_STYLE.get(c.status, "white")
        icon = {"ok": "✓", "warn": "!", "error": "✗"}.get(c.status, "?")
        table.add_row(c.name, f"[{style}]{icon} {c.status.upper()}[/]", c.detail, c.hint or "-")

    console.print(table)
