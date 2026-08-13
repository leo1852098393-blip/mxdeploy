"""mxdeploy doctor — AI 排障命令。"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from mxdeploy.knowledge.rules import SEVERITY_CRITICAL, SEVERITY_WARNING, diagnose
from mxdeploy.tips import DOCTOR_TIPS, tip

console = Console()

_SEVERITY_STYLE = {
    SEVERITY_CRITICAL: "red",
    SEVERITY_WARNING: "yellow",
    "info": "cyan",
}


def _diagnose_with_progress(text: str) -> list:
    """分析日志：终端模式显示排障话术进度条，非终端退化为一行提示。"""
    holder: dict = {"results": None, "error": None}

    def work() -> None:
        try:
            holder["results"] = diagnose(text)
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
            task = progress.add_task(tip(DOCTOR_TIPS, 0), total=None)
            t = threading.Thread(target=work, daemon=True)
            t.start()
            while t.is_alive():
                progress.update(
                    task,
                    description=tip(DOCTOR_TIPS, int(time.time() - start) // 2),
                )
                time.sleep(0.15)
        if holder["error"]:
            raise holder["error"]
        return holder["results"]

    # 非终端：每 1.5 秒打印一条轮换话术
    start = time.time()
    last_print = 0.0
    idx = 0
    t = threading.Thread(target=work, daemon=True)
    t.start()
    while t.is_alive():
        now = time.time()
        if now - last_print >= 1.5:
            console.print(f"[cyan]⏳ {tip(DOCTOR_TIPS, idx)}[/]")
            idx += 1
            last_print = now
        time.sleep(0.2)
    if holder["error"]:
        raise holder["error"]
    return holder["results"]



def run(
    logfile: str = typer.Argument(None, help="日志文件路径；不填则从 stdin 读取"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """AI 排障：分析部署/运行日志，基于知识库定位根因并给出修复建议。"""
    # 读取日志
    if logfile:
        path = Path(logfile)
        if not path.exists():
            console.print(f"[bold red]✗ 文件不存在: {logfile}[/]")
            raise typer.Exit(1)
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        text = sys.stdin.read()

    if not text.strip():
        console.print("[yellow]! 日志为空[/]")
        return

    results = _diagnose_with_progress(text)

    if format == "json":
        console.print(json.dumps(
            [r.to_dict() for r in results], ensure_ascii=False, indent=2
        ))
        return

    if not results:
        console.print("[bold green]✓ 未命中已知问题[/] — 尝试用 --format json 查看更多信息，或提供更多日志")
        return

    console.print(f"[bold]命中 {len(results)} 条已知问题:[/]")
    for i, r in enumerate(results, 1):
        style = _SEVERITY_STYLE.get(r.entry.severity, "white")
        icon = {"critical": "✗", "warning": "!", "info": "ℹ"}.get(r.entry.severity, "?")
        console.print(f"\n[{style}]{icon} [{i}] {r.title}[/]  [dim]({r.entry.id})[/]")
        if r.entry.diagnosis:
            console.print(f"  [bold]诊断:[/] {r.entry.diagnosis}")
        if r.entry.fix:
            console.print(f"  [bold green]修复:[/]")
            for line in r.entry.fix.splitlines():
                console.print(f"    [green]{line}[/]")
        if r.matched_line:
            console.print(f"  [dim]命中上下文: ...{r.matched_line}...[/]")

    critical = [r for r in results if r.entry.severity == SEVERITY_CRITICAL]
    if critical:
        console.print(f"\n[bold red]✗ 存在 {len(critical)} 条严重问题，需处理后继续[/]")
        raise typer.Exit(1)
