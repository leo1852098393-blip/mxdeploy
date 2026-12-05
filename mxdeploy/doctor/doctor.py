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
# 进度提示走 stderr，保证 --format json 时 stdout 只有纯 JSON
err_console = Console(stderr=True)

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
            err_console.print(f"[cyan]⏳ {tip(DOCTOR_TIPS, idx)}[/]")
            idx += 1
            last_print = now
        time.sleep(0.2)
    if holder["error"]:
        raise holder["error"]
    return holder["results"]



def _render_rule_list(format: str) -> None:
    """列出知识库全部规则。"""
    from mxdeploy.knowledge.rules import KNOWLEDGE_BASE

    if format == "json":
        from mxdeploy.output import print_json

        print_json(
            [
                {
                    "id": e.id,
                    "title": e.title,
                    "severity": e.severity,
                    "diagnosis": e.diagnosis,
                    "fix": e.fix,
                }
                for e in KNOWLEDGE_BASE
            ]
        )
        return

    table = Table(title=f"mxdeploy 排障知识库（{len(KNOWLEDGE_BASE)} 条规则）")
    table.add_column("规则 ID", style="cyan", no_wrap=True)
    table.add_column("级别", no_wrap=True)
    table.add_column("问题", style="bold")
    table.add_column("修复方案")

    for e in KNOWLEDGE_BASE:
        style = _SEVERITY_STYLE.get(e.severity, "white")
        fix_first = (e.fix or "-").splitlines()[0] if e.fix else "-"
        table.add_row(e.id, f"[{style}]{e.severity}[/]", e.title, fix_first)

    console.print(table)


def run(
    logfile: str = typer.Argument(None, help="日志文件路径；不填则从 stdin 读取"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
    list_rules: bool = typer.Option(False, "--list", help="列出知识库全部规则后退出"),
) -> None:
    """AI 排障：分析部署/运行日志，基于知识库定位根因并给出修复建议。"""
    if list_rules:
        _render_rule_list(format)
        return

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
    critical = [r for r in results if r.entry.severity == SEVERITY_CRITICAL]

    if format == "json":
        from mxdeploy.output import print_json

        print_json([r.to_dict() for r in results])
        # 退出码语义与表格模式保持一致：命中 critical 同样以非零码退出，
        # 否则 --format json 接进 CI 时会漏掉严重问题（此前提前 return 导致恒为 0）。
        if critical:
            raise typer.Exit(1)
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

    if critical:
        console.print(f"\n[bold red]✗ 存在 {len(critical)} 条严重问题，需处理后继续[/]")
        raise typer.Exit(1)
