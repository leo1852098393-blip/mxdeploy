"""mxdeploy bench — 性能测试命令。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from mxdeploy.bench.benchmark import run_benchmark
from mxdeploy.tips import BENCH_TIPS, tip

console = Console()
# 进度提示走 stderr，保证 --format json 时 stdout 只有纯 JSON
err_console = Console(stderr=True)


def _bench_with_progress(
    base_url: str,
    model: Optional[str],
    requests: int,
    concurrency: int,
    max_tokens: int,
):
    """交互终端：spinner + 进度条 + 轮换话术。"""
    start = time.time()
    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}[/]"),
        BarColumn(bar_width=28),
        TextColumn("[bold]{task.completed}/{task.total}[/]"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(tip(BENCH_TIPS, 0), total=requests)

        def on_progress(done: int, total: int) -> None:
            idx = int(time.time() - start) // 2
            progress.update(task, completed=done, description=tip(BENCH_TIPS, idx))

        return run_benchmark(
            base_url=base_url,
            model=model,
            requests=requests,
            concurrency=concurrency,
            max_tokens=max_tokens,
            on_progress=on_progress,
        )


def _bench_with_text(
    base_url: str,
    model: Optional[str],
    requests: int,
    concurrency: int,
    max_tokens: int,
):
    """非交互终端：每 10 秒打印一行话术 + 进度。"""
    start = time.time()
    state = {"last": 0.0}

    def on_progress(done: int, total: int) -> None:
        now = time.time()
        if now - state["last"] >= 10 or done >= total:
            err_console.print(
                f"[cyan]⏳ {tip(BENCH_TIPS, int(now - start) // 10)}（{done}/{total}，已用 {int(now - start)}s）[/]"
            )
            state["last"] = now

    return run_benchmark(
        base_url=base_url,
        model=model,
        requests=requests,
        concurrency=concurrency,
        max_tokens=max_tokens,
        on_progress=on_progress,
    )



def run(
    base_url: str = typer.Option("http://127.0.0.1:8000", "--base-url", "-u", help="已部署服务地址"),
    model: str = typer.Option(None, "--model", "-m", help="模型名（默认自动探测）"),
    requests: int = typer.Option(50, "--requests", "-n", help="请求数"),
    concurrency: int = typer.Option(8, "--concurrency", "-c", help="并发数"),
    max_tokens: int = typer.Option(256, "--max-tokens", help="每次生成最大 token 数"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json / markdown"),
    output: str = typer.Option(None, "--output", "-o", help="报告保存路径（.json / .md）"),
) -> None:
    """性能测试：对已部署的服务做压测，输出吞吐/延迟/显存报告。"""
    try:
        if console.is_terminal:
            report = _bench_with_progress(
                base_url=base_url,
                model=model,
                requests=requests,
                concurrency=concurrency,
                max_tokens=max_tokens,
            )
        else:
            report = _bench_with_text(
                base_url=base_url,
                model=model,
                requests=requests,
                concurrency=concurrency,
                max_tokens=max_tokens,
            )
    except RuntimeError as e:
        console.print(f"[bold red]✗ {e}[/]")
        raise typer.Exit(1)

    if format == "json":
        from mxdeploy.output import print_json

        print_json(report.to_dict())
    elif format == "markdown":
        console.print(report.to_markdown())
    else:
        _render_table(report)

    # 保存报告
    if output:
        path = Path(output)
        if path.suffix == ".json":
            path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            path.write_text(report.to_markdown(), encoding="utf-8")
        console.print(f"[green]✓ 报告已保存: {path}[/]")


def _render_table(report) -> None:
    d = report.to_dict()
    table = Table(title=f"Benchmark — {d['model']}")
    table.add_column("指标", style="cyan")
    table.add_column("值", justify="right")
    rows = [
        ("成功率", f"{d['success_rate'] * 100:.1f}%"),
        ("吞吐 (tokens/s)", f"{d['throughput_tokens_s']}"),
        ("首 token 延迟均值 (ms)", f"{d['avg_ttft_ms']}"),
        ("首 token 延迟 P95 (ms)", f"{d['p95_ttft_ms']}"),
        ("每 token 延迟均值 (ms)", f"{d['avg_tpot_ms']}"),
        ("总生成 tokens", f"{d['total_tokens']}"),
        ("GPU 显存占用 (MB)", f"{d['gpu_memory_mb']}"),
    ]
    for k, v in rows:
        table.add_row(k, v)
    console.print(table)
