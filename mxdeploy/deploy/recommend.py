"""mxdeploy recommend — 按实测显存推荐部署参数（只建议，不改动任何配置）。"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from mxdeploy.deploy.planner import (
    DEFAULT_UTIL,
    MAX_SAFE_UTIL,
    MIN_USABLE_LEN,
    Recommendation,
    recommend as build_recommendation,
)

console = Console()
# 提示走 stderr，保证 --format json 时 stdout 只有纯 JSON
err_console = Console(stderr=True)


def _render_tp(rec: Recommendation) -> None:
    """多卡 TP 推演（恒为未验证，仅供容量参考）。"""
    if not rec.tp_plan or rec.tp_plan["tensor_parallel_size"] <= 1:
        return
    tp = rec.tp_plan
    console.print()
    console.print("[bold]多卡 TP 推演（未验证）[/]")
    console.print(
        f"  · {tp['tensor_parallel_size']} 卡张量并行可容纳 {tp['quantization'].upper()} 权重"
        f"（每卡约 {tp['per_card_weight_mb']} MB）"
    )
    console.print(f"  · [yellow]{tp['note']}[/]")


def _render(rec: Recommendation) -> None:
    """人类可读输出。"""
    gpu_desc = f"{rec.gpu_model} × {rec.gpu_count}" if rec.gpu_count else rec.gpu_model
    console.print(f"[bold]参数推荐[/] — {rec.model}")
    console.print(f"[dim]实测环境:[/] {gpu_desc}，显存配额 {rec.gpu_memory_mb} MB")

    if rec.params_b is not None:
        console.print(
            f"[dim]参数量:[/] 约 {rec.params_b:g}B"
            f"　[dim]KV/token:[/] {rec.kv_bytes_per_token / 1024:.0f} KB（{rec.kv_source}）"
        )

    if rec.warnings:
        console.print()
        for w in rec.warnings:
            console.print(f"[yellow]⚠ {w}[/]")

    if rec.chosen is None:
        console.print()
        console.print("[bold red]✗ 无法给出可用推荐[/]")
        if not rec.plans:
            console.print("  缺少参数量或显存信息，无法推演预算")
        else:
            quants = " / ".join(p.quantization.upper() for p in rec.plans)
            console.print(f"  {quants} 均无法在单卡上支撑 {MIN_USABLE_LEN} 上下文长度")
        _render_tp(rec)
        return

    c = rec.chosen
    console.print()
    console.print("[bold green]✓ 推荐配置[/]")
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("参数", style="cyan", no_wrap=True)
    table.add_column("推荐值", style="bold")
    table.add_column("说明")
    if rec.detected_precision == c.quantization:
        quant_note = f"模型名已标注 {c.quantization.upper()}，按该精度推演"
    else:
        quant_note = f"需换用 {c.quantization.upper()} 量化版本的模型（如 *-{c.quantization.upper()}）"
    table.add_row("量化", c.quantization.upper(), quant_note)
    table.add_row(
        "--gpu-memory-utilization",
        f"{c.gpu_memory_utilization}",
        f"不建议超过 {MAX_SAFE_UTIL}（MEM-002）",
    )
    table.add_row(
        "--max-model-len",
        str(c.max_model_len),
        f"KV 预算 {c.kv_budget_mb} MB 推算",
    )
    table.add_row(
        "--enforce-eager",
        "是" if c.enforce_eager else "否",
        "跳过 torch.compile" if c.enforce_eager else "保留 compile，性能更好",
    )
    if c.full_len_concurrency:
        table.add_row(
            "满长度并发上限",
            f"约 {c.full_len_concurrency} 条",
            "KV 容量信息，非 --max-num-seqs 建议值",
        )
    console.print(table)

    console.print()
    console.print("[bold]推理依据[/]")
    for r in rec.reasons:
        console.print(f"  · {r}")
    for n in c.notes:
        console.print(f"  · [dim]{n}[/]")

    alts = [p for p in rec.plans if p.quantization != c.quantization]
    if alts:
        console.print()
        console.print("[bold]其他精度下的推演[/]")
        alt = Table(show_header=True, header_style="dim")
        alt.add_column("精度", style="cyan")
        alt.add_column("权重 (MB)", justify="right")
        alt.add_column("KV 预算 (MB)", justify="right")
        alt.add_column("可支撑长度", justify="right")
        alt.add_column("可用")
        for p in alts:
            alt.add_row(
                p.quantization.upper(),
                str(p.weight_mb),
                str(p.kv_budget_mb),
                str(p.max_model_len) if p.max_model_len else "-",
                "[green]✓[/]" if p.fits else "[red]✗[/]",
            )
        console.print(alt)

    _render_tp(rec)

    console.print()
    console.print("[dim]本命令只给建议，不会修改任何配置，也不会启动服务。[/]")
    console.print(
        "[dim]采纳请显式传参，例如：[/]"
        f"mxdeploy deploy {rec.model} -g {c.gpu_memory_utilization} "
        f"-m {c.max_model_len}" + (" --enforce-eager" if c.enforce_eager else "")
    )


def run(
    model: str = typer.Argument(..., help="模型名称或本地路径，如 Qwen/Qwen2.5-7B-Instruct"),
    util: float = typer.Option(
        DEFAULT_UTIL,
        "--gpu-memory-utilization",
        "-g",
        help=f"按此显存利用率推演预算（默认 {DEFAULT_UTIL}，MEM-002 实测安全值）",
    ),
    gpu_memory_mb: int = typer.Option(
        None,
        "--gpu-memory-mb",
        help="手动指定单卡显存配额（MB），跳过 mx-smi 检测（便于在没有国产 GPU 的机器上试算）",
    ),
    gpu_count: int = typer.Option(
        1,
        "--gpu-count",
        help="卡数（仅在 --gpu-memory-mb 手动模式下生效，用于 TP 推演）",
    ),
    no_remote: bool = typer.Option(
        False,
        "--no-remote",
        help="不联网拉取 config.json，KV cache 一律用估算值",
    ),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """按实测显存推荐部署参数：量化方式 / 显存利用率 / max-model-len / 是否 eager。

    只给建议，不改动任何部署参数，也不启动服务。
    推演不出可用配置时退出码为 1（与 stop / doctor 的「无结果即非零」约定一致）。
    """
    rec = build_recommendation(
        model=model,
        gpu_memory_mb=gpu_memory_mb,
        gpu_count=gpu_count if gpu_memory_mb else 0,
        util=util,
        allow_remote_config=not no_remote,
    )

    if format == "json":
        from mxdeploy.output import print_json

        print_json(rec.to_dict())
    else:
        _render(rec)

    if rec.chosen is None:
        raise typer.Exit(code=1)
