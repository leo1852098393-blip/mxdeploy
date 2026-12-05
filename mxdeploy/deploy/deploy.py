"""mxdeploy deploy — 一键部署命令。"""

from __future__ import annotations

import typer
from rich.console import Console

from mxdeploy.deploy.runner import deploy

console = Console()


def run(
    model: str = typer.Argument(..., help="模型名称或 HuggingFace 路径，如 Qwen/Qwen2.5-7B-Instruct"),
    precision: str = typer.Option("auto", "--precision", "-p", help="精度: auto / fp16 / bf16 / int8 / int4"),
    port: int = typer.Option(8000, "--port", help="服务端口"),
    gpu_memory_utilization: float = typer.Option(0.8, "--gpu-memory-utilization", "-g", help="GPU 显存利用率 (0~1)，默认 0.8（0.9 在小显存上易 OOM）"),
    max_model_len: int = typer.Option(8192, "--max-model-len", "-m", help="最大序列长度"),
    no_launch: bool = typer.Option(False, "--no-launch", help="只生成配置不启动（CI/预览）"),
    timeout: int = typer.Option(600, "--timeout", help="健康检查超时（秒）"),
    python_bin: str = typer.Option(None, "--python-bin", help="指定 python 解释器（默认用当前环境）"),
    enforce_eager: bool = typer.Option(False, "--enforce-eager", help="跳过 torch.compile（大模型/显存不足时使用，如 14B 量化）"),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="允许加载模型仓库自定义代码（GLM 系模型需要）"),
    quantization: str = typer.Option(None, "--quantization", help="量化方式: gptq / awq（默认按模型名自动检测）"),
    extra_args: str = typer.Option(None, "--extra-args", help="额外 vLLM 启动参数（空格分隔，如 '--max-num-seqs 4 --swap-space 8'）"),
    format: str = typer.Option("table", "--format", help="输出格式: table / json"),
) -> None:
    """一键部署模型到国产 GPU：精度检查 → vLLM 配置生成 → 服务拉起 → 健康检查。"""
    extra = None
    if extra_args:
        extra = extra_args.split()
    result = deploy(
        model=model,
        precision=precision,
        port=port,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        no_launch=no_launch,
        timeout=timeout,
        python_bin=python_bin,
        extra_args=extra,
        enforce_eager=enforce_eager,
        trust_remote_code=trust_remote_code,
        quantization=quantization,
        json_mode=(format == "json"),
    )
    if format == "json":
        from mxdeploy.output import print_json

        print_json(result.to_dict())
    if not result.success:
        raise typer.Exit(1)
