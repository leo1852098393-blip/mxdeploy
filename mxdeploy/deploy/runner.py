"""部署执行：拉起 vLLM 服务并做健康检查。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from rich.console import Console

from mxdeploy.deploy.downloader import ensure_model_local, is_local_path
from mxdeploy.deploy.state import ServiceRecord, record_service
from mxdeploy.tips import DEPLOY_TIPS, DOWNLOAD_TIPS, tip

console = Console()
# JSON 模式下进度/状态提示改走 stderr，保证 stdout 只有纯 JSON
err_console = Console(stderr=True)


@dataclass
class DeployResult:
    """部署结果。"""

    success: bool
    model: str
    port: int
    pid: Optional[int] = None
    logfile: Optional[str] = None
    health: Optional[dict] = None
    message: str = ""

    def to_dict(self) -> dict:
        """机器可读输出（--format json）。"""
        return {
            "success": self.success,
            "model": self.model,
            "port": self.port,
            "pid": self.pid,
            "logfile": self.logfile,
            "health": self.health,
            "message": self.message,
        }


class VLLMDeployer:
    """vLLM 服务部署器。"""

    # 日志关键词 → 启动阶段（从日志尾部向前匹配）
    STAGES = [
        (("downloading", "fetching", ".cache/huggingface", "huggingface_hub"), "下载模型"),
        (("Loading safetensors", "Loading model weights", "Starting to load", "loading model"), "加载模型权重"),
        (("kv cache", "maximum concurrency"), "分配 KV Cache"),
        (("torch.compile", "compiling"), "编译优化算子"),
        (("enginecore", "engine core", "init_device", "initializing"), "初始化推理引擎"),
        (("application startup complete", "uvicorn running", "started server process"), "HTTP 服务启动"),
    ]

    def __init__(
        self,
        cmd: list[str],
        port: int,
        logfile: str = "/tmp/mxdeploy_vllm.log",
        health_timeout: int = 600,
        health_interval: int = 5,
        out: Optional[Console] = None,
    ):
        self.cmd = cmd
        self.port = port
        self.logfile = logfile
        self.health_timeout = health_timeout
        self.health_interval = health_interval
        self.proc: Optional[subprocess.Popen] = None
        # 输出目标：默认模块级 console（stdout）；JSON 模式传入 stderr console
        self.console = out if out is not None else console

    def _health_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/health"

    def _models_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/models"

    def _port_in_use(self) -> bool:
        """检测目标端口是否已被其他服务占用。"""
        import socket

        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                return True
        except OSError:
            return False

    def start(self) -> None:
        """后台启动 vLLM 服务。"""
        logf = open(self.logfile, "w")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ.copy(),
        )
        self.console.print(f"[cyan]✓ 服务已启动[/] PID={self.proc.pid}，日志: {self.logfile}")

    def _detect_stage(self) -> str:
        """从 vLLM 日志尾部解析当前启动阶段，供进度条展示。"""
        try:
            with open(self.logfile, "r", errors="replace") as f:
                lines = f.readlines()
        except Exception:
            return "启动中"
        for line in reversed(lines[-60:]):
            low = line.lower()
            for keywords, label in self.STAGES:
                if any(k in low for k in keywords):
                    return label
        return "启动中"

    def wait_healthy(self) -> dict:
        """轮询 /health 直到就绪。终端环境显示进度条，非终端退化为文字轮询。"""
        deadline = time.time() + self.health_timeout
        if self.console.is_terminal:
            return self._wait_healthy_progress(deadline)
        return self._wait_healthy_text(deadline)

    def _poll_health(self) -> Optional[dict]:
        """单次健康检查：进程退出抛 RuntimeError，就绪返回 dict，否则返回 None。"""
        if self.proc and self.proc.poll() is not None:
            # 进程提前退出 = 启动失败
            tail = self._tail_log(30)
            raise RuntimeError(
                f"vLLM 进程异常退出 (rc={self.proc.returncode})\n"
                f"日志尾部:\n{tail}"
            )
        try:
            with urllib.request.urlopen(self._health_url(), timeout=5) as resp:
                if resp.status == 200:
                    body = resp.read().decode()
                    return {"health": body.strip()}
        except Exception:
            pass
        return None

    def _wait_healthy_progress(self, deadline: float) -> dict:
        """交互终端：rich 进度条 + 阶段 + 部署话术轮换 + 倒计时。"""
        from rich.progress import (
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )

        start = time.time()
        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}[/]"),
            TimeElapsedColumn(),
            console=self.console,
            transient=True,
        ) as progress:
            task = progress.add_task("启动中", total=None)
            while time.time() < deadline:
                remain = max(0, int(deadline - time.time()))
                idx = int(time.time() - start) // 3
                progress.update(
                    task,
                    description=(
                        f"{self._detect_stage()}… {tip(DEPLOY_TIPS, idx)}"
                        f"（剩余 {remain}s）"
                    ),
                )
                result = self._poll_health()
                if result is not None:
                    return result
                time.sleep(self.health_interval)
        tail = self._tail_log(30)
        raise TimeoutError(
            f"等待服务就绪超时（{self.health_timeout}s），日志尾部:\n{tail}"
        )

    def _wait_healthy_text(self, deadline: float) -> dict:
        """非交互终端：每 10 秒打印一行阶段 + 话术。"""
        start = time.time()
        last_print = 0.0
        while time.time() < deadline:
            now = time.time()
            if now - last_print >= 10:
                remain = max(0, int(deadline - now))
                idx = int(now - start) // 10
                self.console.print(
                    f"[cyan]⏳ {self._detect_stage()}… {tip(DEPLOY_TIPS, idx)}"
                    f"（已等待 {int(now - start)}s，剩余 {remain}s）[/]"
                )
                last_print = now
            result = self._poll_health()
            if result is not None:
                return result
            time.sleep(self.health_interval)
        tail = self._tail_log(30)
        raise TimeoutError(
            f"等待服务就绪超时（{self.health_timeout}s），日志尾部:\n{tail}"
        )

    def fetch_models(self) -> list[dict]:
        """查询已加载模型列表。"""
        try:
            with urllib.request.urlopen(self._models_url(), timeout=10) as resp:
                data = json.loads(resp.read().decode())
                return data.get("data", [])
        except Exception as e:
            return [{"error": str(e)}]

    def _tail_log(self, n: int = 30) -> str:
        try:
            with open(self.logfile, "r", errors="replace") as f:
                lines = f.readlines()
            return "".join(lines[-n:])
        except Exception:
            return "(无法读取日志)"


def _ensure_model_local_with_progress(
    model: str, out: Optional[Console] = None
) -> str:
    """HF 模型名自动下载（终端进度条 / 非终端 \r 原地刷新），本地路径原样返回。

    out 决定输出目标：默认 stdout；JSON 模式传入 stderr console，避免污染 stdout。
    """
    out = out if out is not None else console
    if is_local_path(model):
        return model
    out.print(f"[bold cyan]⬇ 模型未在本地，开始下载:[/] {model}")

    def _fmt_mb(n: int) -> str:
        return f"{n / 1024 / 1024:.0f}MB"

    if out.is_terminal:
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TextColumn,
            TimeElapsedColumn,
        )

        # 布局：spinner + 进度条 + 百分比 + 字节量固定在前，话术放最后（不影响进度条位置）
        start = time.time()
        with Progress(
            SpinnerColumn(),
            BarColumn(bar_width=24),
            TextColumn("[bold]{task.fields[pct]}%[/]"),
            TextColumn("{task.fields[bytes]}"),
            TextColumn("[cyan]{task.description}[/]"),
            TimeElapsedColumn(),
            console=out,
            transient=True,
        ) as progress:
            task = progress.add_task(
                tip(DOWNLOAD_TIPS, 0), total=100, pct=0, bytes="0MB/0MB"
            )

            def on_progress(done: int, total: int, files_done: int) -> None:
                pct = int(done / total * 100) if total else files_done
                idx = int(time.time() - start) // 2
                progress.update(
                    task,
                    completed=min(pct, 100),
                    description=tip(DOWNLOAD_TIPS, idx),
                    pct=pct,
                    bytes=f"{_fmt_mb(done)}/{_fmt_mb(total)}",
                )

            return ensure_model_local(model, on_progress=on_progress)

    # 非终端：\r 原地刷新（~0.8s 一次，接近实时），布局固定：% + 进度条 + 字节在前，话术在后
    import sys as _sys

    stream = getattr(out, "file", None) or _sys.stdout
    start = time.time()
    bar_width = 22
    last_render = [0.0]

    def render(done: int, total: int, files_done: int, force: bool = False) -> None:
        now = time.time()
        if not force and now - last_render[0] < 0.8:
            return
        last_render[0] = now
        pct = int(done / total * 100) if total else files_done
        filled = min(bar_width, int(bar_width * pct / 100))
        bar = "█" * filled + "░" * (bar_width - filled)
        idx = int(now - start) // 2
        elapsed = int(now - start)
        stream.write(
            f"\r⏳ {pct:>3}% {bar} {_fmt_mb(done)}/{_fmt_mb(total)}"
            f" | {tip(DOWNLOAD_TIPS, idx)}（{elapsed}s）"
        )
        stream.flush()

    def on_progress(done: int, total: int, files_done: int) -> None:
        render(done, total, files_done)

    try:
        local = ensure_model_local(model, on_progress=on_progress)
        render(1, 1, 1, force=True)  # 最终 100% 定格
        stream.write("\n")
        return local
    except Exception:
        stream.write("\r" + " " * 100 + "\r")
        raise


def deploy(
    model: str,
    precision: str,
    port: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    no_launch: bool,
    timeout: int,
    python_bin: Optional[str] = None,
    extra_args: list[str] | None = None,
    enforce_eager: bool = False,
    trust_remote_code: bool = False,
    quantization: Optional[str] = None,
    json_mode: bool = False,
) -> DeployResult:
    """执行部署流程：预检 → 生成配置 → 启动 → 健康检查（含 OOM 自动降级重试）。

    json_mode=True 时所有进度/状态提示改走 stderr，stdout 留给调用方输出纯 JSON。
    """
    from mxdeploy.deploy.config import build_config

    out = err_console if json_mode else console
    out.print(f"[bold]部署模型:[/] {model}")

    # 实测显存配额：让预检按真实容量判断，而非写死的 16G 经验值
    detected_mb = 0
    try:
        from mxdeploy.envcheck.detector import check_mx_smi

        detected_mb = check_mx_smi()[2] or 0
    except Exception:  # 检测失败不影响部署，退回经验判断
        detected_mb = 0

    # OOM 自动降级：启动失败且日志含显存不足时，逐步降低显存利用率重试
    max_attempts = 3
    attempt = 0
    while attempt < max_attempts:
        config = build_config(
            model=model,
            precision=precision,
            port=port,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            extra_args=extra_args,
            enforce_eager=enforce_eager,
            trust_remote_code=trust_remote_code,
            gpu_memory_mb=detected_mb or None,
        )
        # 显式 --quantization 覆盖自动检测
        if quantization:
            config.quantization = quantization

        # 打印预检警告
        if config.warnings:
            for w in config.warnings:
                out.print(f"[yellow]⚠ {w}[/]")

        pc = config.warnings and any("FP8" in w for w in config.warnings)
        if pc:
            out.print("[bold red]✗ 模型精度不被支持，部署中止[/]")
            return DeployResult(success=False, model=model, port=port, message="FP8 模型不受支持")

        # 确保模型在本地：HF 模型名自动下载（带进度条），本地路径直接用
        model = _ensure_model_local_with_progress(model, out=out)
        config.model = model

        # 打印将要执行的命令
        if python_bin is None:
            python_bin = sys.executable
        cmd = config.to_command(python_bin=python_bin)
        out.print("[bold cyan]启动命令:[/]")
        out.print("  " + " ".join(cmd))

        if no_launch:
            out.print("[yellow]--no-launch 模式，仅生成配置，不实际启动[/]")
            return DeployResult(
                success=True, model=model, port=port, message="配置已生成（未启动）"
            )

        deployer = VLLMDeployer(cmd=cmd, port=port, health_timeout=timeout, out=out)
        if deployer._port_in_use():
            out.print(
                f"[bold red]✗ 端口 {port} 已被占用[/] — 可能已有服务在运行，"
                f"请先停止旧服务（如 mxdeploy stop 或 kill 对应 vLLM 进程）再部署"
            )
            return DeployResult(
                success=False, model=model, port=port, message=f"端口 {port} 被占用"
            )
        deployer.start()
        try:
            health = deployer.wait_healthy()
        except RuntimeError as e:
            err_text = str(e).lower()
            if "out of memory" in err_text and gpu_memory_utilization > 0.6:
                gpu_memory_utilization = round(gpu_memory_utilization - 0.05, 2)
                attempt += 1
                out.print(
                    f"[yellow]⚠ 检测到显存不足，降低显存利用率至 {gpu_memory_utilization} 重试 ({attempt}/{max_attempts})[/]"
                )
                continue
            out.print(f"[bold red]✗ 部署失败[/]\n{e}")
            return DeployResult(
                success=False, model=model, port=port, logfile=deployer.logfile, message=str(e)
            )
        except TimeoutError as e:
            out.print(f"[bold red]✗ 部署超时[/]\n{e}")
            return DeployResult(
                success=False, model=model, port=port, logfile=deployer.logfile, message=str(e)
            )

        models = deployer.fetch_models()
        out.print(f"[bold green]✓ 服务就绪[/] http://127.0.0.1:{port}")
        if models and "error" not in models[0]:
            served_id = models[0].get("id", "")
            # 校验就绪服务是否为本次部署的模型（防止端口被旧服务占用时的误判）
            if served_id and model not in served_id and served_id not in model:
                out.print(
                    f"[bold yellow]⚠ 注意:[/] 端口 {port} 上运行的是其他模型 ({served_id})，"
                    f"不是 {model} — 请确认服务状态（可能端口被旧服务占用）"
                )
            for m in models:
                out.print(f"  [cyan]模型:[/] {m.get('id', '?')}")
        else:
            out.print(f"  [yellow]模型列表:[/] {models}")

        # 记录服务状态，供 mxdeploy status / stop / logs 使用
        try:
            record_service(
                ServiceRecord(
                    model=model,
                    port=port,
                    pid=deployer.proc.pid if deployer.proc else None,
                    logfile=deployer.logfile,
                    started_at=time.time(),
                    command=list(cmd),
                )
            )
        except Exception:
            # 状态记录失败不应影响部署结果
            pass

        return DeployResult(
            success=True,
            model=model,
            port=port,
            pid=deployer.proc.pid if deployer.proc else None,
            logfile=deployer.logfile,
            health=health,
            message="部署成功",
        )

    return DeployResult(
        success=False, model=model, port=port, message="多次尝试后仍显存不足，请换量化模型或增大显存"
    )
