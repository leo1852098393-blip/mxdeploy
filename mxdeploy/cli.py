"""mxdeploy — 国产 GPU 一键部署助手 CLI 入口。"""

import sys

# Windows 终端默认 GBK，强制 UTF-8 避免 rich 输出符号报错
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import typer
from rich.console import Console

from mxdeploy.envcheck import envcheck
from mxdeploy.deploy import deploy, recommend
from mxdeploy.bench import bench
from mxdeploy.doctor import doctor
from mxdeploy.service import logs, status, stop

app = typer.Typer(
    name="mxdeploy",
    help="国产 GPU (曦云 C500 / MXMACA) 一键部署 + 评测 + AI 排障工具",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()

app.command(name="init")(envcheck.run)
app.command(name="deploy")(deploy.run)
app.command(name="recommend")(recommend.run)
app.command(name="bench")(bench.run)
app.command(name="doctor")(doctor.run)
app.command(name="status")(status)
app.command(name="stop")(stop)
app.command(name="logs")(logs)


@app.command("version")
def version() -> None:
    """显示版本信息。"""
    from mxdeploy import __version__

    console.print(f"[bold cyan]mxdeploy[/] v{__version__} — 国产 GPU 一键部署助手")


if __name__ == "__main__":
    app()
