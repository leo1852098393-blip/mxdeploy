"""测试 deploy 进度条：启动阶段解析 + wait_healthy 轮询。"""

import urllib.error
import urllib.request
from unittest import mock

import pytest

from mxdeploy.deploy.runner import VLLMDeployer


class FakeProc:
    """假的 subprocess.Popen。"""

    def __init__(self, poll_result=None):
        self._poll = poll_result
        self.returncode = poll_result

    def poll(self):
        return self._poll


class FakeResp:
    """假的 HTTP 响应（200 OK）。"""

    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return b"OK"


def _deployer(log_text="", poll_result=None, health_interval=0, health_timeout=30):
    import tempfile

    tmp = tempfile.NamedTemporaryFile("w", delete=False, suffix=".log")
    tmp.write(log_text)
    tmp.close()
    d = VLLMDeployer(
        cmd=["echo"],
        port=8000,
        logfile=tmp.name,
        health_timeout=health_timeout,
        health_interval=health_interval,
    )
    d.proc = FakeProc(poll_result)
    return d


def test_detect_stage_loading():
    d = _deployer("INFO Loading model weights took 12.0 GB\n")
    assert d._detect_stage() == "加载模型权重"


def test_detect_stage_download():
    d = _deployer("Downloading model.safetensors: 45%|████▌| 2.7G/6.0G")
    assert d._detect_stage() == "下载模型"


def test_detect_stage_kvcache():
    d = _deployer("GPU KV cache size: 5.00 GB\n")
    assert d._detect_stage() == "分配 KV Cache"


def test_detect_stage_engine():
    d = _deployer("(EngineCore_DP0 pid=1) INFO Initializing a V1 LLM engine\n")
    assert d._detect_stage() == "初始化推理引擎"


def test_detect_stage_http():
    d = _deployer("INFO:     Application startup complete.\n")
    assert d._detect_stage() == "HTTP 服务启动"


def test_detect_stage_compile():
    d = _deployer("INFO: Compiling torch.compile graph\n")
    assert d._detect_stage() == "编译优化算子"


def test_detect_stage_default():
    d = _deployer("some random log line\n")
    assert d._detect_stage() == "启动中"


def test_detect_stage_empty():
    d = _deployer("")
    assert d._detect_stage() == "启动中"


def test_detect_stage_latest_wins():
    """多阶段日志应返回最新（最后出现）的阶段。"""
    d = _deployer(
        "Loading model weights...\n"
        "GPU KV cache size: 5.00 GB\n"
        "INFO: Application startup complete.\n"
    )
    assert d._detect_stage() == "HTTP 服务启动"


def test_wait_healthy_success():
    d = _deployer("")
    with mock.patch.object(urllib.request, "urlopen", return_value=FakeResp()):
        result = d.wait_healthy()
    assert result["health"] == "OK"


def test_wait_healthy_proc_exit():
    d = _deployer("boom\n", poll_result=1)
    with mock.patch.object(
        urllib.request, "urlopen", side_effect=urllib.error.URLError("refused")
    ):
        with pytest.raises(RuntimeError, match="vLLM 进程异常退出"):
            d.wait_healthy()


def test_wait_healthy_progress_mode(monkeypatch):
    """终端模式下走 rich 进度条分支，逻辑一致。"""
    from mxdeploy.deploy import runner

    monkeypatch.setattr(runner.console, "_force_terminal", True)
    d = _deployer("")
    with mock.patch.object(urllib.request, "urlopen", return_value=FakeResp()):
        result = d.wait_healthy()
    assert result["health"] == "OK"


def test_wait_healthy_text_mode(monkeypatch):
    """非终端模式：打印文字进度，仍正常返回。"""
    from mxdeploy.deploy import runner

    monkeypatch.setattr(runner.console, "_force_terminal", False)
    d = _deployer("")
    with mock.patch.object(urllib.request, "urlopen", return_value=FakeResp()):
        result = d.wait_healthy()
    assert result["health"] == "OK"


def test_wait_healthy_timeout():
    d = _deployer("", health_timeout=0)
    with mock.patch.object(
        urllib.request, "urlopen", side_effect=urllib.error.URLError("refused")
    ):
        with pytest.raises(TimeoutError, match="等待服务就绪超时"):
            d.wait_healthy()


def test_port_in_use_true():
    d = _deployer("")
    with mock.patch("socket.create_connection", return_value=mock.MagicMock()):
        assert d._port_in_use() is True


def test_port_in_use_false():
    d = _deployer("")
    with mock.patch(
        "socket.create_connection", side_effect=OSError("refused")
    ):
        assert d._port_in_use() is False


def test_deploy_rejects_occupied_port():
    """端口被占时 deploy 应直接失败，不启动服务。"""
    from mxdeploy.deploy.runner import deploy

    with mock.patch(
        "mxdeploy.deploy.runner.VLLMDeployer._port_in_use", return_value=True
    ), mock.patch("mxdeploy.deploy.config.build_config") as mock_cfg, mock.patch(
        "mxdeploy.deploy.runner._ensure_model_local_with_progress",
        return_value="Qwen/Qwen2.5-0.5B-Instruct",
    ):
        mock_cfg.return_value.warnings = []
        mock_cfg.return_value.quantization = None
        mock_cfg.return_value.to_command.return_value = ["python", "-m", "vllm"]
        result = deploy(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            precision="auto",
            port=8000,
            gpu_memory_utilization=0.8,
            max_model_len=8192,
            no_launch=False,
            timeout=30,
        )
        assert result.success is False
        assert "被占用" in result.message


def test_deploy_warns_wrong_model_on_port():
    """端口上有其他模型时给出警告。"""
    from mxdeploy.deploy import runner

    with mock.patch("mxdeploy.deploy.config.build_config") as mock_cfg, mock.patch(
        "mxdeploy.deploy.runner._ensure_model_local_with_progress",
        return_value="Qwen/Qwen2.5-0.5B-Instruct",
    ):
        mock_cfg.return_value.warnings = []
        mock_cfg.return_value.quantization = None
        mock_cfg.return_value.to_command.return_value = ["python", "-m", "vllm"]
        deployer = mock.Mock()
        deployer._port_in_use.return_value = False
        deployer.proc.pid = 123
        deployer.logfile = "/tmp/x.log"
        deployer.wait_healthy.return_value = {"health": ""}
        deployer.fetch_models.return_value = [{"id": "/data/models/Qwen2.5-3B-Instruct/"}]
        with mock.patch(
            "mxdeploy.deploy.runner.VLLMDeployer", return_value=deployer
        ), mock.patch.object(runner.console, "print") as mock_print:
            result = runner.deploy(
                model="Qwen/Qwen2.5-0.5B-Instruct",
                precision="auto",
                port=8000,
                gpu_memory_utilization=0.8,
                max_model_len=8192,
                no_launch=False,
                timeout=30,
            )
            assert result.success is True
            warns = [str(c) for c in mock_print.call_args_list]
            assert any("其他模型" in w for w in warns)
