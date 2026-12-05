"""envcheck 模块单元测试。"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from unittest import mock

from mxdeploy.envcheck.detector import (
    STATUS_ERROR,
    STATUS_OK,
    STATUS_WARN,
    _get_vgpu_quota_mb,
    check_mx_smi,
    check_python,
    check_torch,
    check_vllm,
    run_all,
)


FAKE_MX_SMI_FULL = """mx-smi  version: 2.2.12
Attached GPUs                                     : 1
+------------------+-----------------+---------------------+----------------------|
| 0     MetaX C500 | 0           Off | 0000:12:00.0        | 0%           Enabled |
| 68W / 350W       | 37C          P9 | 17631/65536 MiB     | Available            |
+------------------+-----------------+---------------------+----------------------+
| Sliced GPU                                                                      |
| Minor    GPU    sGPU-Id    Compute | Vram Quota          | sGPU-Util            |
| 014      0      2          25%     | 12906/16000 MiB     | 0%                   |
+------------------------------------+---------------------+----------------------+
End of Log
"""


class TestCheckMxSmi:
    def test_no_mx_smi(self):
        with mock.patch("shutil.which", return_value=None):
            model, count, mem, detail = check_mx_smi()
            assert count == 0
            assert "未找到" in detail

    def test_mx_smi_detects_c500(self):
        fake_out = "GPU 0: MetaX 曦云 C500 | Usage: 42%\nGPU 1: MetaX 曦云 C500 | Usage: 10%\n"
        mem_out = "vram total: 67108864 KB\nvram used: 846384 KB\n"
        with mock.patch("shutil.which", return_value="/usr/bin/mx-smi"), mock.patch(
            "mxdeploy.envcheck.detector._run_cmd"
        ) as mock_run:
            mock_run.side_effect = [
                (0, fake_out),  # --show-usage
                (0, FAKE_MX_SMI_FULL),  # mx-smi 默认输出（Vram Quota 16000）
                (0, mem_out),  # --show-memory（不应走到）
            ]
            model, count, mem, detail = check_mx_smi()
            assert model == "曦云 C500"
            assert count == 2
            assert mem == 16000  # vGPU 配额，而非物理卡 64G

    def test_mx_smi_quota_fallback_to_memory(self):
        """quota 解析失败时回退 --show-memory。"""
        fake_out = "GPU 0: MetaX 曦云 C500 | Usage: 42%\n"
        mem_out = "vram total: 67108864 KB\nvram used: 846384 KB\n"
        with mock.patch("shutil.which", return_value="/usr/bin/mx-smi"), mock.patch(
            "mxdeploy.envcheck.detector._run_cmd"
        ) as mock_run, mock.patch(
            "mxdeploy.envcheck.detector._get_torch_visible_memory_mb", return_value=None
        ):
            mock_run.side_effect = [
                (0, fake_out),  # --show-usage
                (0, "no sliced table here"),  # mx-smi 默认输出（无 quota）
                (0, mem_out),  # --show-memory fallback
            ]
            model, count, mem, detail = check_mx_smi()
            assert mem == 65536  # 物理卡 67108864 KB // 1024

    def test_mx_smi_failure(self):
        with mock.patch("shutil.which", return_value="/usr/bin/mx-smi"), mock.patch(
            "mxdeploy.envcheck.detector._run_cmd", return_value=(1, "driver error")
        ):
            model, count, mem, detail = check_mx_smi()
            assert count == 0
            assert "执行失败" in detail


class TestCheckPython:
    def test_ok(self):
        result = check_python()
        assert result.status == STATUS_OK
        assert "Python" in result.detail


class TestGetVgpuQuota:
    def test_parse_quota(self):
        with mock.patch(
            "mxdeploy.envcheck.detector._run_cmd", return_value=(0, FAKE_MX_SMI_FULL)
        ):
            assert _get_vgpu_quota_mb() == 16000

    def test_no_sliced_section(self):
        with mock.patch(
            "mxdeploy.envcheck.detector._run_cmd", return_value=(0, "no table")
        ):
            assert _get_vgpu_quota_mb() is None

    def test_cmd_failure(self):
        with mock.patch(
            "mxdeploy.envcheck.detector._run_cmd", return_value=(1, "error")
        ):
            assert _get_vgpu_quota_mb() is None


class TestCheckTorch:
    def test_metax_marker_fast_path(self):
        """快路径：读包元数据版本，不 import torch（torch 模块设为 None 可验证）。"""
        with mock.patch(
            "importlib.metadata.version", return_value="2.8.0+metax3.5.3.9"
        ), mock.patch.dict("sys.modules", {"torch": None}):
            result = check_torch()
            assert result.status == STATUS_OK
            assert "适配版" in result.hint

    def test_metax_marker(self):
        # 不依赖本机是否安装 torch：强制走慢路径（包元数据查不到）并注入假 torch 模块，
        # 保证 CI 纯 CPU 环境（无 torch）也能跑通。
        fake = mock.Mock()
        fake.__version__ = "2.6.0+metax"
        fake.cuda.is_available.return_value = False
        with mock.patch(
            "importlib.metadata.version", side_effect=PackageNotFoundError("torch")
        ), mock.patch.dict("sys.modules", {"torch": fake}):
            result = check_torch()
            assert result.status == STATUS_OK
            assert "适配版" in result.hint

    def test_plain_torch_warns(self):
        # 公版 torch（无 +metax 标记）且未检测到国产设备 → 警告
        fake = mock.Mock()
        fake.__version__ = "2.8.0+cpu"
        fake.cuda.is_available.return_value = False
        with mock.patch(
            "importlib.metadata.version", side_effect=PackageNotFoundError("torch")
        ), mock.patch.dict("sys.modules", {"torch": fake}):
            result = check_torch()
            assert result.status == STATUS_WARN

    def test_metax_device_without_marker_warns(self):
        # 检测到国产设备但版本无 +metax 标记 → 警告并提示确认适配版
        fake = mock.Mock()
        fake.__version__ = "2.8.0"
        fake.cuda.is_available.return_value = True
        fake.cuda.get_device_name.return_value = "MetaX C500"
        with mock.patch(
            "importlib.metadata.version", side_effect=PackageNotFoundError("torch")
        ), mock.patch.dict("sys.modules", {"torch": fake}):
            result = check_torch()
            assert result.status == STATUS_WARN
            assert "国产设备" in result.hint

    def test_no_torch(self):
        # sys.modules 置 None 使 import torch 抛 ImportError
        with mock.patch.dict("sys.modules", {"torch": None}):
            result = check_torch()
            assert result.status == STATUS_WARN
            assert "未安装" in result.detail


class TestCheckVllm:
    def test_maca_marker(self):
        # vllm 本机未装，patch 模块即可
        fake = mock.Mock()
        fake.__version__ = "0.8.5+maca"
        with mock.patch.dict("sys.modules", {"vllm": fake}):
            result = check_vllm()
            assert result.status == STATUS_OK

    def test_no_vllm_no_maca_path(self):
        # 无 vllm 且 MACA_PATH 未设置 → ERROR（可诊断的高频坑）
        with mock.patch.dict("sys.modules", {"vllm": None}), mock.patch(
            "os.getenv", return_value=None
        ):
            result = check_vllm()
            assert result.status == STATUS_ERROR
            assert "MACA_PATH" in result.hint


class TestRunAll:
    def test_no_gpu_report(self):
        with mock.patch("mxdeploy.envcheck.detector.check_mx_smi", return_value=("未知", 0, 0, "not found")):
            report = run_all()
            assert report.has_gpu is False
            assert any(c.name == "mx-smi" and c.status == STATUS_ERROR for c in report.checks)

    def test_gpu_report(self):
        with mock.patch(
            "mxdeploy.envcheck.detector.check_mx_smi",
            return_value=("曦云 C500", 1, 65536, "ok"),
        ):
            report = run_all()
            assert report.has_gpu is True
            assert report.is_metax_env is True
            summary = report.summary()
            assert summary["gpu_count"] == 1
            assert summary["is_metax_env"] is True
