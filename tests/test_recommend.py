"""recommend 参数推荐测试：预算推演 / 知识库回归 / CLI 输出与退出码。

推演常数来自知识库实测（MEM-001~003、MISC-005），因此这里的断言同时是回归防线：
推荐结果不得超出实测已验证可行的范围。
"""

from __future__ import annotations

import json
from unittest import mock

import pytest
from typer.testing import CliRunner

from mxdeploy.cli import app
from mxdeploy.deploy.config import build_config
from mxdeploy.deploy.planner import (
    DEFAULT_UTIL,
    MIN_USABLE_LEN,
    _kv_from_config,
    recommend,
)

runner = CliRunner()

# Qwen2.5-7B-Instruct 真实 config.json 的相关字段（用于验证精确 KV 计算）
QWEN25_7B_CONFIG = {
    "num_hidden_layers": 28,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "hidden_size": 3584,
    "max_position_embeddings": 32768,
}


class TestKvFromConfig:
    def test_gqa_exact_bytes(self):
        # 2(K+V) × 28 层 × 4 个 KV 头 × 128 维 × 2 bytes = 57344（56 KB/token）
        assert _kv_from_config(QWEN25_7B_CONFIG) == 57344

    def test_mha_falls_back_to_attention_heads(self):
        cfg = {
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "hidden_size": 512,
        }
        # 无 num_key_value_heads → 按 MHA 处理，head_dim = 512/8 = 64
        assert _kv_from_config(cfg) == 2 * 4 * 8 * 64 * 2

    def test_explicit_head_dim_wins(self):
        cfg = dict(QWEN25_7B_CONFIG, head_dim=64)
        assert _kv_from_config(cfg) == 2 * 28 * 4 * 64 * 2

    def test_missing_fields_returns_none(self):
        assert _kv_from_config({"hidden_size": 3584}) is None
        assert _kv_from_config({}) is None


class TestBudget:
    """按显存推演，不联网（KV 用估算值）。"""

    def test_3b_fits_fp16_on_16g(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert rec.chosen is not None
        assert rec.chosen.quantization == "fp16"
        assert rec.chosen.fits is True
        assert rec.chosen.max_model_len >= 8192

    def test_7b_fp16_does_not_fit_on_16g(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        fp16 = next(p for p in rec.plans if p.quantization == "fp16")
        assert fp16.fits is False
        assert fp16.weight_mb == 14336  # 7B × 2 GB/B
        # 放不下的方案不应给出 --enforce-eager 建议
        assert not any("enforce-eager" in n for n in fp16.notes)

    def test_7b_16g_picks_quantized(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert rec.chosen is not None
        assert rec.chosen.quantization in ("int8", "int4")

    def test_int8_plan_marks_estimate(self):
        """INT8 系数无实测标定，必须在 notes 里明说，不能伪装成精确值。"""
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        int8 = next(p for p in rec.plans if p.quantization == "int8")
        assert any("估算" in n for n in int8.notes)

    def test_7b_fits_fp16_on_64g(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=64000, allow_remote_config=False)
        assert rec.chosen is not None
        assert rec.chosen.quantization == "fp16"

    def test_higher_util_gives_more_kv(self):
        low = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, util=0.7, allow_remote_config=False)
        high = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, util=0.85, allow_remote_config=False)
        assert high.chosen.kv_budget_mb > low.chosen.kv_budget_mb

    def test_default_util_is_0_8(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert rec.chosen.gpu_memory_utilization == DEFAULT_UTIL == 0.8

    def test_tiny_memory_has_no_recommendation(self):
        rec = recommend("Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=4000, allow_remote_config=False)
        assert rec.chosen is None
        assert any("无法支撑" in w for w in rec.warnings)


class TestKnowledgeRegression:
    """用知识库实测结论反向校验推荐结果。"""

    def test_mem003_14b_int4_on_16g(self):
        """MEM-003：16G 上 14B-INT4 在 8192 长度 OOM，降到 4096 成功。

        推荐长度不得超过实测失败值，且必须给 eager。
        """
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
            gpu_memory_mb=16000,
            allow_remote_config=False,
        )
        assert rec.chosen is not None
        assert rec.chosen.quantization == "int4"
        assert rec.chosen.enforce_eager is True
        assert rec.chosen.max_model_len <= 4096
        assert rec.chosen.max_model_len >= MIN_USABLE_LEN

    def test_misc005_int4_always_eager(self):
        """MISC-005：GPTQ-Int4 在 compile 模式有 fused 层分片检查 bug，64G 也建议 eager。"""
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
            gpu_memory_mb=64000,
            allow_remote_config=False,
        )
        assert rec.chosen.enforce_eager is True

    def test_mem002_mentions_util_reason(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert any("MEM-002" in r for r in rec.reasons)

    def test_mem001_fp16_weight_estimate(self):
        """MEM-001：7B FP16 ≈ 14GB，权重推算应与此一致。"""
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        fp16 = next(p for p in rec.plans if p.quantization == "fp16")
        assert 13.5 * 1024 <= fp16.weight_mb <= 14.5 * 1024

    def test_prec001_fp8_warns(self):
        rec = recommend("Qwen2.5-72B-Instruct-FP8", gpu_memory_mb=64000, allow_remote_config=False)
        assert any("FP8" in w for w in rec.warnings)

    def test_conservative_note_present(self):
        """固定开销是估算，推荐里必须说明并提示可上调。"""
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert any("保守估算" in r for r in rec.reasons)


class TestQuantizedModelName:
    def test_int4_model_never_recommends_fp16(self):
        """模型权重已是 INT4，64G 上也不能推荐 FP16（换精度得换模型版本）。"""
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
            gpu_memory_mb=64000,
            allow_remote_config=False,
        )
        assert [p.quantization for p in rec.plans] == ["int4"]
        assert any("仅按该精度推演" in w for w in rec.warnings)

    def test_fp16_model_gets_all_three_plans(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert [p.quantization for p in rec.plans] == ["fp16", "int8", "int4"]


class TestConfigSource:
    def test_estimate_when_no_remote(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert "估算" in rec.kv_source
        assert rec.kv_bytes_per_token == 7 * 12 * 1024
        # 未读到 config.json → 无法按模型最大上下文截断，必须提示
        assert any("未读到 config.json" in w for w in rec.warnings)

    def test_remote_config_gives_exact_kv(self):
        with mock.patch(
            "mxdeploy.deploy.planner._load_config_remote",
            return_value=QWEN25_7B_CONFIG,
        ):
            rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000)
        assert rec.kv_source == "config.json（HF）"
        assert rec.kv_bytes_per_token == 57344
        assert not any("未读到 config.json" in w for w in rec.warnings)

    def test_max_position_embeddings_caps_length(self):
        cfg = dict(QWEN25_7B_CONFIG, max_position_embeddings=4096)
        with mock.patch("mxdeploy.deploy.planner._load_config_remote", return_value=cfg):
            rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=64000)
        assert rec.chosen.max_model_len == 4096

    def test_local_config_preferred(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps(QWEN25_7B_CONFIG), encoding="utf-8")
        rec = recommend(str(tmp_path), gpu_memory_mb=16000, allow_remote_config=True)
        assert rec.kv_source == "config.json（本地）"
        assert rec.kv_bytes_per_token == 57344

    def test_remote_failure_falls_back_to_estimate(self):
        with mock.patch("mxdeploy.deploy.planner._load_config_remote", return_value=None):
            rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000)
        assert "估算" in rec.kv_source


class TestNoGpuOrUnknownModel:
    def test_unknown_model_warns(self):
        rec = recommend("my-custom-model", gpu_memory_mb=16000, allow_remote_config=False)
        assert rec.params_b is None
        assert rec.chosen is None
        assert any("无法从模型名解析参数量" in w for w in rec.warnings)

    def test_no_gpu_detected_warns(self):
        with mock.patch(
            "mxdeploy.envcheck.detector.check_mx_smi",
            return_value=("未知", 0, 0, "mx-smi 未找到"),
        ):
            rec = recommend("Qwen/Qwen2.5-7B-Instruct", allow_remote_config=False)
        assert rec.gpu_memory_mb == 0
        assert rec.chosen is None
        assert any("未能检测到显存配额" in w for w in rec.warnings)


class TestToDict:
    def test_json_shape(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        payload = rec.to_dict()
        assert set(payload) == {
            "model",
            "gpu_model",
            "gpu_memory_mb",
            "gpu_count",
            "params_b",
            "kv_bytes_per_token",
            "kv_source",
            "detected_precision",
            "chosen",
            "plans",
            "tp_plan",
            "reasons",
            "warnings",
        }
        # plans 含全部精度推演，chosen 单独给出
        assert len(payload["plans"]) == 3
        assert payload["chosen"]["quantization"] in ("int8", "int4")

    def test_plan_to_dict(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        plan = rec.chosen.to_dict()
        assert set(plan) == {
            "quantization",
            "weight_mb",
            "kv_budget_mb",
            "gpu_memory_utilization",
            "max_model_len",
            "enforce_eager",
            "fits",
            "full_len_concurrency",
            "notes",
        }


class TestConcurrency:
    """满长度并发上限：容量信息，不是 --max-num-seqs 建议值。"""

    def test_3b_16g_concurrency(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        c = rec.chosen
        # KV 预算 4608 MB / (32768 × 36 KB) = 4
        assert c.full_len_concurrency == 4

    def test_matches_formula(self):
        rec = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=64000, allow_remote_config=False)
        c = rec.chosen
        expected = c.kv_budget_mb * 1024 * 1024 // (c.max_model_len * rec.kv_bytes_per_token)
        assert c.full_len_concurrency == expected

    def test_zero_when_not_fit(self):
        rec = recommend("Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=4000, allow_remote_config=False)
        assert all(p.full_len_concurrency == 0 for p in rec.plans)

    def test_note_warns_against_max_num_seqs(self):
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        note = " ".join(rec.chosen.notes)
        assert "--max-num-seqs" in note
        assert "抢占" in note

    def test_bigger_budget_more_concurrency(self):
        small = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        big = recommend("Qwen/Qwen2.5-7B-Instruct", gpu_memory_mb=64000, allow_remote_config=False)
        assert big.chosen.full_len_concurrency > small.chosen.full_len_concurrency


class TestTensorParallel:
    """TP 推演：恒为未验证，仅供容量参考。"""

    def test_single_card_no_tp(self):
        rec = recommend(
            "Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, gpu_count=1, allow_remote_config=False
        )
        assert rec.tp_plan["tensor_parallel_size"] == 1

    def test_two_cards_14b_uses_int8_tp2(self):
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=16000, gpu_count=2, allow_remote_config=False
        )
        # FP16 双卡仍装不下（14336+2048 > 12800），退到 INT8 × 2
        assert rec.tp_plan["quantization"] == "int8"
        assert rec.tp_plan["tensor_parallel_size"] == 2

    def test_four_cards_14b_uses_fp16_tp4(self):
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=16000, gpu_count=4, allow_remote_config=False
        )
        assert rec.tp_plan["quantization"] == "fp16"
        assert rec.tp_plan["tensor_parallel_size"] == 4

    def test_never_exceeds_gpu_count(self):
        rec = recommend(
            "Qwen/Qwen2.5-72B-Instruct", gpu_memory_mb=16000, gpu_count=2, allow_remote_config=False
        )
        assert rec.tp_plan is None or rec.tp_plan["tensor_parallel_size"] <= 2

    def test_always_marked_unverified(self):
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=16000, gpu_count=4, allow_remote_config=False
        )
        assert rec.tp_plan["verified"] is False
        assert "未在真机验证" in rec.tp_plan["note"]

    def test_multi_card_warns(self):
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct", gpu_memory_mb=16000, gpu_count=2, allow_remote_config=False
        )
        assert any("未在真机验证" in w for w in rec.warnings)

    def test_tp_not_recommended_for_quantized_model(self):
        """模型名带 INT4 后缀时，TP 推演也只按 INT4。"""
        rec = recommend(
            "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
            gpu_memory_mb=16000,
            gpu_count=4,
            allow_remote_config=False,
        )
        assert rec.tp_plan["quantization"] == "int4"

    def test_no_tp_plan_when_card_count_unknown(self):
        """卡数未知（gpu_count=0）时不做 TP 推演，避免凭空猜测。"""
        rec = recommend("Qwen/Qwen2.5-3B-Instruct", gpu_memory_mb=16000, allow_remote_config=False)
        assert rec.gpu_count == 0
        assert rec.tp_plan is None


class TestCli:
    def test_registered_in_help(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "recommend" in result.stdout

    def test_table_output(self):
        result = runner.invoke(
            app,
            ["recommend", "Qwen/Qwen2.5-7B-Instruct", "--gpu-memory-mb", "16000", "--no-remote"],
        )
        assert result.exit_code == 0
        assert "推荐配置" in result.stdout
        assert "--max-model-len" in result.stdout

    def test_json_stdout_is_pure_json(self):
        result = runner.invoke(
            app,
            [
                "recommend",
                "Qwen/Qwen2.5-7B-Instruct",
                "--gpu-memory-mb",
                "16000",
                "--no-remote",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["model"] == "Qwen/Qwen2.5-7B-Instruct"
        assert payload["gpu_memory_mb"] == 16000

    def test_exit_1_when_no_recommendation(self):
        with mock.patch(
            "mxdeploy.envcheck.detector.check_mx_smi",
            return_value=("未知", 0, 0, "mx-smi 未找到"),
        ):
            result = runner.invoke(
                app, ["recommend", "Qwen/Qwen2.5-7B-Instruct", "--no-remote", "--format", "json"]
            )
        assert result.exit_code == 1
        payload = json.loads(result.stdout)
        assert payload["chosen"] is None

    def test_gpu_memory_mb_skips_detection(self):
        with mock.patch("mxdeploy.envcheck.detector.check_mx_smi") as mock_smi:
            result = runner.invoke(
                app,
                ["recommend", "Qwen/Qwen2.5-3B-Instruct", "--gpu-memory-mb", "16000", "--no-remote"],
            )
        assert result.exit_code == 0
        mock_smi.assert_not_called()

    def test_gpu_count_enables_tp_plan(self):
        result = runner.invoke(
            app,
            [
                "recommend",
                "Qwen/Qwen2.5-14B-Instruct",
                "--gpu-memory-mb",
                "16000",
                "--gpu-count",
                "4",
                "--no-remote",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0
        payload = json.loads(result.stdout)
        assert payload["tp_plan"]["tensor_parallel_size"] == 4
        assert payload["tp_plan"]["verified"] is False


class TestBuildConfigMemory:
    """build_config 显存预检：按实测配额判断，不再写死 13.5GB。"""

    def test_64g_does_not_warn_for_7b_fp16(self):
        cfg = build_config("Qwen/Qwen2.5-7B-Instruct", precision="fp16", gpu_memory_mb=64000)
        assert not any("超出" in w for w in cfg.warnings)

    def test_16g_warns_for_7b_fp16(self):
        cfg = build_config("Qwen/Qwen2.5-7B-Instruct", precision="fp16", gpu_memory_mb=16000)
        assert any("超出" in w for w in cfg.warnings)

    def test_16g_no_warn_for_3b_fp16(self):
        cfg = build_config("Qwen/Qwen2.5-3B-Instruct", precision="fp16", gpu_memory_mb=16000)
        assert not any("超出" in w for w in cfg.warnings)

    def test_fallback_without_memory_keeps_16g_assumption(self):
        """未传显存时退回 16G 经验值，但措辞要说明并引导 recommend。"""
        cfg = build_config("Qwen/Qwen2.5-7B-Instruct", precision="fp16")
        assert any("超出" in w for w in cfg.warnings)
        assert any("recommend" in w for w in cfg.warnings)

    def test_warning_points_to_recommend(self):
        cfg = build_config("Qwen/Qwen2.5-7B-Instruct", precision="fp16", gpu_memory_mb=16000)
        assert any("recommend" in w for w in cfg.warnings)


@pytest.mark.parametrize(
    "mem_mb,expect_fits",
    [(8000, False), (16000, True), (64000, True)],
)
def test_14b_int4_across_memory_sizes(mem_mb, expect_fits):
    rec = recommend(
        "Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4",
        gpu_memory_mb=mem_mb,
        allow_remote_config=False,
    )
    assert (rec.chosen is not None) is expect_fits
