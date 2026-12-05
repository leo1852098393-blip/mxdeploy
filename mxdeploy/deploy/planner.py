"""参数自动推荐：按实测显存推荐量化方式 / 显存利用率 / max-model-len / 是否 eager。

**只给建议，不改动任何部署参数，也不启动服务。** 推荐结果需由用户自行决定是否采纳。

所有常数都标注了来源（知识库规则 ID 或实测数据）；估算值在输出中明确标注为估算，
不伪装成精确计算。
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from mxdeploy.deploy.config import estimate_params

# ============================================================
# 权重占用：GB / B 参数
# ============================================================
# FP16/BF16：2 bytes/param。实测佐证：7B FP16 ≈ 14GB（MEM-001 evidence）
WEIGHT_GB_PER_B_FP16 = 2.0
# INT8（GPTQ）：约 1 byte/param + 约 10% scale/zero 开销。**估算值，无实测标定**
WEIGHT_GB_PER_B_INT8 = 1.1
# INT4（GPTQ）：按 14B-INT4 实测权重约 11GB 标定 → 11 / 14 ≈ 0.79（MEM-003 evidence）
WEIGHT_GB_PER_B_INT4 = 0.79

WEIGHT_GB_PER_B = {
    "fp16": WEIGHT_GB_PER_B_FP16,
    "int8": WEIGHT_GB_PER_B_INT8,
    "int4": WEIGHT_GB_PER_B_INT4,
}

# ============================================================
# 固定开销与预留
# ============================================================
# CUDA context + 激活等固定开销。**估算值**
RUNTIME_OVERHEAD_MB = 1024
# torch.compile autotune 额外需要约 1G 显存（MEM-002 evidence）
COMPILE_RESERVE_MB = 1024
# KV cache 预算低于此值时建议跳过 compile（MEM-002：autotune 需要额外约 1G）
EAGER_KV_THRESHOLD_MB = 1536

# ============================================================
# 显存利用率
# ============================================================
# 默认 0.8（MEM-002：16G vGPU 上 util 0.9 触发 autotune OOM，0.8 实测安全）
DEFAULT_UTIL = 0.8
# 不建议超过此值：需为 autotune 与显存碎片留出空间（MEM-002）
MAX_SAFE_UTIL = 0.85

# ============================================================
# KV cache 估算
# ============================================================
# 无 config.json 时的粗估：约 12 KB / token / B 参数。
# 依据 Qwen2.5 系列 GQA 结构推算：3B≈36KB(12KB/B)、7B≈56KB(8KB/B)、14B≈196KB(14KB/B)
# 区间 8~14 KB/B，取中值 12 KB/B，**误差可达 ±50%，仅供量级参考**
KV_BYTES_PER_TOKEN_PER_B = 12 * 1024
KV_ESTIMATE_NOTE = "估算（±50%，未读到 config.json）"

# 低于此长度认为不可用
MIN_USABLE_LEN = 2048

# 固定开销按保守值估算，实际 KV cache 往往更大；提示用户可逐步上调
CONSERVATIVE_NOTE = (
    f"固定开销按 {RUNTIME_OVERHEAD_MB} MB 保守估算（无实测标定），"
    "实际 KV cache 可能更大：可从推荐值起步，确认稳定后逐步上调 max-model-len"
)

# 量化方案按质量从高到低排列
QUANT_ORDER = ("fp16", "int8", "int4")

# ============================================================
# 并发上限（容量信息，不是 --max-num-seqs 建议值）
# ============================================================
CONCURRENCY_NOTE = (
    "满长度并发上限是 KV 容量信息，**不是** --max-num-seqs 的建议值："
    "vLLM 会按 KV 容量自动调度、满了就抢占，硬设上限反而可能限制吞吐"
)

# ============================================================
# 张量并行（TP）推演
# ============================================================
# TP 候选档位（vLLM 要求为 2 的幂）
TP_CANDIDATES = (1, 2, 4, 8)
# 知识库 14 条规则中没有任何多卡 / 张量并行记录，TP 支持性未经真机验证
TP_UNVERIFIED_NOTE = (
    "TP 推演**未在真机验证**：vllm_metax 0.17 + MACA 3.5.3 的多卡支持性"
    "在知识库中无记录，以下仅为显存分片推演，落地前需实测确认"
)


@dataclass
class Plan:
    """某个量化方案下的推荐配置。"""

    quantization: str
    weight_mb: int
    kv_budget_mb: int
    gpu_memory_utilization: float
    max_model_len: int
    enforce_eager: bool
    fits: bool
    # KV 预算最多能支撑多少条「每条都跑满 max_model_len」的并发
    full_len_concurrency: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "quantization": self.quantization,
            "weight_mb": self.weight_mb,
            "kv_budget_mb": self.kv_budget_mb,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "max_model_len": self.max_model_len,
            "enforce_eager": self.enforce_eager,
            "fits": self.fits,
            "full_len_concurrency": self.full_len_concurrency,
            "notes": list(self.notes),
        }


@dataclass
class Recommendation:
    """完整推荐结果。"""

    model: str
    gpu_model: str
    gpu_memory_mb: int
    gpu_count: int
    params_b: Optional[float]
    kv_bytes_per_token: int
    kv_source: str
    detected_precision: str
    plans: list[Plan]
    chosen: Optional[Plan]
    reasons: list[str]
    warnings: list[str]
    # TP 推演（显存分片），verified 恒为 False —— 真机未验证
    tp_plan: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "gpu_model": self.gpu_model,
            "gpu_memory_mb": self.gpu_memory_mb,
            "gpu_count": self.gpu_count,
            "params_b": self.params_b,
            "kv_bytes_per_token": self.kv_bytes_per_token,
            "kv_source": self.kv_source,
            "detected_precision": self.detected_precision,
            "chosen": self.chosen.to_dict() if self.chosen else None,
            # plans 含全部精度推演（含 chosen），便于调用方自行比对
            "plans": [p.to_dict() for p in self.plans],
            "tp_plan": self.tp_plan,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


# ============================================================
# KV cache：优先读 config.json 精确计算
# ============================================================
def _kv_from_config(cfg: dict) -> Optional[int]:
    """按模型结构精确计算每 token 的 KV cache 字节数（FP16 KV）。

    KV/token = 2(K+V) × num_hidden_layers × num_key_value_heads × head_dim × 2 bytes
    """
    layers = cfg.get("num_hidden_layers")
    attn_heads = cfg.get("num_attention_heads")
    kv_heads = cfg.get("num_key_value_heads") or attn_heads
    hidden = cfg.get("hidden_size")
    if not (layers and kv_heads and hidden):
        return None

    head_dim = cfg.get("head_dim")
    if not head_dim and attn_heads:
        head_dim = hidden // attn_heads
    if not head_dim:
        return None

    return 2 * int(layers) * int(kv_heads) * int(head_dim) * 2


def _load_config_local(model: str) -> Optional[dict]:
    """从本地模型目录读取 config.json。"""
    path = Path(model) / "config.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _load_config_remote(model: str, timeout: float = 5.0) -> Optional[dict]:
    """从 HF（含 HF_ENDPOINT 镜像）拉取 config.json；失败返回 None。

    仅读取单个 JSON，不下载权重；失败即回退到估算，不影响命令可用性。
    """
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/{model}/resolve/main/config.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "mxdeploy"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _max_position_embeddings(cfg: Optional[dict]) -> Optional[int]:
    if not cfg:
        return None
    for key in ("max_position_embeddings", "max_sequence_length", "n_positions"):
        val = cfg.get(key)
        if isinstance(val, int) and val > 0:
            return val
    return None


# ============================================================
# 单个方案的预算推演
# ============================================================
def _round_len(n: int) -> int:
    """向下取到常见档位，避免给出 5731 这种无意义数字。"""
    if n <= 0:
        return 0
    for step in (32768, 16384, 8192, 4096, 2048):
        if n >= step:
            return step
    return n


def _build_plan(
    quantization: str,
    params_b: float,
    total_mb: int,
    util: float,
    kv_bytes_per_token: int,
    len_cap: Optional[int],
    prefer_eager: bool,
) -> Plan:
    weight_mb = int(params_b * WEIGHT_GB_PER_B[quantization] * 1024)
    usable_mb = int(total_mb * util)

    # 先按不 eager 试算，若 KV 预算吃紧再切 eager（省下 compile 预留的 1G）
    for eager in ((True, False) if prefer_eager else (False, True)):
        reserve = RUNTIME_OVERHEAD_MB + (0 if eager else COMPILE_RESERVE_MB)
        kv_budget = usable_mb - weight_mb - reserve
        max_len = 0
        if kv_budget > 0 and kv_bytes_per_token > 0:
            max_len = int(kv_budget * 1024 * 1024 / kv_bytes_per_token)
        if len_cap:
            max_len = min(max_len, len_cap)
        max_len = _round_len(max_len)

        # KV 预算低于阈值时，compile 的 1G 预留不划算，直接建议 eager（MEM-002）
        if not eager and kv_budget < EAGER_KV_THRESHOLD_MB:
            continue
        if max_len >= MIN_USABLE_LEN or eager:
            break
    else:  # pragma: no cover - 循环必然 break
        eager = True

    fits = max_len >= MIN_USABLE_LEN
    notes: list[str] = []
    if quantization == "int8":
        notes.append("INT8 权重占用为估算值（1.1 GB/B），无实测标定")
    if quantization == "int4":
        notes.append("INT4 权重占用按 14B-INT4 实测 11GB 标定（0.79 GB/B，MEM-003）")
    if eager and fits:
        notes.append("建议 --enforce-eager：跳过 torch.compile，省下约 1G autotune 预留（MEM-002）")
    if not fits:
        notes.append(f"显存不足：可用 KV 预算仅 {max(kv_budget, 0)} MB，支撑不了 {MIN_USABLE_LEN} 长度")

    # 满长度并发上限：KV 预算 / 单条跑满 max_model_len 的 KV 占用
    concurrency = 0
    if fits and max_len > 0 and kv_bytes_per_token > 0:
        per_seq_bytes = max_len * kv_bytes_per_token
        concurrency = int(max(kv_budget, 0) * 1024 * 1024 // per_seq_bytes)
        notes.append(f"满长度并发上限约 {concurrency} 条（{CONCURRENCY_NOTE}）")

    return Plan(
        quantization=quantization,
        weight_mb=weight_mb,
        kv_budget_mb=max(kv_budget, 0),
        gpu_memory_utilization=util,
        max_model_len=max_len,
        enforce_eager=eager,
        fits=fits,
        full_len_concurrency=concurrency,
        notes=notes,
    )


def _min_tp(weight_mb: int, per_card_mb: int, util: float, gpu_count: int) -> int:
    """返回能装下权重的最小 TP 档位；0 表示最大档位也装不下。"""
    if gpu_count <= 1:
        return 1 if weight_mb + RUNTIME_OVERHEAD_MB + COMPILE_RESERVE_MB <= per_card_mb * util else 0
    usable = per_card_mb * util
    reserve = RUNTIME_OVERHEAD_MB + COMPILE_RESERVE_MB
    for n in TP_CANDIDATES:
        if n > gpu_count:
            break
        # TP 下权重按卡分片，KV cache 同样分片
        if weight_mb / n + reserve <= usable:
            return n
    return 0


def _suggest_tp(
    params_b: float,
    per_card_mb: int,
    util: float,
    gpu_count: int,
    quant_candidates: tuple[str, ...],
) -> Optional[dict]:
    """按显存分片推演 TP 档位；结果恒为未验证，仅供容量参考。"""
    if per_card_mb <= 0 or gpu_count <= 0:
        return None
    for quant in quant_candidates:
        weight_mb = int(params_b * WEIGHT_GB_PER_B[quant] * 1024)
        n = _min_tp(weight_mb, per_card_mb, util, gpu_count)
        if n:
            return {
                "quantization": quant,
                "tensor_parallel_size": n,
                "weight_mb": weight_mb,
                "per_card_weight_mb": int(weight_mb / n),
                "verified": False,
                "note": TP_UNVERIFIED_NOTE,
            }
    return None


# ============================================================
# 主入口
# ============================================================
def recommend(
    model: str,
    gpu_memory_mb: Optional[int] = None,
    gpu_model: str = "未知",
    gpu_count: int = 0,
    util: float = DEFAULT_UTIL,
    allow_remote_config: bool = True,
) -> Recommendation:
    """按实测显存给出部署参数建议（不启动服务、不修改任何配置）。"""
    warnings: list[str] = []
    reasons: list[str] = []

    if gpu_memory_mb is None:
        from mxdeploy.envcheck.detector import check_mx_smi

        gpu_model, gpu_count, detected_mb, detail = check_mx_smi()
        gpu_memory_mb = detected_mb
        if gpu_memory_mb <= 0:
            warnings.append(f"未能检测到显存配额（{detail}），以下建议仅供参考")

    params_b = estimate_params(model)
    if params_b is None:
        warnings.append(
            f"无法从模型名解析参数量（{model}），无法推算权重与 KV cache；"
            "请确认名称形如 Qwen2.5-7B，或直接使用本地模型目录"
        )

    lowered = model.lower()
    if any(mark in lowered for mark in ("fp8", "e4m3", "e5m2")):
        warnings.append("检测到 FP8 模型：曦云 C500 不支持 FP8，需换 FP16/BF16/INT8/INT4 版本（PREC-001）")

    if "gptq" in lowered and "int4" in lowered:
        detected_precision = "int4"
    elif "int8" in lowered or ("gptq" in lowered and "int8" in lowered):
        detected_precision = "int8"
    elif "awq" in lowered or "gptq" in lowered:
        detected_precision = "int8"
    else:
        detected_precision = "fp16"

    # KV cache：优先 config.json 精确值
    cfg = _load_config_local(model)
    kv_source = "config.json（本地）"
    if cfg is None and allow_remote_config:
        cfg = _load_config_remote(model)
        kv_source = "config.json（HF）" if cfg else ""
    kv_bytes = _kv_from_config(cfg) if cfg else None
    if kv_bytes is None:
        kv_source = KV_ESTIMATE_NOTE
        kv_bytes = int(params_b * KV_BYTES_PER_TOKEN_PER_B) if params_b else 0
    len_cap = _max_position_embeddings(cfg)

    plans: list[Plan] = []
    chosen: Optional[Plan] = None

    # 模型名已带量化后缀时，权重精度是固定的，不能再按 FP16 推演（换精度需换模型版本）
    candidates = QUANT_ORDER if detected_precision == "fp16" else (detected_precision,)
    if detected_precision != "fp16":
        warnings.append(
            f"模型名标注为 {detected_precision.upper()}，仅按该精度推演；"
            "若要换其他精度，需改用对应量化版本的模型"
        )

    if params_b and gpu_memory_mb > 0 and kv_bytes > 0:
        prefer_eager = detected_precision == "int4"  # MISC-005：GPTQ-Int4 compile 模式有 fused 层检查 bug
        for quant in candidates:
            plan = _build_plan(
                quantization=quant,
                params_b=params_b,
                total_mb=gpu_memory_mb,
                util=util,
                kv_bytes_per_token=kv_bytes,
                len_cap=len_cap,
                prefer_eager=prefer_eager,
            )
            plans.append(plan)
            if chosen is None and plan.fits:
                chosen = plan

        if chosen is None:
            warnings.append(
                "在当前显存下，"
                + (" / ".join(c.upper() for c in candidates))
                + f" 无法支撑 {MIN_USABLE_LEN} 上下文长度——建议换更小的模型或更大显存的实例"
            )
        else:
            reasons.append(
                f"显存配额 {gpu_memory_mb} MB × util {chosen.gpu_memory_utilization} "
                f"= {int(gpu_memory_mb * chosen.gpu_memory_utilization)} MB 可用"
            )
            reasons.append(
                f"{chosen.quantization.upper()} 权重约 {chosen.weight_mb} MB，"
                f"扣除固定开销与 compile 预留后 KV cache 预算约 {chosen.kv_budget_mb} MB"
            )
            reasons.append(
                f"按 {kv_bytes / 1024:.0f} KB/token（{kv_source}）推算，"
                f"可支撑 max-model-len ≈ {chosen.max_model_len}"
            )
            if chosen.quantization != "fp16" and detected_precision == "fp16":
                reasons.append(
                    f"FP16 权重约 {int(params_b * WEIGHT_GB_PER_B['fp16'] * 1024)} MB 超出预算，"
                    f"故推荐 {chosen.quantization.upper()} 量化"
                )
            if len_cap is None:
                warnings.append(
                    "未读到 config.json，推荐长度未按模型最大上下文截断；"
                    f"请确认模型支持 {chosen.max_model_len} 长度，否则按模型上限调小"
                )
            reasons.append(CONSERVATIVE_NOTE)
    elif gpu_memory_mb > 0:
        reasons.append(f"显存配额 {gpu_memory_mb} MB；因参数量未知，仅给出默认建议")

    # TP 推演：单卡装不下时给出分片档位（恒为未验证，仅供容量参考）
    tp_plan: Optional[dict] = None
    if params_b and gpu_memory_mb > 0:
        tp_plan = _suggest_tp(params_b, gpu_memory_mb, util, gpu_count, candidates)
        if tp_plan and tp_plan["tensor_parallel_size"] > 1:
            warnings.append(TP_UNVERIFIED_NOTE)
            if chosen is None:
                reasons.append(
                    f"单卡放不下，但 {tp_plan['tensor_parallel_size']} 卡 TP 可容纳 "
                    f"{tp_plan['quantization'].upper()} 权重（每卡约 {tp_plan['per_card_weight_mb']} MB，未验证）"
                )

    reasons.append(
        f"显存利用率建议 {util}：MEM-002 实测 16G vGPU 上 util 0.9 触发 torch.compile "
        f"autotune OOM，0.8 安全；不建议超过 {MAX_SAFE_UTIL}"
    )

    return Recommendation(
        model=model,
        gpu_model=gpu_model,
        gpu_memory_mb=gpu_memory_mb,
        gpu_count=gpu_count,
        params_b=params_b,
        kv_bytes_per_token=kv_bytes,
        kv_source=kv_source,
        detected_precision=detected_precision,
        plans=plans,
        chosen=chosen,
        reasons=reasons,
        warnings=warnings,
        tp_plan=tp_plan,
    )
