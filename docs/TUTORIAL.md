# mxdeploy 上手教程（从零到会用）

> 面向第一次使用 mxdeploy 的同学。跟着做一遍，你就能独立完成：**环境体检 → 参数推荐 → 一键部署 → 服务管理 → 性能压测 → 报错排障** 全流程。
>
> 本教程所有命令与输出均对应 **v0.4.0**，示例输出来自真实运行。

---

## 0. mxdeploy 是干嘛的？（30 秒版）

mxdeploy 是**国产 GPU（沐曦曦云 C500 / MXMACA 生态）的一键部署 + 评测 + 排障工具**。

以前你部署一个大模型到国产卡上，要手动配环境、手动装依赖、踩一堆没人回答过的坑；现在：

```bash
mxdeploy init      # 体检：环境行不行？
mxdeploy deploy    # 部署：把模型跑起来
mxdeploy status    # 状态：服务还活着吗？
mxdeploy bench     # 压测：跑多快？卡不卡？
mxdeploy doctor    # 排障：报错了？自动诊断
```

八条命令（另有 `stop` / `logs` / `version`），从"想跑模型"到"模型跑起来、知道性能、出问题能定位"。

---

## 1. 环境要求

| 项 | 要求 | 说明 |
|---|---|---|
| 系统 | Linux | 实测环境：模力方舟曦云 C500 实例（16G vGPU / 64G 整卡） |
| Python | 3.10+ | `python3 --version` 确认 |
| GPU | 沐曦曦云 C500（MXMACA 生态） | 有 `mx-smi` 命令即可 |
| 依赖 | torch(+metax)、vllm(+maca) | 沐曦官方适配版，**千万别用 pip 覆盖** |

> 💡 没有国产 GPU 也能学：`init` / `doctor` / `status` / `stop` / `logs` 可以在普通机器上跑（会提示检测不到 mx-smi），`deploy` / `bench` 需要真机。

---

## 2. 安装

```bash
# 方式一：pip 安装（推荐）
pip install mxdeploy

# 如果报 "No matching distribution"（镜像同步延迟），用官方源：
pip install mxdeploy -i https://pypi.org/simple

# 方式二：源码安装（开发用）
git clone https://github.com/leo1852098393-blip/mxdeploy
cd mxdeploy
pip install -e ".[dev]"
```

验证安装：

```bash
mxdeploy version
# mxdeploy v0.4.0 — 国产 GPU 一键部署助手
```

> **旧环境提示**：部分国产算力镜像的 pip 关闭了 build isolation（`no-build-isolation=true`），会使用系统自带的旧版 setuptools（< 61），此时可用 `pip install --no-build-isolation` 安装。

---

## 3. 第一步：环境体检 `mxdeploy init`

部署前先体检，看看这台机器能不能跑模型、缺什么：

```bash
mxdeploy init
```

在一台**没有国产 GPU** 的机器上，真实输出如下（节选）：

```
                                       mxdeploy 环境体检报告
┌────────┬─────────┬──────────────────────────────────────┬───────────────────────────────────────┐
│ 检查项 │ 状态    │ 详情                                 │ 提示                                  │
├────────┼─────────┼──────────────────────────────────────┼───────────────────────────────────────┤
│ mx-smi │ ✗ ERROR │ mx-smi 未找到（非国产 GPU            │ 未检测到国产                          │
│        │         │ 环境或驱动未安装）                   │ GPU，检查驱动或确认运行在国产算力实 … │
│ python │ ✓ OK    │ Python 3.12.9 (CPython)              │ -                                     │
│ torch  │ ! WARN  │ torch 2.8.0+cpu                      │ 未检测到 +metax/+maca 标记，若在国产  │
│        │         │                                      │ GPU 环境请使用官方适配版（pip instal… │
│ vllm   │ ✗ ERROR │ vllm 导入失败且 MACA_PATH 未设置     │ export MACA_PATH=/opt/maca（triton    │
│        │         │                                      │ metax 后端依赖此变量）                │
│ system │ ✓ OK    │ Windows 11 (AMD64) | RAM 31924 MB    │ -                                     │
└────────┴─────────┴──────────────────────────────────────┴───────────────────────────────────────┘

✗ 2 项异常 — 环境不可用，先处理后再继续
```

**关键点：`+metax` 和 `+maca` 后缀**。这两个后缀代表"沐曦适配版"。如果 torch 显示 `2.8.0`（没后缀），说明有人用 pip 覆盖了适配版，GPU 会用不了——这时候先跑 `mxdeploy doctor` 看怎么修。

常用选项：

```bash
mxdeploy init --format json     # 机器可读输出（脚本 / CI 用）
mxdeploy init --exit-code       # 存在 error 项时以非零码退出，便于 CI 卡点
```

> `init` 是秒级的：显存读 `mx-smi` 的 Vram Quota（vGPU 配额），torch 版本读包元数据，不 import torch（15s → 0.38s）。

---

## 4. 参数推荐 `mxdeploy recommend`（部署前先算一算）

不确定该用什么量化、显存利用率、上下文长度？先让它按**实测显存配额**推演一遍：

```bash
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct
```

它会做三件事：读 `mx-smi` 拿显存配额 → 读模型 `config.json` 精确算每 token 的 KV cache（读不到就估算并明确标注）→ 按「权重 + 固定开销 + compile 预留 = 剩余给 KV cache」推演可支撑的上下文长度与满长度并发上限。

**它只给建议，不会改任何配置，也不会启动服务**，采纳与否由你决定。

真实输出（16G vGPU 配额，联网读到了 config.json）：

```console
$ mxdeploy recommend Qwen/Qwen2.5-7B-Instruct --gpu-memory-mb 16000
参数推荐 — Qwen/Qwen2.5-7B-Instruct
实测环境: 未知 × 1，显存配额 16000 MB
参数量: 约 7B　KV/token: 56 KB（config.json（HF））

✓ 推荐配置
┌──────────────────────────┬─────────┬────────────────────────────────────────┐
│ 参数                     │ 推荐值  │ 说明                                   │
├──────────────────────────┼─────────┼────────────────────────────────────────┤
│ 量化                     │ INT8    │ 需换用 INT8 量化版本的模型（如         │
│                          │         │ *-INT8）                               │
│ --gpu-memory-utilization │ 0.8     │ 不建议超过 0.85（MEM-002）             │
│ --max-model-len          │ 32768   │ KV 预算 2868 MB 推算                   │
│ --enforce-eager          │ 否      │ 保留 compile，性能更好                 │
│ 满长度并发上限           │ 约 1 条 │ KV 容量信息，非 --max-num-seqs 建议值  │
└──────────────────────────┴─────────┴────────────────────────────────────────┘

推理依据
  · 显存配额 16000 MB × util 0.8 = 12800 MB 可用
  · INT8 权重约 7884 MB，扣除固定开销与 compile 预留后 KV cache 预算约 2868 MB
  · 按 56 KB/token（config.json（HF））推算，可支撑 max-model-len ≈ 32768
  · FP16 权重约 14336 MB 超出预算，故推荐 INT8 量化
  · 固定开销按 1024 MB 保守估算（无实测标定），实际 KV cache 
可能更大：可从推荐值起步，确认稳定后逐步上调 max-model-len
  · 显存利用率建议 0.8：MEM-002 实测 16G vGPU 上 util 0.9 触发 torch.compile 
autotune OOM，0.8 安全；不建议超过 0.85
  · INT8 权重占用为估算值（1.1 GB/B），无实测标定
  · 满长度并发上限约 1 条（满长度并发上限是 KV 容量信息，**不是** 
--max-num-seqs 的建议值：vLLM 会按 KV 
容量自动调度、满了就抢占，硬设上限反而可能限制吞吐）

其他精度下的推演
┌──────┬───────────┬──────────────┬────────────┬──────┐
│ 精度 │ 权重 (MB) │ KV 预算 (MB) │ 可支撑长度 │ 可用 │
├──────┼───────────┼──────────────┼────────────┼──────┤
│ FP16 │     14336 │            0 │          - │ ✗    │
│ INT4 │      5662 │         5090 │      32768 │ ✓    │
└──────┴───────────┴──────────────┴────────────┴──────┘

本命令只给建议，不会修改任何配置，也不会启动服务。
采纳请显式传参，例如：mxdeploy deploy Qwen/Qwen2.5-7B-Instruct -g 0.8 -m 32768
```

**常用选项：**

```bash
# 按指定显存利用率推演（默认 0.8）
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct -g 0.85

# 手动指定单卡显存配额（MB），跳过 mx-smi —— 没有国产 GPU 的机器上也能试算
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct --gpu-memory-mb 16000

# 配合 --gpu-memory-mb 指定卡数，做多卡 TP 推演（未验证，仅供容量参考）
mxdeploy recommend Qwen/Qwen2.5-14B-Instruct --gpu-memory-mb 16000 --gpu-count 4

# 不联网拉 config.json，KV cache 一律用估算值
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct --no-remote

# 机器可读输出
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct --format json
```

**几个容易踩的点：**

- **推荐值都有出处**：每条依据都标了知识库规则 ID（如 `MEM-002`）或「估算」字样，没有凭空捏造的精确数字。
- **模型名带量化后缀时不会乱推荐**：比如 `*-GPTQ-Int4`，它只会按 INT4 推演——权重精度是固定的，想换精度得换模型版本。
- **推演不出可用配置时退出码为 1**（和 `stop` / `doctor` 的「无结果即非零」一致），方便脚本判断。
- **固定开销是保守估算**：推荐长度偏保守，确认稳定后可以逐步往上调。
- **「满长度并发上限」别当成 `--max-num-seqs` 的值**：它是 KV 容量信息（每条都跑满上下文时能放几条）。vLLM 会自己调度、满了就抢占，硬设上限反而可能压低吞吐。
- **多卡 TP 推演尚未在真机验证**：vllm_metax 0.17 + MACA 3.5.3 的多卡支持性在知识库中无记录，输出里会明确标「未验证」，落地前必须实测。

---

## 5. 第二步：一键部署 `mxdeploy deploy`

体检没问题，开始部署模型（以 Qwen2.5-3B 为例）：

```bash
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct
```

**一条命令内部自动完成：**

```
① 精度检查   → 检查模型格式（FP8？FP16？）是否被 C500 支持，不支持直接拦截
② 模型下载   → HF 模型名自动下载到 ~/.cache/mxdeploy/models（带实时进度条）
③ 配置生成   → 根据模型和显存生成 vLLM 启动配置
④ 服务拉起   → 后台启动 vLLM，实时显示启动阶段与剩余超时
⑤ 健康检查   → 轮询 /health 直到就绪，并校验端口上跑的确实是本次部署的模型
```

服务就绪后会打印 `✓ 服务就绪 http://127.0.0.1:8000`，并把服务记录写入 `~/.mxdeploy/state.json`，供 `status` / `stop` / `logs` 使用。

**常用选项：**

```bash
# 换端口 / 调显存利用率 / 调最大序列长度
mxdeploy deploy Qwen/Qwen2.5-7B-Instruct --port 8001 -g 0.85 -m 4096

# 14B 量化模型：跳过 torch.compile（规避 GPTQ fused 层分片检查 bug）
mxdeploy deploy Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4 --enforce-eager -m 4096

# GLM 系模型：允许执行仓库自定义代码
mxdeploy deploy THUDM/glm-4-9b-chat --trust-remote-code

# 透传任意 vLLM 参数
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct --extra-args '--max-num-seqs 4 --swap-space 8'

# 只生成配置不启动（CI / 预览）
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct --no-launch

# 机器可读输出：进度提示走 stderr，stdout 只有纯 JSON
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct --format json
```

**会被自动拦截的情况：**

```bash
# FP8 模型 → 曦云 C500 不支持，直接中止并提示换 FP16/INT8
mxdeploy deploy Qwen/Qwen2.5-72B-Instruct-FP8
```

**OOM 自动降级**：启动失败且日志含显存不足时，会自动逐步降低 `--gpu-memory-utilization` 重试（最多 3 次）。

> 💡 如果下载模型很慢或超时（huggingface 连不上），先设置镜像：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

---

## 6. 服务生命周期：`status` / `logs` / `stop`

部署完不用手工 `kill`，mxdeploy 自己管得住。

```bash
# 查看本机由 mxdeploy 拉起的服务
mxdeploy status

# 只看某个端口 / 某个模型
mxdeploy status --port 8000
mxdeploy status --model Qwen/Qwen2.5-3B-Instruct

# 看日志（末尾 50 行），或持续跟踪
mxdeploy logs --port 8000
mxdeploy logs --port 8000 --lines 200 --follow

# 优雅停止（先 SIGTERM，超时未退出再强制结束）
mxdeploy stop --port 8000

# 立即强制结束，不等待优雅退出
mxdeploy stop --port 8000 --force

# 停掉全部记录的服务
mxdeploy stop --all
```

没有任何服务时，`status` 的真实输出：

```
! 没有正在运行的 mxdeploy 服务
提示: 用 mxdeploy deploy <model> 部署，或用 mxdeploy status 查看历史记录
```

`status` 会同时显示**进程是否存活**和 **HTTP 健康检查**结果；进程已退出的陈旧记录会被自动清理。

---

## 7. 性能压测 `mxdeploy bench`

模型部署好了，测测它到底多快：

```bash
mxdeploy bench
```

`bench` 会自动探测已部署的模型（通过 `/v1/models`），默认并发 8 / 请求 50 / max_tokens 256。

```bash
# 指定模型 / 服务地址 / 压测强度
mxdeploy bench --model Qwen/Qwen2.5-3B-Instruct --base-url http://127.0.0.1:8001
mxdeploy bench --requests 100 --concurrency 16 --max-tokens 512

# 输出格式与保存报告
mxdeploy bench --format json            # 机器可读
mxdeploy bench --format markdown        # Markdown 表格
mxdeploy bench --output report.md       # 保存到文件（.json / .md）
```

**指标怎么读？**

| 指标 | 大白话 | 什么时候该关注 |
|---|---|---|
| 吞吐 | 单路请求每秒能吐多少字 | 对比不同模型 / 精度 |
| TTFT | 打字聊天时"卡不卡" | 对话应用（在线交互） |
| P95 | 最慢的 5% 请求有多慢 | 服务稳定性 / SLA |
| TPOT | 每个字的生成速度 | 流式输出的流畅度 |
| 成功率 | 有没有请求挂掉 | 服务健康度 |

> ⚠️ **指标口径说明（重要）**
>
> 当前 `bench` 报告的**「吞吐」是单路（per-stream）吞吐**，不是服务端聚合吞吐：它按「总生成量 ÷ 各请求耗时之和」计算，并发 N 时约等于单路生成速度（可用 `1000 / TPOT` 交叉验证）。若要评估服务端聚合吞吐，请结合并发数换算。
>
> 另外，**「tokens」实际统计的是流式返回的字符数**（`len(delta)`），压测 prompt 为中文，因此与真实 token 数存在偏差，跨语言不可直接比较。
>
> 完整实测矩阵见 [BENCHMARK_MATRIX_C500_16G.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/BENCHMARK_MATRIX_C500_16G.md) 与 [BENCHMARK_64G_C500.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/BENCHMARK_64G_C500.md)。

---

## 8. AI 排障 `mxdeploy doctor`

部署或运行出错了？把日志喂给 doctor：

```bash
# 部署日志 / 运行日志都行；不填则从 stdin 读
mxdeploy doctor deploy.log
cat deploy.log | mxdeploy doctor
```

**内置知识库会自动命中已知坑。** 以真实的 `MACA_PATH` 缺失崩溃日志为例：

```
命中 1 条已知问题:

✗ [1] MACA_PATH 未设置导致 vllm/triton 导入崩溃  (ENV-001)
  诊断: vllm/triton 的 metax 后端通过环境变量 MACA_PATH 定位国产 GPU SDK，该变量未设置时
os.path.join 收到 None 直接崩溃。常见场景：非交互式 SSH 会话不加载 .bashrc，导致 export 未生效。
  修复:
    export MACA_PATH=/opt/maca
    export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:$LD_LIBRARY_PATH
    export MACA_CLANG_PATH=/opt/maca/mxgpu_llvm/bin
    # 或直接: source /root/.bashrc （交互式 shell）
  命中上下文: ... __init__     self.libmaca_dirs = libmaca_dirs() TypeError: expected str, bytes or
os.PathLike object, not NoneType ...

✗ 存在 1 条严重问题，需处理后继续
```

命中 **critical** 级别问题时，`doctor` 会以非零码退出，可直接接进 CI。

查看知识库全部规则（当前 14 条，均来自真实环境实测）：

```bash
mxdeploy doctor --list
mxdeploy doctor --list --format json
```

> 💡 遇到新坑并解决了？欢迎按 [CONTRIBUTING.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/CONTRIBUTING.md) 贡献一条知识库规则——这是对本项目最高价值的贡献形式。

---

## 9. 机器可读输出（`--format json`）

**除 `version` 外的八条命令都支持 `--format json`**：`init` / `recommend` / `deploy` / `bench` / `doctor` / `status` / `stop` / `logs`。

约定：

- **stdout 只有纯 JSON**，可直接 `json.loads` 解析
- 进度条、话术、警告等人类可读内容**全部走 stderr**
- 出错时以**非零退出码**结束，便于脚本判断

```bash
# stdout 拿到纯 JSON，进度提示不影响解析
mxdeploy status --format json | jq '.[0].alive'

# CI 里卡点：存在 error 项就失败
mxdeploy init --exit-code

# 排障结果给脚本消费
mxdeploy doctor deploy.log --format json
```

JSON 输出统一走 `mxdeploy/output.py`，绕开 rich 渲染——因为 rich 的 `Console.print` 会按终端宽度折行，把 JSON 结构插进换行符导致解析失败。

---

## 10. 完整实战：从零到报告

```bash
# ① 安装
pip install mxdeploy -i https://pypi.org/simple

# ② 体检（确认 torch 带 +metax，vLLM 带 +maca）
mxdeploy init

# ③ 先算一算参数（只建议，不改配置）
mxdeploy recommend Qwen/Qwen2.5-3B-Instruct

# ④ 部署
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct

# ⑤ 确认服务状态
mxdeploy status

# ⑥ 压测出报告
mxdeploy bench --output report.md

# ⑦ 模拟一个错误日志，交给 doctor
printf 'TypeError: expected str, bytes or os.PathLike object, not NoneType\n' > deploy.log
mxdeploy doctor deploy.log

# ⑧ 收工
mxdeploy stop --all
```

一套流程走完，你就能回答这三个问题：

1. 环境能不能跑？（init）
2. 该用什么参数、跑起来没？（recommend + deploy + status）
3. 跑多快、出问题怎么办？（bench + doctor）

---

## 11. 常见问题 FAQ

**Q1：pip install 报错 "No matching distribution"？**
镜像同步延迟，用官方源：`pip install mxdeploy -i https://pypi.org/simple`

**Q2：init 显示 torch 没有 `+metax` 后缀？**
适配版被覆盖了。检查 `pip list | grep -e torch -e metax -e maca`，从官方软件中心重新安装适配版。**严禁随意 `pip install/upgrade` 核心库。**

**Q3：部署时报 HF 超时？**
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

**Q4：非交互 SSH 里 vLLM 起不来？**
非交互 SSH 不加载 `.bashrc`，需要显式导出：
```bash
export MACA_PATH=/opt/maca
```

**Q5：FP8 模型部署被拦？**
曦云 C500 不支持 FP8，换 FP16 / BF16 / INT8 版本模型。

**Q6：OOM 显存不足？**
`deploy` 会自动降 `--gpu-memory-utilization` 重试；仍不行就减小 `--max-model-len`、换量化模型，或加 `--enforce-eager` 跳过 torch.compile。

**Q7：14B GPTQ 量化模型报 "Detected some but not all shards ... are quantized"？**
这是 vllm_metax 0.17 compile 模式的检查 bug，加 `--enforce-eager` 绕过（16G / 64G 均验证）。

**Q8：GLM 系模型报需要 trust-remote-code？**
加 `--trust-remote-code`。

**Q9：量化版模型 bench 全部失败（ChatTemplateResolutionError）？**
社区量化版 tokenizer 缺 `chat_template`，从官方仓库下载 `tokenizer_config.json` 覆盖本地模型目录同名文件。

**Q10：端口被占用？**
`mxdeploy status` 看是不是有旧服务，`mxdeploy stop --port 8000` 停掉，或换端口 `--port 8001`。

**Q11：Windows 上能跑吗？**
CLI 能跑（`init` / `doctor` / `status` / `stop` / `logs` 可完整体验），`deploy` / `bench` 需要 Linux + 曦云真机。

---

## 12. 想参与开发？

```bash
git clone https://github.com/leo1852098393-blip/mxdeploy
cd mxdeploy
pip install -e ".[dev]"
pytest          # 148 项测试全绿
```

- 提 Bug / 建议：GitHub Issues
- 加知识库规则：看 `mxdeploy/knowledge/rules.py`，格式照着写就行（详见 [CONTRIBUTING.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/CONTRIBUTING.md) 第七节）
- 路线图：[ROADMAP.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/ROADMAP.md)

---

## 13. 学习路线（接下来学什么）

1. ✅ 今天：跟着教程跑完第 10 节，你已经是"会用"级别
2. 📖 想深入：看 `docs/BENCHMARK_MATRIX_C500_16G.md`，理解指标背后的意义
3. 🔧 想动手：跑 `mxdeploy doctor --list` 看知识库，试着给知识库加一条你自己的踩坑规则
4. 🚀 想进阶：看 [ROADMAP.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/ROADMAP.md)，了解 Provider 架构与 Agent 化方向

---

*有问题随时开 Issue，或者直接找我（Leo77）。教程会跟着版本持续更新。*
