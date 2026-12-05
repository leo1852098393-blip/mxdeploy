# mxdeploy

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/leo1852098393-blip/mxdeploy/blob/master/LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyPI](https://img.shields.io/pypi/v/mxdeploy?color=%2334D058&label=pypi%20package)](https://pypi.org/project/mxdeploy/)
[![CI](https://github.com/leo1852098393-blip/mxdeploy/actions/workflows/ci.yml/badge.svg)](https://github.com/leo1852098393-blip/mxdeploy/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/platform-Linux-blue)]()

> 国产 GPU（MetaX 曦云 C500 / MXMACA 生态）一键部署 + 评测 + AI 排障 CLI。
> 一条命令把模型跑起来，出 benchmark 报告，报错自动诊断。

本项目入选**「青年开源专项基金种子计划」基础级项目**（由 CCF 开源发展技术委员会、木兰开源社区、沐曦股份等联合发起）。

📖 **新手教程**：[docs/TUTORIAL.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/TUTORIAL.md) — 从安装到实战，10 分钟上手。

## 它解决什么问题

在国产 GPU 上部署一个开源模型，常见的卡点不是「模型跑不起来」，而是：

- **环境没配好**：非交互 SSH 缺少 `MACA_PATH`，vLLM 直接 import 崩溃（ENV-001）
- **装错依赖**：一句 `pip install torch` 覆盖官方适配版，GPU 彻底不可用（DEP-001）
- **下载连不上**：国内直连 huggingface.co 超时（NET-001）
- **显存踩坑**：FP8 不被支持、KV cache 不够、compile 阶段 OOM（PREC-001 / MEM-001~003）
- **服务收不住**：部署完没有停止/查看手段，只能手工 kill

mxdeploy 把这些真实踩坑沉淀成**可执行的一键流程与知识库**，而不是停在「建议你去看看文档」。

## Features

- **参数推荐**：`recommend` 按实测显存配额推演量化方式 / 显存利用率 / max-model-len / 是否 eager，推理依据全部标注来源（知识库规则 ID 或实测数据），估算值明确标注为估算；**只给建议，不改任何配置**
- **一键部署**：精度检查 → vLLM 配置生成 → 服务拉起 → 健康检查，全程自动化；FP8 等不支持的模型提前拦截；HF 模型自动下载（带实时进度条）
- **环境体检**：秒级检测 mx-smi / torch(+metax) / vLLM(+maca) 适配状态（读包元数据，不加载 torch，15s → 0.38s）
- **服务生命周期**：`status` 查看运行状态、`stop` 优雅停止、`logs` 跟踪日志，部署状态自动持久化
- **性能评测**：流式压测吞吐 / 首 token 延迟 / P95 / TPOT / 显存，输出 table / JSON / Markdown 报告
- **AI 排障**：内置 14 条真实踩坑规则，喂日志即出根因和修复方案，critical 级别自动失败退出
- **机器可读输出**：除 `version` 外所有命令支持 `--format json`，进度提示走 stderr，stdout 只有纯 JSON，便于接入 CI
- **趣味进度反馈**：init / deploy / bench / doctor 全部带进度条 + 各命令专属颜文字话术轮换

## 安装

```bash
pip install mxdeploy
```

要求 Python 3.10+，目标平台为 Linux（模力方舟曦云 C500 实测环境）。

> **旧环境提示**：部分国产算力镜像的 pip 关闭了 build isolation（`no-build-isolation=true`），
> 会使用系统自带的旧版 setuptools（< 61），此时 pip 的 PEP 621 元数据不被识别。
> 本项目已提供 `setup.cfg` 兼容路径，并可用 `pip install --no-build-isolation` 正常安装。

## 快速开始

```bash
# 1. 环境体检 —— 检测 mx-smi / torch(+metax) / vLLM(+maca)
mxdeploy init

# 2. 先看参数建议 —— 按实测显存推演量化 / util / max-model-len（只建议，不改配置）
mxdeploy recommend Qwen/Qwen2.5-7B-Instruct

# 3. 一键部署模型（HF 模型自动下载 + 进度条）
mxdeploy deploy Qwen/Qwen2.5-3B-Instruct

# 4. 查看服务状态
mxdeploy status

# 5. 性能测试，出报告（自动探测已部署模型）
mxdeploy bench

# 6. AI 排障 —— 把报错日志喂给它
mxdeploy doctor deploy.log

# 7. 查看日志 / 停止服务
mxdeploy logs --port 8000
mxdeploy stop --port 8000
```

## 命令一览

| 命令 | 功能 |
|------|------|
| `mxdeploy init` | 环境体检：mx-smi / torch / vLLM / 系统信息（秒级） |
| `mxdeploy recommend <model>` | 参数推荐：按实测显存推演量化 / util / max-model-len / eager（只建议） |
| `mxdeploy deploy <model>` | 一键部署：模型下载 → 精度检查 → 配置生成 → 服务拉起 → 健康检查 |
| `mxdeploy bench` | 性能测试：吞吐 / TTFT / P95 / TPOT / 显存（自动探测模型） |
| `mxdeploy doctor <log>` | AI 排障：规则引擎命中根因 + 修复方案 |
| `mxdeploy doctor --list` | 列出知识库全部规则（含级别与修复方案） |
| `mxdeploy status` | 查看本机由 mxdeploy 拉起的服务状态 |
| `mxdeploy stop` | 停止服务（支持 `--port` / `--model` / `--all`） |
| `mxdeploy logs` | 查看部署服务日志（支持 `--follow` 跟踪） |
| `mxdeploy version` | 版本信息 |

### recommend 示例（16G vGPU 实跑输出）

```console
$ mxdeploy recommend Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4 --gpu-memory-mb 16000 --no-remote
参数推荐 — Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4
实测环境: 未知，显存配额 16000 MB
参数量: 约 14B　KV/token: 168 KB（估算（±50%，未读到 config.json））

⚠ 模型名标注为 INT4，仅按该精度推演；若要换其他精度，需改用对应量化版本的模型
⚠ 未读到 config.json，推荐长度未按模型最大上下文截断；请确认模型支持 2048 
长度，否则按模型上限调小

✓ 推荐配置
┌──────────────────────────┬─────────┬───────────────────────────────────────┐
│ 参数                     │ 推荐值  │ 说明                                  │
├──────────────────────────┼─────────┼───────────────────────────────────────┤
│ 量化                     │ INT4    │ 模型名已标注 INT4，按该精度推演       │
│ --gpu-memory-utilization │ 0.8     │ 不建议超过 0.85（MEM-002）            │
│ --max-model-len          │ 2048    │ KV 预算 451 MB 推算                   │
│ --enforce-eager          │ 是      │ 跳过 torch.compile                    │
│ 满长度并发上限           │ 约 1 条 │ KV 容量信息，非 --max-num-seqs 建议值 │
└──────────────────────────┴─────────┴───────────────────────────────────────┘
```

推演不出可用配置时退出码为 1（与 `stop` / `doctor` 的「无结果即非零」约定一致）。
`--gpu-count` 可做多卡 TP 推演（**未在真机验证**，仅供容量参考）。
完整输出含推理依据与其他精度推演，见 [docs/TUTORIAL.md](docs/TUTORIAL.md)。

## 实测数据（模力方舟曦云 C500 16G vGPU，统一：并发8/请求50/max_tokens 256/util 0.8）

| 模型 | 精度 | 模式 | 吞吐 (t/s) | TTFT (ms) | TPOT (ms) | 成功率 |
|------|------|------|-----------|-----------|-----------|--------|
| Qwen2.5-1.5B | FP16 | compile | **204.75** | 38.15 | 4.77 | 100% |
| DeepSeek-R1-Distill-1.5B | FP16 | compile | **200.55** | 34.54 | 4.93 | 100% |
| Qwen2.5-3B | FP16 | compile | **153.65** | 48.21 | 6.40 | 100% |
| Qwen2.5-7B-GPTQ-Int8 | INT8 | compile | **159.21** | 41.67 | 6.15 | 100% |
| GLM-4-9B-GPTQ-Int4 | INT4 | eager | **90.51** | 45.97 | 10.79 | 100% |
| Qwen2.5-14B-GPTQ-Int4 | INT4 | eager | **46.58** | 1398.79 | 14.05 | 100% |

完整矩阵报告见 [docs/BENCHMARK_MATRIX_C500_16G.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/BENCHMARK_MATRIX_C500_16G.md)。

> ⚠️ **指标口径**：表中「吞吐」为**单路（per-stream）吞吐**，按「总生成量 ÷ 各请求耗时之和」计算，并发 8 时约等于单路生成速度（可用 `1000 / TPOT` 交叉验证，如 1.5B 的 1000/4.77 ≈ 209.6 ≈ 204.75），**不是服务端聚合吞吐**。「tokens」统计的是流式返回的**字符数**（`len(delta)`），压测 prompt 为中文，与真实 token 数存在偏差。跨语言对比请注意。详见 [docs/TUTORIAL.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/TUTORIAL.md) 第 6 节。

### 64G 整卡（模力方舟曦云 C500 64G，PyTorch 可见 63.59 GiB，同参数）

| 模型 | 精度 | 模式 | 吞吐 (t/s) | TTFT (ms) | TPOT (ms) | 成功率 |
|------|------|------|-----------|-----------|-----------|--------|
| Qwen2.5-7B-Instruct | FP16 | compile | **101.78** | 478.56 | 8.17 | 100% |
| GLM-4-9B-chat | FP16 | compile | **79.84** | 54.23 | 12.22 | 100% |
| Qwen2.5-14B-Instruct-GPTQ-Int4 | INT4 | eager | **46.57** | 1408.63 | 14.15 | 100% |

> 关键洞察：14B-INT4 eager 在 64G 整卡 46.57 t/s ≈ 16G vGPU 的 46.58 t/s——同一物理卡计算力，vGPU 分片不影响 eager 吞吐；64G 的优势是能跑 compile 模式和更大模型。
> 完整报告见 [docs/BENCHMARK_64G_C500.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/docs/BENCHMARK_64G_C500.md)。

## 排障知识库

全部规则来自真实部署实测，命中即给出修复方案：

| 规则 | 场景 |
|------|------|
| NET-001 | huggingface.co 超时 → 自动提示 HF_ENDPOINT 镜像 |
| ENV-001 | 非交互 SSH 缺 MACA_PATH → vLLM import 崩溃 |
| DEP-001 | pip 覆盖官方 torch(+metax) 适配版 |
| PREC-001 | 曦云 C500 不支持 FP8 → 提示换 FP16/INT8 |
| MEM-001 | 显存不足 → 给出量化/换卡建议 |
| MEM-002 | util 0.9 + torch.compile autotune OOM → 降 0.8 |
| MEM-003 | KV cache 不足 → 降 max-model-len（实测 14B-INT4 8192→4096） |
| MISC-001 | 新模型架构未适配 → 提示等待软件栈更新或换模型 |
| MISC-002 | vLLM 端口占用 → 提示清理旧进程或换端口 |
| MISC-003 | 模型需 trust-remote-code → 加 `--trust-remote-code` |
| MISC-004 | 量化版缺 chat_template → 从官方仓库补齐 tokenizer |
| MISC-005 | GPTQ fused 层分片精度检查 bug（compile 模式）→ 加 `--enforce-eager` |
| MISC-006 | MACA_CLANG_PATH 须指向含 mxcc 的目录（非 clangd 文件） |
| MISC-007 | 外部 supervisorctl stop 致服务 STOPPED 不自愈 → supervisord 托管 |
| ... | 更多规则见 `mxdeploy doctor --list` |

## 项目结构

```
mxdeploy/
├── cli.py              # 命令入口（init/recommend/deploy/bench/doctor/status/stop/logs）
├── output.py           # 机器可读输出（JSON 绕开 rich 渲染，保证 stdout 纯净）
├── service.py          # 服务生命周期管理（status/stop/logs）
├── tips.py             # 各命令专属颜文字话术池
├── envcheck/           # 环境体检：mx-smi / torch / vLLM / 系统信息
├── deploy/             # 部署：精度检查、配置生成、模型下载、服务拉起
│   ├── planner.py      # 参数推荐引擎（显存预算推演，常数均标注来源）
│   ├── recommend.py    # recommend 命令（只建议，不改配置）
│   └── state.py        # 部署状态持久化（~/.mxdeploy/state.json）
├── bench/              # 压测：吞吐 / TTFT / P95 / TPOT / 显存
├── doctor/             # 排障：规则匹配 + 修复建议
└── knowledge/          # 排障知识库（14 条规则，均来自真实环境实测）
```

## 兼容性

- **平台**：Linux（模力方舟曦云 C500 实例实测）
- **Python**：3.10+
- **依赖**：沐曦适配版 `torch`（+metax）、`vllm`（+maca）——切勿用 pip 覆盖官方适配版
- **注意**：非交互 SSH 环境需显式 `export MACA_PATH=/opt/maca`

## 开发

```bash
git clone https://github.com/leo1852098393-blip/mxdeploy
cd mxdeploy
pip install -e ".[dev]"
pytest        # 190 tests
```

贡献指南见 [CONTRIBUTING.md](CONTRIBUTING.md)，行为准则见 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)，
安全问题上报见 [SECURITY.md](SECURITY.md)。路线图见 [docs/ROADMAP.md](docs/ROADMAP.md)。

## License

[Apache-2.0](https://github.com/leo1852098393-blip/mxdeploy/blob/master/LICENSE)
