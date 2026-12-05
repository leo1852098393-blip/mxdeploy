# Changelog

## 未发布（Unreleased）

- **新增 `mxdeploy recommend` 参数推荐**：按实测显存配额推演量化方式 / 显存利用率 / max-model-len / 是否 eager。KV cache 优先读模型 `config.json` 精确计算（`2 × layers × kv_heads × head_dim × 2`），读不到则回退估算并明确标注误差范围。**只给建议，不改任何配置、不启动服务**；每条推理依据都标注来源（知识库规则 ID 或「估算」），推演不出可用配置时退出码为 1
- **推荐引擎内置知识库回归防线**：MEM-002（util 0.8 安全、0.9 触发 autotune OOM）、MEM-003（16G 上 14B-INT4 需降到 4096）、MISC-005（GPTQ-Int4 必须 eager）、PREC-001（FP8 不支持）均已固化为测试断言，推荐结果不会超出实测验证过的范围
- **修复 build_config 写死 13.5GB 的显存预检**：改为按实测显存配额 × util 动态推算（口径与 recommend 一致），未检测到显存时才退回 16G 经验值；64G 整卡不再误报「超出 16G 实例承载」
- **修复已量化模型被推荐 FP16 的错误**：模型名带 `GPTQ-Int4` / `AWQ` 等后缀时，权重精度固定，推荐引擎只按该精度推演并提示「换精度需换模型版本」
- **deploy / stop / logs 补齐 `--format json`**：兑现 README 的机器可读输出承诺；`stop` 输出 `{model, port, pid, stopped, forced, reason}` 列表，`logs` 输出 `{model, port, logfile, lines}`，错误路径统一 `{"error": ...}`；`--format json` 与 `--follow` 互斥
- **修复 `--force` 在 Linux 不强制**：`stop` 改用 `SIGKILL`（原先只有 `SIGTERM`）
- **修复 `doctor --format json` 退出码恒为 0**：JSON 分支提前 return 跳过了非零退出逻辑，现与表格模式语义一致（命中 critical 即非零）
- **修复 CI 纯 CPU 环境因缺 torch 而失败**：测试不再依赖本机安装 torch，改为强制走包元数据慢路径 + `sys.modules` 注入假 torch；项目 CI 首次全绿
- **依赖升级**：`actions/checkout` 4 → 7、`actions/setup-python` 5 → 7
- **文档**：`docs/TUTORIAL.md` 全文重写对齐真实 CLI（原文档有 5 处命令根本不存在），新增 recommend 章节；README 补充 bench 指标口径说明（吞吐为单流 per-stream、tokens 实为字符数）与 recommend 示例；示例输出均取自真实运行
- **recommend 补「满长度并发上限」**：按 KV 预算 ÷ 单条跑满上下文的 KV 占用给出容量信息，并在输出中明确说明**不是** `--max-num-seqs` 的建议值（vLLM 会自动调度与抢占，硬设上限反而压吞吐）
- **recommend 补多卡 TP 推演**：单卡装不下时按显存分片给出最小 TP 档位（1/2/4/8），新增 `--gpu-count`；结果恒带 `verified: false` 与「未在真机验证」警告——vllm_metax 0.17 + MACA 3.5.3 的多卡支持性在知识库中无记录，落地前必须实测
- 204 项测试全绿（recommend 累计新增 56 项：42 项预算推演与知识库回归 + 14 项并发上限与 TP）

## 0.4.0 (2026-11-28) — 工程化与社区基建（入选青年开源专项基金种子计划基础级）

- **入选青年开源专项基金种子计划基础级项目**：本版本面向开源社区评审口径（技术价值 / 项目可行性 / 开源影响力 / 社区潜力 / 生态贡献）做系统性升级
- **服务生命周期管理**：新增 `mxdeploy status` / `stop` / `logs` 三个命令，部署状态自动持久化到 `~/.mxdeploy/state.json`（按端口索引，进程退出自动清理陈旧记录）
- **doctor --list**：新增 `--list` 选项，列出知识库全部规则（此前 README 已提及但未实现），支持 `--format json`
- **修复 --format json 输出被破坏**：rich 的 Console.print 会按终端宽度对文本换行，导致 JSON 结构损坏（CI / 脚本解析直接失败）。新增 `mxdeploy/output.py`，所有 JSON 输出绕开 rich 渲染
- **进度提示改走 stderr**：init / bench / doctor 的进度话术不再污染 stdout，`--format json` 时 stdout 只有纯 JSON
- **修复 Windows 进程探测致命缺陷**：Windows 上 `os.kill(pid, 0)` 会直接 TerminateProcess 目标进程（并非 POSIX 的探测语义），改为 ctypes 读取退出码，不再误杀被检查的进程
- **打包兼容旧版 setuptools**：新增 `setup.cfg` + `setup.py`。部分国产算力镜像 pip 关闭 build isolation，使用系统自带 setuptools（< 61）时，PEP 621 `[project]` 不被识别，会构建出 `UNKNOWN-0.0.0` 空 wheel；现两条路径均可正确安装
- **修复 pytest 无法收集测试**：pyproject.toml 增加 `pythonpath = ["."]`，源码树可直接 `pytest`，无需先 pip install
- **CI 与发布流水线**：新增 GitHub Actions（Python 3.10-3.13 测试矩阵、ruff lint、`python -m build` + 安装冒烟校验），tag 触发 Trusted Publishing 发布 PyPI 并自动创建 GitHub Release
- **社区基建**：新增 CONTRIBUTING.md（含知识库规则贡献流程）、CODE_OF_CONDUCT.md、SECURITY.md、issue/PR 模板、dependabot 配置
- **README 重写**：补充入选信息、问题场景、命令总览、项目结构、可复现安装说明
- **版本号单一来源**：pyproject.toml / setup.cfg / `mxdeploy.__version__` 三处一致，由 tests/test_packaging.py 保证
- 137 项测试全绿（新增 45 项：服务状态、CLI 契约、打包元数据一致性）

## 0.2.3 (2026-08-14) — 知识库 +2 规则（14 条）

- **新规则 MISC-006**：MACA_CLANG_PATH 必须指向含 mxcc 的目录（而非 clangd 文件），vllm_metax 会追加 /mxcc 查找编译器（16G 实例实测：指向文件启动失败，改目录后正常）
- **新规则 MISC-007**：外部 supervisorctl stop 导致 vllm 服务 STOPPED 不自愈（游离进程启动会被平台监管层周期性 SIGTERM，autorestart 不拉起显式停止的进程；处置：supervisord 托管 + 检测 STOPPED 自动 start）
- **知识库沉淀管线**：配套 _kb_ingest.py（候选 JSON → 校验去重 → 自动入库 → 自动生成测试），支持 Agent 诊断经验自动沉淀
- 92 项测试全绿（新增 6 项规则命中用例）

## 0.2.2 (2026-08-14) — 全命令进度反馈 + 模型自动下载 + init 提速 40×

- **deploy 启动阶段进度条**：服务拉起后实时显示启动阶段（下载模型 → 加载权重 → 分配 KV Cache → 编译 → 初始化引擎 → HTTP 服务）+ 已用时 + 剩余超时倒计时；阶段从 vLLM 日志实时解析
- **deploy 模型自动下载**：HF 模型名直接部署（无需手动预热），下载进度条实时平滑推进（百分比 + 进度条 + 字节量 + 话术轮换，0.8s 刷新）；连接中断自动重试 3 次
- **端口占用保护**：部署前检测端口占用直接拦截；就绪后校验模型身份，防止被旧服务误判
- **init 提速 40×（15s → 0.38s）**：显存检测改解析 mx-smi Vram Quota（vGPU 配额）；torch 版本改读包元数据（importlib.metadata），不再 import torch（仅 fallback）
- **init/doctor/bench 进度条**：全部带轮换话术进度条（完成自动消失）；非终端退化为文字保底
- **各命令专属话术池**：init 体检 / deploy 部署 / bench 压测 / doctor 排障 / 下载 各 10~14 条颜文字话术（不用 emoji，GBK 安全），等待时每 2 秒轮换
- **下载进度布局固定**：百分比/进度条/字节量固定在前，话术放末尾（不影响进度条位置），终端 \r 原地刷新
- 86 项测试全绿（新增 33 项进度/下载/端口用例）

## 0.2.1 (2026-08-08) — 64G 整卡实测 + MISC-005

- **新规则 MISC-005**：GPTQ fused 层分片精度检查 bug（vllm_metax 0.17 compile 模式），提示 `--enforce-eager` 绕过（16G/64G 均验证）
- **64G 整卡实测报告**：docs/BENCHMARK_64G_C500.md（7B FP16 101.78 t/s / GLM-9B FP16 79.84 t/s / 14B-INT4 46.57 t/s）
- **README 更新**：新增 64G 实测小节 + 知识库表补齐/修正规则 ID
- **脚本归档**：64G 测试脚本归入 scripts/64g/
- 53 项测试全绿

## 0.2.0 (2026-08-07) — v0.2 里程碑

- **deploy 参数透传**：新增 --enforce-eager / --trust-remote-code / --quantization / --extra-args（14B/GLM 等特殊模型一键部署）
- **init 显存检测修正**：改用 PyTorch 可见显存（vGPU 实例实际配额，16G 实例不再误报物理 64G）
- **默认显存利用率 0.9 → 0.8**：规避 torch.compile autotune OOM（MEM-002）
- **OOM 自动降级重试**：部署遇显存不足自动降 util 重试（最多 3 次）
- **量化自动识别完善**：GPTQ-Int4 模型自动加 --quantization gptq
- **bench fallback**：chat 接口失败自动切换 completions 接口
- **文本去公司名**：MetaX/沐曦/模力方舟 → 中性表述（软著合规）
- 52 项测试全绿

## 0.1.3 (2026-08-07)

- 新增知识库规则：MISC-003（trust-remote-code）、MISC-004（chat_template 缺失）、MEM-003（KV cache 不足）
- 实测矩阵扩展至 6 模型：新增 GLM-4-9B-GPTQ-Int4（90.51 t/s）、Qwen2.5-14B-GPTQ-Int4（46.58 t/s）
- 44 项测试全绿

## 0.1.2 (2026-08-07)

- 新增知识库规则 MEM-002：vLLM 启动 OOM（torch.compile autotune 显存不足）→ 降 gpu-memory-utilization 至 0.8
- 多模型实测矩阵：Qwen2.5-1.5B / DeepSeek-R1-Distill-1.5B / Qwen2.5-3B / Qwen2.5-7B-GPTQ-Int8（docs/BENCHMARK_MATRIX_C500_16G.md）
- 41 项测试全绿

## 0.1.1 (2026-08-07)

- 修复 README 相对链接（PyPI 渲染失效）→ 改为 GitHub 绝对链接

## 0.1.0 (2026-08-07) — 首个开源版本

- **init**：环境体检 — mx-smi / torch(+metax) / vLLM(+maca) / 系统信息检测，table/json 输出
- **deploy**：一键部署 — 精度检查（FP8 拦截）、vLLM 配置生成、服务拉起、健康检查、推理验证
- **bench**：性能测试 — 流式压测吞吐 / TTFT / P95 / TPOT / 显存，table/json/markdown 输出
- **doctor**：AI 排障 — 内置 8+ 条真实踩坑规则（NET-001 / ENV-001 / PIP-001 / FP8-001 / OOM-001 等），支持 LLM 分析
- 40 项单元测试全绿
- 实测：Qwen2.5-3B-Instruct @ 曦云 C500 16G vGPU，吞吐 160.99 tokens/s
