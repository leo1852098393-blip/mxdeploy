# Changelog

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
