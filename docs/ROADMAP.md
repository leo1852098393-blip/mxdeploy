# Roadmap

> mxdeploy 的演进路线：从「沐曦专属部署工具」走向「国产 GPU 零接触运维平台」。
> 里程碑与版本规划会随社区反馈和实测数据动态调整。

## 现状（v0.4.0，2026-11）

- ✅ init / deploy / bench / doctor 四命令闭环 + status / stop / logs 服务生命周期管理
- ✅ 沐曦曦云 C500 真实环境验证（Qwen2.5-1.5B ~ 14B-INT4，实测矩阵见 docs/）
- ✅ Apache-2.0 开源，GitHub + PyPI 双渠道分发，CI 与发布流水线打通
- ✅ 入选「青年开源专项基金种子计划」基础级项目
- ✅ 机器可读输出标准化（`--format json`，stdout 纯 JSON，进度走 stderr）
- ⚠️ 局限：仅支持沐曦 + vLLM，单机单卡，知识库靠手工积累

## 升级方向

### 1. 多平台适配（Provider 架构）— 最高优先

从「沐曦硬编码」重构为 Provider 插件化：一套 CLI，通吃国产 GPU。

- [ ] 定义 Provider 接口（环境检测 / 精度检查 / 引擎拉起 / 显存查询）
- [ ] 沐曦重构为首个 Provider（回归验证）
- [ ] 昇腾 CANN Provider（Atlas 实测）
- [ ] 寒武纪 MLU / 海光 DCU Provider（社区共建）

### 2. Agent 化（零接触运维闭环）

mxdeploy 命令作为 Agent 工具被编排：部署 → 评测 → 排障 → 自动修复的全自动闭环。

- [x] deploy / bench / doctor 输出标准化（稳定 JSON + 退出码语义）
- [ ] 作为 AgentTeams / MCP 工具接入
- [ ] Manager 编排：异常自动触发 doctor → 自动修复 → 重新部署

### 3. doctor 进化（排障智能）

- [ ] 规则库 → RAG 知识库（自动沉淀社区报错与修复方案）
- [ ] 自动修复（诊断后直接执行修复命令，支持 dry-run）
- [ ] 参数自动推荐（按模型 + 显存自动推荐 TP / 量化 / 并发数）

### 4. 引擎与模型扩展

- [ ] SGLang 引擎支持
- [ ] INT8 / INT4 / AWQ 量化支持
- [ ] 实测矩阵扩展：DeepSeek / GLM / Qwen 全系
- [ ] 多卡张量并行（TP）/ 流水线并行（PP）

### 5. 企业化

- [ ] YAML 配置驱动部署（可复现、可审计）
- [ ] 定时巡检 + 告警（cron + webhook）
- [ ] 部署审计日志

## 版本规划

| 版本 | 内容 | 状态 |
|------|------|------|
| v0.2.x | 参数透传、OOM 降级、精度拦截、进度反馈 | ✅ 已发布 |
| v0.3.x | 知识库扩充至 14 条规则 | ✅ 已发布 |
| v0.4.0 | 工程化与社区基建：服务生命周期管理、JSON 输出契约、打包兼容、CI 与发布流水线 | ✅ 当前版本 |
| v0.5.0 | Provider 架构抽象（沐曦首个 Provider）+ 昇腾 CANN 适配 | 规划中 |
| v0.6.0 | doctor 自动修复 + YAML 配置驱动部署 | 规划中 |
| v1.0.0 | SGLang 引擎、多卡 TP/PP、定时巡检告警 | 规划中 |

## 参与

欢迎任何形式的贡献：Provider 适配、知识库规则、实测数据、文档。

- 提 Issue / PR：[GitHub](https://github.com/leo1852098393-blip/mxdeploy)
- 贡献指南：[CONTRIBUTING.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/CONTRIBUTING.md)
- 讨论方向：在 Issue 中带 `[roadmap]` 标签

> **知识库规则贡献**：最欢迎的贡献形式。每条规则须来自真实国产 GPU 环境日志，
> 需填写 `evidence` 字段说明实测来源，并配套 `tests/test_kb_<规则ID>.py` 用例。
> 详见 [CONTRIBUTING.md](https://github.com/leo1852098393-blip/mxdeploy/blob/master/CONTRIBUTING.md)。
