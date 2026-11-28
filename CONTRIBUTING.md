# 贡献指南（CONTRIBUTING）

感谢你关注 **mxdeploy**！

mxdeploy 是一个面向国产 GPU（MetaX 曦云 C500 / MXMACA）的开源命令行工具，提供
**一键部署 + 性能评测 + AI 智能排障 + 环境体检** 四项能力，帮助使用者把
"模型跑在国产卡上" 这件事从几天缩短到几十分钟。

本项目已进入 **青年开源专项基金种子计划（基础级）**，由 CCF 开源发展技术委员会、
木兰开源社区与沐曦股份共同推进。我们非常欢迎来自国产算力平台、高校实验室和
一线运维同学的贡献——尤其是**来自真实国产 GPU 环境的排障经验**，它们会直接
进入 mxdeploy 的知识库，成为工具的一部分。

---

## 一、项目简介

| 项目 | 说明 |
| --- | --- |
| 仓库地址 | <https://github.com/leo1852098393-blip/mxdeploy> |
| 默认分支 | `master` |
| 许可证 | Apache-2.0 |
| 主要语言 | Python（要求 Python >= 3.10） |
| 运行环境 | Linux（Ubuntu 20.04 + Python 3.10）为生产目标；Windows / macOS 可用于开发与自测 |

主要子模块：

- `mxdeploy/deploy/` —— 模型下载与部署（vLLM 拉起、精度拦截、显存预估等）
- `mxdeploy/bench/` —— 吞吐 / 延迟评测
- `mxdeploy/doctor/` —— 基于知识库的 AI 智能排障
- `mxdeploy/envcheck/` —— 运行环境体检
- `mxdeploy/knowledge/rules.py` —— 排障知识库规则（**社区贡献的主要入口**）

---

## 二、参与方式

你可以通过以下几种方式参与，难度从低到高：

1. **提 Issue**：使用缺陷报告 / 功能建议模板，描述你在国产 GPU 上的问题与期望。
2. **完善文档**：修正 `docs/`、README 中的错误，补充使用示例。
3. **补充测试**：为现有功能补充边界场景的用例。
4. **贡献知识库规则**（**最高价值**）：把你在真实国产 GPU 环境里踩过的坑整理成排障规则。
5. **提交代码**：新功能、缺陷修复、CI 改进。

---

## 三、开发环境准备

```bash
# 1. Fork 并克隆仓库（若你已 fork，把 <你的用户名> 换成你的账号）
git clone https://github.com/<你的用户名>/mxdeploy.git
cd mxdeploy

# 2. 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. 安装项目与开发依赖（可编辑模式）
pip install -e ".[dev]"

# 4. 运行测试
pytest
```

说明：

- 提交 PR 前请确保 `pytest` 全部通过（CI 会在 Python 3.10 / 3.11 / 3.12 / 3.13 上分别执行）。
- mxdeploy 本身**不依赖** torch / vllm，安装 mxdeploy 不会影响你本机已有的 CUDA / MACA 环境；
  只有真正执行 `mxdeploy deploy` 时才会用到目标机器上的 vLLM。
- 代码风格由 `ruff` 统一管理：

  ```bash
  pip install ruff
  ruff check .
  ruff format .
  ```

  目前 CI 中的 ruff 检查为**非阻塞**（历史代码存在少量格式告警），但请在提交前自行格式化，
  让代码风格保持一致。

---

## 四、分支与提交规范

### 分支命名

从 `master` 切出独立分支，命名使用以下前缀：

| 前缀 | 用途 | 示例 |
| --- | --- | --- |
| `feature/` | 新功能 | `feature/support-qwen3` |
| `fix/` | 缺陷修复 | `fix/kb-rule-misc-008` |
| `docs/` | 文档更新 | `docs/update-tutorial` |
| `test/` | 测试补充 | `test/add-bench-cases` |

不要直接向 `master` 推送提交，所有改动请走 Pull Request。

### 提交信息

推荐使用 [Conventional Commits](https://www.conventionalcommits.org/zh-hans/) 规范：

```
<type>(<scope>): <简短描述>

<body>
```

- `type`：`feat` / `fix` / `docs` / `test` / `ci` / `refactor` / `chore`
- `scope`：模块名，如 `deploy` / `bench` / `doctor` / `envcheck` / `knowledge` / `cli`
- 示例：
  - `feat(doctor): 新增 MACA_PATH 未设置排障规则`
  - `fix(deploy): 修正 16G 显存下 FP8 拦截判断`
  - `docs(tutorial): 补充 Qwen2.5-7B 部署示例`
  - `test(knowledge): 为规则 MISC-006 补充回归用例`

---

## 五、代码规范

1. **类型注解**：新增/修改的函数请补齐参数与返回值类型注解，参考现有代码中
   `from __future__ import annotations` + `typing.Optional` 的写法。
2. **中文注释与 docstring**：本仓库的注释与 docstring 一律使用**简体中文**，
   说明"为什么这么做"，避免逐行翻译代码。
3. **风格工具**：提交前执行 `ruff format .` 与 `ruff check .`。
4. **CLI 改动**：新增命令行参数时，同步更新 `--help` 文案、README 与 `docs/` 中的对应章节，
   并保证在 Windows / macOS 下也能正常 import（国产 GPU 相关逻辑要做平台判断，不要在导入期直接报错）。
5. **不要引入强依赖**：新增运行时依赖请先在 Issue 中讨论，避免让安装变重。
6. **日志输出**：面向用户的输出一律走 `rich`（`Console`），保持表格与颜色风格统一；
   调试信息请使用 `logging`，不要用 `print` 混进业务流程。

---

## 六、提交 PR 流程

1. **Fork 仓库**到你的账号。
2. **克隆你的 Fork**并切出功能分支（见第四节分支命名）。
3. **提交代码**：保持每个提交聚焦一件事，提交信息遵循 Conventional Commits。
4. **同步上游**：提交 PR 前执行 `git fetch upstream && git rebase upstream/master`（或 merge），
   保持历史整洁、减少冲突。
5. **本地自测**：至少执行 `pytest`；若改动影响 CLI 输出，请手动跑一遍相关命令。
6. **填写 PR 模板**：使用 [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md)，
   填清变更说明、关联 Issue、变更类型、测试情况与兼容性。
7. **关联 Issue**：在 PR 描述中写 `Closes #编号`，对应 Issue 会在合并后自动关闭。
8. **等待评审**：维护者会 review 并可能提出修改意见，回复评论并推送新的提交即可。
   CI（测试 / 构建 / lint）全绿后即可合并。

---

## 七、知识库规则贡献流程（**核心贡献路径**）

mxdeploy 的排障能力来自 `mxdeploy/knowledge/rules.py` 中的知识库规则。
一条高质量的规则往往比一个新命令更有价值——它能让后来者在**几分钟内**定位到问题。
你不需要读懂整个项目，只要会复现问题、会写日志，就可以贡献规则。

### 7.1 规则的基本结构

规则定义在 `mxdeploy/knowledge/rules.py` 的 `KNOWLEDGE_BASE` 列表中，每条规则是一个
`KnowledgeEntry`：

```python
KnowledgeEntry(
    id="MISC-006",                      # 规则唯一 ID
    title="mxcc 缺失导致 kernel 编译失败",  # 简短标题
    severity=SEVERITY_CRITICAL,          # critical / warning / info
    patterns=[r"mxcc not found"],        # 正则模式，命中任一即触发
    diagnosis="mxcc 不在 PATH 中，...",    # 问题定位
    fix="export MACA_PATH=/opt/...",     # 修复建议
    evidence="国产算力平台 16G C500 实测：...",  # 证据来源（必填）
)
```

### 7.2 提交流程

1. **确认真实性**：规则必须来自**真实国产 GPU 环境**的日志或复现记录，
   不能凭想象编写。请在 `evidence` 字段中写明来源，例如：
   `国产算力平台 16G C500 实测（2026-08-07）：非交互 SSH 执行 import vllm 崩溃于 triton/backends/metax/driver.py:30`。
   官方文档明确的信息也可以写明出处，例如 `官方文档明确：C500 暂不支持 FP8`。
2. **编辑 `mxdeploy/knowledge/rules.py`**：在 `KNOWLEDGE_BASE` 中新增一条 `KnowledgeEntry`。
   - `id` 沿用现有前缀习惯：`ENV-`（环境变量）、`NET-`（网络）、`PREC-`（精度）、
     `DEP-`（依赖）、`MEM-`（显存）、`MISC-`（其它）；编号顺延，不要复用已下线的 ID。
   - `patterns` 使用正则，务必覆盖同一条错误的多种写法（大小写、路径差异）。
3. **补充测试**：在 `tests/` 下新增对应测试文件，命名参考现有约定
   `tests/test_kb_<规则ID>.py`（例如 `tests/test_kb_MISC_006.py`），至少覆盖三件事：
   - 规则存在：`get_by_id("MISC-006")` 返回非 `None`；
   - 规则命中：真实日志片段能被 `entry.match(sample)` 命中；
   - 排障输出正确：`diagnose(sample)` 的结果中包含该规则。
4. **本地验证**：

   ```bash
   pytest tests/test_kb_MISC_006.py -q
   pytest -q
   ```

5. **提交 PR**：在 PR 描述中说明这条规则对应的**真实报错原文**与**修复动作**，
   维护者会重点核验 `evidence` 与样例日志。

### 7.3 规则质量要求

- `diagnosis` 要说清"问题出在哪"，`fix` 要给出**可直接复制执行**的命令或配置。
- `patterns` 不要过于宽泛，避免误报（例如把 `error` 作为模式会命中几乎所有日志）。
- 规则应尽量给出**环境信息**（GPU 型号、显存、驱动版本），便于排障时判断适用范围。

---

## 八、测试要求

- 新增功能必须配套测试；缺陷修复必须附带能复现该缺陷的回归测试。
- 测试放在 `tests/` 目录，使用标准 `pytest`，不引入额外的测试框架。
- 测试命名参考现有风格：模块级 `tests/test_<模块>.py`，知识库规则 `tests/test_kb_<ID>.py`。
- 测试应尽量**不依赖真实 GPU**：涉及硬件的逻辑请通过 mock / 参数化隔离，
  保证 CI（纯 CPU 环境）也能跑通。
- 提交前必须执行 `pytest -q` 且全部通过。

---

## 九、文档要求

- 文档与代码同源修改：新增命令行参数、配置字段、输出格式时，同步更新
  `README.md`、`docs/` 中的相关章节。
- 文档使用简体中文；命令、参数名、模型名保持英文原文。
- 示例中的输出请粘贴**真实运行结果**，不要手写臆测的输出。
- 教程类内容请写清楚前置条件（GPU 型号、显存、驱动版本、模型名称）。

---

## 十、安全问题请不要提 Issue

如果你在 mxdeploy 中发现了安全漏洞（命令注入、路径穿越、不安全的临时文件处理等），
**请不要公开提交 Issue 或 PR**。请按 [SECURITY.md](SECURITY.md) 中的流程私下报告给维护者，
以便在修复发布后再公开披露。

---

## 十一、行为准则

参与本项目即表示你同意遵守[行为准则（CODE_OF_CONDUCT.md）](CODE_OF_CONDUCT.md)。
维护者有权也有责任对违反行为准则的行为采取必要且适当的措施。

---

## 十二、许可协议

mxdeploy 采用 **Apache License 2.0** 许可证（见仓库根目录 [LICENSE](LICENSE)）。

你提交的任何贡献（包括 Issue、PR、文档、代码与知识库规则），即表示：

- 你同意将你的贡献以 **Apache-2.0** 协议授权给本项目；
- 你确认贡献的内容是你原创的，或已获得必要授权；
- 你同意本项目可将该贡献以 **CLA（Contributor License Agreement）** 的方式记录与托管。

除非另有说明，你的贡献将与本项目现有代码以相同的 Apache-2.0 协议发布。

---

再次感谢你的贡献！如果你在贡献过程中遇到问题，欢迎在 Issue 中 @ 维护者。
