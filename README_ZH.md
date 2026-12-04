<div align="center">

<img src="assets/banner.svg" alt="HerbAgent Banner" width="100%"/>

<br/><br/>

[![CI](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache%202.0-0f766e.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE%20Streaming-009688.svg)](https://fastapi.tiangolo.com/)
[![MCP](https://img.shields.io/badge/MCP-2024--11--05%20Ready-4338ca.svg)](docs/tools_and_mcp.md)

[English](README.md) | **简体中文**

*面向多靶点网络药理学与天然产物作用机制发现的开源 **多智能体科研助手（AI Co-Scientist）***
<br/>
*输入任意复方、单味药材或活性成分，**HerbAgent** 通过“生成—辩论—演化”闭环输出可验证的四跳因果假设——**`药物 → 活性成分 → 靶点 → 疾病`**，并附带图谱证据链、生信富集与文献佐证。*

[快速开始](#-快速开始) · [界面预览](#-web-studio-预览) · [系统架构](#-系统架构) · [MCP 接入](#-原生-mcp-server-接入) · [基准评测](#-基准评测) · [路线图](#-路线图)

</div>

---

## ✨ 核心亮点

多成分天然产物与复方药物通过“**多成分 → 多靶点 → 多通路**”协同发挥作用，传统单靶点药物发现范式难以刻画其系统机制；而直接调用纯大模型容易产生幻觉（测试集上纯 LLM 的完整图谱可验证率仅 **4.1%**）。

**HerbAgent** 采用 **7 个专职智能体围绕共享黑板协作** 的架构，集成 **17 个领域科研工具** 与 **94,951 条边的内存级知识图谱**（零数据库依赖，开箱即用）：

- **7 智能体“生成—辩论—演化”闭环**：规划（Planner）、相似度（Similarity）、生成（Generation）、排名（Ranking）、反思（Reflection）、演化（Evolution）、元评审（Meta-Review）协同工作，经多源核验与定向变异迭代优化假设（最多 2 轮）。
- **17 个科研级工具**：
  - **知识图谱（9 个）**：多语言实体链接、方剂组成与君臣佐使、多跳束搜索（Beam Search）、逐跳关系核验；
  - **生物信息学（6 个）**：KEGG/GO 通路富集（Python/R 双后端）、STRING v12 PPI 互作网络、UniProt 靶点注释、PubChem 类药性（ADMET）、CACTVS 指纹结构相似性迁移（SEA）、AlphaFold 蛋白结构查询；
  - **学术文献（2 个）**：Europe PMC 标题/摘要共现检索与 PubMed 检索，内置限速与 SQLite 本地缓存。
- **未收录药物零样本泛化**：针对图谱未收录的方剂自动拆解组成并按君臣佐使加权；针对未收录药材/成分推断活性物质并通过 **PubChem 指纹 Tanimoto ≥ 0.85** 进行靶点迁移。
- **原生 MCP（Model Context Protocol）支持**：执行 `herbagent mcp` 即可将 17 个药理科研工具与多智能体推理引擎无缝接入 **Claude Desktop、Cursor、OpenCode** 等主流 AI Agent 宿主。
- **多模型兼容与自适应思考路由**：支持 **DeepSeek / OpenAI / Qwen / OpenRouter / vLLM / Ollama** 等所有 OpenAI 兼容接口，按任务难度自动路由 **快思考 / 标准 / 慢思考** 模式，兼顾推理深度与单次成本（平均仅 **$0.0137 / 药**）。
- **Agent 算法与自进化 RLVR 体系（v0.5 · 详见 [算法设计文档](docs/agent_algorithms.md)）**：
  - **测试时算力扩展（`algorithms/mcts_planner.py`）**：基于步级过程奖励模型（PRM）与 AlphaZero PUCT 策略的预算可控 MCTS 规划器，支持 $N \in [16, 256]$ 模拟预算下的测试时扩展；
  - **可验证奖励模型与 DPO/GRPO 轨迹蒸馏（`rl/reward.py`、`rl/trajectory.py`）**：无裁判偏置的多目标可验证奖励函数（RLVR），自动计算 GRPO 组内相对优势，并将反思/演化轨迹一键导出为 TRL / verl 兼容的 DPO 偏好对数据集；
  - **上下文多臂老虎机算力路由（`rl/bandit_router.py`）**：基于 Disjoint LinUCB 在线学习不同难度查询的最优思考模式（`fast / standard / slow`），在 300 步基准仿真中达到 Oracle 最优收益的 **97.6%**；
  - **严格统计评测与上下文治理（`evals/harness.py`、`engine/context.py`）**：实现无偏 `Pass@k`、ECE/Brier 校准误差、配对置换显著性检验、6 类故障自动归因，以及优先级截断的 `ContextBudgeter` 与并发工具执行器 `ParallelToolExecutor`。
- **双向计算发现引擎（v0.4 · 无需 API Key 毫秒级运行）**：
  - **反向疾病药物重定位（`algorithms/repurposing.py`）**：输入任意疾病（如糖尿病、哮喘、阿尔茨海默病），基于超几何靶点富集（BH FDR 校正）与多成分汇聚度在毫秒内筛选全库 504 味药材与 14,315 活性成分，输出机制桥接通路；
  - **配伍网络协同分析（`algorithms/combination_synergy.py`）**：实现 Menche–Cheng 经典网络分离度算法 $s_{AB} = \langle d_{AB} \rangle - (\langle d_{AA}\rangle + \langle d_{BB}\rangle)/2$，在人类 PPI 网络上量化任意药对的互补协同与靶点重叠机制；
  - 已全面接入 Web Studio 独立「重定位与协同」实验室、REST API、CLI（`herbagent repurpose` / `herbagent synergy`）与 **20 个原生 MCP 工具**。
- **算法与工程核心创新（v0.3）**：
  - **Dempster–Shafer 多源信念融合（`algorithms/belief_fusion.py`）**：将知识图谱证据等级、文献共现、KEGG 富集、STRING PPI 中心性与审稿结论统一映射为 `(belief, disbelief, uncertainty)` 质量函数并按 Dempster 规则融合，显式量化模态冲突系数 $K$ 与认知不确定度。
  - **Bradley–Terry MLE + RRF + 子模 MMR 排序（`algorithms/tournament.py`）**：通过 MM 迭代将锦标赛排序转化为潜在 Elo 强度，使用尺度不变的倒数排名融合（RRF）聚合多路排序，并以子模最大边际相关性（MMR）替代启发式截断，避免输出坍缩至少数高频成分。
  - **多成分网络协同拓扑评分（`algorithms/network_synergy.py`）**：在药物专属三部异构子图（成分→靶点→疾病）上计算 **Personalized PageRank（PPR）** 与香农熵加权的 **多成分协同指数（MCSI）**。
  - **确定性证据审计与内联引用绑定（`algorithms/grounding.py`）**：自动核验每条生成解释的实体覆盖率与 PMID 真实性，拦截幻觉文献编号并自动绑定 `[KG:...]` / `[PMID:...]` / `[KEGG:...]` 可追溯标签。
  - **生产级可观测架构（`engine/`）**：DAG 阶段级容错遥测（`ExecutionReport`）、滑动故障熔断器（`CircuitBreaker`）、Pydantic v2 强契约、`X-Request-ID` 链路追踪、同步 `/api/analyze/sync` 与流式 SSE 双接口，以及原生 Prometheus `/metrics` 指标暴露。
- **交互式 Web Studio**：极简科研工作台，支持 SSE 实时协作轨迹、实时假设池、桑基图、可回放的动画架构图、四系统评测看板及交互式知识图谱浏览器。

---

## 🖥️ Web Studio 预览

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui_discovery.png" alt="反向药物重定位与组合协同实验室"/>
      <p align="center"><b>重定位与协同实验室（免 Key）</b> — 毫秒级反向疾病筛选（BH FDR）与 Menche–Cheng <i>s<sub>AB</sub></i> 协同分析</p>
    </td>
    <td width="50%">
      <img src="assets/ui_demo_huoxiang.png" alt="零样本复方推理与实时轨迹"/>
      <p align="center"><b>零样本复方解析</b> — 实时多智能体协作轨迹、君臣佐使拆解与桑基图</p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_architecture.png" alt="可交互多智能体架构图"/>
      <p align="center"><b>动态架构可视化</b> — 7 智能体环形闭环与工具调用光点粒子动画回放</p>
    </td>
    <td width="50%">
      <img src="assets/ui_evaluation.png" alt="多系统基准评测看板"/>
      <p align="center"><b>开放评测看板</b> — 多智能体 vs ReAct vs 图谱启发式 vs 纯 LLM 全维对比</p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_graph.png" alt="交互式知识图谱"/>
      <p align="center"><b>交互式知识图谱</b> — 504 药材、14,315 成分、4,968 靶点、1,416 疾病多跳探索</p>
    </td>
    <td width="50%">
      <img src="assets/ui_dataset.png" alt="标准化四跳测试集"/>
      <p align="center"><b>500 条四跳基准测试集</b> — 覆盖 20 类功效与 13 大疾病系统，支持筛选与下载</p>
    </td>
  </tr>
</table>

---

## 🏗️ 系统架构

<p align="center">
  <img src="assets/architecture.svg" alt="HerbAgent 架构图" width="100%"/>
</p>

详细算法设计与多智能体分工请见 [docs/architecture.md](docs/architecture.md)。

---

## 🚀 快速开始

### 本地安装（30 秒启动）

```bash
git clone https://github.com/hwfengcs/HerbAgent.git
cd HerbAgent

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 配置任意 OpenAI 兼容模型密钥（DeepSeek / OpenAI / Qwen / OpenRouter / Ollama）
cp .env.example .env

# 启动 Web Studio（默认 http://127.0.0.1:8000）
herbagent serve

# 离线体验模式（无需 API Key 即可体验知识图谱、评测看板与 8 个真实录制案例）
herbagent serve --offline
```

### Docker 一键部署

```bash
cp .env.example .env
docker compose up --build
```

### Python SDK 与命令行

```python
from herbagent import MultiAgentSystem

mas = MultiAgentSystem()
result = mas.run("藿香正气丸的作用机制是什么？")

for p in result["answer"]["paths"]:
    print(f"[{p['rank']}] {p['drug']} → {p['ingredient']['name']} → {p['target']['symbol']} → {p['disease']['name']}")
    print("    ", p["explanation"])
```

```bash
herbagent repurpose "糖尿病" --top-k 10       # 免 Key 反向疾病药物重定位
herbagent synergy "人参" "丹参"               # 免 Key 配伍 s_AB 网络协同分析
herbagent analyze "丹参发挥药效的物质基础和作用靶点是什么？"
herbagent info
pytest -v   # 全离线运行 36 项核心、RL/MCTS、算法、发现、API 与 MCP 测试
```

---

## 🔌 原生 MCP Server 接入

将以下配置粘贴到 **Claude Desktop / Cursor / OpenCode** 的 MCP 配置文件，即可让你的 AI 编程/科研助手直接调用 HerbAgent 的 17 个药理工具与多智能体推理管道：

```json
{
  "mcpServers": {
    "herbagent": {
      "command": "herbagent",
      "args": ["mcp"],
      "env": {
        "LLM_API_KEY": "sk-your-api-key",
        "LLM_BASE_URL": "https://api.deepseek.com",
        "LLM_MODEL": "deepseek-chat"
      }
    }
  }
}
```

完整工具列表与 MCP 协议说明见 [docs/tools_and_mcp.md](docs/tools_and_mcp.md)。

---

## 📊 基准评测

在药物严格互斥的标准化四跳测试集（**500 条参考通路 / 220 个药物**，涵盖 179 味已收录药材、39 味遮蔽泛化药材及 2 个中成药方剂）上，对比四个系统（相同模型与相同 17 个工具）：

| 系统 | 参考集精确率@8 | Path-Hit@8 | MRR@8 | 成分命中 | 靶点命中 | 疾病命中 | 图谱可验证率 | 平均耗时 | 单药成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HerbAgent（多智能体）** | **71.56%** | **4.80%** | **0.0172** | **46.80%** | **36.20%** | **32.80%** | **89.09%** | 52.2s | $0.0137 |
| ReAct 单智能体 | 49.39% | 1.20% | 0.0037 | 36.20% | 21.60% | 18.80% | 85.91% | 25.4s | $0.0086 |
| 图谱启发式（无 LLM） | 57.33% | 2.60% | 0.0057 | 32.20% | 18.40% | 20.00% | 82.27% | 0.1s | $0.0000 |
| 纯 LLM（无工具） | 2.78% | 0.00% | 0.0000 | 18.00% | 11.00% | 6.80% | 4.09% | 25.4s | $0.0055 |

- **消融实验（61 药同批子集）**：关闭反思/演化闭环导致参考集精确率下降 **17.3 个百分点**（71.40% → 54.10%），关闭文献核验下降 **14.4 个百分点**（→ 56.97%）。
- **透明边界说明**：参考集基于图谱与 PubMed 摘要共现弱监督构建，不代表临床疗效金标准；60 药解释盲评中 ReAct 叙述均分更高（4.30 vs 3.94），而 HerbAgent 在参考集精确率上高出 **22.17 个百分点**。详见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## 🗺️ 路线图

- [x] **v0.2** — 7 智能体生成-辩论-演化架构、17 科研工具、多模型适配、原生 MCP Server、Docker & CI、Web Studio
- [x] **v0.3** — Dempster–Shafer 多源信念融合、Bradley–Terry + RRF + 子模 MMR 选优、PPR 网络协同指数（MCSI）、确定性证据审计与内联引用绑定、DAG 遥测与 Prometheus `/metrics`
- [ ] **v0.4** — 3D 分子对接与结合亲和力插件（AutoDock Vina / DiffDock / Boltz-2）及调控方向极性识别（激活/抑制）
- [ ] **v0.5** — 单细胞/转录组扰动图谱（LINCS L1000 / CMap）融合与轨迹级强化学习优化

---

## 📜 开源协议与声明

本项目基于 [Apache 2.0 协议](LICENSE) 开源。项目生成的药物机制假设、文献共现与推断结果仅供计算药理学研究参考，不构成任何临床诊断或用药建议。
