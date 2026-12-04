<div align="center">

<img src="assets/banner.svg" alt="HerbAgent Banner" width="100%"/>

<br/><br/>

[![CI](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml/badge.svg)](https://github.com/hwfengcs/HerbAgent/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.5.0-0f766e.svg)](https://github.com/hwfengcs/HerbAgent/releases/tag/v0.5.0)
[![License](https://img.shields.io/badge/License-Apache%202.0-2563eb.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-20%20Tools%20Ready-4338ca.svg)](docs/tools_and_mcp.md)
[![Tests](https://img.shields.io/badge/Offline%20Tests-36%20Passed-16a34a.svg)](tests/)

[English](README.md) | **简体中文**

<h3>面向多靶点网络药理学与药物发现的开源多智能体科研助手（AI Co-Scientist）</h3>

<p>
  正向解析可验证的四跳分子作用机制（<code>药物 → 活性成分 → 靶点 → 疾病</code>），<br/>
  内置 <b>免 API Key</b> 毫秒级反向疾病药物重定位与 <i>s<sub>AB</sub></i> 配伍协同引擎，<br/>
  并集成 <b>PUCT MCTS+PRM</b>、<b>RLVR / GRPO 轨迹蒸馏</b> 与 <b>LinUCB 自适应算力路由</b>。
</p>

<p>
  <a href="#-快速开始">快速开始</a> ·
  <a href="#-web-studio-预览">界面预览</a> ·
  <a href="#-核心算法与工程创新">算法与 RLVR</a> ·
  <a href="#-系统架构">系统架构</a> ·
  <a href="#-原生-mcp-server">MCP 接入</a> ·
  <a href="#-基准评测与扩展曲线">基准评测</a> ·
  <a href="docs/agent_algorithms.md">算法设计文档</a>
</p>

</div>

---

<table>
  <tr>
    <td align="center" width="25%"><h3>94,951</h3><sub>内存知识图谱关系<br/>零数据库部署</sub></td>
    <td align="center" width="25%"><h3>+22.17 pp</h3><sub>较同模型 ReAct 精确率提升<br/>(71.56% vs. 49.39%)</sub></td>
    <td align="center" width="25%"><h3>97.6%</h3><sub>LinUCB 算力路由达 Oracle 收益<br/>测试时自适应分配</sub></td>
    <td align="center" width="25%"><h3>20 个工具</h3><sub>原生 MCP Server<br/>Claude · Cursor · OpenCode</sub></td>
  </tr>
</table>

---

## ✨ 核心特性

多成分天然产物与复方药物通过“**多成分 → 多靶点 → 多通路**”协同起效，传统单靶点方法难以刻画其系统机制；而纯大模型极易产生幻觉（测试集上纯 LLM 图谱可验证率仅 **4.1%**）。**HerbAgent** 以严谨的概率融合、树搜索、可验证强化学习与工程可观测性重构了完整科研闭环：

- **正向机制发现（7 智能体“生成—辩论—演化”闭环）**：规划、相似度、生成、排名、反思、演化、元评审 7 个专职智能体围绕共享黑板协作，调度 **17 个图谱 / 生信 / 文献工具**，并对未收录方剂/药材支持零样本拆解与 PubChem 指纹（SEA）靶点迁移。
- **免 API Key 双向发现实验室**：无需任何外部密钥，毫秒级运行 **反向疾病药物重定位**（超几何靶点富集 + BH FDR）与 **配伍网络协同分析**（Menche–Cheng PPI 分离度 $s_{AB}$）。
- **测试时算力扩展与自进化 RLVR**：实现预算可控 **PUCT MCTS + 步级 PRM**、无裁判偏置的 **可验证奖励模型（RLVR）**、兼容 TRL/verl 的 **GRPO / DPO 偏好数据导出** 及在线 **LinUCB 上下文老虎机算力路由**。
- **多模型兼容 + 原生 MCP**：支持 DeepSeek / OpenAI / Qwen / OpenRouter / vLLM / Ollama，执行 `herbagent mcp` 即可将 20 个科研工具接入 Claude Desktop、Cursor 与 OpenCode。

---

## 🖥️ Web Studio 预览

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui_home.png" alt="HerbAgent 分析工作台"/>
      <p align="center"><b>分析工作台</b><br/><sub>支持实体联想与 8 个真实运行录制案例回放</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_discovery.png" alt="免 Key 重定位与协同实验室"/>
      <p align="center"><b>重定位与协同实验室（免 Key）</b><br/><sub>毫秒级反向疾病筛选（BH FDR）与 Menche–Cheng <i>s<sub>AB</sub></i> 协同分析</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_demo_huoxiang.png" alt="零样本复方推理"/>
      <p align="center"><b>零样本复方解析</b><br/><sub>实时 SSE 协作轨迹、君臣佐使拆解与桑基图</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_architecture.png" alt="可交互多智能体架构"/>
      <p align="center"><b>动态架构回放</b><br/><sub>7 智能体环形闭环与工具调用粒子动画</sub></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="assets/ui_evaluation.png" alt="开放评测看板"/>
      <p align="center"><b>开放评测看板</b><br/><sub>四系统端到端对比、消融实验与 LLM 盲评</sub></p>
    </td>
    <td width="50%">
      <img src="assets/ui_graph.png" alt="交互式知识图谱"/>
      <p align="center"><b>交互式知识图谱</b><br/><sub>504 药材、14,315 成分、4,968 靶点与 1,416 疾病多跳探索</sub></p>
    </td>
  </tr>
</table>

---

## 🏗️ 系统架构

<p align="center">
  <img src="assets/architecture.svg" alt="HerbAgent v0.5 系统架构" width="100%"/>
</p>

---

## 🧠 核心算法与工程创新

所有算法均提供独立模块化实现与全离线单元测试，完整数学推导见 **[docs/agent_algorithms.md](docs/agent_algorithms.md)**：

| 维度 | 核心模块 | 算法与工程设计 |
|---|---|---|
| **测试时扩展** | `algorithms/mcts_planner.py` | **预算可控 PUCT MCTS + 步级 PRM** — 支持 $N \in [16, 256]$ 模拟预算平滑扩展。 |
| **自进化 RLVR** | `rl/reward.py` · `rl/trajectory.py` | **多目标可验证奖励模型**、**GRPO 组内相对优势** 与 TRL/verl 兼容的 **DPO 偏好对导出**。 |
| **算力路由** | `rl/bandit_router.py` | **Disjoint LinUCB 上下文多臂老虎机** — 在线学习 `fast/standard/slow` 最优分配（达 Oracle **97.6%**）。 |
| **不确定度融合** | `algorithms/belief_fusion.py` | **Dempster–Shafer 多源信念融合** — 量化 `[belief, plausibility]` 置信区间与模态冲突系数 $K$。 |
| **排序与多样性** | `algorithms/tournament.py` | **Bradley–Terry MLE + RRF + 子模 MMR** — 聚合多路排序信号并抑制高频枢纽成分坍缩。 |
| **网络医学** | `algorithms/network_synergy.py` · `repurposing.py` · `combination_synergy.py` | **PPR & 多成分协同指数（MCSI）**、**反向疾病重定位（BH FDR）** 与 **Menche–Cheng 网络分离度（$s_{AB}$）**。 |
| **忠实度审计** | `algorithms/grounding.py` | **确定性证据审计器** — 自动校验实体与 PMID 真实性、拦截幻觉并绑定 `[KG:...]` / `[PMID:...]` 标签。 |
| **评测与运行时** | `evals/harness.py` · `engine/` | 无偏 **`Pass@k`**、**ECE / Brier**、**配对置换检验**、6 类故障归因、**`ContextBudgeter`**、**`ParallelToolExecutor`**、熔断器与 **Prometheus `/metrics`**。 |

---

## 🚀 快速开始

```bash
git clone https://github.com/hwfengcs/HerbAgent.git
cd HerbAgent

python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 1. 免 API Key 立即体验（本地知识图谱毫秒级运行）
herbagent repurpose "糖尿病" --top-k 5
herbagent synergy "人参" "丹参"
herbagent serve --offline          # 访问 http://127.0.0.1:8000

# 2. 配置任意 OpenAI 兼容模型密钥，开启完整多智能体实时推理
cp .env.example .env
herbagent serve

# 3. 一键复现 MCTS 扩展曲线、LinUCB 仿真与 36 项全离线测试
python scripts/eval_scaling_and_calibration.py
pytest -v
```

Docker 一键部署：`cp .env.example .env && docker compose up --build`

---

## 🔌 原生 MCP Server

将以下配置粘贴到 **Claude Desktop / Cursor / OpenCode**，即可直接调用 HerbAgent 的 **20 个药理与发现工具**：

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

---

## 📊 基准评测与扩展曲线

### 1. 四系统端到端对比（220 个互斥药物 · 500 条四跳参考通路）

| 系统 | 参考集精确率@8 | Path-Hit@8 | MRR@8 | 成分命中 | 靶点命中 | 疾病命中 | 图谱可验证率 | 均耗时 | 单药成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **HerbAgent（多智能体）** | **71.56%** | **4.80%** | **0.0172** | **46.80%** | **36.20%** | **32.80%** | **89.09%** | 52.2s | $0.0137 |
| ReAct 单智能体 | 49.39% | 1.20% | 0.0037 | 36.20% | 21.60% | 18.80% | 85.91% | 25.4s | $0.0086 |
| 图谱启发式（无 LLM） | 57.33% | 2.60% | 0.0057 | 32.20% | 18.40% | 20.00% | 82.27% | 0.1s | $0.0000 |
| 纯 LLM（无工具） | 2.78% | 0.00% | 0.0000 | 18.00% | 11.00% | 6.80% | 4.09% | 25.4s | $0.0055 |

### 2. 测试时算力扩展与 LinUCB 路由实测

- **PUCT MCTS + PRM 扩展曲线**：模拟预算 $N = 16 \to 32 \to 64 \to 128 \to 256$ 时，Top-8 均值单调提升 `0.1024 → 0.3055 → 0.7132 → 0.7398 → 0.7498`（平均探索终点通路 `1.1 → 39.3` 条）。
- **LinUCB 算力路由（300 步仿真）**：均值收益 **`0.6378`**（达 Oracle `0.6533` 的 **97.6%**），显著优于 Always-Fast（`0.6049`）与 Always-Slow（`0.5323`）。
- **消融与透明边界**：关闭反思/演化导致精确率下降 **17.3 pp**，关闭文献核验下降 **14.4 pp**；完整实验与盲评分析见 [docs/benchmarks.md](docs/benchmarks.md)。

---

## ⭐ Star History 与开源协议

<div align="center">
  <a href="https://star-history.com/#hwfengcs/HerbAgent&Date">
    <img src="https://api.star-history.com/svg?repos=hwfengcs/HerbAgent&type=Date" alt="Star History Chart" width="680"/>
  </a>
</div>

<br/>

本项目基于 [Apache 2.0 协议](LICENSE) 开源，欢迎提交 Issue 与 PR（详见 [CONTRIBUTING.md](CONTRIBUTING.md)）。输出结果仅供计算药理学科研与假设生成，不构成任何临床诊断或用药建议。
