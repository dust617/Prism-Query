# 🧠 SearchBrain — 给 AI Agent 的智能搜索大脑

> **SearchBrain 不是一个新的搜索引擎，而是一个看懂问题、自动联网、帮你把结果整理好的"搜索大脑"。**
>
> *SearchBrain is not another search engine. It's a "search brain" that figures out what you actually need, goes online when it's truly necessary, and hands you clean, trustworthy results.*

---

## 💡 这是什么？/ What is this?

你有没有发现：同一个 AI 模型，在官方网页端（ChatGPT、Gemini、Claude 网页版）问问题时搜索很聪明，但一换到 CLI、桌面端、或第三方 Agent，搜索能力就"变瞎"了？

**原因很简单**：官方网页端的强，不是靠一个搜索接口，而是靠一整套"该不该搜、搜什么、去哪搜、搜到什么程度、结果可不可信"的智能判断。

**SearchBrain 就是把这一整套判断搬出来，做成一个任何 Agent 都能插上就用的独立服务。**

> Ever noticed how the same AI model searches smartly in the official web app, but goes blind in CLI / desktop / third-party agents? That's because the official apps don't rely on a single search API — they rely on a whole orchestration: *when to search, what to search, where to search, how deep to go, and whether the results are trustworthy.*

> **SearchBrain** extracts that orchestration and wraps it into a standalone service any AI agent can plug into.

---

## ✨ 特点 / Features

### 🧠 智能判断"该不该搜" — *Knows when NOT to search*
不是所有问题都需要联网。`解释什么是TCP` → 不搜；`Python 最新稳定版是什么` → 搜；`比较两种数据库的一致性模型` → 不搜（模型知识够）；`X上大家怎么评价GPT` → 搜（模型编不出真实舆情）。它区分的是：**稳定知识 vs 需要外部验证的动态事实**。

### 🎯 搜索深度自动调节 — *Depth that adapts*
简单问题 1 次搜索就结束（S1）；复杂调研自动多源交叉验证（S3）；真正重要的研究才进入深度模式（S4）。内部五档深度（S0-S4），用户只需说 `auto`，废话少花。

### 🌍 多搜索源，各用所长 — *Route to the best search source*
日常检索优先 Keenable；查官网、技术文档和项目优先考虑免密钥 Exa、Parallel。Google News 用于新闻与葡语、西语资料。遇到限流、缺少证据或需要多源核对时，在预算内换源。DuckDuckGo 和耗时较长的模型搜索留作备用。

> *Jina Reader（免 key JS 渲染兜底）默认关闭：设 `SEARCHBRAIN_ENABLE_JINA=1` 启用（部分网络被风控）。

### 💰 成本敏感，先便宜够用 — *Cost-aware, cheap-first*
默认优先使用实测可用的免费入口，保留已配置的额度型和按量计费渠道。`SEARCHBRAIN_KEYLESS=1` 可只使用免密钥入口。`trace.cost` 记录渠道报告的估计搜索费用，未包含所有辅助模型、抓页等费用，实际计费以供应商账单为准。

`economy` 和 `auto` 浅搜（S1/S2）默认直接返回网页证据和上游已有的答案，`answer` 可能为空。需要额外合成可选 `balanced`、`quality`、`deep`，或设 `SEARCHBRAIN_SYNTH=1`；设为 `0` 关闭合成。模型需要另行配置。`trace.multiple_evidence_providers` 表示至少两个不同搜索源贡献了去重后可用的网页，结论是否一致仍需核对。

### 🛡️ 结果带置信度 — *Results come with confidence*
每个回答都带一个 0-1 的置信分，如实反映"信息够不够全、够不够权威"。Agent 能据此决定是否采信，而不是盲目相信。

### 🔓 免 key / 复用已有凭据 — *Zero-config sources*
- **OpenAI 搜索**：优先复用本机已登录的 OpenAI 会话授权（开箱即用，无需单独配置 API Key）；无登录态时可用 `OPENAI_API_KEY`（官方付费）或 `OPENAI_RESPONSES_URL`（Responses 兼容网关）。
- **Exa**：无 key 时 `exa` 走托管 MCP。配有 `EXA_API_KEY` 时优先使用 `exa_mcp`，`exa` 保留为按次计费的 API 入口。
- **DuckDuckGo**：完全免 key。
- **[Keenable Pro](https://keenable.ai/pricing)**：公共 REST 接口，每 IP 每小时 1,000 次，搜索与抓取共享。注册后的每月 10 万次属于独立账户额度。
- **[Parallel Fast](https://parallel.ai/pricing)**：匿名 MCP，免费且动态限流。绑卡账户的每月 $5 属于另一套额度。

这两个源只走匿名入口，不使用账户额度或自动切到付费接口。限流或请求失败时，SearchBrain 在剩余查询预算内按原规则换源；其他已配置的源可能收费。公共接口可能保留查询内容，请勿搜索私密数据。

### 🔌 MCP 即插即用 — *Plug-and-play via MCP*
一个命令接入 Claude Code / Codex / OpenCode / 任何支持 MCP 的 Agent，只暴露一个 `search(query, mode)`。

### 🌐 HTTP API（零依赖）— *HTTP API*
除 MCP 外，还内置一个 stdlib HTTP 服务，任何能发 HTTP 的客户端都能用：

```bash
python -m searchbrain.http_server              # 默认 http://127.0.0.1:8973
curl -X POST http://127.0.0.1:8973/search -H 'Content-Type: application/json' \
     -d '{"query":"Python 最新稳定版","mode":"auto"}'
```

### ⚡ 搜索缓存 — *Short-term cache*
相同查询、搜索源、模式和结果数可复用缓存。普通问题默认 600 秒，价格、版本等时效问题默认 60 秒，分别由 `SEARCHBRAIN_CACHE_TTL`、`SEARCHBRAIN_CACHE_TTL_FRESH` 调整；`SEARCHBRAIN_DISABLE_CACHE=1` 关闭。Python 请求指定域名或发布日期过滤时跳过缓存。

---

## 🏗️ 架构 / Architecture

```
                 Orchestrator  (只暴露一个 search())
       ┌───────────────┼────────────────┐
  Decision Plane   Execution Plane   Evidence Plane
  决策层             执行层            证据层
  Trigger / Depth   Search/Fetch     Normalize / Dedupe
  Policy / Router   Provider         SourceAssign / Assess / Gap
```

**决策层**回答四个问题：该不该搜？搜多深？信什么类型的来源？让谁搜？
**执行层**：各搜索 Provider 真正去搜。
**证据层**：把各家结果归一化成统一"证据"，评估够不够、还缺什么，缺了且值得才补搜。

*Decision plane answers: should we search? how deep? what kind of sources to trust? who searches? Execution plane actually fetches. Evidence plane normalizes everything into uniform evidence, judges sufficiency, and only re-searches when there's a real gap worth filling.*

---

## 🚀 快速开始 / Quick Start

```bash
# 1. 安装（带 MCP 支持）
pip install -e ./searchbrain[mcp]

# 2. 配凭据：项目根建 .searchbrain-credentials.env（每个 Provider 一个 key，缺哪个就少用哪个）
#    OPENROUTER_API_KEY=...   EXA_API_KEY=...   FIRECRAWL_API_KEY=...
#    TAVILY_API_KEY=...       ANYSEARCH_API_KEY=...   ARK_API_KEY=...

# 3. 用起来
from searchbrain import search
r = search("Python 最新稳定版", mode="auto")
print(r.answer)          # 直接答案（问答型源）
print(r.results)         # 统一证据（标题/链接/摘要/来源类型）
print(r.confidence)      # 置信度 0-1
print(r.trace)           # 用了几次搜索、花了多少钱、为什么停

# CLI
PYTHONIOENCODING=utf-8 python -m searchbrain "你的问题" --json

# MCP（接入 Claude Code / Codex / OpenCode）
python -m searchbrain.mcp_server
```

OpenCode V2 可使用项目级 `mcp.servers.searchbrain`：stdio 命令 `python -X utf8 -m searchbrain.mcp_server`，`cwd` 指向含 `pyproject.toml` 的项目目录。建议试用时设 `SEARCHBRAIN_KEYLESS=1`：不读本机凭据文件或 OAuth 缓存，也不使用继承的 API key，仅注册免 Key 免费入口（Exa 托管 MCP、Keenable、Parallel、Hacker News、GitHub、OpenAlex、Wikipedia、DuckDuckGo 和 Google News）。可再设 `SEARCHBRAIN_DISABLE_CACHE=1` 和 `SEARCHBRAIN_DISABLE_USAGE_LOG=1`，避免存本次查询。未启用免 key 时，既有客户端行为保持默认。

MCP 可选 `max_queries`（1–12），只收紧档位预算；失败的渠道也占名额。`trace.attempted_providers` 包含失败的尝试，不含缓存。美元成本仍是估算，不是账单硬上限，也不包含所有模型辅助动作。

- `auto` 可以判定不联网；明确要搜简短关键词时用 `economy`，不是让 `auto` 猜。复杂比较用 `quality`，`trace.covered_subqueries` 可区分对象是否有证据；同一个引擎覆盖两个对象不代表独立交叉验证。
- 查确切参数名、错误码可传 `exact`，它只校验可见标题、摘要或 URL，不搜索整页；返回 `exact_not_found_in_preview` 时，如需确认全文请再读原文。
- 单一主流语言/框架/数据库（Python、Node.js、Go、Rust、PostgreSQL 等）当前版本题可用官方清单或 `endoflife.date` 补证，避免误把旧补丁或预发布当最新稳定版。安装、兼容和多产品比较仍走通用搜索。

---

## 📦 输出结构 / Output (one schema everywhere)

```json
{
  "answer": "带引用的直接回答（可为空）",
  "evidence": [{"title": "", "url": "", "snippet": "", "source_type": "official_docs|community|social|news|web", "provider": "glm"}],
  "sources": ["https://..."],
  "confidence": 0.83,
  "trace": {"searched": true, "depth": "S3", "providers": ["perplexity","tavily"], "queries": 2, "cost": 0.0037, "stop_reason": "sufficient_information"}
}
```

`evidence` 是核心资产——每个条目都标注了来源类型和 Provider，方便 Agent 判断取舍。

---

## 🔗 搜索源 / Providers（全部真实 API 实测接入）

| Provider | 特长 | 典型场景 |
|---|---|---|
| **GLM 智谱** | 中文关键词搜索，便宜快速 | 中文/国内问题 |
| **Perplexity** | 问答 + 逐条引用 | 英文综合、舆情 |
| **Exa** | 语义检索，找"意思相近" | 项目/报告/竞品调研 |
| **Keenable** | Pro 搜索，返回片段与发布日期（如有） | 中英文网页检索 |
| **Parallel** | Fast 搜索，返回相关段落 | 网页查证和多源补搜 |
| **Hacker News / GitHub / OpenAlex / Wikipedia** | 免 Key 垂直源（社区/开源仓库/学术/百科兜底） | 英文社区口碑、开源仓库、论文、稳定兜底 |
| **Brave / Serper / 博查 / SearXNG / xAI** | 按需配置环境变量自动启用 | 独立索引、Google SERP、中文 AI 搜、自托管、X 舆情 |
| **DeepSeek** | 自动改写多查询 + 深度 | 复杂调研 |
| **Tavily** | 独立 SERP，结构化 + answer | 网页结果补充 |
| **AnySearch** | 全文正文，区域感知 | 中英文全文 |
| **Firecrawl** | 抓页/网页理解 | 需要读具体页面 |
| **豆包** | 中文深度（模型自动搜） | 中文深度补充 |

新增一个源 = 写一个类 + 注册一行，Router 自动识别。详见 **DEVELOPER.md**。

---

## ✅ 测试 / Evals（数据驱动，不玄学）

```bash
python evals/run_evals.py            # 决策层（不触发网络）
python evals/run_evals.py --live     # 追加真实搜索抽样
```

当前 52 条真实问题：**Trigger Precision/Recall 1.0 · Depth 12/12 · Router 12/12**。
新增 case 直接追加到 `evals/*.jsonl`——每次改动跑一遍，就知道有没有退化。

---

## 🗺️ 路线图 / Roadmap

- **V0.1**：核心四件事分离 + 8 搜索源 + MCP + Evals ✅
- **V0.2**：结果压缩（compact/facts/full）✅、HTTP API ✅、成本统计 ✅、搜索缓存 ✅
- **V0.3**：Research Loop ✅、交叉验证 ✅、来源可信度模型（进行中：权威度已相对问题类型落地）
- **V1.0**：Search Memory、领域搜索策略、长期知识库

---

## 📚 文档 / Docs

- **DEVELOPER.md** — 给开发者/Agent 读的设计思路、为什么这样设计、如何扩展
- 详尽调研与设计历史为本项目私有文档，未公开

*Made for AI agents, by an agent. 欢迎使用、扩展、反馈。*
