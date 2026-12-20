# SearchBrain — 开发者概要

> 面向后续开发者 / Agent 的精简说明：整体设计思路、为什么这样设计、如何扩展与运行。
> 详细设计、调研、演进历史见非公开文档（未纳入本仓库）。

## 这是什么

给任意 LLM / CLI / Agent 用的**智能搜索中间层**。不是搜索引擎，而是一个"搜索大脑"：

> 决定该不该搜、搜什么、去哪搜、花多少钱搜、搜到什么程度、结果是否可信、还缺什么、是否值得继续。

## 为什么这样设计

很多类似项目最后变成一个巨大的 Agent Prompt（"请判断是否搜索、选源、搜几次、判断结果"），全交给模型决定，导致可控性 / 成本 / 调试都很差。

所以 SearchBrain 把问题**彻底拆开成独立模块**，每个环节可单独调试与优化：

| 模块 | 决策平面 | 回答的问题 |
|---|---|---|
| Trigger | 决策层 | 该不该搜？ |
| Depth / Budget | 决策层 | 搜多深？ |
| Source Policy | 决策层 | 该信什么类型来源？ |
| Router | 决策层 | 该让谁搜？ |
| Evidence Plane | 证据层 | 结果够不够？还缺什么？ |

核心思想：
- **该不该搜 和 该搜多深 完全拆开**（两个独立评分）
- **权威相对问题类型**（查官网资料→官网源优先；查体验→社区源优先），不是固定域名权重
- **Best-fit first, Cost-aware**：先找最擅长这个问题的源，同等效果才比便宜
- **初始深度 + 动态升级**：先给初始预算，只有发现明确信息缺口且值得才动态加深
- **补搜必须对应明确缺口**（InfoGap），没有明确缺口就停，绝不"为了搜而搜"

## 模块与文件

```
searchbrain/
├── searchbrain/
│   ├── trigger.py      # SearchNeedScore：该不该搜（规则层，8 维度打分）
│   ├── trigger_model.py # Trigger 灰区模型仲裁（规则分低且无负向时问一次小模型）
│   ├── depth.py        # SearchDepth + S0-S4 + Budget（初始+动态升级）
│   ├── policy.py       # Source Policy：信什么类型来源
│   ├── router.py       # Best-fit Router：选能力→选 Provider
│   ├── evidence.py     # 证据层：normalize/dedupe/assess/gap + 词面相关性
│   ├── cache.py        # 搜索缓存（非时效问题短期复用，省 token）
│   ├── http_server.py  # 零依赖 HTTP API（POST /search、GET /health）
│   ├── orchestrator.py # 主控制器（只暴露 search()）
│   ├── models.py       # 数据模型（Evidence/InfoGap/...）
│   └── providers/      # base + glm + perplexity + exa + firecrawl + deepseek
```

## 如何扩展（加一个新搜索源）

1. 在 `providers/` 新增一个类，继承 `providers/base.py` 的 `SearchProvider`
2. 实现统一的 `search(request) -> ProviderResult`（返回 `SearchItem` 列表，可带 `answer`）
3. 声明 `capabilities`（如 `search_web` / `search_social` / `research` / `answer_with_citations`）和 `cost_level`
4. 在 `providers/register.py` 注册（按是否配 key 决定）

核心代码无需修改——Router 会自动按能力路由，Evidence 层会自动归一化。

## 主要 Provider 与路由

| Provider | 能力 | 定位 | key 来源 |
|---|---|---|---|
| GLM 智谱 | search_web/research/zh | 中文主力 | auth.json(zhipu) |
| Perplexity | search_web/research/answer/global | 国外问答主力 | OPENROUTER_API_KEY |
| Tavily | search_web/answer/global/cheap | SERP 补充 | TAVILY_API_KEY |
| AnySearch | search_web/global/cheap | 全文搜索(区域感知) | ANYSEARCH_API_KEY |
| Keenable Pro | search_web/zh/global | 日常检索、原生域名与日期过滤 | 公共 REST |
| Parallel Fast | search_web/global | 官方资料、补搜 | 匿名 MCP |
| Exa | search_web/search_code/global | 语义/项目/报告 | 托管 MCP；可选 EXA_API_KEY |
| Google News / DuckDuckGo | search_web | 多语新闻 / 通用备用 | 免 Key |
| Hacker News / GitHub / OpenAlex / Wikipedia | search_social/search_code/academic/web | 社区/开源/论文/百科兜底 | 免 Key（GitHub 可选 GITHUB_TOKEN） |
| Brave / Serper / Bocha / SearXNG / xAI | search_web/search_social/news | 按需增强源 | 各自对应 API Key / SEARCHBRAIN_SEARXNG_URL |
| Firecrawl | fetch_url/extract/crawl/search | 网页理解层 | FIRECRAWL_API_KEY |
| DeepSeek | search_web/research/answer/zh | 深度/改写(自动多查询) | auth.json(deepseek) |
| Doubao 豆包 | search_web/research/answer/zh/global | 中文深度补充(模型自动搜) | ARK_API_KEY+DOUBAO_MODEL |

- `router.rank_candidates()` 同时服务正常调用与 `python bench_scores.py`。先排除已用源和冷却源，并按场景与域名门控垂直源；S1/S2 保持免费公有源优先，S3/S4 放开让高适配专业源同档竞争；HTTP 429/401/403 立即熔断冷却，连续 3 次网络/上游异常触发熔断（正常空结果按剩余预算自动换源但不全局熔断）。
- HTTP 服务默认禁止跨站 Origin 访问且要求 `Content-Type: application/json`（仅 `SEARCHBRAIN_HTTP_CORS_ORIGIN` 白名单回显），支持 `SEARCHBRAIN_HTTP_TOKEN` 可选 Bearer 鉴权，并透传 `domains`/`exclude_domains`/`freshness_days`/`max_results`/`max_cost`。
- `max_queries` 约束搜索尝试，失败和缓存命中都占一次。S1–S4 的初始/最高次数分别为 1/3、2/4、4/8、8/12。只有存在缺口、失败或尚未完成的对象才扩大预算。相同查询连续三次无匹配就停止补搜。
- 搜索请求按剩余时间和单源上限缩短网络超时。`SEARCHBRAIN_TOTAL_TIMEOUT_S` 是协作式时间预算，DNS、系统网络栈和正在进行的读取可能超时返回。显式费用上限在派发前过滤已知固定单价超余量的源，并在返回后累计估算判断；按 token 浮动计费源（如 Perplexity/DeepSeek）的单次真实费用仍可能高于预估，不能替代账单硬上限。
- 新增 Provider 只需：实现 `providers/base.py` 的 `SearchProvider` + 在 `register.py` 注册（key 自动检测）
- 凭据统一放 `.searchbrain-credentials.env`（不入仓库）；智谱/DeepSeek 从 `~/.pi/agent/auth.json` 读取

## 运行

```bash
# 凭据放 .searchbrain-credentials.env（不在仓库内）或 ~/.pi/agent/auth.json
# 包内：
from searchbrain import search
r = search("Python 最新稳定版", mode="auto")
print(r.answer, r.results, r.trace)

# CLI
PYTHONIOENCODING=utf-8 python -m searchbrain "你的问题"
PYTHONIOENCODING=utf-8 python -m searchbrain "你的问题" --mode quality --json

# HTTP API（零依赖，供任意客户端）
python -m searchbrain.http_server

# MCP（供 Claude Code / Codex / OpenCode / GPT CLI 等调用）
# 已配置到本机 Claude Code 和 Codex：
#   claude mcp add searchbrain -e PYTHONPATH=<searchbrain目录> -- python -m searchbrain.mcp_server
#   codex mcp add searchbrain -e PYTHONPATH=<searchbrain目录> -- python -m searchbrain.mcp_server
# 或直接运行： python -m searchbrain.mcp_server
```

## 搜索缓存

相同 query+provider 短时间内重复搜索会复用上次结果（默认 TTL 600s），省 token 省时。

- 命中 `trigger.is_time_sensitive`（价格/最新/舆情/版本等）时使用短 TTL（默认 60 秒，`SEARCHBRAIN_CACHE_TTL_FRESH` 可调）。带 `domains`、`exclude_domains` 或 `freshness_days` 的请求跳过缓存，返回前再次过滤；日期不可核对的页面不进限时结果。
- 命中后 estimated_cost 归零、token 剔除，避免用量日志重复计费
- `SEARCHBRAIN_CACHE_TTL` 调 TTL（秒）；`SEARCHBRAIN_DISABLE_CACHE=1` 关闭；
  目录默认 `~/.searchbrain/cache`（`SEARCHBRAIN_CACHE_DIR` 可覆盖）

## InfoGap 模型化（可选、默认开）

S3/S4 档位且规则找不到机械缺口时，会调用小模型（DeepSeek）分析已有证据，
输出结构化"还缺什么"（missing_information），由系统判断值不值得补搜。

- 规则 gap 找机械缺口（数量不足/来源单一）；模型 gap 找语义缺口（缺官方价格/一手资料）
- 关闭：在 `config.py` 设 `Defaults.GAP_MODEL_ENABLED = False`
- 失败/超时会静默回退到规则版，不中断主流程

## Trigger 灰区模型化（可选、默认开）

规则分低于阈值但无明确负向（penalty=0）时，用小模型仲裁一次"该不该搜"：
判"要搜"按 need>=0.4 定深（AUTO 下即 S1，便宜先探一次）；判"不搜"/模型不可用
→ 维持不搜。规则明确（强信号命中 / 负向 penalty）时不花模型调用。

- 为什么：规则词表判不了语言灰区——"pnpm 和 npm 有什么区别"该搜（工具生态
  迭代快），"TCP 和 UDP 有什么区别"不该搜（稳定知识），两者规则分相同，
  只有语义判断能区分。仲裁提示词偏向"拿不准倾向搜"。
- trigger.py v2 规则层已补：疑问句式(question) + 版本实体(specific) 维度、
  发布类/体验类词表（出了没有/新特性/changelog/体验/有坑/稳不稳…）
- 判决按 query 有界备忘（同题不重复仲裁）；trace.trigger_model 可观测
  （arbitrated_search / model_no / unavailable）
- 关闭：环境变量 `SEARCHBRAIN_TRIGGER_MODEL=0`（或 `Defaults.TRIGGER_MODEL_ENABLED`）

## 测试

```bash
cd searchbrain
python -c "from searchbrain.trigger import compute_need_score; print(compute_need_score('解释TCP')[0])"   # 应接近 0（不搜）
```
真实搜索会调用已配 key 的 Provider，成本通常 <$0.01/次。

## 边界与注意
- Provider 的 key 只在 `config.py` 加载，代码里不落明文
- S0 问题（稳定知识/写作/计算）不触发搜索
- 舆情/时效类问题有"强信号"，会强制触发搜索
- `search_social` 目前缺少专项源（xAI 未接入），舆情暂由 Perplexity/问答型承担
