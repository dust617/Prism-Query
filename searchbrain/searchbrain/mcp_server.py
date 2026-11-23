"""最薄 MCP wrapper：只向 Agent 暴露一个 search(query, mode="auto")。

用法：
    python -m searchbrain.mcp_server          # stdio 传输，供 MCP 客户端连接

在支持 MCP 的 CLI（Claude Code / Codex / OpenCode / GPT CLI 等）配置为
本地 stdio server：命令 `python -m searchbrain.mcp_server`。
"""
from __future__ import annotations

from typing import Annotated

from fastmcp import FastMCP
from pydantic import Field

from . import search as sb_search
from .models import SearchMode, SearchRequest

mcp = FastMCP("SearchBrain")


@mcp.tool()
def search(query: Annotated[str, Field(min_length=1, max_length=1000, pattern=r"\S")],
           mode: SearchMode = SearchMode.AUTO, search_bias: float | None = None,
           max_queries: Annotated[int, Field(ge=1, le=12)] | None = None,
           exact: Annotated[str, Field(min_length=1, max_length=160, pattern=r"\S")] | None = None) -> dict:
    """联网搜索：查证外部事实，返回 answer/evidence/sources/confidence。

    何时调用（满足任一条就搜）：
    - 答案依赖"现在的"状态：最新版本、价格、新闻、某项目近况、库存、榜单
    - 具体事实你无法逐字确定：数字、日期、参数名、API 签名、star 数
    - 用户会据你的回答做实际决策（购买、升级、选型、安全配置）
    - 涉及你训练截止之后的事
    - 提到具体产品/服务/工具/公司/渠道的**评价、好坏、可靠性、强度、对比**——
      这类主观结论高度依赖近期真实反馈，凭记忆作答最容易过时或片面
    - 你在两个答案之间犹豫，或"印象里是…但不确定"

    何时不要调用：
    - 语言语法、数学推导、通用概念解释——记忆稳定可靠
    - 答案就在当前代码库/本地文件里（用本地搜索）
    - 纯创作、观点、头脑风暴

    适合中文资料、技术选型和多来源验证。是否联网、搜多深由内部 auto 模式判断。
    查询可能发给独立上游；不要传入凭据、个人资料或未公开的项目正文。

    Args:
        query: 要搜索的问题。
        mode: auto（判断是否联网）| economy（明确联网，优先省）| balanced | quality | deep。
        search_bias: 可选搜索倾向系数，0.5–3.0；只影响是否触发，不提高初始深度。
        max_queries: 可选渠道次数上限（1–12），失败也占名额；不提高当前档位的上限。
        exact: 可选字面词，如参数名。只返回可见标题、摘要或 URL 包含它的证据；不代表已查全文。
    """
    request = SearchRequest(query=query, mode=mode, search_bias=search_bias,
                            max_queries=max_queries, exact=exact)
    return sb_search(request).to_dict()


if __name__ == "__main__":
    mcp.run()
