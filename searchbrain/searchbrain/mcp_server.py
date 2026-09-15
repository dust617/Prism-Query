"""最薄 MCP wrapper：只向 Agent 暴露一个 search(query, mode="auto")。

用法：
    python -m searchbrain.mcp_server          # stdio 传输，供 MCP 客户端连接

在支持 MCP 的 CLI（Claude Code / Codex / OpenCode / GPT CLI 等）配置为
本地 stdio server：命令 `python -m searchbrain.mcp_server`。
"""
from __future__ import annotations

from fastmcp import FastMCP

from . import search as sb_search
from .models import SearchMode, SearchRequest

mcp = FastMCP("SearchBrain")


@mcp.tool()
def search(query: str, mode: str = "auto", search_bias: float | None = None) -> dict:
    """联网搜索：查证外部事实，返回 answer/evidence/sources/confidence。

    何时调用（满足任一条就搜）：
    - 答案依赖"现在的"状态：最新版本、价格、新闻、某项目近况、库存、榜单
    - 具体事实你无法逐字确定：数字、日期、参数名、API 签名、star 数
    - 用户会据你的回答做实际决策（购买、升级、选型、安全配置）
    - 涉及你训练截止之后的事

    何时不要调用：
    - 语言语法、数学推导、通用概念解释——记忆稳定可靠
    - 答案就在当前代码库/本地文件里（用本地搜索）
    - 纯创作、观点、头脑风暴

    拿不准时：搜。单次成本极低，凭印象给出错误的具体事实代价更高。
    问题原样传入即可，是否联网、搜多深由内部 auto 模式判断。

    Args:
        query: 要搜索的问题。
        mode: auto（自动判断）| economy（最省）| balanced | quality（多源）| deep。
        search_bias: 可选搜索倾向系数，0.5–3.0；只影响是否触发，不提高初始深度。
    """
    mode_enum = SearchMode(mode) if mode in SearchMode._value2member_map_ \
        else SearchMode.AUTO
    request = SearchRequest(query=query, mode=mode_enum, search_bias=search_bias)
    return sb_search(request).to_dict()


if __name__ == "__main__":
    mcp.run()