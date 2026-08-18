"""Source Policy：决定"这个问题应该相信什么类型的来源"。

核心思想（用户文档）：
    "权威"是相对于问题而言的，不是一个网站固定拥有的分数。
    - 查"GLM API 支持什么/多少钱" → 官网/官方文档压倒性优先
    - 查"GLM 实际体验/稳定性" → GitHub issue、开发者社区更重要
    - 查"舆情" → X/Reddit/论坛更重要

初版：按问题类型给来源类别的偏好权重，用于对结果重排。
"""
from __future__ import annotations

import re

# 问题类型 → 来源偏好权重 {official, community, social, technical, news}
# 权重越高，该类型来源越靠前。
_PREF = {
    "official": {"official": 1.0, "technical": 0.6, "news": 0.3,
                 "community": 0.2, "social": 0.1},
    "experience": {"community": 1.0, "social": 0.8, "technical": 0.6,
                   "official": 0.3, "news": 0.2},
    "social": {"social": 1.0, "community": 0.7, "news": 0.4,
               "official": 0.1, "technical": 0.1},
    "news": {"news": 1.0, "official": 0.5, "technical": 0.3,
             "community": 0.2, "social": 0.3},
    "technical": {"technical": 1.0, "official": 0.8, "community": 0.6,
                  "news": 0.2, "social": 0.1},
    "general": {"official": 0.5, "technical": 0.4, "community": 0.5,
                "news": 0.5, "social": 0.3},
}

# 来源类型 → 域名特征
_OFFICIAL = re.compile(
    r"(\.gov|\.gob|\.gov\.br|docs\.|openai\.com|anthropic\.com|bigmodel\.cn|"
    r"aliyun\.com|azure\.com|aws\.amazon\.com|google\.com|developers\.|"
    r"platform\.|microsoft\.com|firecrawl\.dev|exa\.ai|tavily\.com"
    r"|\.org$|\.edu$|\.mil)", re.I)
_COMMUNITY = re.compile(r"(github\.com|stackoverflow\.com|reddit\.com|"
                        r"zhihu\.com|v2ex\.com|discord|forum|issues)", re.I)
_SOCIAL = re.compile(r"(x\.com|twitter\.com|weibo\.com|threads\.net|"
                     r"reddit\.com|t\.me|facebook\.com)", re.I)
_NEWS = re.compile(
    r"(news|reuters|bloomberg|bbc|cnn|techcrunch|the-verge|"
    r"theverge|36kr|pingwest|ithome|sina|163|sohu|qq\.com)", re.I)
_TECHNICAL = re.compile(r"(github\.com|stackoverflow\.com|gitlab|"
                        r"readthedocs|w3\.org|arxiv|docs\.|developer\.)", re.I)


def classify_intent(query):
    """判断问题最偏向哪种来源。"""
    q = query.lower()
    # 技术/代码/开源类优先（GitHub issues 等不应算"体验"类）
    if re.search(r"github|gitlab|开源|代码|源码|框架|electron|tauri|react|vue|"
                 r"sdk|library|dependency|npm|pip|stackoverflow|技术栈|活跃度|stars|项目仓库", q):
        return "technical"
    if re.search(r"体验|稳定性|口碑|评价|好用吗|好用不|好用么|好不好用|怎么样|稳不稳|坑|问题|bug|反馈|"
                 r"experience|stable|reliable|review|issues|bug", q):
        return "experience"
    if re.search(r"舆情|怎么看|讨论|争议|社区|x上|twitter|reddit|论坛|"
                 r"opinion|discuss|sentiment|social", q):
        return "social"
    if re.search(r"新闻|最新.*发布|宣布|推出|行情|动态|news|release|"
                 r"announce|trend", q):
        return "news"
    if re.search(r"官方|api|mcp|文档|docs|接口|参数|价格|多少钱|单价|支持|规格|"
                 r"spec|how much|price|support|能不能|好不好|收费标准", q):
        return "official"
    return "general"


# ---- Domain 级来源可信度 ----
# 为什么：source_type 只分 5 大类（official/community/social/news/technical），
# 同一类里不同域名权威差异很大（openai.com 官方 > 某个 .org 站）。这里给高频
# 高层级域名一个基础可信度（0-1），与 source_type 偏好融合后更精确。
# 未列出的域名回退到 source_type 偏好（不影响现有行为）。
import urllib.parse as _urlparse

# 高层级域名 → 基础可信度（按权威度分档）
_DOMAIN_CRED = [
    # 一级：官方/权威厂商/机构
    (("openai.com", "anthropic.com", "microsoft.com", "apple.com",
      "google.com", "amazon.com", "aliyun.com", "bigmodel.cn",
      "python.org", "mozilla.org", "w3.org", "github.com",
      "npmjs.com", "pypi.org", "readthedocs.io"), 0.95),
    # 二级：高信誉技术社区/文档
    (("stackoverflow.com", "gitlab.com", "arxiv.org", "developer.mozilla.org",
      "rust-lang.org", "golang.org", "kubernetes.io"), 0.85),
    # 三级：主流媒体/行业媒体
    (("reuters.com", "bloomberg.com", "bbc.com", "techcrunch.com",
      "theverge.com", "wired.com", "36kr.com", "ithome.com"), 0.8),
]


def domain_credibility(url: str) -> float | None:
    """返回 url 对应主域名的基础可信度（0-1）；未命中返回 None。"""
    try:
        host = (_urlparse.urlsplit(url).hostname or "").lower()
    except ValueError:
        return None
    if not host:
        return None
    for domains, score in _DOMAIN_CRED:
        for d in domains:
            if host == d or host.endswith("." + d):
                return score
    return None