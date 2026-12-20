"""Google News RSS Provider（免 key 的多语本地新闻源）。

为什么需要它（2026-10-24 实测发现的语言盲区）：
    中文/英文源覆盖再好，也搜不到葡语/西语的本地报道。查巴西市场时用中文关键词
    "漫剧 出海 巴西" 拿到的全是国内媒体转述；换成葡语 "microdrama novela vertical"
    打 news.google.com/rss/search，1.1s 返回 52 条巴西本地媒体（TELA VIVA、Meio e
    Mensagem、O Liberal），还能看到 Globoplay 自己做竖屏微剧这种一手动态。
    免 key、免额度，正好补 pt/es 的语言盲区。

局限（如实说明）：
    - <link> 是 Google 的跳转链接（CBMi...），不是媒体原文 URL；点开在浏览器里解析。
      原文 URL 不在这层能拿到（base64 解出来只有 Google 的内部 ID）。
    - 标题带 " - 媒体名" 后缀，这里拆出来放进 source，方便判断权威度。
    - 覆盖的是 Google News 索引，自媒体与聚合站也会混进来，不能当权威源用。
"""
from __future__ import annotations

import email.utils as _email_utils
import html as _html
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from ..evidence import detect_locale_lang
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider

_URL = "https://news.google.com/rss/search"
_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")

# 语言判别标记：葡语有 ã/õ/ç，西语有 ñ/¿/¡；其余靠高频虚词区分
_PT_CHARS = re.compile(r"[ãõçÃÕÇ]")
_ES_CHARS = re.compile(r"[ñ¿¡Ñ]")
_PT_WORDS = re.compile(
    r"\b(não|uma|com|mais|onde|quando|assinatura|preço|você|também|já|"
    r"novela|microdrama|brasil|notícias|brasileir[oa])\b", re.I)
_ES_WORDS = re.compile(
    r"\b(con|más|dónde|cuándo|precio|usted|también|ya|novela|"
    r"mercado mexicano|mexican[oa]|español)\b", re.I)


def _locale(query: str) -> tuple[str, str, str]:
    """按查询语言选 hl/gl/ceid（复用统一语种识别，剔除 URL/.com 误判）。"""
    lang = detect_locale_lang(query)
    if lang == "pt":
        return "pt-BR", "BR", "BR:pt-419"
    if lang == "es":
        return "es-419", "MX", "MX:es-419"
    if lang == "zh":
        return "zh-CN", "CN", "CN:zh-Hans"
    return "en-US", "US", "US:en"


def _timeout() -> float:
    """单次等待上限（秒），SEARCHBRAIN_GNEWS_TIMEOUT_S 可覆盖（实测 0.6~1.2s）。"""
    try:
        v = float(os.environ.get("SEARCHBRAIN_GNEWS_TIMEOUT_S", "10"))
    except ValueError:
        return 10.0
    return v if 3.0 <= v <= 60.0 else 10.0


def _iso_pubdate(raw: str) -> str | None:
    """把 RSS RFC-2822 pubDate 归一为 UTC ISO 字符串，便于限时过滤。"""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        dt = _email_utils.parsedate_to_datetime(text)
        if dt.tzinfo is not None:
            dt = dt.astimezone(_email_utils.datetime.timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return text


class GoogleNewsProvider(SearchProvider):
    name = "gnews"
    # pt/es 是它的主场（本地语报道），global 让它也能服务英文题；
    # 不打 zh 标记：中文题的本地源已由 deepseek_search/glm 覆盖，不必让它挤进来。
    capabilities = {"search_web", "news", "pt", "es", "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"           # 免 key、免额度
    latency_class = "fast"     # 实测 0.6~1.2s
    evidence_mode = "urls"

    def search(self, request: SearchRequest) -> ProviderResult:
        hl, gl, ceid = _locale(request.query)
        qs = urllib.parse.urlencode({"q": request.query, "hl": hl, "gl": gl,
                                     "ceid": ceid})
        req = urllib.request.Request(
            f"{_URL}?{qs}", headers={"User-Agent": _UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout(_timeout())) as r:
                raw = r.read()
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": f"parse {exc}"[:200]})

        items: list[SearchItem] = []
        limit = request.max_results or 10
        for node in root.iter("item"):
            link = (node.findtext("link") or "").strip()
            if not link:
                continue
            title = _html.unescape((node.findtext("title") or "").strip())
            # 媒体名留在标题里（证据层只保留 title/url/snippet，" - 媒体名"
            # 是用户判断可信度最直接的线索），同时单独抽出来备用。
            publisher = ""
            m = re.match(r"^(.*\S)\s+-\s+([^-]{2,40})$", title)
            if m:
                publisher = m.group(2).strip()
            snippet = _html.unescape(
                re.sub(r"<[^>]+>", " ", node.findtext("description") or ""))
            snippet = re.sub(r"\s+", " ", snippet).strip()
            items.append(SearchItem(
                title=title or link, url=link,
                snippet=(snippet or publisher)[:240],
                source=publisher or self.name,
                published_at=_iso_pubdate(node.findtext("pubDate") or "")))
            if len(items) >= limit:
                break
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0,
                              raw_metadata={"locale": hl})
