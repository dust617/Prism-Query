"""免 Key 垂直/兜底搜索源：Hacker News (Algolia)、GitHub、Wikipedia、OpenAlex。

统一约束：
  - 全免 Key / 零额外依赖（stdlib only）；GitHub 可选读 GITHUB_TOKEN（KEYLESS 模式自动屏蔽）。
  - 任何网络/解析/限流/HTTP 200 内嵌错误一律转为 raw_metadata["error"]（含 retry_after_s），
    绝不抛未捕获异常，确保熔断器立即生效并自动切换至下一个搜索源。
  - 拼接日期/域过滤条件前先为过滤后缀预留长度，避免截断丢条件。
"""
from __future__ import annotations

import datetime as _dt
import html as _html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPException

from ..config import get_key
from ..models import ProviderResult, SearchItem, SearchRequest
from ..timing import timeout
from .base import SearchProvider

_UA = "SearchBrain/0.2 (+https://github.com/dust617/Prism-Query)"
_ZH = re.compile(r"[\u4e00-\u9fff]")
_TAG_RE = re.compile(r"<[^>]+>")
_GH_ISSUE = re.compile(r"\b(?:issue|issues|bug|error|exception|crash)\b|报错|崩溃|踩坑|问题", re.I)
_GH_FILLER = re.compile(
    r"(?:\b(?:github|repository|repo|repos|open\s*source|stars?|issues?)\b|"
    r"某|开源项目|项目仓库|仓库|活跃度|多不多|怎么样|和|的|吗|呢)",
    re.I,
)


def _http_error_meta(exc: urllib.error.HTTPError) -> dict:
    meta: dict = {"error": f"HTTP {exc.code}"}
    headers = exc.headers or {}
    retry = headers.get("Retry-After", "")
    if retry and str(retry).strip().isdecimal() and len(str(retry).strip()) <= 6:
        meta["retry_after_s"] = int(str(retry).strip())
    elif exc.code in (403, 429):
        rem = headers.get("X-RateLimit-Remaining", "")
        reset = headers.get("X-RateLimit-Reset", "")
        if str(rem).strip() == "0" and str(reset).strip().isdecimal():
            wait = max(60, min(int(str(reset).strip()) - int(time.time()), 3600))
            meta["retry_after_s"] = wait
            meta["error"] = f"HTTP {exc.code} rate limit"
    try:
        exc.close()
    except Exception:
        pass
    return meta


def _embedded_error(data: object) -> str:
    """识别 HTTP 200 响应体中的内嵌错误：合并根级与 error 内部数值状态码（如 429/401/403）及业务码。"""
    if not isinstance(data, dict):
        return "invalid json root"
    root_status = next(
        (data.get(k) for k in ("status", "statusCode", "code")
         if isinstance(data.get(k), int) and data.get(k) >= 400),
        None,
    )
    err = data.get("error")
    if isinstance(err, dict):
        parts: list[str] = []
        inner_status = next(
            (err.get(k) for k in ("status", "statusCode", "code")
             if isinstance(err.get(k), int) and err.get(k) >= 400),
            None,
        )
        num_status = inner_status or root_status
        if num_status is not None:
            parts.append(f"HTTP {num_status}")
        code = err.get("code")
        if code is not None and code != num_status:
            parts.append(f"HTTP {code}" if isinstance(code, int) else str(code))
        msg = err.get("message") or err.get("info") or ""
        if msg:
            parts.append(str(msg))
        elif not parts:
            parts.append(str(err))
        return " ".join(parts)[:240]
    if isinstance(err, str) and err.strip():
        return (f"HTTP {root_status} {err}".strip() if root_status is not None else err.strip())[:240]
    if root_status is not None:
        msg = data.get("message") or data.get("msg") or f"HTTP {root_status}"
        return f"HTTP {root_status} {msg}"[:240]
    if data.get("success") is False:
        msg = data.get("message") or data.get("msg") or data.get("detail") or "upstream error"
        return str(msg)[:240]
    return ""


def _clean_html(text: str) -> str:
    return re.sub(r"\s+", " ", _html.unescape(_TAG_RE.sub(" ", text or ""))).strip()


def _join_bounded(base_query: str, suffix: str | list[str], max_len: int) -> str:
    """保留查询核心正文（至少保留一半上限或完整正文），剩余空间仅追加完整过滤项，不足交由本地 filter_items 兜底。"""
    base = (base_query or "").strip()
    tokens = [t.strip() for t in (suffix if isinstance(suffix, list) else [suffix]) if t and t.strip()]
    if not tokens:
        return base[:max_len]
    # 先确定正文保底长度：绝不被大量 site: 挤空查询主题
    min_base = min(len(base), max(80, max_len // 2))
    full_suffix = " ".join(tokens)
    if len(base) + 1 + len(full_suffix) <= max_len:
        return f"{base} {full_suffix}".strip()
    # 尝试保留尽量长的正文 + 全部完整过滤项
    if len(full_suffix) + 1 + min_base <= max_len:
        avail = max_len - len(full_suffix) - 1
        return f"{base[:avail].strip()} {full_suffix}".strip()
    # 过滤项本身过长（如 18 个域名）：保住正文，仅附装得下的完整过滤项
    kept_base = base[:min(len(base), max_len // 2)].strip()
    out = kept_base
    for tok in tokens:
        cand = f"{out} {tok}".strip() if out else tok
        if len(cand) <= max_len:
            out = cand
    return out[:max_len]


class HackerNewsProvider(SearchProvider):
    """Hacker News Algolia API：免 Key、极快，覆盖英文技术/AI 工具真实社区口碑。"""
    name = "hn"
    capabilities = {"search_web", "search_social", "community", "technical",
                    "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"
    latency_class = "fast"

    def search(self, request: SearchRequest) -> ProviderResult:
        endpoint = ("https://hn.algolia.com/api/v1/search_by_date"
                    if request.freshness_days else "https://hn.algolia.com/api/v1/search")
        params: dict[str, str] = {
            "query": request.query[:250],
            "tags": "story",
            "hitsPerPage": str(max(1, min(request.max_results, 15))),
        }
        if request.freshness_days:
            cutoff = int(time.time()) - request.freshness_days * 86400
            params["numericFilters"] = f"created_at_i>{cutoff}"
        url = f"{endpoint}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout(6)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items: list[SearchItem] = []
        for hit in (data.get("hits") or [])[:request.max_results]:
            if not isinstance(hit, dict):
                continue
            oid = str(hit.get("objectID") or "").strip()
            hn_url = f"https://news.ycombinator.com/item?id={oid}" if oid else ""
            raw_url = hit.get("url")
            item_url = (raw_url.strip() if isinstance(raw_url, str) and raw_url.strip() else hn_url)
            if not item_url.startswith(("http://", "https://")):
                continue
            title = str(hit.get("title") or hit.get("story_title") or item_url).strip()
            pts = hit.get("points") or 0
            cmts = hit.get("num_comments") or 0
            body = _clean_html(str(hit.get("story_text") or ""))
            meta_prefix = f"[HN {pts} points, {cmts} comments]"
            if hn_url and item_url != hn_url:
                meta_prefix += f" ({hn_url})"
            snippet = f"{meta_prefix} {body}".strip()[:600]
            pub = hit.get("created_at")
            items.append(SearchItem(
                title=title, url=item_url, snippet=snippet, source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0)


class GitHubSearchProvider(SearchProvider):
    """GitHub REST Search API：免 Key（10次/分）或可选 GITHUB_TOKEN（30次/分）。"""
    name = "github"
    capabilities = {"search_web", "search_code", "technical", "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"
    latency_class = "fast"

    def search(self, request: SearchRequest) -> ProviderResult:
        is_issue = bool(_GH_ISSUE.search(request.query))
        cleaned = re.sub(r"\s+", " ", _GH_FILLER.sub(" ", request.query)).strip()
        base_q = cleaned or request.query.strip()
        if not base_q or len(base_q) < 2:
            return ProviderResult(provider=self.name, query=request.query,
                                  items=[], estimated_cost=0.0)
        suffix = ""
        if request.freshness_days:
            day = (_dt.datetime.now(_dt.timezone.utc)
                   - _dt.timedelta(days=request.freshness_days)).strftime("%Y-%m-%d")
            suffix = f"{'updated' if is_issue else 'pushed'}:>={day}"
        q = _join_bounded(base_q, suffix, 250)
        endpoint = ("https://api.github.com/search/issues"
                    if is_issue else "https://api.github.com/search/repositories")
        params = urllib.parse.urlencode({
            "q": q,
            "per_page": str(max(1, min(request.max_results, 10))),
        })
        headers = {
            "User-Agent": _UA,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        token = get_key("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{endpoint}?{params}", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout(6)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items: list[SearchItem] = []
        for row in (data.get("items") or [])[:request.max_results]:
            if not isinstance(row, dict):
                continue
            raw_url = row.get("html_url")
            if not isinstance(raw_url, str):
                continue
            html_url = raw_url.strip()
            if not html_url.startswith(("http://", "https://")):
                continue
            if is_issue:
                title = str(row.get("title") or html_url).strip()
                state = row.get("state") or ""
                cmts = row.get("comments") or 0
                body = re.sub(r"\s+", " ", str(row.get("body") or "")).strip()
                snippet = f"[{state}, {cmts} comments] {body}".strip()[:600]
                pub = row.get("updated_at") or row.get("created_at")
            else:
                full_name = str(row.get("full_name") or html_url).strip()
                stars = row.get("stargazers_count") or 0
                forks = row.get("forks_count") or 0
                open_issues = row.get("open_issues_count") or 0
                lang = row.get("language") or ""
                pushed = str(row.get("pushed_at") or "")[:10]
                desc = str(row.get("description") or "").strip()
                title = f"{full_name} ({stars}★)"
                parts = [f"★{stars}", f"forks:{forks}", f"issues:{open_issues}"]
                if lang:
                    parts.append(lang)
                if pushed:
                    parts.append(f"pushed:{pushed}")
                snippet = f"{' · '.join(parts)} — {desc}" if desc else " · ".join(parts)
                snippet = snippet[:600]
                pub = row.get("pushed_at") or row.get("updated_at")
            items.append(SearchItem(
                title=title, url=html_url, snippet=snippet, source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0)


class WikipediaProvider(SearchProvider):
    """Wikipedia MediaWiki Search API：免 Key、中英双语、稳定的实体/百科兜底源。"""
    name = "wikipedia"
    capabilities = {"search_web", "zh", "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"
    latency_class = "fast"

    def search(self, request: SearchRequest) -> ProviderResult:
        lang = "zh" if _ZH.search(request.query) else "en"
        params = urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": request.query[:240],
            "srlimit": str(max(1, min(request.max_results, 8))),
            "format": "json",
            "utf8": "1",
        })
        url = f"https://{lang}.wikipedia.org/w/api.php?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout(6)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        rows = (data.get("query") or {}).get("search") or []
        items: list[SearchItem] = []
        for row in rows[:request.max_results]:
            if not isinstance(row, dict):
                continue
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            slug = urllib.parse.quote(title.replace(" ", "_"), safe="()/:")
            page_url = f"https://{lang}.wikipedia.org/wiki/{slug}"
            snippet = _clean_html(str(row.get("snippet") or ""))[:600]
            ts = row.get("timestamp")
            items.append(SearchItem(
                title=f"{title} - Wikipedia", url=page_url, snippet=snippet,
                source=self.name, published_at=ts if isinstance(ts, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0)


def _reconstruct_abstract(inv: object) -> str:
    if not isinstance(inv, dict) or not inv:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inv.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pairs.append((pos, word))
    if not pairs:
        return ""
    pairs.sort(key=lambda x: x[0])
    return " ".join(w for _, w in pairs[:120])


class OpenAlexProvider(SearchProvider):
    """OpenAlex 开放学术索引 API：免 Key、高限额，补论文与科研调研场景。"""
    name = "openalex"
    capabilities = {"search_web", "research", "academic", "global", "free", "cheap"}
    cost_level = "low"
    billing = "free"
    latency_class = "fast"

    def search(self, request: SearchRequest) -> ProviderResult:
        params: dict[str, str] = {
            "search": request.query[:250],
            "per-page": str(max(1, min(request.max_results, 10))),
            "select": "id,doi,title,publication_date,cited_by_count,primary_location,locations,abstract_inverted_index,authorships",
        }
        if request.freshness_days:
            day = (_dt.datetime.now(_dt.timezone.utc)
                   - _dt.timedelta(days=request.freshness_days)).strftime("%Y-%m-%d")
            params["filter"] = f"from_publication_date:{day}"
        url = f"https://api.openalex.org/works?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout(8)) as r:
                data = json.loads(r.read().decode("utf-8", "ignore"))
        except urllib.error.HTTPError as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata=_http_error_meta(exc))
        except Exception as exc:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": str(exc)[:200] or type(exc).__name__})

        emb = _embedded_error(data)
        if emb:
            return ProviderResult(provider=self.name, query=request.query,
                                  raw_metadata={"error": emb})
        items: list[SearchItem] = []
        for work in (data.get("results") or [])[:request.max_results]:
            if not isinstance(work, dict):
                continue
            loc = work.get("primary_location") or {}
            cand_urls: list[str] = []
            for raw_u in (
                loc.get("landing_page_url") if isinstance(loc, dict) else None,
                work.get("doi"),
                work.get("id"),
            ):
                if isinstance(raw_u, str) and raw_u.strip().startswith(("http://", "https://")):
                    cand_urls.append(raw_u.strip())
            for extra_loc in (work.get("locations") or []):
                if isinstance(extra_loc, dict):
                    lu = extra_loc.get("landing_page_url")
                    if isinstance(lu, str) and lu.strip().startswith(("http://", "https://")) and lu.strip() not in cand_urls:
                        cand_urls.append(lu.strip())
            if not cand_urls:
                continue
            work_url = ""
            if request.domains:
                wanted = tuple(d.casefold().strip(". ") for d in request.domains)
                for cu in cand_urls:
                    host = (urllib.parse.urlsplit(cu).hostname or "").casefold()
                    if any(host == w or host.endswith("." + w) for w in wanted):
                        work_url = cu
                        break
            if not work_url:
                # 默认优先 DOI，其次主落地页与 OpenAlex ID
                work_url = next((u for u in cand_urls if "doi.org" in u), cand_urls[0])
            title = str(work.get("title") or work_url).strip()
            cites = work.get("cited_by_count") or 0
            pub = work.get("publication_date")
            authors = []
            for a in (work.get("authorships") or [])[:3]:
                if isinstance(a, dict) and isinstance(a.get("author"), dict):
                    nm = a["author"].get("display_name")
                    if isinstance(nm, str) and nm:
                        authors.append(nm)
            abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
            head = f"[Citations: {cites}" + (f" · {', '.join(authors)}" if authors else "") + "]"
            snippet = f"{head} {abstract}".strip()[:700]
            items.append(SearchItem(
                title=title, url=work_url, snippet=snippet, source=self.name,
                published_at=pub if isinstance(pub, str) else None,
            ))
        return ProviderResult(provider=self.name, query=request.query,
                              items=items, estimated_cost=0.0)
