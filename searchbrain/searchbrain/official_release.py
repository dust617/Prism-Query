"""当前/最新版本题直接读官网发布清单。

搜索摘要会把旧补丁、预发布和当前稳定版混在一起。Python 与 Node.js
优先读各自官方清单；其余主流语言/框架/数据库及主清单异常时回退到
免 Key 的 endoflife.date 公开 JSON API（第三方索引，不冒充官网）。
"""
from __future__ import annotations

import json
import re
import urllib.request

from .models import Evidence
from .timing import timeout

_NODE = re.compile(r"node\.?js", re.I)
_PYTHON = re.compile(r"(?<![A-Za-z0-9_])python(?![A-Za-z0-9_])", re.I)
# 不用 Unicode \b（中文紧邻 LTS 如“当前LTS版本”会被当成同一词字符）
_LTS = re.compile(r"(?<![A-Za-z0-9])lts(?![A-Za-z0-9])|长期支持", re.I)
_VERSION = re.compile(r"版本|最新版|稳定版|长期支持|(?<![A-Za-z0-9])(?:version|release|stable|lts)(?![A-Za-z0-9])", re.I)
_OTHER_TASK = re.compile(r"怎么|如何|安装|支持哪些|兼容|对比|比较|计划|时间表|生命周期|特性|更新日志|"
                         r"\b(?:how to|install|compatib\w*|compare|schedule|roadmap|changelog|release notes|eol)\b", re.I)
# 常见非目标复合词（含连字符/空格，避免把 Pokémon GO、React-Native 等误判）
_FALSE_COMPOUND = re.compile(
    r"pok[eé]mon[\s-]*go|cs:?go|(?<![A-Za-z0-9])go[\s-]+kart(?![A-Za-z0-9])|"
    r"react[\s-]+native|vue[\s-]+router|(?<![A-Za-z0-9])nuxt(?![A-Za-z0-9])|"
    r"ruby[\s-]+on[\s-]+rails|php[\s-]*myadmin|spring[\s-]+boot|angular[\s-]*js|next[\s-]+gen",
    re.I,
)
# 指定具体分支/主版本（如 Redis 6.2 / v6.2 / 6.2.x、PostgreSQL 15）时不套用全局最新版模板
_PINNED_BRANCH = re.compile(
    r"(?<![A-Za-z0-9.])v?\d+\.\d+(?:\.(?:\d+|x))?(?![A-Za-z0-9.])|"
    r"(?:python|node\.?js|go(?:lang)?|rust|ruby|php|react|vue|next\.?js|angular|typescript|"
    r"django|postgres(?:ql)?|mysql|redis|mongodb|kubernetes|k8s|ubuntu|debian|nginx|bun|deno|electron|\.net|dotnet)"
    r"[\s-]+v?\d{1,3}(?:\.x)?(?![\dA-Za-z])",
    re.I,
)
_PRE = re.compile(
    r"(?:^|[-._\s]+)(?:alpha|beta|rc|pre|dev|nightly)(?:\d*|\b)(?![A-Za-z])|\d+(?:a|b|rc)\d+\b",
    re.I,
)
# 精确区分完整预发布后缀（如 3.16.0rc1 / 3.13.0-rc1 / 3.13.0  rc1），
# 绝不把 “Python 3.13.0 and” 中的 and 误认成 alpha 后缀 a。
_PY_VER = re.compile(
    r"Python\s+(\d+\.\d+\.\d+)(?:(?P<pre_tight>(?:a|b|rc)\d+\b)|[-._\s]+(?P<pre_sep>(?:alpha|beta|rc|pre|dev)\d*\b|(?:a|b)\d+\b))?",
    re.I,
)
_PRE_LINE = re.compile(r"(\d+\.\d+)\s+pre-release", re.I)
_STATUS_ROW = re.compile(
    r'class="release-version"[^>]*>\s*(?:Python\s+)?(\d+\.\d+)\s*'
    r'.*?class="release-status"[^>]*>\s*([^<]+)',
    re.I | re.S,
)
_UA = "SearchBrain/0.2"

# endoflife.date 覆盖的主流开发产品：(正则, slug, 展示名)
_EOL_PRODUCTS: tuple[tuple[re.Pattern, str, str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9_])(?:golang|go\s*语言|go)(?![A-Za-z0-9_])", re.I), "go", "Go"),
    (re.compile(r"(?<![A-Za-z0-9_])rust(?![A-Za-z0-9_])", re.I), "rust", "Rust"),
    (re.compile(r"(?<![A-Za-z0-9_])ruby(?![A-Za-z0-9_])", re.I), "ruby", "Ruby"),
    (re.compile(r"(?<![A-Za-z0-9_])php(?![A-Za-z0-9_])", re.I), "php", "PHP"),
    (re.compile(r"(?<![A-Za-z0-9_])react(?![A-Za-z0-9_])", re.I), "react", "React"),
    (re.compile(r"(?<![A-Za-z0-9_])vue(?:\.?js)?(?![A-Za-z0-9_])", re.I), "vue", "Vue"),
    (re.compile(r"(?<![A-Za-z0-9_])next\.?js(?![A-Za-z0-9_])", re.I), "nextjs", "Next.js"),
    (re.compile(r"(?<![A-Za-z0-9_])angular(?![A-Za-z0-9_])", re.I), "angular", "Angular"),
    (re.compile(r"(?<![A-Za-z0-9_])typescript(?![A-Za-z0-9_])", re.I), "typescript", "TypeScript"),
    (re.compile(r"(?<![A-Za-z0-9_])django(?![A-Za-z0-9_])", re.I), "django", "Django"),
    (re.compile(r"(?<![A-Za-z0-9_])postgres(?:ql)?(?![A-Za-z0-9_])", re.I), "postgresql", "PostgreSQL"),
    (re.compile(r"(?<![A-Za-z0-9_])mysql(?![A-Za-z0-9_])", re.I), "mysql", "MySQL"),
    (re.compile(r"(?<![A-Za-z0-9_])redis(?![A-Za-z0-9_])", re.I), "redis", "Redis"),
    (re.compile(r"(?<![A-Za-z0-9_])mongodb(?![A-Za-z0-9_])", re.I), "mongodb", "MongoDB"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:kubernetes|k8s)(?![A-Za-z0-9_])", re.I), "kubernetes", "Kubernetes"),
    (re.compile(r"(?<![A-Za-z0-9_])ubuntu(?![A-Za-z0-9_])", re.I), "ubuntu", "Ubuntu"),
    (re.compile(r"(?<![A-Za-z0-9_])debian(?![A-Za-z0-9_])", re.I), "debian", "Debian"),
    (re.compile(r"(?<![A-Za-z0-9_])nginx(?![A-Za-z0-9_])", re.I), "nginx", "Nginx"),
    (re.compile(r"(?<![A-Za-z0-9_])bun(?![A-Za-z0-9_])", re.I), "bun", "Bun"),
    (re.compile(r"(?<![A-Za-z0-9_])deno(?![A-Za-z0-9_])", re.I), "deno", "Deno"),
    (re.compile(r"(?<![A-Za-z0-9_])electron(?![A-Za-z0-9_])", re.I), "electron", "Electron"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:\.net|dotnet)(?![A-Za-z0-9_])", re.I), "dotnet", ".NET"),
)


def _ver_key(version: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", version)
    return tuple(int(n) for n in nums) if nums else (0,)


def _is_prerelease(version: str) -> bool:
    return bool(_PRE.search(version or ""))


def _lookup_eol(query: str, slug: str, display: str,
                fetch=None) -> tuple[str, Evidence] | None:
    url = f"https://endoflife.date/api/{slug}.json"
    raw = (fetch or _fetch)(url)
    if not raw:
        return None
    try:
        cycles = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(cycles, list):
        return None
    return eol_fact(query, slug, display, cycles)


def eol_fact(query: str, slug: str, display: str,
             cycles: list) -> tuple[str, Evidence] | None:
    """从 endoflife.date 周期列表提取最新稳定版或 LTS 版本。找不到 LTS 时返回 None 交回搜索。"""
    want_lts = bool(_LTS.search(query))
    valid = [c for c in cycles if isinstance(c, dict)
             and isinstance(c.get("latest"), str) and c["latest"].strip()
             and not _is_prerelease(c["latest"])]
    if not valid:
        return None
    if want_lts:
        lts_rows = [c for c in valid if c.get("lts") not in (None, False, "")]
        if not lts_rows:
            return None  # 没有 LTS 分支时绝不拿普通版本冒充 LTS
        chosen = max(lts_rows, key=lambda c: _ver_key(str(c["latest"])))
    else:
        chosen = max(valid, key=lambda c: _ver_key(str(c["latest"])))
    latest = str(chosen["latest"]).strip()
    if not latest:
        return None
    rel_date = str(chosen.get("latestReleaseDate") or chosen.get("releaseDate") or "")
    source = f"https://endoflife.date/{slug}"
    zh = bool(re.search(r"[\u4e00-\u9fff]", query))
    if want_lts:
        title = f"{display} {latest} LTS (endoflife.date)"
        date_part = f"（发布日期 {rel_date}）" if rel_date else ""
        answer = (f"{display} 当前 LTS 稳定版是 {latest}{date_part}。来源：{source}"
                  if zh else
                  f"The current {display} LTS release is {latest}"
                  + (f" (released {rel_date})." if rel_date else ".")
                  + f" Source: {source}")
    else:
        title = f"{display} {latest} (endoflife.date)"
        date_part = f"（发布日期 {rel_date}）" if rel_date else ""
        answer = (f"{display} 最新稳定版是 {latest}{date_part}。来源：{source}"
                  if zh else
                  f"The latest stable {display} release is {latest}"
                  + (f" (released {rel_date})." if rel_date else ".")
                  + f" Source: {source}")
    # 第三方维护的版本索引：如实标注 technical/endoflife，不冒充官方站。
    ev = Evidence(
        url=source, title=title, snippet=answer, source_type="technical",
        provider="endoflife", relevance=0.95, authority=0.85,
    )
    return answer, ev


def lookup_official_release(query: str, fetch=None):
    """返回 (答案, 证据)；不是这类问题、指定特定分支、命中复合误判或读取失败时返回 None。"""
    if (not query or not _VERSION.search(query) or _OTHER_TASK.search(query)
            or _FALSE_COMPOUND.search(query) or _PINNED_BRANCH.search(query)
            or not re.search(r"当前|最新|现在|稳定版|(?<![A-Za-z0-9])(?:lts|current|latest)(?![A-Za-z0-9])", query, re.I)):
        return None
    node, python = bool(_NODE.search(query)), bool(_PYTHON.search(query))
    eol_hits = [(slug, display) for pat, slug, display in _EOL_PRODUCTS if pat.search(query)]
    matched_count = int(node) + int(python) + len(eol_hits)
    if matched_count != 1:
        return None  # 不让单产品模板替代比较或其它问题。
    if node:
        raw = (fetch or _fetch)("https://nodejs.org/dist/index.json")
        if raw:
            try:
                data = json.loads(raw)
                res = node_fact(query, data if isinstance(data, list) else [])
                if res:
                    return res
            except json.JSONDecodeError:
                pass
        return _lookup_eol(query, "nodejs", "Node.js", fetch=fetch) if fetch is None else None
    if python:
        raw = (fetch or _fetch)("https://www.python.org/downloads/")
        if raw:
            res = python_fact(query, raw)
            if res:
                return res
        return _lookup_eol(query, "python", "Python", fetch=fetch) if fetch is None else None
    slug, display = eol_hits[0]
    return _lookup_eol(query, slug, display, fetch=fetch)


def _fetch(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout(5)) as resp:
            data = resp.read(2_000_000)
    except Exception:
        return None
    return data.decode("utf-8", "ignore")


def node_fact(query: str, releases: list) -> tuple[str, Evidence] | None:
    """从 Node.js 发布列表按语义版本降序选最新稳定版或 Active LTS（不依赖列表排序）。"""
    want_lts = bool(_LTS.search(query))
    candidates: list[dict] = []
    for item in releases:
        if not isinstance(item, dict):
            continue
        version = str(item.get("version") or "").strip()
        if not version or _is_prerelease(version):
            continue
        lts = item.get("lts")
        if want_lts and not (isinstance(lts, str) and lts.strip()):
            continue
        candidates.append(item)
    if not candidates:
        return None
    chosen = max(candidates, key=lambda it: _ver_key(str(it.get("version") or "")))
    version = str(chosen.get("version"))
    date = str(chosen.get("date") or "")
    lts = chosen.get("lts")
    zh = bool(re.search(r"[\u4e00-\u9fff]", query))
    if want_lts and isinstance(lts, str):
        title = f"Node.js {version} Active LTS ({lts})"
        answer = (f"Node.js 当前 Active LTS 是 {version}（代号 {lts}，发布日期 {date}）。"
                  if zh else
                  f"The current Node.js Active LTS is {version} ({lts}, released {date}).")
    else:
        title = f"Node.js {version}"
        answer = (f"Node.js 最新稳定版是 {version}（发布日期 {date}）。"
                  if zh else
                  f"The latest stable Node.js release is {version} (released {date}).")
    source = "https://nodejs.org/dist/index.json"
    answer += f"来源：{source}" if zh else f" Source: {source}"
    return answer, _evidence(source, title, answer)


def _pre_release(html: str) -> str | None:
    """官网版本表把版本号和 pre-release 拆在两个标签里，纯文本里则挨在一起。"""
    for match in _STATUS_ROW.finditer(html):
        status = match.group(2).strip().lower()
        if "pre-release" in status or "prerelease" in status:
            return match.group(1)
    plain = _PRE_LINE.search(html)
    return plain.group(1) if plain else None


def python_fact(query: str, html: str) -> tuple[str, Evidence] | None:
    # Python 官方不设 LTS 版本分档，询问“Python 当前 LTS 版本”时回退搜索避免误答。
    if _LTS.search(query):
        return None
    stable: list[str] = []
    for match in _PY_VER.finditer(html):
        if match.group("pre_tight") or match.group("pre_sep") or _is_prerelease(match.group(0)):
            continue
        version = match.group(1)
        if version not in stable:
            stable.append(version)
    if not stable:
        return None
    stable.sort(key=_ver_key, reverse=True)
    latest = stable[0]
    previous = None
    parts = latest.split(".")
    if len(parts) == 3:
        prefix = f"{parts[0]}.{int(parts[1]) - 1}."
        previous = next((version for version in stable if version.startswith(prefix)), None)
    pre = _pre_release(html)
    zh = bool(re.search(r"[\u4e00-\u9fff]", query))
    if zh:
        answer = f"Python 最新稳定版是 {latest}。"
        if previous:
            answer += f"上一个维护分支的最新补丁是 {previous}。"
        if pre:
            answer += f"{pre} 仍是预发布版。"
        answer += "来源：https://www.python.org/downloads/"
    else:
        answer = f"The latest stable Python release is {latest}."
        if previous:
            answer += f" The latest patch on the previous branch is {previous}."
        if pre:
            answer += f" {pre} is still a pre-release."
        answer += " Source: https://www.python.org/downloads/"
    return answer, _evidence("https://www.python.org/downloads/", f"Python {latest}", answer)


def _evidence(url: str, title: str, snippet: str) -> Evidence:
    return Evidence(
        url=url, title=title, snippet=snippet, source_type="official_docs",
        provider="official", relevance=1.0, authority=1.0,
    )
