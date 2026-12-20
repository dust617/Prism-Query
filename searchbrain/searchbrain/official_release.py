"""当前/最新版本题直接读官网发布清单。

搜索摘要会把旧补丁、预发布和当前稳定版混在一起。Python 与 Node.js
有稳定的官方清单，命中这类问题时用清单里的版本号作为答案。
"""
from __future__ import annotations

import json
import re
import urllib.request

from .models import Evidence
from .timing import timeout

_NODE = re.compile(r"node\.?js", re.I)
_PYTHON = re.compile(r"(?<![A-Za-z0-9_])python(?![A-Za-z0-9_])", re.I)
_LTS = re.compile(r"\blts\b|长期支持", re.I)
_VERSION = re.compile(r"版本|最新版|稳定版|长期支持|\b(?:version|release|stable|lts)\b", re.I)
_OTHER_TASK = re.compile(r"怎么|如何|安装|支持哪些|兼容|对比|比较|计划|时间表|生命周期|特性|更新日志|"
                         r"\b(?:how to|install|compatib\w*|compare|schedule|roadmap|changelog|release notes|eol)\b", re.I)
_PRE = re.compile(r"(?:alpha|beta|rc)\b", re.I)
_PY_VER = re.compile(r"Python (\d+\.\d+\.\d+)(rc|a|b)?", re.I)
_PRE_LINE = re.compile(r"(\d+\.\d+)\s+pre-release", re.I)
_STATUS_ROW = re.compile(
    r'class="release-version"[^>]*>\s*(?:Python\s+)?(\d+\.\d+)\s*'
    r'.*?class="release-status"[^>]*>\s*([^<]+)',
    re.I | re.S,
)
_UA = "SearchBrain/0.2"


def lookup_official_release(query: str, fetch=None):
    """返回 (答案, 证据)；不是这类问题或官网读失败时返回 None。"""
    if (not query or not _VERSION.search(query) or _OTHER_TASK.search(query)
            or not re.search(r"当前|最新|现在|稳定版|lts|current|latest", query, re.I)):
        return None
    node, python = _NODE.search(query), _PYTHON.search(query)
    if bool(node) == bool(python):
        return None  # 不让单产品模板替代比较或其它问题。
    if node:
        raw = (fetch or _fetch)("https://nodejs.org/dist/index.json")
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return node_fact(query, data if isinstance(data, list) else [])
    if python:
        raw = (fetch or _fetch)("https://www.python.org/downloads/")
        if not raw:
            return None
        return python_fact(query, raw)
    return None


def _fetch(url: str) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout(5)) as resp:
            data = resp.read(2_000_000)
    except Exception:
        return None
    return data.decode("utf-8", "ignore")


def node_fact(query: str, releases: list) -> tuple[str, Evidence] | None:
    want_lts = bool(_LTS.search(query))
    chosen = None
    for item in releases:
        if not isinstance(item, dict):
            continue
        version = str(item.get("version") or "")
        if not version or _PRE.search(version):
            continue
        lts = item.get("lts")
        if want_lts:
            if isinstance(lts, str) and lts:
                chosen = item
                break
            continue
        chosen = item
        break
    if not chosen:
        return None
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
    stable: list[str] = []
    for match in _PY_VER.finditer(html):
        if match.group(2):
            continue
        version = match.group(1)
        if version not in stable:
            stable.append(version)
    if not stable:
        return None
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
