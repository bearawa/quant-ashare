"""新闻快讯拉取器 - 替代原浏览器插件, 直接 HTTP 抓取写入 radar 事件流.

原设计: 浏览器插件抓财联社/同花顺网页 → POST api_server → memory.db.
现设计: 本模块定时直连东财快讯 (无鉴权公开 JSON) → 归一化 → memory.db,
        无需插件、无需 FastAPI. 由 scripts/radar_pull.py 定时调用.

纯 requests + curl 兜底 (对齐 em_direct.py / dazi_monitor.py 的一贯做法),
不引 akshare, 保持最小安装.

产出的事件 dict 结构对齐 memory.storage.MemoryStore.add_radar_events:
    { id, source, ts, code?, title, tags, score, url }
按 source+id 幂等去重, 重复轮询安全.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import requests

_ROOT = Path(__file__).resolve().parent.parent
_NAME2CODE_CACHE = _ROOT / "cache" / "name2code.json"

# 东财全球财经快讯 (kuaixun 102 频道), UTF-8 JSONP: var ajaxResult={...LivesList...}
_EASTMONEY_KUAIXUN = (
    "https://newsapi.eastmoney.com/kuaixun/v1/getlist_102_ajaxResult_50_1_.html"
)
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36",
    "Referer": "https://kuaixun.eastmoney.com/",
}

# 关键词 → 打分 (供 min_score 过滤 / 简报排序; 不是精确信号, 只做粗筛)
_SCORE_KEYWORDS: dict[str, int] = {
    "涨停": 40, "跌停": 35, "中标": 35, "中标候选": 30, "收购": 35, "并购": 30,
    "重组": 35, "借壳": 40, "减持": 30, "增持": 30, "回购": 25, "股权激励": 20,
    "业绩预增": 35, "业绩预告": 25, "预亏": 30, "扭亏": 30, "分红": 15,
    "涨价": 25, "提价": 25, "订单": 25, "签约": 20, "合同": 20, "投产": 20,
    "获批": 25, "获得": 12, "中标金额": 30, "立案": 30, "问询": 20, "停牌": 20,
    "解禁": 25, "破产": 30, "退市": 35, "涉诉": 20, "处罚": 20, "利好": 15,
    "新高": 20, "突破": 15, "龙头": 15, "国产替代": 20, "算力": 20, "机器人": 20,
}
_CODE_RE = re.compile(r"(?<!\d)([603]\d{5}|0\d{5})(?!\d)")


class NewsFeedError(RuntimeError):
    pass


# ---------------- HTTP (requests → curl 兜底) ----------------
def _http_get(url: str, timeout: int = 10) -> str:
    """先 requests, 失败退 curl subprocess (Windows 偶发连接问题)."""
    try:
        r = requests.get(url, headers=_HEADERS, timeout=timeout)
        r.raise_for_status()
        return r.content.decode("utf-8", errors="replace")
    except Exception as e_req:  # noqa: BLE001
        try:
            hdr = []
            for k, v in _HEADERS.items():
                hdr += ["-H", f"{k}: {v}"]
            out = subprocess.run(
                ["curl", "-s", "--max-time", str(timeout), *hdr, url],
                capture_output=True, timeout=timeout + 5,
            )
            if out.returncode == 0 and out.stdout:
                return out.stdout.decode("utf-8", errors="replace")
            raise NewsFeedError(f"curl rc={out.returncode}")
        except Exception as e_curl:  # noqa: BLE001
            raise NewsFeedError(
                f"requests({e_req}) + curl({e_curl}) 均失败"
            ) from e_curl


def _parse_jsonp(text: str) -> dict:
    """剥 'var ajaxResult=' 前缀 + 尾分号, 取花括号体 json.loads."""
    text = text.strip()
    lo, hi = text.find("{"), text.rfind("}")
    if lo < 0 or hi <= lo:
        raise NewsFeedError("响应无 JSON 体")
    return json.loads(text[lo:hi + 1])


def _showtime_to_ts(s: str) -> int:
    """'2026-07-09 11:17:11' → 秒级 epoch (本地 Asia/Shanghai); 失败退 now."""
    try:
        return int(time.mktime(time.strptime(s.strip(), "%Y-%m-%d %H:%M:%S")))
    except Exception:  # noqa: BLE001
        return int(time.time())


def _score_and_tags(text: str) -> tuple[int, list[str]]:
    hits = [kw for kw in _SCORE_KEYWORDS if kw in text]
    score = min(100, sum(_SCORE_KEYWORDS[kw] for kw in hits))
    return score, hits


# ---------------- 名称→代码解析 (快讯标题多是公司名, 无数字代码) ----------------
_NAME2CODE: dict[str, str] | None = None
_NAME_SORTED: list[tuple[str, str]] | None = None


def _load_klineshare():
    """importlib 按路径加载 klineshare (news_feed 本身也是被 importlib 单独加载的)."""
    spec = importlib.util.spec_from_file_location(
        "ks_for_news", _ROOT / "data_adapter" / "klineshare.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _build_name2code() -> dict[str, str]:
    """全市场 name→code 映射, 缓存到 cache/name2code.json (7 天). 拉不到退回旧缓存/空."""
    try:                                               # 先用未过期缓存, 免每次拉全市场
        if (_NAME2CODE_CACHE.exists()
                and time.time() - _NAME2CODE_CACHE.stat().st_mtime < 7 * 86400):
            return json.loads(_NAME2CODE_CACHE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        pass
    for line in (_ROOT / ".env").read_text(encoding="utf-8").splitlines() \
            if (_ROOT / ".env").exists() else []:      # klineshare 需 key
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
    try:
        ks = _load_klineshare()
        m = {s["name"]: s["code"] for s in ks.list_stocks(("sh", "sz"))
             if s.get("name") and s.get("code")}
        if m:
            _NAME2CODE_CACHE.parent.mkdir(parents=True, exist_ok=True)
            _NAME2CODE_CACHE.write_text(
                json.dumps(m, ensure_ascii=False), encoding="utf-8")
        return m
    except Exception:  # noqa: BLE001
        try:                                           # 网络失败: 退回过期缓存
            return json.loads(_NAME2CODE_CACHE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}


def resolve_code(text: str, existing: str = "") -> str:
    """从标题里认出公司名 → 返回代码. 已有数字代码则原样保留.

    策略: 全市场股票名按长度降序, 最长者优先匹配 (长名更具体, 少误判);
    只匹配长度≥3 的名, 避开 '万科A' 这类过短名带来的噪音. 认不出返回 ''.
    """
    if existing:
        return existing
    global _NAME2CODE, _NAME_SORTED
    if _NAME2CODE is None:
        _NAME2CODE = _build_name2code()
        _NAME_SORTED = sorted(_NAME2CODE.items(), key=lambda kv: -len(kv[0]))
    for name, code in (_NAME_SORTED or []):
        if len(name) >= 3 and name in text:
            return code
    return ""


# ---------------- 东财快讯 ----------------
def fetch_eastmoney_kuaixun(timeout: int = 10) -> list[dict]:
    """拉一页东财全球财经快讯 (约 50 条), 归一化为 radar 事件 dict 列表."""
    text = _http_get(_EASTMONEY_KUAIXUN, timeout=timeout)
    data = _parse_jsonp(text)
    lives = data.get("LivesList") or []
    events: list[dict] = []
    for it in lives:
        raw_id = str(it.get("newsid") or it.get("id") or "")
        if not raw_id:
            continue
        title = (it.get("title") or "").strip()
        digest = (it.get("digest") or "").strip()
        blob = f"{title} {digest}"
        m = _CODE_RE.search(blob)
        score, tags = _score_and_tags(blob)
        events.append({
            "id": raw_id,
            "source": "eastmoney_kuaixun",
            "ts": _showtime_to_ts(it.get("showtime") or ""),
            "code": resolve_code(blob, m.group(1) if m else ""),
            "title": title or digest,
            "tags": tags,
            "score": score,
            "url": it.get("url_w") or it.get("url_m") or "",
        })
    return events


# ---------------- Google News RSS (美国政策/特朗普言论, 免 key 公开只读) ----------------
_US_POLICY_QUERIES = [
    "Trump tariff",
    "Trump China trade",
    "Fed rate decision",
    "US China trade war",
    "White House China policy",
]
_GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"


def _rss_pubdate_to_ts(s: str) -> int:
    """RFC822 pubDate (如 'Wed, 22 Jul 2026 10:00:00 GMT') → 秒级 epoch. 失败退 now."""
    try:
        return int(parsedate_to_datetime(s).timestamp())
    except Exception:  # noqa: BLE001
        return int(time.time())


def fetch_google_news_rss(queries: list[str] | None = None, per_query_limit: int = 8,
                          timeout: int = 10) -> list[dict]:
    """按关键词查 Google News RSS (免 key/免认证公开只读), 归一化为 radar 事件 dict 列表.

    覆盖"美国政策/特朗普言论"这类不在东财快讯里的信号源. 用 stdlib XML 解析,
    不引 feedparser (对齐项目最小安装原则). 单个 query 失败不影响其它 query.
    """
    queries = queries or _US_POLICY_QUERIES
    events: list[dict] = []
    for q in queries:
        url = _GOOGLE_NEWS_RSS.format(q=quote(q))
        try:
            text = _http_get(url, timeout=timeout)
            root = ET.fromstring(text)
        except Exception as e:  # noqa: BLE001
            print(f"[news_feed] google_news_us 查询 '{q}' 失败: {e}")
            continue
        tag0 = q.split()[0].lower()
        for item in root.findall(".//item")[:per_query_limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            if not title or not link:
                continue
            events.append({
                "id": hashlib.md5(link.encode("utf-8")).hexdigest()[:16],
                "source": "google_news_us",
                "ts": _rss_pubdate_to_ts(item.findtext("pubDate") or ""),
                "code": None,
                "title": title,
                "tags": ["us_policy", tag0],
                "score": 20,
                "url": link,
            })
    return events


# ---------------- 多源分发壳 ----------------
_SOURCES = {
    "eastmoney": fetch_eastmoney_kuaixun,
    "google_news_us": fetch_google_news_rss,
}


def fetch_news(sources: Iterable[str] = ("eastmoney",),
               timeout: int = 10) -> list[dict]:
    """按 sources 拉取并合并去重 (按 source+id). 单源失败不影响其它源."""
    seen: set[tuple[str, str]] = set()
    merged: list[dict] = []
    for name in sources:
        fn = _SOURCES.get(name)
        if fn is None:
            continue
        try:
            for e in fn(timeout=timeout):
                key = (e["source"], e["id"])
                if key in seen:
                    continue
                seen.add(key)
                merged.append(e)
        except Exception as e:  # noqa: BLE001
            print(f"[news_feed] 源 {name} 拉取失败: {e}")
    return merged


if __name__ == "__main__":
    evs = fetch_news()
    print(f"拉到 {len(evs)} 条")
    for e in evs[:5]:
        print(f"  {e['score']:>3} [{e['code'] or '----'}] {e['title'][:40]}  {e['tags']}")
