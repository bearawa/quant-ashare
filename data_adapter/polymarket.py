"""Polymarket 宏观基调因子 (Gamma API, 免 key/免认证公开只读).

⚠️ 不做个股级别映射. Polymarket 反映的是宏观事件概率(关税/贸易战/衰退等), 不是
   针对单只股票的信号; 给所有候选股加同一个常数分在数学上不影响排序(常数平移),
   等于白做. 这里只产出一个"宏观基调" tilt ∈ [-1, 1], 由 daily_advisor.py 的
   apply_macro_tilt() 拿去调节【已有 6 个量价因子之间的相对权重】(risk-off 时
   加权低波动/流动性因子, 压低动量类因子) —— 差异化完全来自模型里本来就有、
   且经 ic_panel/daily_review 校验过的客观因子暴露, 不是编个股-事件映射表.

关键词匹配是粗筛, 有已知局限(见 match_macro_markets 文档字符串), 因此:
  - 返回值带逐条命中市场明细, 不是黑箱数字, 供事后审计
  - 调用方(daily_advisor --macro-tilt)默认关闭, 上线后先观察 2-4 周再决定是否转正
"""
from __future__ import annotations

import json
import time

import requests

GAMMA_BASE = "https://gamma-api.polymarket.com"

# 关键词 → 该市场 "Yes" 概率上升对应的宏观含义: +1 risk-off, -1 risk-on
# 刻意只留语义清晰、不易被"否定句"/"阶梯式重复问题"(如 Will 0/1/2/...N cuts happen)
# 带偏的关键词. 不含 rate cut/fed cut 这类会因阶梯问句重复命中同一主题的词.
_KEYWORD_DIRECTIONS: dict[str, int] = {
    "tariff": 1, "trade war": 1, "recession": 1, "government shutdown": 1,
    "invasion": 1, "military conflict": 1,
}


def fetch_active_events(limit: int = 100, max_pages: int = 6, timeout: int = 10) -> list[dict]:
    """分页拉活跃市场事件. 单页/单次失败不影响已拉到的部分."""
    events: list[dict] = []
    for page in range(max_pages):
        try:
            r = requests.get(f"{GAMMA_BASE}/events",
                             params={"active": "true", "closed": "false",
                                    "limit": limit, "offset": page * limit},
                             timeout=timeout)
            r.raise_for_status()
            data = r.json()
        except Exception:
            break
        if not data:
            break
        events.extend(data)
        if len(data) < limit:
            break
    return events


def match_macro_markets(events: list[dict]) -> list[dict]:
    """按关键词过滤市场问题文本, 解析 outcomePrices, 算每个市场的 contribution.

    已知局限(不掩盖, 明确记录):
      1. 纯关键词匹配, 不做语义/否定句识别 (如 "Will X NOT happen" 也会命中 "X" 关键词,
         方向可能与实际相反).
      2. 按 event 去重(同一 event 下常有多个阶梯式重复问题, 如 "Will 0/1/2/...N cuts
         happen" 这种问同一件事的不同版本), 只取每个 event 下 |contribution| 最大的一条,
         避免同一主题因问句数量被重复计入.
    """
    seen_events: dict[str, dict] = {}
    for ev in events:
        event_id = str(ev.get("id") or ev.get("slug") or "")
        for m in ev.get("markets", []) or []:
            question = (m.get("question") or "")
            ql = question.lower()
            # 跳过复合条件句 (如 "Will there be no X and will Y happen?"): 多个 "will"
            # 是常见信号, 这类问句的 Yes 概率被两个条件同时压低, 简单方向标注会失真.
            if ql.count("will") > 1:
                continue
            direction = 0
            for kw, d in _KEYWORD_DIRECTIONS.items():
                if kw in ql:
                    direction = d
                    break
            if direction == 0:
                continue
            try:
                outcomes = json.loads(m.get("outcomes") or "[]")
                prices = json.loads(m.get("outcomePrices") or "[]")
                yes_idx = outcomes.index("Yes")
                prob_yes = float(prices[yes_idx])
            except Exception:
                continue
            contribution = direction * (prob_yes - 0.5) * 2  # -1~1
            contribution = max(-1.0, min(1.0, contribution))
            hit = {"question": question, "slug": m.get("slug") or ev.get("slug"),
                   "prob_yes": round(prob_yes, 3), "direction": direction,
                   "contribution": round(contribution, 3)}
            key = event_id or question
            if key not in seen_events or abs(contribution) > abs(seen_events[key]["contribution"]):
                seen_events[key] = hit
    return list(seen_events.values())


def compute_macro_tilt(timeout: int = 10) -> dict:
    """主入口. 全程 try/except, 失败返回 tilt=0 的空结果 (不阻塞主流程).

    Returns:
        {"tilt": float[-1,1], "n_markets": int, "markets": [...逐条明细...],
         "fetched_at": iso8601}
    """
    empty = {"tilt": 0.0, "n_markets": 0, "markets": [],
             "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    try:
        events = fetch_active_events(timeout=timeout)
        if not events:
            return empty
        hits = match_macro_markets(events)
        if not hits:
            return empty
        tilt = sum(h["contribution"] for h in hits) / len(hits)
        return {"tilt": round(max(-1.0, min(1.0, tilt)), 3), "n_markets": len(hits),
                "markets": hits, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    except Exception as e:
        empty["error"] = str(e)[:150]
        return empty


if __name__ == "__main__":
    import pprint
    pprint.pprint(compute_macro_tilt())
