"""美股隔夜行情快照 (yfinance, 免 key). 仅供 明日大盘 LLM 展望的背景参考.

⚠️ 没有"哪只 A 股该跟随英伟达"的映射表, 这里只出量化数字, 不做任何个股/因子打分,
   由 daily_advisor.py 的 market_outlook_llm() 把数字喂给 LLM 做叙述性解读.

yfinance 走的是 Yahoo 非官方接口, 不稳定/易被限流 (已实测), 全程 try/except 兜底,
失败返回 None, 不阻塞主流程. 只在 daily_advisor 的 am 场次调用一次 (见调用方注释).
"""
from __future__ import annotations

US_TICKERS = {
    "^IXIC": "纳指", "^GSPC": "标普500", "^SOX": "费城半导体",
    "NVDA": "英伟达", "AAPL": "苹果", "TSLA": "特斯拉",
}


def fetch_overnight_us(timeout: int = 10) -> dict | None:
    """一次性拉 US_TICKERS 最近两个交易日收盘, 算隔夜涨跌幅. 失败返回 None."""
    try:
        import yfinance as yf
        df = yf.download(list(US_TICKERS), period="5d", interval="1d",
                         progress=False, auto_adjust=True, timeout=timeout)
        if df is None or df.empty:
            return None
        close = df["Close"] if "Close" in df.columns.get_level_values(0) else df
        if len(close) < 2:
            return None
        last, prev = close.iloc[-1], close.iloc[-2]
        out = {}
        for ticker, name in US_TICKERS.items():
            if ticker not in last.index or ticker not in prev.index:
                continue
            p0, p1 = float(prev[ticker]), float(last[ticker])
            if p0 <= 0:
                continue
            out[ticker] = {"name": name, "chg_pct": round((p1 / p0 - 1) * 100, 2),
                           "close": round(p1, 2)}
        return out or None
    except Exception:
        return None


def format_summary(data: dict | None) -> str:
    """把 fetch_overnight_us 结果格式化成一行摘要文本. data=None 时返回空字符串."""
    if not data:
        return ""
    parts = [f"{v['name']}{v['chg_pct']:+.1f}%" for v in data.values()]
    return "隔夜美股: " + " ".join(parts)
