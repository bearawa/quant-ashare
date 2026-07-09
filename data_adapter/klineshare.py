"""klineshare.cn 盘中实时 A股行情 API 适配器.

对外行情 API (market-data-api), 提供沪深 T+0 实时行情 / 多周期 K 线 / 分时 /
涨停专题等. 相比 em_direct (东财直连), 本源是**官方付费接口**, 盘中实时性更好、
字段更规整, 且带正式的 scope / 限流保障.

设计原则 (与 em_direct.py 对齐, 可直接互换):
    - realtime_quote(code)  -> dict, 字段同 em_direct.realtime_quote
    - batch_realtime(codes) -> dict[code, dict], 单请求批量 (≤20/次, 基础版)
    - fetch_daily(code,...) -> DataFrame, 列同 em_direct.fetch_daily
    请求失败一律优雅降级 (返回 None / 空 DataFrame), 由上层决定是否 fallback.

鉴权:
    Key 从环境变量 KLINESHARE_API_KEY 读取; 未设置时回退解析项目根 .env
    (无需 python-dotenv). Host 默认官方 MCP/REST 端点, 可用 KLINESHARE_HOST 覆盖.

套餐边界 (基础版):
    ✓ realtime / kline / trend / stock / corp / calendar
    ✓ limit_up (每日试用 2 次)
    ✗ lhb / hot_money / moneyflow / etf  -> 调用返回 403, 本模块抛 KlineshareError

限流: 全局 300/min; realtime 150/min; kline 200/min.
"""
from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_HOST = "http://120.77.200.82"


class KlineshareError(RuntimeError):
    """API 返回 success=false 或 HTTP 非 2xx 时抛出 (含 code/message)."""


# ==================== 鉴权 / 配置 ====================
@lru_cache(maxsize=1)
def _api_key() -> str:
    """优先环境变量, 回退解析 .env. 找不到抛出清晰错误."""
    key = os.getenv("KLINESHARE_API_KEY")
    if key:
        return key.strip()
    env_path = _PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("KLINESHARE_API_KEY") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise KlineshareError(
        "缺少 API Key: 请在环境变量或项目根 .env 设置 KLINESHARE_API_KEY=tg_xxx"
    )


def _host() -> str:
    return (os.getenv("KLINESHARE_HOST") or _DEFAULT_HOST).rstrip("/")


@lru_cache(maxsize=1)
def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"X-API-Key": _api_key(), "Accept": "application/json"})
    return s


def _curl_get(url: str, params: dict | None, timeout: int) -> dict | None:
    """curl 兜底: 部分环境 (如某些 Windows) requests 直连超时, 但 curl 可通.
    bytes+utf-8 解码避开 Windows gbk. 失败返 None."""
    import subprocess
    from urllib.parse import urlencode
    full = url + ("?" + urlencode(params) if params else "")
    try:
        out = subprocess.run(
            ["curl", "-s", "-H", f"X-API-Key: {_api_key()}", "-H", "Accept: application/json",
             "--max-time", str(timeout), full],
            capture_output=True, timeout=timeout + 2)
        if out.returncode == 0 and out.stdout:
            return json.loads(out.stdout.decode("utf-8", "replace"))
    except Exception:
        return None
    return None


def _get(path: str, params: dict | None = None,
         retries: int = 3, timeout: int = 10) -> dict:
    """GET /v1{path}, 返回 JSON dict. 指数退避重试; success=false 抛 KlineshareError.

    requests 优先; 失败时 curl 兜底 (本机 requests 直连有时不通, 但服务/数据正常).
    """
    url = f"{_host()}/v1{path}"
    last_exc: Exception | None = None
    for attempt in range(retries):
        r = None
        try:
            r = _session().get(url, params=params, timeout=timeout)
            payload = r.json()
        except Exception as e:                     # requests 失败 -> curl 兜底
            payload = _curl_get(url, params, timeout)
            if payload is None:
                last_exc = e
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise KlineshareError(f"请求失败 {url}: {e}") from e
        if isinstance(payload, dict) and payload.get("success") is False:
            code = payload.get("code", getattr(r, "status_code", 0))   # r 可能为 None (curl 兜底)
            msg = payload.get("message", "")
            # 429 限流: 退避后重试; 其余业务错误 (403/400/404) 直接抛
            if code == 429 and attempt < retries - 1:
                retry_after = getattr(r, "headers", {}).get("Retry-After", 2 ** attempt) if r else 2 ** attempt
                time.sleep(int(retry_after))
                continue
            raise KlineshareError(f"[{code}] {msg} ({path})")
        return payload
    raise KlineshareError(f"重试耗尽 {url}: {last_exc}")


# ==================== 代码格式 ====================
def to_symbol(code: str) -> str:
    """裸 6 位代码 -> 带交易所后缀. '600519'->'600519.SS', '000001'->'000001.SZ'.

    已带 .SS/.SZ 后缀的原样返回. 沪市: 6/900/5 开头; 其余归深市.
    """
    code = str(code).strip().upper()
    if code.endswith((".SS", ".SZ")):
        return code
    code = code.zfill(6)
    is_sh = code[0] == "6" or code.startswith(("900", "5"))
    return f"{code}.{'SS' if is_sh else 'SZ'}"


def to_bare(symbol: str) -> str:
    """'600519.SS' -> '600519' (去后缀, 对齐项目内部 6 位代码习惯)."""
    return str(symbol).split(".")[0].zfill(6)


# ==================== 实时行情 ====================
def _normalize_quote(d: dict) -> dict:
    """API realtime 对象 -> 项目标准 quote dict (字段对齐 em_direct.realtime_quote).

    注意 change_pct 单位: API 返回小数 (0.05=5%), 这里 ×100 转为百分数 (5.0),
    与 em_direct / fetch_daily 的 pct_chg 口径一致.
    """
    price = d.get("price", d.get("close"))
    px_change = d.get("px_change")
    pre_close = (price - px_change) if (price is not None and px_change is not None) else None
    return {
        "code": to_bare(d.get("symbol", "")),
        "symbol": d.get("symbol"),
        "name": d.get("name") or d.get("prod_name") or "",
        "price": price,
        "high": d.get("high"),
        "low": d.get("low"),
        "open": d.get("open"),
        "pre_close": pre_close,
        "volume": d.get("volume"),          # 成交量 (股)
        "amount": d.get("turnover"),        # 成交额 (元)
        "change_pct": (d.get("change_percent") or 0.0) * 100,  # 百分数
        "change_abs": px_change,
        "trade_status": d.get("trade_status"),
        "timestamp": int((d.get("timestamp") or time.time() * 1000) / 1000),
    }


def realtime_quote(code: str, timeout: int = 5) -> dict | None:
    """单只实时报价. 失败返回 None (与 em_direct 一致)."""
    try:
        payload = _get("/realtime", {"symbol": to_symbol(code)}, timeout=timeout)
    except KlineshareError:
        return None
    data = payload.get("data")
    if not data:
        return None
    obj = data[0] if isinstance(data, list) else data
    return _normalize_quote(obj)


def batch_realtime(codes: list[str], chunk: int = 20,
                   timeout: int = 8) -> dict[str, dict]:
    """批量实时行情. 单请求最多 20 只 (基础版), 自动分块.

    比 em_direct.batch_realtime (逐只循环) 快一个数量级.
    Returns: {裸6位代码: quote_dict}
    """
    out: dict[str, dict] = {}
    syms = [to_symbol(c) for c in codes]
    for i in range(0, len(syms), chunk):
        batch = syms[i:i + chunk]
        try:
            payload = _get("/realtime", {"symbol": ",".join(batch)}, timeout=timeout)
        except KlineshareError:
            continue
        data = payload.get("data") or []
        if isinstance(data, dict):
            data = [data]
        for obj in data:
            q = _normalize_quote(obj)
            if q["code"]:
                out[q["code"]] = q
        time.sleep(0.05)
    return out


# ==================== K 线 ====================
_ADJUST_MAP = {"qfq": "forward", "hfq": "backward", "": "none",
               "forward": "forward", "backward": "backward", "none": "none"}
_PERIOD_DAILY = 86400


def fetch_kline(code: str, period: int = _PERIOD_DAILY, count: int = 256,
                adjust: str = "forward", indicators: list[str] | None = None,
                timeout: int = 10) -> pd.DataFrame:
    """通用 K 线. period 秒: 60/300/900/1800/3600/86400/604800/2592000.

    Returns: DataFrame[date, open, high, low, close, volume, amount, code]
             indicators 提供时额外附带各指标列 (如 'ma:5' -> 列 'ma_5').
    基础版 count 上限 800, 超出由服务端裁切.
    """
    params: dict = {
        "symbol": to_symbol(code),
        "period": period,
        "adjust_type": _ADJUST_MAP.get(adjust, "forward"),
        "count": min(int(count), 800),
    }
    if indicators:
        params["indicators"] = indicators   # requests 会展开为重复 query 参数
    try:
        payload = _get("/kline", params, timeout=timeout)
    except KlineshareError:
        return pd.DataFrame()
    bars = payload.get("data") or []
    if not bars:
        return pd.DataFrame()
    rows = []
    for b in bars:
        row = {
            "date": b.get("date"),
            "open": _f(b.get("open")), "high": _f(b.get("high")),
            "low": _f(b.get("low")), "close": _f(b.get("close")),
            "volume": _f(b.get("volume")), "amount": _f(b.get("turnover")),
        }
        ind = b.get("indicators") or {}
        for spec, vals in ind.items():
            if isinstance(vals, dict):
                for k, v in vals.items():
                    row[f"{spec.split(':')[0]}_{k}"] = _f(v)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["code"] = to_bare(code)
    return df


def fetch_daily(code: str, start: str = "20200101", end: str = "20261231",
                adjust: str = "qfq", timeout: int = 10) -> pd.DataFrame:
    """日 K, 签名对齐 em_direct.fetch_daily (可直接互换).

    Args:
        adjust: 'qfq'/'hfq'/'' (基础版不支持 '' 不复权, 会返回空)
    Returns:
        DataFrame[date, open, close, high, low, volume, amount, turnover,
                  pct_chg, code]. 按 [start,end] 过滤, date 升序.
    """
    df = fetch_kline(code, period=_PERIOD_DAILY, count=800, adjust=adjust,
                     timeout=timeout)
    if df.empty:
        return df
    df = df.sort_values("date").reset_index(drop=True)
    df = df[(df["date"] >= start) & (df["date"] <= end)].reset_index(drop=True)
    df["pct_chg"] = df["close"].pct_change() * 100
    df["turnover"] = 0.0   # 换手率 kline 不提供, 留空 (与 sina fallback 一致)
    return df[["date", "open", "close", "high", "low", "volume",
               "amount", "turnover", "pct_chg", "code"]]


# ==================== 分时 ====================
def fetch_trend(code: str, date: str | None = None,
                timeout: int = 10) -> pd.DataFrame:
    """当日/历史分时. date=YYYYMMDD 查历史交易日.

    Returns: DataFrame[timestamp, price, avg_price, volume, turnover,
                       high, low, change, change_percent]
    """
    params: dict = {"symbol": to_symbol(code)}
    if date:
        params["date"] = date
    try:
        payload = _get("/trend", params, timeout=timeout)
    except KlineshareError:
        return pd.DataFrame()
    data = payload.get("data") or {}
    ticks = data.get("data") if isinstance(data, dict) else data
    df = pd.DataFrame(ticks or [])
    if not df.empty:
        df["code"] = to_bare(code)
    return df


# ==================== 涨停专题 (基础版每日试用 2 次) ====================
def limit_up_pool(timeout: int = 10) -> pd.DataFrame:
    """当日盘中涨停数据 (实时). ⚠️ 基础版每日仅试用 2 次, 超限 403."""
    payload = _get("/limit-up", timeout=timeout)
    return pd.DataFrame(payload.get("data") or [])


def limit_up_ladder(timeout: int = 10) -> list[dict]:
    """连板天梯 (按连板高度分组). ⚠️ 基础版每日仅试用 2 次."""
    payload = _get("/limit-up/ladder", timeout=timeout)
    return payload.get("data") or []


# ==================== 全市场列表 / 流动性 ====================
def list_stocks(markets: tuple[str, ...] = ("sh", "sz"),
                exclude_st: bool = True, timeout: int = 10) -> list[dict]:
    """翻页拉全市场股票列表. 默认只要沪深 (北交所 bj 不能走 /realtime).

    Returns: [{code, name, market, symbol}, ...] (裸 code + 带后缀 symbol)
    """
    out: list[dict] = []
    for mkt in markets:
        page = 1
        while True:
            payload = _get("/stocks", {"market": mkt, "page": page}, timeout=timeout)
            data = payload.get("data") or []
            if not data:
                break
            for d in data:
                name = d.get("name", "")
                if exclude_st and ("ST" in name.upper() or "退" in name):
                    continue
                out.append({"code": d.get("code"), "name": name,
                            "market": d.get("market"), "symbol": d.get("symbol")})
            meta = payload.get("meta") or {}
            total = meta.get("total", 0)
            if page * 100 >= total or len(data) < 100:
                break
            page += 1
            time.sleep(0.05)
    return out


def scan_liquidity(codes: list[str], chunk: int = 20, sleep: float = 0.5,
                   progress: bool = True) -> dict[str, float]:
    """批量实时取成交额 (元), 用于流动性排名. 限速 <150/min 避免 429.

    Returns: {裸6位代码: 当日成交额}
    """
    amt: dict[str, float] = {}
    syms = [to_symbol(c) for c in codes]
    total = (len(syms) + chunk - 1) // chunk
    for i in range(0, len(syms), chunk):
        try:
            payload = _get("/realtime", {"symbol": ",".join(syms[i:i + chunk])})
        except KlineshareError:
            time.sleep(sleep)
            continue
        data = payload.get("data") or []
        if isinstance(data, dict):
            data = [data]
        for o in data:
            code = to_bare(o.get("symbol", ""))
            if code:
                amt[code] = o.get("turnover") or 0.0
        if progress and (i // chunk + 1) % 20 == 0:
            print(f"    流动性扫描 {i // chunk + 1}/{total} 批, 已收 {len(amt)}")
        time.sleep(sleep)
    return amt


def top_liquid_universe(n: int = 300, markets: tuple[str, ...] = ("sh", "sz"),
                        exclude_st: bool = True) -> list[str]:
    """当日成交额 Top-N 最活跃股 (100% klineshare, 作为大盘/CSI300 代理池)."""
    stocks = list_stocks(markets, exclude_st)
    codes = [s["code"] for s in stocks if s["code"]]
    print(f"    全市场候选 {len(codes)} 只 (沪深, 剔除ST), 开始流动性扫描...")
    amt = scan_liquidity(codes)
    ranked = sorted(amt.items(), key=lambda kv: kv[1] or 0, reverse=True)
    return [c for c, _ in ranked[:n]]


# ==================== 公司资料 (股本 / 行业, 供 Barra) ====================
def corp_info(code: str, timeout: int = 10) -> dict | None:
    """个股股本 + 行业. 用于 Barra Size(总市值) 与行业中性化.

    Returns: {code, total_shares, float_shares, industry, concepts}
             股本单位股 (原始万股 ×1e4). 失败返回 None.
    """
    try:
        payload = _get("/corp", {"symbol": to_symbol(code)}, timeout=timeout)
    except KlineshareError:
        return None
    d = payload.get("data") or {}
    cap = d.get("capital") or {}
    cls = d.get("classification") or {}
    fin = d.get("financials") or {}
    unit = 1e4 if cap.get("unit") == "万股" else 1.0
    # 只用可靠字段: eps_last_year(上年度EPS) + bps(每股净资产).
    # ⚠️ eps / eps_ttm 量纲有 bug, 不要用 (茅台 eps_ttm=827, 格力=291).
    eps_ly = fin.get("eps_last_year")
    bps = fin.get("bps")
    return {
        "code": to_bare(code),
        "total_shares": (cap.get("total_shares") or 0) * unit,
        "float_shares": (cap.get("float_shares") or cap.get("float_a_shares") or 0) * unit,
        "industry": (cls.get("industry") or {}).get("name") or "未知",
        "concepts": cls.get("concepts") or [],
        "eps_last_year": eps_ly,
        "bps": bps,
        "close_days_ago": fin.get("close_price_days_ago") or {},
    }


def valuation(code: str, price: float | None = None, timeout: int = 10) -> dict:
    """真实估值 PE(基于上年EPS)/PB. price 缺省时现拉实时价.

    ⚠️ 只能算估值, klineshare 无营收/毛利/ROE/负债等完整财报三表.
    Returns: {price, eps_last_year, bps, pe, pb, is_loss}
    """
    info = corp_info(code, timeout=timeout) or {}
    if price is None:
        q = realtime_quote(code) or {}
        price = q.get("price")
    eps, bps = info.get("eps_last_year"), info.get("bps")
    pe = price / eps if (price and eps and eps > 0) else None
    pb = price / bps if (price and bps and bps > 0) else None
    return {
        "price": price, "eps_last_year": eps, "bps": bps,
        "pe": pe, "pb": pb, "is_loss": bool(eps is not None and eps <= 0),
        "industry": info.get("industry"),
    }


def batch_corp_info(codes: list[str], sleep: float = 0.32,
                    progress: bool = True) -> dict[str, dict]:
    """批量拉公司资料 (股本+行业). corp 限流 200/min, sleep 控速."""
    out: dict[str, dict] = {}
    for i, c in enumerate(codes):
        info = corp_info(c)
        if info:
            out[info["code"]] = info
        if progress and (i + 1) % 50 == 0:
            print(f"    corp 拉取 {i + 1}/{len(codes)}, 成功 {len(out)}")
        time.sleep(sleep)
    return out


# ==================== 诊断 ====================
def health(timeout: int = 5) -> bool:
    try:
        return bool(_get("/health", timeout=timeout).get("success"))
    except KlineshareError:
        return False


def permissions(timeout: int = 8) -> dict:
    """当前 Key 的套餐 / scope / 限流摘要 (GET /v1/me)."""
    return _get("/me", timeout=timeout)


def _f(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    print("health:", health())
    q = realtime_quote("600519")
    print("茅台:", q)
    k = fetch_daily("600519", "20260101", "20261231")
    print("日K:", k.shape)
    print(k.tail(3))
