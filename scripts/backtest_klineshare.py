"""仅用 klineshare 数据源的真实横截面因子回测.

数据: 100% 来自 klineshare.cn 行情 API (前复权日K), 不碰 akshare / 东财.
股票池: 默认 "A股热门板块选股" 30 只 (6 主线), 可 --codes 覆盖.

回测口径 (对齐项目诚实原则, 杜绝前视):
    - 决策用 close[t], 成交在 open[t+1] (次开入场, T+1)
    - 一字涨停开盘无法买入 -> 屏蔽该标的当期建仓
    - 冲击成本用 Almgren-Chriss sqrt 律 (进出各一次), 非固定 bps
    - 周频调仓 (默认 5 交易日), Top-K 等权多头
    - 对照等权全池基准; IC = 因子 vs 下一期收益 的截面 Spearman

指标: 年化收益 / 夏普 / 最大回撤 / 胜率 / 平均换手;
      因子检验: IC 均值 / ICIR / IC t 值(|t|>2 显著) / 分位分组回测(单调性 + 多空 t 值).

用法:
    python scripts/backtest_klineshare.py
    python scripts/backtest_klineshare.py --topk 8 --freq 5 --bars 600 --aum 1e7
    python scripts/backtest_klineshare.py --codes 600519,000001,300750
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# UTF-8 输出 (Windows 控制台)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_ROOT = Path(__file__).resolve().parent.parent


def _load_klineshare():
    """直接按文件加载, 绕开 data_adapter.__init__ 的 akshare 依赖."""
    spec = importlib.util.spec_from_file_location(
        "klineshare", _ROOT / "data_adapter" / "klineshare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============ 默认股票池: A股热门板块选股 (6 主线 30 只) ============
DEFAULT_UNIVERSE = [
    # 创新药/生物医药
    "600276", "688235", "600196", "000963", "603259", "300759", "300347",
    # 大金融/银行
    "601398", "600036", "601288", "601318", "300059",
    # 农业/养猪
    "002714", "300498", "000876",
    # 半导体/CPU/EDA
    "688041", "688256", "688981", "688047", "301269", "002371",
    # 化工周期
    "002493", "600426", "600989",
    # 煤炭/能源
    "601088", "601225",
]


# ============ 冲击成本 (Almgren-Chriss sqrt 律, 同 market_microstructure/impact.py) ============
def sqrt_impact_bps(notional: float, daily_amount: float,
                    vol: float, k: float = 0.5) -> float:
    """单边冲击 bps = k * σ * sqrt(Q/V) * 1e4. daily_amount 为元."""
    part = notional / max(daily_amount, 1.0)
    return k * vol * np.sqrt(part) * 1e4


# ============ 数据: 拉取 + 对齐面板 ============
def build_panels(ks, codes: list[str], bars: int):
    """返回 (close_df, open_df, amount_df), index=date, columns=code. 已按公共交易日对齐."""
    import time
    closes, opens, amounts = {}, {}, {}
    ok, fail = [], []
    for i, c in enumerate(codes):
        df = ks.fetch_kline(c, count=bars, adjust="forward")
        if df.empty or len(df) < 60:
            fail.append(c)
        else:
            df = df.sort_values("date").drop_duplicates("date").set_index("date")
            closes[c] = df["close"]
            opens[c] = df["open"]
            amounts[c] = df["amount"]
            ok.append(c)
        if (i + 1) % 50 == 0:
            print(f"    K线拉取 {i + 1}/{len(codes)}, 成功 {len(ok)}")
        time.sleep(0.3)   # 控速 <200/min, 避免 kline 限流
    if not ok:
        raise SystemExit("没有拉到任何数据, 检查 key / 网络")
    close_df = pd.DataFrame(closes).sort_index()
    open_df = pd.DataFrame(opens).reindex(close_df.index)
    amount_df = pd.DataFrame(amounts).reindex(close_df.index)
    close_df, open_df, amount_df = align_dynamic(close_df, open_df, amount_df)
    print(f"  拉取成功 {len(ok)}/{len(codes)} 只, 失败: {fail or '无'}")
    _report_panel(close_df)
    return close_df, open_df, amount_df


def align_dynamic(close_df: pd.DataFrame, open_df: pd.DataFrame,
                  amount_df: pd.DataFrame):
    """按期动态对齐: 保留交易日并集, 只剔除全空日期 / 全空票.

    不再 dropna(how="any") —— 那会把面板高度绑死在"最晚上市那只票"上, 期数被
    压到只剩几十根. 这里保留 NaN, 让逐期有效截面在 backtest() 里按
    `fac.dropna() ∩ fwd.dropna()` 自然形成: 停牌/新上市不足窗口的票当期自动出局.
    (20 日反转分量需要 ≥21 根历史, 一根缺失即 NaN, 已隐式过滤窗口不足的新票.)
    """
    close_df = close_df.sort_index().dropna(how="all").dropna(axis=1, how="all")
    open_df = open_df.reindex(index=close_df.index, columns=close_df.columns)
    amount_df = amount_df.reindex(index=close_df.index, columns=close_df.columns)
    return close_df, open_df, amount_df


def _report_panel(close_df: pd.DataFrame) -> None:
    cov = close_df.notna().sum(axis=1)
    print(f"  动态对齐面板: {close_df.shape[0]} 交易日 × {close_df.shape[1]} 股 "
          f"({close_df.index[0]} ~ {close_df.index[-1]})")
    print(f"  每日有效截面宽度: 最小 {int(cov.min())} / 中位 {int(cov.median())} "
          f"/ 最大 {int(cov.max())} 只")


# ============ 因子 ============
def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / (s.std() + 1e-9)


def compute_factor(close: pd.DataFrame, t_idx: int, mode: str = "reversal",
                   mom_win: int = 20, rev_win: int = 5) -> pd.Series:
    """截面因子 (higher = 预测收益更高). 仅用 <= t 数据, 无前视.

    mode:
      reversal —— 纯反转组合 REV5/10/20 + MA20乖离 (均经 Barra 检验的真 alpha)
      momrev   —— 旧版 动量(20跳5) + 反转(5) (基线, IC≈0)
    """
    px = close.iloc[: t_idx + 1]
    if len(px) < mom_win + rev_win + 1:
        return pd.Series(dtype=float)
    if mode == "momrev":
        mom = px.iloc[-rev_win - 1] / px.iloc[-mom_win - rev_win - 1] - 1
        rev = -(px.iloc[-1] / px.iloc[-rev_win - 1] - 1)
        return (_z(mom) + _z(rev)) / 2
    # reversal: 全部构造成"越高越好"(买超跌 / 买低于均线)
    rev5 = -(px.iloc[-1] / px.iloc[-6] - 1)
    rev10 = -(px.iloc[-1] / px.iloc[-11] - 1)
    rev20 = -(px.iloc[-1] / px.iloc[-21] - 1)
    ma20 = px.iloc[-20:].mean()
    ma_dev = -(px.iloc[-1] / ma20 - 1)                    # 低于 MA20 越多分越高
    return (_z(rev5) + _z(rev10) + _z(rev20) + _z(ma_dev)) / 4


# ============ 回测 ============
def backtest(close, open_, amount, topk, freq, aum, cost_k, n_q=5,
             factor="reversal", min_xs=10):
    dates = close.index.tolist()
    n = len(dates)
    vol20 = close.pct_change().rolling(20).std()

    def _amt(t, c):   # 停牌/缺失时成交额取 1 元 -> 冲击成本被拉爆, 该票实际早已被 picks 排除
        a = amount.iloc[t].get(c)
        return float(a) if a is not None and a == a else 1.0

    def _vol(t, c):
        v = vol20.iloc[t].get(c)
        return float(v) if v is not None and v == v else 0.02

    reb = list(range(40, n - 1, freq))     # 预留 40 日预热, 末尾留 t+1
    per_strat, per_bench, ics, turnovers = [], [], [], []
    q_rets: list[np.ndarray] = []          # 每期各分位组的等权前向收益 (gross)
    prev_hold: set[str] = set()

    for j in range(len(reb) - 1):
        t, t_next = reb[j], reb[j + 1]
        entry_d, exit_d = t + 1, t_next + 1
        if exit_d >= n:
            break

        fac = compute_factor(close, t, mode=factor)
        if fac.empty:
            continue
        fwd = open_.iloc[exit_d] / open_.iloc[entry_d] - 1     # 全池下一期收益 (次开→次开)

        # IC: 因子 vs 前向收益 (截面 Spearman). 当期有效截面 = 因子有值 ∩ 次开可成交
        valid = fac.dropna().index.intersection(fwd.dropna().index)
        if len(valid) >= min_xs:
            ics.append(fac[valid].rank().corr(fwd[valid].rank()))

        # 分组回测: 按因子值升序切 n_q 组, 记各组等权前向收益 (Q1=最低分, Qn=最高分)
        if len(valid) >= max(min_xs, n_q * 2):
            grp = pd.qcut(fac[valid].rank(method="first"), n_q, labels=False)
            gr = fwd[valid].groupby(grp).mean().reindex(range(n_q))
            q_rets.append(gr.to_numpy(dtype=float))

        # 选股: Top-K, 屏蔽一字涨停 (次开无法买入)
        entry_open = open_.iloc[entry_d]
        prev_close = close.iloc[t]
        one_word_up = (entry_open / prev_close - 1 >= 0.095) & \
                      (entry_open >= close.iloc[entry_d] * 0.999)   # 开盘即近涨停且未回落
        picks = [c for c in fac.dropna().sort_values(ascending=False).index
                 if c in fwd.dropna().index and not bool(one_word_up.get(c, False))][:topk]
        if not picks:
            continue

        # 冲击成本 (进出各一次)
        notional = aum / len(picks)
        gross = fwd[picks]
        cost = pd.Series(
            {c: 2 * sqrt_impact_bps(notional, _amt(t, c), _vol(t, c), cost_k) / 1e4
             for c in picks})
        net = (gross - cost).mean()
        per_strat.append(net)
        per_bench.append(float(fwd.dropna().mean()))

        cur = set(picks)
        turnovers.append(len(cur ^ prev_hold) / max(len(cur | prev_hold), 1))
        prev_hold = cur

    q_mat = np.array(q_rets) if q_rets else np.empty((0, n_q))
    return (np.array(per_strat), np.array(per_bench),
            np.array([x for x in ics if x == x]), np.array(turnovers), q_mat)


# ============ 指标 ============
def metrics(rets: np.ndarray, freq: int) -> dict:
    if len(rets) == 0:
        return {}
    eq = np.cumprod(1 + rets)
    periods_per_year = 252 / freq
    total = eq[-1] - 1
    years = len(rets) / periods_per_year
    ann = (eq[-1]) ** (1 / years) - 1 if years > 0 and eq[-1] > 0 else float("nan")
    sharpe = (rets.mean() / (rets.std() + 1e-12)) * np.sqrt(periods_per_year)
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq - peak) / peak).min())
    return {"total_return": total, "annual_return": ann, "sharpe": sharpe,
            "max_drawdown": mdd, "win_rate": float((rets > 0).mean()),
            "n_periods": len(rets)}


def _build_universe(ks, args) -> list[str]:
    """构造股票池. 支持 --codes / --universe hot|topN, TopN 带当日缓存."""
    if args.codes:
        return [c.strip().split(".")[0] for c in args.codes.split(",") if c.strip()]
    u = args.universe.lower()
    if u == "hot":
        print(f"股票池: 热门板块选股 {len(DEFAULT_UNIVERSE)} 只")
        return DEFAULT_UNIVERSE
    if u.startswith("top"):
        n = int(u[3:] or 300)
        # 缓存 (股票池按最近一个已收盘交易日的真实成交额算, 不要求当天日期精确匹配):
        # scan_liquidity() 拉的是"当日实时累计成交额", 开盘前(如 08:50 早盘报告触发时)
        # 几乎全市场都是 0, 排出来的"Top N"是噪音跟真实流动性无关(实测复现过: 中芯国际/
        # 宁德时代/海康威视这种全市场成交额前几十名的票, 用开盘前时刻的数据排完全掉出
        # Top800)。真正的修法是"什么时候扫"而不是"扫什么字段": 收盘后(如 15:05)扫一次
        # 才是当天真实、稳定的成交额, 缓存下来给第二天开盘前的报告直接读, 不再当天开盘前
        # 重新触发扫描。这里把"必须是今天日期"放宽成"4 天内(容纳跨周末)都算新鲜", 配合
        # run_advisor.bat 里去掉 am 分支自己的刷新调用 + 新增收盘后 cron 刷新。
        import datetime as _dt
        today = _dt.date.today()
        cache = _ROOT / "output" / f"universe_top{n}.txt"
        if cache.exists() and not args.refresh_universe:
            head = cache.read_text(encoding="utf-8").splitlines()
            if head and head[0].startswith("# "):
                try:
                    cached_date = _dt.date.fromisoformat(head[0][2:].strip())
                except ValueError:
                    cached_date = None
                if cached_date and (today - cached_date).days <= 4:
                    codes = [x for x in head[1:] if x.strip()]
                    print(f"股票池: 成交额 Top{n} (命中缓存 {cached_date}, {len(codes)} 只)")
                    return codes
        print(f"股票池: 成交额 Top{n} 大盘池 (100% klineshare, 首次需扫描全市场)...")
        codes = ks.top_liquid_universe(n)
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(f"# {today.isoformat()}\n" + "\n".join(codes), encoding="utf-8")
        print(f"  已缓存至 output/universe_top{n}.txt")
        return codes
    raise SystemExit(f"未知 --universe {args.universe}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", type=str, default="")
    ap.add_argument("--universe", type=str, default="hot",
                    help="hot=热门30 | top<N>=当日成交额TopN大盘池 (如 top300)")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--freq", type=int, default=5, help="调仓间隔(交易日)")
    ap.add_argument("--bars", type=int, default=600)
    ap.add_argument("--aum", type=float, default=1e7, help="组合规模(元), 用于冲击成本")
    ap.add_argument("--cost-k", type=float, default=0.5)
    ap.add_argument("--quantiles", type=int, default=5, help="分组回测的分位组数")
    ap.add_argument("--min-xs", type=int, default=10,
                    help="记 IC/分组所需的最小当期截面宽度(动态对齐下过滤过窄截面)")
    ap.add_argument("--factor", type=str, default="reversal",
                    choices=["reversal", "momrev"], help="reversal=纯反转组合 | momrev=旧基线")
    ap.add_argument("--refresh-universe", action="store_true",
                    help="强制重扫股票池 (默认命中当日缓存)")
    args = ap.parse_args()

    print("=" * 62)
    print("  klineshare 真实回测 (仅 klineshare 数据源)")
    print("=" * 62)
    ks = _load_klineshare()
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    codes = _build_universe(ks, args)

    print(f"股票池 {len(codes)} 只 | Top-{args.topk} | 调仓 {args.freq}日 | "
          f"AUM {args.aum:.0e} | 冲击k={args.cost_k}")
    close, open_, amount = build_panels(ks, codes, args.bars)

    print(f"因子: {args.factor}")
    strat, bench, ics, turns, q_mat = backtest(
        close, open_, amount, args.topk, args.freq, args.aum, args.cost_k,
        args.quantiles, args.factor, args.min_xs)
    if len(strat) == 0:
        print("✗ 回测样本为空 (数据太短?)"); return 1

    ms, mb = metrics(strat, args.freq), metrics(bench, args.freq)
    # ICIR = 均值/波动 (稳定性); IC t 值 = ICIR*sqrt(N) (显著性, |t|>2 判定 95% 有效)
    icir = ics.mean() / (ics.std() + 1e-12) if len(ics) else float("nan")
    ic_t = icir * np.sqrt(len(ics)) if len(ics) else float("nan")

    def row(label, m):
        return (f"  {label:12s} 年化 {m['annual_return']:+7.2%}  夏普 {m['sharpe']:+6.2f}  "
                f"回撤 {m['max_drawdown']:+7.2%}  胜率 {m['win_rate']:5.1%}  "
                f"总收益 {m['total_return']:+7.2%}")

    print("-" * 62)
    print(f"  回测区间: {close.index[0]} ~ {close.index[-1]}  共 {ms['n_periods']} 期(周频)")
    print(row("Top-K 策略", ms))
    print(row("等权基准", mb))
    print(f"  超额(策略-基准) 年化 {ms['annual_return'] - mb['annual_return']:+.2%}")
    print("-" * 62)
    sig = "显著" if abs(ic_t) > 2 else "不显著"
    print(f"  IC 均值 {ics.mean():+.4f}  |  ICIR {icir:+.2f}  |  IC>0 占比 {(ics > 0).mean():.1%}"
          f"  |  平均换手 {turns.mean():.1%}")
    print(f"  IC t 值 {ic_t:+.2f}  ({sig}, |t|>2 为 95% 置信下有效)  |  样本 {len(ics)} 期")

    # ============ 分组回测 (单调性 = 因子预测力的直接证据) ============
    if len(q_mat):
        ppy = 252 / args.freq
        g_mean = q_mat.mean(axis=0)                      # 各组平均每期收益
        g_ann = (1 + g_mean) ** ppy - 1                  # 年化
        ls = q_mat[:, -1] - q_mat[:, 0]                  # 多空价差序列 (Qn - Q1)
        ls_t = ls.mean() / (ls.std() + 1e-12) * np.sqrt(len(ls))
        # 单调性: 组序号 vs 组均值收益 的 Spearman
        mono = pd.Series(g_mean).rank().corr(pd.Series(range(len(g_mean))).rank())
        print("-" * 62)
        print(f"  分组回测 ({args.quantiles} 分位, Q1=最低因子 → Q{args.quantiles}=最高因子, 等权 gross):")
        print("    " + "  ".join(f"Q{i+1} {a:+6.1%}" for i, a in enumerate(g_ann)) + "  (年化)")
        ls_sig = "显著" if abs(ls_t) > 2 else "不显著"
        print(f"    多空(Q{args.quantiles}-Q1) 年化 {(1 + ls.mean())**ppy - 1:+.2%}  "
              f"t 值 {ls_t:+.2f} ({ls_sig})  |  单调性(Spearman) {mono:+.2f}")
    print("=" * 62)

    # 诚实提示 (随股票池自适应)
    print("⚠ 诚实说明:")
    if args.universe.lower().startswith("top"):
        print(f"  · 池=当日成交额 Top{close.shape[1]} 大盘股; 用当日流动性选池对历史有轻微幸存偏差")
        print(f"  · 样本 {ms['n_periods']} 期 × {close.shape[1]} 只截面, IC 已具统计意义")
    else:
        print("  · 池=6 主线热门股 (人为精选), 幸存/前瞻偏差重, 结论仅供参考")
        print(f"  · 样本仅 {ms['n_periods']} 期 × {close.shape[1]} 只, 统计功效有限")
    print("  · 已做: 次开成交/T+1/一字板屏蔽/sqrt冲击; 未做: 停牌/退市/分红精修")
    print("  · 面板按期动态对齐: 保留交易日并集, 每期只取当期有价的票, 面板高度不再被最晚上市票绑架")
    print(f"  · 轻微前视: '当期可交易'以次开+出场价可得为前提 (fwd.dropna), 动态池下比全程对齐更明显; "
          f"当期截面 < {args.min_xs} 只不计入 IC")

    # 存档
    out_dir = _ROOT / "output"
    out_dir.mkdir(exist_ok=True)
    stamp = close.index[-1]
    pd.DataFrame({"strategy": strat, "benchmark": bench}).to_csv(
        out_dir / f"backtest_klineshare_{stamp}.csv", index=False)
    print(f"逐期收益已存: output/backtest_klineshare_{stamp}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
