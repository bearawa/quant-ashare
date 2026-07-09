"""单只股票 · LLM 多智能体辩论决策 (Hermes XML 风格).

三分析师(基本面/技术/情绪) → Bull vs Bear 多轮辩论 → Judge 裁决 → 交易员 → 风控。
数据 100% klineshare 实时; LLM 默认走千问 Qwen (--backend qwen) 或 DMXAPI (--backend openai)。

⚠️ 诚实前提: LLM 辩论是"结构化推理演示", 不是预测。本项目实测无公开 alpha,
   这里的输出是让你看多空双方逻辑如何交锋, 不构成买入建议。

用法:
  python scripts/agent_debate.py 688126                 # 沪硅产业, DeepSeek
  python scripts/agent_debate.py 600584 --rounds 2      # 长电科技, 2轮辩论
  python scripts/agent_debate.py 688126 --backend openai --model gpt-4o-mini  # 走 DMXAPI
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _load_env():
    """把 .env 灌进 os.environ (供 llm backend 读 key)."""
    f = _ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


_load_env()
ks = _load("ks", "data_adapter/klineshare.py")
from llm_layer.agents import TradingAgentTeam
from llm_layer import xml_parser as xp
from llm_layer.debate_runner import build_inputs, save_decision  # 运行+落盘逻辑, 与网页共用


def show(title, raw):
    print(f"\n── {title} ──")
    for tag in ["THINKING", "REASONING", "SOLUTION", "RISK", "ACTION", "EXPLANATION"]:
        v = xp.extract_tag(raw, tag)
        if v and v.strip():
            print(f"  [{tag}] {v.strip()[:280]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("code", nargs="?", default="688126")
    ap.add_argument("--backend", default="qwen")
    ap.add_argument("--model", default="qwen-plus")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    if args.backend == "openai":                       # 走 DMXAPI
        os.environ.setdefault("OPENAI_API_KEY", os.environ.get("DMXAPI_API_KEY", ""))
        os.environ.setdefault("OPENAI_BASE_URL", os.environ.get("DMXAPI_BASE_URL", ""))

    print("=" * 66)
    print(f"  LLM 多智能体辩论  {args.code}  (backend={args.backend}/{args.model}, {args.rounds}轮)")
    print("=" * 66)
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    name, fund, kline, ind, sent, fscore, summ = build_inputs(args.code)
    print(f"标的: {name} | 技术: {ind}")
    print("\n拉起 3 分析师并行 → Bull/Bear 辩论 → Judge → 交易员 → 风控 ...")

    team = TradingAgentTeam(
        backend=args.backend, analyst_model=args.model, researcher_model=args.model,
        trader_model=args.model, risk_model=args.model, debate_rounds=args.rounds)

    macro = {"regime": "分化/震荡", "market_trend": "大盘弱分化,成长略强",
             "money_effect": "半导体/大硅片主线资金净流入", "events": "none"}
    port = {"total_value": 1_000_000, "current_position": 0, "available_cash": 1_000_000,
            "position_count": 0, "daily_pnl": 0, "current_drawdown": 0,
            "cash_ratio": 1.0, "industry_distribution": ""}

    dec = team.decide(
        code=args.code, name=name, fundamentals=fund, kline=kline,
        factor_score=fscore, indicators=ind, sentiment_data=sent,
        portfolio_state=port, macro_signals=macro)

    rec = save_decision(dec, name)                    # 落盘, 网页「Agent 辩论记录」即可读到
    print(f"\n💾 已保存辩论记录: output/debates/{rec['id']}.json")

    tr = dec.raw_traces
    av = dec.analyst_views
    print("\n" + "=" * 66 + "\n  三分析师观点\n" + "=" * 66)
    for key, label in [("fundamental", "基本面"), ("technical", "技术"), ("sentiment", "情绪")]:
        v = av.get(key, {})
        print(f"  【{label}】view={v.get('view','?')}  {str(v.get('solution',''))[:180]}")

    print("\n" + "=" * 66 + "\n  Bull vs Bear 辩论\n" + "=" * 66)
    for rd in dec.debate_log:
        print(f"\n--- 第 {rd['round']} 轮 ---")
        print(f"  🐂 Bull: {xp.extract_tag(rd['bull'],'SOLUTION').strip()[:220]}")
        print(f"       论据: {xp.extract_tag(rd['bull'],'REASONING').strip()[:220]}")
        print(f"  🐻 Bear: {xp.extract_tag(rd['bear'],'SOLUTION').strip()[:220]}")
        print(f"       论据: {xp.extract_tag(rd['bear'],'REASONING').strip()[:220]}")

    show("⚖️ Judge 裁决", tr.get("researcher", ""))
    show("💼 交易员", tr.get("trader", ""))
    show("🛡️ 风控", tr.get("risk", ""))

    print("\n" + "=" * 66 + "\n  最终决策\n" + "=" * 66)
    print(f"  动作={dec.action}  仓位={dec.size_pct:.1%}  入场={dec.price}  "
          f"止损={dec.stop_loss_price}  止盈={dec.take_profit_price}  持有={dec.holding_days}日")
    print(f"  信念={dec.conviction}  评分={dec.score}  风控={dec.risk_decision}")
    print(f"  理由: {dec.reasoning[:300]}")
    print("\n⚠️ 这是 LLM 结构化推理演示, 不是预测/投资建议。本项目实测无公开 alpha。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
