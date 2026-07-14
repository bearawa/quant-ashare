"""统一数据门面 - Real/Mock 自动切换.

QUANT_WEB_MODE 环境变量:
    "real" (默认): 接真实源 (klineshare REST + 东财 HTTP + daily_report json + 现场回测),
                   任一真实源失败 → 该函数回退 mock (dict 结果打 data_source 标记)。
    "mock":       强制全 mock (无网络/演示用)。
"""
from __future__ import annotations

import os

from . import mock_data as _mock
from . import real_data as _real
from utils.logger import logger


DATA_MODE = os.getenv("QUANT_WEB_MODE", "real").lower()


def is_mock() -> bool:
    return DATA_MODE == "mock"


def _real_or_mock(name: str, real_fn, mock_fn, mark: bool = False):
    """real 模式下试真实源, 失败回退 mock; mock 模式直接 mock."""
    if DATA_MODE != "mock":
        try:
            return real_fn()
        except Exception as e:
            logger.warning(f"[data_providers] {name} 真实源失败, 回退 mock: {e}")
            r = mock_fn()
            if mark and isinstance(r, dict):
                r["data_source"] = f"mock (real 失败: {e.__class__.__name__})"
            return r
    return mock_fn()


# ==================== 对外 API ====================
def get_market_regime():
    return _real_or_mock("get_market_regime", _real.market_regime,
                         _mock.get_market_regime, mark=True)


def get_theme_scores():
    return _real_or_mock("get_theme_scores", _real.theme_scores, _mock.get_theme_scores)


def get_today_signals(top_k: int = 20):
    return _real_or_mock("get_today_signals", lambda: _real.today_signals(top_k),
                         lambda: _mock.get_today_signals(top_k))


def get_portfolio_allocation():
    return _real_or_mock("get_portfolio_allocation", _real.portfolio_allocation,
                         _mock.get_portfolio_allocation)


def get_stock_kline(code: str, days: int = 120):
    return _real_or_mock("get_stock_kline", lambda: _real.stock_kline(code, days),
                         lambda: _mock.get_stock_kline(code, days))


def get_stock_factors(code: str):
    return _real_or_mock("get_stock_factors", lambda: _real.stock_factors(code),
                         lambda: _mock.get_stock_factors(code))


def get_stock_themes(code: str):
    return _real_or_mock("get_stock_themes", lambda: _real.stock_themes(code),
                         lambda: _mock.get_stock_themes(code))


def get_stock_info(code: str):
    return _real_or_mock("get_stock_info", lambda: _real.stock_info(code),
                         lambda: _mock.get_stock_info(code))


def get_stock_events(code: str, name: str = ""):
    """该股近 72h 真实 radar 事件文本; 无 radar 数据时回退提示串."""
    return _real_or_mock(
        "get_stock_events", lambda: _real.stock_events(code, name),
        lambda: f"近 72h 无 {code} 相关 radar 事件 (radar 未启动或无该股事件)")


def get_backtest_report():
    return _real_or_mock("get_backtest_report", _real.backtest_report,
                         _mock.get_backtest_report)


# Agent 辩论: 始终读真实引擎落盘的记录 (无 mock), 由 .env 的 LLM key 驱动, 与 DATA_MODE 无关。
def get_recent_debates():
    from llm_layer.debate_runner import list_decisions
    return list_decisions()


def get_debate_detail(decision_id: str):
    from llm_layer.debate_runner import load_decision
    return load_decision(decision_id)


def run_new_debate(code: str, rounds: int = 1) -> dict:
    """现场调用多智能体引擎跑一条新辩论并落盘, 返回页面 schema 记录."""
    from llm_layer.debate_runner import run_debate
    _dec, rec = run_debate(code, rounds=rounds)
    return rec
