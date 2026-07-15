"""Webapp 项目元信息与动态文案辅助."""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent.parent
WEBAPP_DIR = ROOT / "webapp"
TEST_DIR = ROOT / "tests"
REPORT_DIR = ROOT / "output" / "daily_report"
_REPORT_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:_(am|pm))?$")
_SESSION_LABELS = {"am": "早盘", "pm": "午盘"}


def _report_sort_key(path: Path) -> tuple[str, int, str]:
    m = _REPORT_RE.match(path.stem)
    if m:
        session = m.group(2) or "legacy"
        order = {"am": 0, "pm": 1, "legacy": 2}.get(session, 99)
        return m.group(1), order, path.stem
    return path.stem, 99, path.stem


def _report_label(stem: str) -> str:
    m = _REPORT_RE.match(stem)
    if not m:
        return stem
    session = m.group(2)
    if session in _SESSION_LABELS:
        return f"{m.group(1)} {_SESSION_LABELS[session]}"
    return m.group(1)


def _iter_python_files():
    for path in ROOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        yield path


def _count_test_functions() -> int:
    total = 0
    for path in TEST_DIR.rglob("test_*.py"):
        text = path.read_text(encoding="utf-8")
        total += len(re.findall(r"^def test_", text, flags=re.MULTILINE))
    return total


@lru_cache(maxsize=1)
def get_project_stats() -> dict[str, int]:
    return {
        "pages": len(list((WEBAPP_DIR / "pages").glob("*.py"))) + 1,
        "modules": sum(1 for _ in _iter_python_files()),
        "test_functions": _count_test_functions(),
        "packages": sum(
            1 for path in ROOT.iterdir()
            if path.is_dir() and (path / "__init__.py").exists()
        ),
    }


def latest_daily_report_date() -> str | None:
    reports = sorted(REPORT_DIR.glob("20*.json"), key=_report_sort_key)
    return _report_label(reports[-1].stem) if reports else None


def report_status_line() -> str:
    latest = latest_daily_report_date()
    if latest:
        return f"最新日报: {latest}"
    return "最新日报: 暂无，等待 daily_advisor 生成"


def default_research_window(years_back: int = 3) -> tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=365 * years_back)
    return start.strftime("%Y%m%d"), end.strftime("%Y%m%d")
