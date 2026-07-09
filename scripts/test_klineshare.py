"""klineshare 行情适配器冒烟测试.

跑通: 健康检查 / 权限摘要 / 单只实时 / 批量实时 / 日K / 分时.
需要有效 KLINESHARE_API_KEY (环境变量或项目根 .env).

用法:
    python scripts/test_klineshare.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

# Windows 控制台强制 UTF-8, 避免中文乱码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
else:  # py<3.7 兜底
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# 直接从模块文件导入, 绕开 data_adapter.__init__ 的 akshare 依赖
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "klineshare",
    Path(__file__).resolve().parent.parent / "data_adapter" / "klineshare.py",
)
ks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ks)


def main() -> int:
    ok = True

    print("=" * 56)
    print("  klineshare 行情适配器冒烟测试")
    print("=" * 56)

    # 1. health
    h = ks.health()
    print(f"[1] health           : {'✓' if h else '✗'} {h}")
    ok &= h

    # 2. permissions
    me = ks.permissions()
    acc = me.get("account", {})
    scopes = [s["scope"] for s in me.get("scopes", []) if s.get("allowed")]
    print(f"[2] 账号/套餐         : {acc.get('name')} / {acc.get('plan')} "
          f"(到期 {acc.get('expires_at', '')[:10]})")
    print(f"    可用 scope        : {', '.join(scopes)}")

    # 3. 单只实时
    q = ks.realtime_quote("600519")
    if q:
        print(f"[3] 实时 600519       : {q['name']} ¥{q['price']} "
              f"({q['change_pct']:+.2f}%) status={q['trade_status']}")
    else:
        print("[3] 实时 600519       : ✗ 无数据")
        ok = False

    # 4. 批量实时
    batch = ks.batch_realtime(["600519", "000001", "300750"])
    print(f"[4] 批量实时(3只)     : 命中 {len(batch)} -> "
          + ", ".join(f"{c}={v['price']}" for c, v in batch.items()))
    ok &= len(batch) >= 1

    # 5. 日K
    k = ks.fetch_daily("600519", "20260101", "20261231")
    print(f"[5] 日K 600519        : {k.shape[0]} 行, 最新 "
          f"{k.iloc[-1]['date']} close={k.iloc[-1]['close']}" if not k.empty
          else "[5] 日K 600519        : ✗ 空")
    ok &= not k.empty

    # 6. 分时
    t = ks.fetch_trend("600519")
    print(f"[6] 分时 600519       : {t.shape[0]} tick"
          if not t.empty else "[6] 分时 600519       : ✗ 空")

    print("=" * 56)
    print(f"结果: {'全部通过 ✓' if ok else '存在失败 ✗'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
