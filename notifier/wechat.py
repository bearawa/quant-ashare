"""统一微信推送 (Server酱 sctapi.ftqq.com) — 全项目唯一推送通道.

替代原 lark-cli 飞书通道 (已下线): Windows 无 lark-cli, 且飞书 open_id/bot 认证
在本机不可用. Server酱纯 HTTP POST, 跨平台, 只需 .env 里的 SERVERCHAN_SENDKEY.

Server酱一个 SendKey 只绑定一个微信账号, 没有"转发给好友"这种功能. 要多人接收,
每个人各自去 https://sct.ftqq.com 用自己的微信登录拿自己的 SendKey, 主账号填
SERVERCHAN_SENDKEY, 其余人填 SERVERCHAN_SENDKEY_EXTRA (逗号分隔), 每条消息会
对所有 key 各发一次 (互不占用彼此的每日免费额度).

用法:
    from notifier.wechat import send
    send("## 标题\\n正文 markdown")
    send(md, title="自定义标题")
    send(md, dry_run=True)          # 只打印不推送 (调试/回测)

获取 SendKey: https://sct.ftqq.com 微信登录 → 填到 .env 的 SERVERCHAN_SENDKEY=
                                    (更多接收人 → SERVERCHAN_SENDKEY_EXTRA=key2,key3)
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent

# .env 惰性加载 (供脚本单独调用时也能读到 SendKey)
_env = _ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())


def _title_from(markdown: str) -> str:
    """未指定 title 时, 取首个非空行 (去掉 markdown 记号) 作标题."""
    for line in markdown.splitlines():
        s = line.strip().lstrip("#*> ").strip()
        if s:
            return s[:100]
    return "量化推送"


def _all_keys() -> list[str]:
    """主账号 SERVERCHAN_SENDKEY + 额外接收人 SERVERCHAN_SENDKEY_EXTRA (逗号分隔)."""
    keys = []
    primary = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
    if primary:
        keys.append(primary)
    extra = os.environ.get("SERVERCHAN_SENDKEY_EXTRA", "").strip()
    if extra:
        keys.extend(k.strip() for k in extra.split(",") if k.strip())
    return keys


def _send_one(key: str, title: str, markdown: str) -> bool:
    """对单个 SendKey 推送一次. 优先 requests, 失败 fallback curl."""
    url = f"https://sctapi.ftqq.com/{key}.send"
    try:
        import requests
        r = requests.post(url, data={"title": title[:100], "desp": markdown}, timeout=15)
        if r.status_code == 200 and r.json().get("code", -1) == 0:
            return True
        print(f"  ⚠️ Server酱返回异常 ({key[:8]}...): {r.text[:150]}")
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["curl", "-s", "--max-time", "15", url,
             "--data-urlencode", f"title={title[:100]}",
             "--data-urlencode", f"desp={markdown}"],
            capture_output=True, timeout=18)
        return out.returncode == 0 and b'"code":0' in (out.stdout or b"")
    except Exception as e:
        print(f"  ⚠️ 微信推送失败 ({key[:8]}..., {e})")
        return False


def send(markdown: str, title: str | None = None, dry_run: bool = False) -> bool:
    """推送一条 markdown 到微信 (Server酱), 对所有配置的 SendKey 各发一次.

    Args:
        markdown: 正文 (Server酱 desp 字段, 支持 markdown)
        title:    标题 (默认取正文首行)
        dry_run:  True 时只打印不实际推送

    Returns:
        至少一个 SendKey 推送成功即 True (各 key 每日额度互相独立, 不互相影响).
    """
    if not markdown or not markdown.strip():
        return False
    title = title or _title_from(markdown)
    if dry_run:
        print(f"[dry-run 微信推送] {title}\n{markdown}")
        return True

    keys = _all_keys()
    if not keys:
        print("  ⚠️ 未配置 SERVERCHAN_SENDKEY (.env), 跳过推送")
        return False

    results = [_send_one(k, title, markdown) for k in keys]
    ok_count = sum(results)
    if len(keys) > 1:
        print(f"  微信推送: {ok_count}/{len(keys)} 个接收人成功")
    return ok_count > 0


def send_lark(markdown: str, user_id=None, dry_run: bool = False) -> bool:
    """向后兼容别名 (原飞书 lark-cli 已下线, 现统一走 send()). user_id 未使用."""
    return send(markdown, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    ok = send("## 🧪 wechat.py 推送测试\n若收到说明统一微信通道已打通。",
              dry_run="--dry-run" in sys.argv)
    print("结果:", "✓" if ok else "✗")
