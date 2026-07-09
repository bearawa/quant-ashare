# klineshare / em_direct 是纯 HTTP (不依赖 akshare), 始终可导。
# fetcher / qlib_converter 依赖 akshare — 懒加载, 无 akshare 环境不阻断 klineshare/em_direct 的子模块导入。
from . import klineshare

try:
    from .fetcher import DataFetcher
    from .universe import get_stock_universe
    from .qlib_converter import AkshareToQlibConverter
except ImportError:                       # akshare 缺失 (如 webapp 纯 klineshare 环境)
    DataFetcher = None
    get_stock_universe = None
    AkshareToQlibConverter = None

__all__ = [
    "DataFetcher", "get_stock_universe", "AkshareToQlibConverter",
    "klineshare",
]
