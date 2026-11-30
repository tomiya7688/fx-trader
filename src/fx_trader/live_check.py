# {
#   "責務": {
#     "live_check": "記録中の約定の足を、照合で確定した約定の足と比べ、銘柄ごとの合否を書いて読む"
#   },
#   "補足": [
#     "合格した銘柄だけ、仮想取引の判定の口座が記録中の足を使った入力で建てられます",
#     "結果が48時間より古いか読めない場合は、合格の銘柄を空にします"
#   ]
# }
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from fx_trader.config import Config
from fx_trader.live_bars import LiveBarStore, LiveMinute
from fx_trader.models import Bar
from fx_trader.sources import bitflyer, gmo
from fx_trader.storage import Store

LIVE_CHECK_DAYS = 7
LIVE_CHECK_LAG_MS = 3_600_000
LIVE_VALID_MS = 172_800_000
LIVE_MIN_COVERED = 4_320
LIVE_MIN_BAR_MINUTES = 300
LIVE_MIN_RATIO = 0.995
LIVE_PRICE_TOLERANCE = 1e-4
# 確認の結果のファイルの名前。価格の保存先と同じフォルダに置く
LIVE_CHECK_FILE = "live_bars_check.json"
_DAY_MS = 86_400_000
# 合格の一覧を読み直す間隔
_VERIFIED_REREAD_MS = 60_000


# {
#   "責務": {"LiveCheck": "1つの銘柄の、記録中の約定の足の確認の結果を表す"},
#   "フィールド": {
#     "source": "取得元", "symbol": "銘柄", "covered_minutes": "比べたそろった分の数",
#     "bar_minutes": "その中で、どちらかに足がある分の数",
#     "matched": "その中で、足の有無が同じで四本値が一致した分の数",
#     "ratio": "一致の割合。足がある分がなければ0", "passed": "合格ならTrue"
#   }
# }
@dataclass(frozen=True)
class LiveCheck:
    source: str
    symbol: str
    covered_minutes: int
    bar_minutes: int
    matched: int
    ratio: float
    passed: bool


# {
#   "責務": {"trade_symbols": "記録中の約定の足を作る取得元の銘柄を返す"},
#   "処理": ["GMOコインの暗号資産、bitFlyerの順に並べる"],
#   "引数": {"config": "設定"},
#   "戻り値": {"symbols": "(取得元, 銘柄)の一覧"}
# }
def trade_symbols(config: Config) -> list[tuple[str, str]]:
    return [(gmo.CRYPTO_SOURCE, symbol) for symbol in config.gmo_crypto_symbols] + [
        (bitflyer.SOURCE, symbol) for symbol in config.bitflyer_products
    ]


# {
#   "責務": {"check_live_bars": "銘柄ごとに、記録中の約定の足と照合で確定した約定の足を比べる"},
#   "処理": [
#     "照合で確定した最後の約定の足を探す。なければ不合格",
#     "直近7日のそろった分のうち、最後の確定した足より60分以上前の分を比べる",
#     "どちらかに足がある分を数え、足の有無が同じで四本値の相対の差が全部0.0001以下なら一致にする",
#     "そろった分4320以上、足がある分300以上、一致99.5%以上で合格にする"
#   ],
#   "引数": {
#     "market": "価格の保存先", "live": "記録中の約定の足の保存先",
#     "symbols": "(取得元, 銘柄)の一覧", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"checks": "銘柄の順の結果"},
#   "エラー": {"sqlite3.Error": "読めない"},
#   "補足": ["最後の確定した足の近くは、約定の取り込みの途中の分があるため比べません"]
# }
def check_live_bars(
    market: Store, live: LiveBarStore, symbols: Sequence[tuple[str, str]], now_ms: int
) -> list[LiveCheck]:
    checks = []
    for source, symbol in symbols:
        found = market.bar_time_range(source, symbol, "trade", now_ms)
        start_ms = now_ms - LIVE_CHECK_DAYS * _DAY_MS
        # 最後の確定した足のちょうど60分前に始まる分までを比べる
        end_ms = start_ms if found is None else found[1] - LIVE_CHECK_LAG_MS + 1
        if end_ms <= start_ms:
            checks.append(LiveCheck(source, symbol, 0, 0, 0, 0.0, False))
            continue
        covered = [row for row in live.minutes(source, symbol, start_ms, end_ms) if row.complete]
        bars = {
            bar.start_ms: bar for bar in market.iter_bars(source, symbol, "trade", start_ms, end_ms)
        }
        bar_minutes = matched = 0
        for row in covered:
            bar = bars.get(row.start_ms)
            if bar is None and row.trades == 0:
                continue
            bar_minutes += 1
            if bar is not None and row.trades > 0 and _same_prices(row, bar):
                matched += 1
        ratio = matched / bar_minutes if bar_minutes else 0.0
        passed = (
            len(covered) >= LIVE_MIN_COVERED
            and bar_minutes >= LIVE_MIN_BAR_MINUTES
            and ratio >= LIVE_MIN_RATIO
        )
        checks.append(LiveCheck(source, symbol, len(covered), bar_minutes, matched, ratio, passed))
    return checks


# {
#   "責務": {"_same_prices": "記録中の分と確定した足の四本値が一致するか調べる"},
#   "処理": ["確定した足に対する相対の差が、全部0.0001以下か調べる"],
#   "引数": {"row": "記録中の分(約定あり)", "bar": "確定した足"},
#   "戻り値": {"same": "一致すればTrue"}
# }
def _same_prices(row: LiveMinute, bar: Bar) -> bool:
    pairs = (
        (row.open, bar.open),
        (row.high, bar.high),
        (row.low, bar.low),
        (row.close, bar.close),
    )
    # 確定した足の価格は正のため、割っても符号は変わらない
    return all(
        abs(value - float(base)) / float(base) <= LIVE_PRICE_TOLERANCE for value, base in pairs
    )


# {
#   "責務": {"write_live_check": "確認の結果をJSONのファイルに書く"},
#   "処理": ["確認の時刻と結果を別の名前に書いてから、名前を変える"],
#   "引数": {"path": "ファイルの場所", "checks": "結果", "now_ms": "確認の時刻"},
#   "戻り値": [],
#   "副作用": {"ファイル": "結果を作るか置き換える"},
#   "エラー": {"OSError": "書けない"}
# }
def write_live_check(path: Path, checks: Sequence[LiveCheck], now_ms: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"checked_ms": now_ms, "checks": [asdict(check) for check in checks]}
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.replace(path)


# {
#   "責務": {"read_live_check": "確認の結果から、合格した銘柄を読む"},
#   "処理": [
#     "JSONを読む。読めないか形が違えば空",
#     "確認の時刻が現在より後か、48時間より古ければ空",
#     "合格の印がTrueの銘柄を返す"
#   ],
#   "引数": {"path": "ファイルの場所", "now_ms": "現在の時刻"},
#   "戻り値": {"symbols": "合格した(取得元, 銘柄)"}
# }
def read_live_check(path: Path, now_ms: int) -> frozenset[tuple[str, str]]:
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        checked = content["checked_ms"]
        # 真偽値は整数の一種のため除く
        if type(checked) is not int or not 0 <= now_ms - checked <= LIVE_VALID_MS:
            return frozenset()
        found = set()
        for item in content["checks"]:
            source, symbol = item["source"], item["symbol"]
            if item["passed"] is True and isinstance(source, str) and isinstance(symbol, str):
                found.add((source, symbol))
        return frozenset(found)
    except OSError, ValueError, TypeError, KeyError, AttributeError:
        return frozenset()


# {
#   "責務": {"run_live_check": "設定の銘柄を確認して、結果を価格の保存先と同じフォルダに書く"},
#   "処理": [
#     "記録中の約定の足の保存先を読み取り専用で開く",
#     "ファイルがなければ、全部の分をそろっていない分とする",
#     "確認して書く"
#   ],
#   "引数": {"config": "設定", "market": "価格の保存先", "now_ms": "確認の時刻"},
#   "戻り値": {"checks": "結果"},
#   "副作用": {"ファイル": "結果を作るか置き換える"},
#   "エラー": {"sqlite3.Error": "読めない", "OSError": "書けない"}
# }
def run_live_check(config: Config, market: Store, now_ms: int) -> list[LiveCheck]:
    with LiveBarStore.read_only(config.live_bar_db_path) as live:
        checks = check_live_bars(market, live, trade_symbols(config), now_ms)
    write_live_check(config.db_path.parent / LIVE_CHECK_FILE, checks, now_ms)
    return checks


# {
#   "責務": {"VerifiedSymbols": "合格した銘柄の一覧を、1分に1回だけ読み直して返す"},
#   "フィールド": {
#     "_path": "確認の結果のファイル", "_clock": "現在の時刻を返す関数",
#     "_read_ms": "最後に読んだ時刻かNone", "_value": "最後に読んだ一覧"
#   },
#   "補足": ["仮想取引は銘柄と版ごとに毎分読むため、ファイルを毎回読まないようにします"]
# }
class VerifiedSymbols:
    # {
    #   "責務": {"__init__": "まだ読んでいない状態にする"},
    #   "処理": ["指定を持つ"],
    #   "引数": {"path": "確認の結果のファイル", "clock": "現在の時刻を返す関数"},
    #   "戻り値": []
    # }
    def __init__(self, path: Path, clock: Callable[[], int]) -> None:
        self._path = Path(path)
        self._clock = clock
        self._read_ms: int | None = None
        self._value: frozenset[tuple[str, str]] = frozenset()

    # {
    #   "責務": {"__call__": "合格した銘柄を返す"},
    #   "処理": ["前に読んでから1分以上たてば読み直す"],
    #   "引数": {},
    #   "戻り値": {"symbols": "合格した(取得元, 銘柄)"}
    # }
    def __call__(self) -> frozenset[tuple[str, str]]:
        now = self._clock()
        if self._read_ms is None or now - self._read_ms >= _VERIFIED_REREAD_MS:
            self._value = read_live_check(self._path, now)
            self._read_ms = now
        return self._value
