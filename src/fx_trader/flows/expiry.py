# {
#   "責務": {"expiry": "決まった曜日と時刻の前後の売買を、1分足の始値と暦の帰無で測る部品"},
#   "補足": ["設計は docs/features/expiry-flow.md。評価用で、発注はしません"]
# }
import datetime as dt

import numpy as np

MIN_MS = 60_000
HOUR_MS = 3_600_000


# {
#   "責務": {"price_at": "各時刻以後、待つ上限の中で最初の足の始値を返す"},
#   "引数": {"book": "(分の開始ミリ秒の昇順, 始値)", "at": "時刻の配列", "wait_ms": "待つ上限"},
#   "戻り値": ["始値。上限の中に足が無ければNaN"]
# }
def price_at(book, at: np.ndarray, wait_ms: int) -> np.ndarray:
    ts, price = book
    at = np.asarray(at, dtype=np.int64)
    i = np.searchsorted(ts, at)
    j = np.minimum(i, len(ts) - 1)
    have = (i < len(ts)) & (ts[j] - at < wait_ms)
    return np.where(have, price[j], np.nan)


# {
#   "責務": {"anchors": "期間の中の、指定の曜日と時刻(UTC)を並べる"},
#   "引数": {"first": "最初の日", "last": "最後の日", "weekday": "月曜が0", "hour": "UTCの時"},
#   "戻り値": ["ミリ秒の配列"]
# }
def anchors(first: dt.date, last: dt.date, *, weekday: int, hour: int) -> np.ndarray:
    day = first + dt.timedelta(days=(weekday - first.weekday()) % 7)
    found = []
    while day <= last:
        stamp = dt.datetime(day.year, day.month, day.day, hour, tzinfo=dt.UTC)
        found.append(int(stamp.timestamp() * 1000))
        day += dt.timedelta(days=7)
    return np.array(found, dtype=np.int64)


# {
#   "責務": {"gross_bp": "基準の時刻ごとの、費用の前の損益(bp)を返す"},
#   "処理": [
#     "sideが0の時は、signalの2時点の値動きの逆向きを建てる。値動きが0なら建てない",
#     "建てと返しは、指定の分の足の始値"
#   ],
#   "引数": {"book": "足", "at": "基準の時刻", "spec": "版の定義", "wait_ms": "待つ上限"},
#   "戻り値": ["損益。値が無い、建てない時はNaN"]
# }
def gross_bp(book, at: np.ndarray, spec: dict, wait_ms: int) -> np.ndarray:
    def price(minute):
        return price_at(book, at + minute * MIN_MS, wait_ms)

    if spec["side"]:
        side = np.full(len(at), float(spec["side"]))
    else:
        start, end = spec["signal"]
        side = -np.sign(price(end) - price(start))
        side[side == 0] = np.nan
    return side * np.log(price(spec["exit_min"]) / price(spec["entry_min"])) * 1e4


# {
#   "責務": {"combine": "銘柄ごとの費用の前の損益から費用を引き、値のある銘柄を平均する"},
#   "引数": {"gross": "銘柄ごとの配列の列", "cost": "銘柄ごとの往復の費用(bp)"},
#   "戻り値": ["基準の時刻ごとの費用の後の値。全部欠ければNaN"]
# }
def combine(gross: list, cost: list) -> np.ndarray:
    net = np.stack([g - c for g, c in zip(gross, cost, strict=True)])
    count = np.isfinite(net).sum(axis=0)
    total = np.where(np.isfinite(net), net, 0.0).sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


# {
#   "責務": {"calendar_p": "置き方の中で、版をまたいだ最大のtが対象に届く割合を返す"},
#   "引数": {"t": "置き方×版のt値", "target": "対象の置き方の行"},
#   "戻り値": ["版ごとの割合(対象の置き方も数える)"]
# }
def calendar_p(t: np.ndarray, target: int) -> np.ndarray:
    best = t.max(axis=1)
    return np.array([(best >= value).mean() for value in t[target]])


# {
#   "責務": {"is_last_of_month": "同じ曜日で、その月の最後の日かを返す"},
#   "引数": {"days": "日の列"},
#   "戻り値": ["最後ならTrue"]
# }
def is_last_of_month(days: list) -> np.ndarray:
    return np.array([(d + dt.timedelta(days=7)).month != d.month for d in days])
