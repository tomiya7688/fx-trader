# {
#   "責務": {"modes.market_days": "銘柄ごとの、市場が開いた取引日を求める"},
#   "補足": [
#     "取引日は日本時間7時から翌日7時です",
#     "その間に、1時間ごとの時刻のどれかで市場が開いていれば、開いた日とします",
#     "市場の開閉は market_hours.is_open です。FXの週末と休日、暗号資産のメンテナンスを含みます"
#   ]
# }
from collections.abc import Callable, Mapping, Sequence

from fx_trader.market_hours import is_open

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
# 取引日の番号から、その日の始め(日本時間7時)への差
_DAY_SHIFT_MS = 2 * _HOUR_MS


# {
#   "責務": {"market_open_days": "銘柄から取得元を引き、市場が開いた取引日を返す関数を作る"},
#   "引数": {
#     "sources": "銘柄から取得元(gmo_fx、gmo_crypto、bitflyer)への対応",
#     "fx_holidays": "FXの休日(MM-DD)"
#   },
#   "戻り値": {"open_days": "(銘柄, 始めの日, 終わりの日)から開いた取引日の一覧を返す関数"},
#   "エラー": {"KeyError": "対応にない銘柄を渡した時(返した関数の呼び出し時)"}
# }
def market_open_days(
    sources: Mapping[str, str], fx_holidays: Sequence[str]
) -> Callable[[str, int, int], list[int]]:
    # {
    #   "責務": {"open_days": "始めの日から終わりの日までの、市場が開いた取引日を返す"},
    #   "引数": {"symbol": "銘柄", "first": "始めの日", "last": "終わりの日"},
    #   "戻り値": {"days": "開いた取引日"}
    # }
    def open_days(symbol: str, first: int, last: int) -> list[int]:
        source = sources[symbol]
        found = []
        for day in range(first, last + 1):
            start = day * _DAY_MS - _DAY_SHIFT_MS
            if any(is_open(source, start + hour * _HOUR_MS, fx_holidays) for hour in range(24)):
                found.append(day)
        return found

    return open_days
