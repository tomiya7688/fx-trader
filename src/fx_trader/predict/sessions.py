# {
#   "責務": {"sessions": "取引日の区切り、建てない時間帯、全決済の時刻と、時間幅ごとの窓を決める"},
#   "補足": [
#     "時刻はUTCのエポックミリ秒です。予測の時刻は、使う最後の足の開始の1分後です",
#     "取引日は日本時間の7時で区切ります。新しく建てないのは3時から7時の前、全決済は3時30分です",
#     "時間幅の1440は、当日の終わり(次の全決済の時刻)までを表します",
#     "取引日、全決済、建てない時間帯の計算は、配列にも1つの整数にも使えます",
#     "このモジュールの関数はFXと暗号資産の規則です",
#     "株式の市場は、SessionRuleで資産の種類ごとの規則を持ちます"
#   ]
# }
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from fx_trader.equities import VENUE_EXCHANGE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS

# 当日の終わりまでを表す時間幅(分)
EOD_HORIZON = 1440
# 全決済までの残りがこれ未満の時刻は、当日の終わりまでの予想をしない(分)
EOD_MIN_REMAINING_MIN = 120
# 日本時間の7時で区切るためのずれ。日本時間はUTCより9時間先なので、UTCに2時間を足して日にする
TRADING_DAY_SHIFT_MS = 2 * 3_600_000
_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_JST_MS = 9 * _HOUR_MS
# 新しく建てない時間帯(日本時間の0時からの時間)
_NO_ENTRY_FROM_MS = 3 * _HOUR_MS
_NO_ENTRY_UNTIL_MS = 7 * _HOUR_MS
# 建玉をすべて決済する時刻(日本時間の3時30分)
_CLOSE_ALL_MS = 3 * _HOUR_MS + 30 * MINUTE_MS
# この分までの時間幅は、時刻の窓を付けず、全部の時刻で予想する
_ALL_DAY_MAX_HORIZON_MIN = 60
# 当日の終わりまでの損切りの幅に使う足の分
_EOD_STOP_BASIS_MIN = 240
# 前の取引日とみなす足の本数。FXと暗号資産は1日が長い。株式は日本の立会(325本)を含めるため低くし、
# 半日の立会(米国210本)は短い日として除く
_FX_MIN_DAY_BARS = 360
_EQUITY_MIN_DAY_BARS = 300
# 市場が開いた日とみなす、予想する時刻の分の合計。株式は予想できる時刻が午後に限られるため低い
_FX_OPEN_DAY_MIN = 360
_EQUITY_OPEN_DAY_MIN = 120
# 株式の損切りの幅に使う足の分の上限。240分の足は、昼休みと立会の始めと終わりで全部の分がそろわない
_EQUITY_STOP_BASIS_MAX_MIN = 60


# {
#   "責務": {"trading_day": "時刻を、日本時間の7時で区切る取引日の番号にする"},
#   "処理": ["時刻をずらして、1日の長さで割る"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"day": "順に並ぶ日の番号(int64)"}
# }
def trading_day(ts_ms: np.ndarray) -> np.ndarray:
    return (ts_ms + TRADING_DAY_SHIFT_MS) // _DAY_MS


# {
#   "責務": {"next_close_all": "指定の時刻より後の、最初の日本時間3時30分を返す"},
#   "処理": ["同じ日の3時30分を求め、時刻以前なら翌日にする"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"close_ms": "全決済の時刻のUTCエポックミリ秒"}
# }
def next_close_all(ts_ms: np.ndarray) -> np.ndarray:
    local = ts_ms + _JST_MS
    close_local = local - local % _DAY_MS + _CLOSE_ALL_MS
    return close_local + _DAY_MS * (close_local <= local) - _JST_MS


# {
#   "責務": {"no_entry": "新しく建てない時間帯かを判定する"},
#   "処理": ["日本時間の時刻が3時から7時の前かを調べる"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒(int64の配列か整数)"},
#   "戻り値": {"closed": "建てない時間帯ならTrue"}
# }
def no_entry(ts_ms: np.ndarray) -> np.ndarray:
    local = (ts_ms + _JST_MS) % _DAY_MS
    return (local >= _NO_ENTRY_FROM_MS) & (local < _NO_ENTRY_UNTIL_MS)


# {
#   "責務": {"prediction_window": "時間幅ごとに、予想する予測の時刻かを判定する"},
#   "処理": [
#     "60分までの時間幅は、全部の時刻を予想する",
#     "長い時間幅は、建てない時間帯を除き、次の全決済までの残りが足りる時刻にする",
#     "必要な残りは、当日の終わりまでは120分、他は時間幅の分にする"
#   ],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"window": "予想する時刻ならTrue(bool)"},
#   "補足": ["長い時間幅の正解が、全決済の時刻をまたがないようにします"]
# }
def prediction_window(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray:
    if horizon_min <= _ALL_DAY_MAX_HORIZON_MIN:
        return np.ones(np.shape(ts_ms), dtype=bool)
    minimum = EOD_MIN_REMAINING_MIN if horizon_min == EOD_HORIZON else horizon_min
    enough = next_close_all(ts_ms) - ts_ms >= minimum * MINUTE_MS
    return enough & np.logical_not(no_entry(ts_ms))


# {
#   "責務": {"label_end_ms": "予測の時刻ごとに、正解の終わりの時刻を返す"},
#   "処理": ["当日の終わりまでは次の全決済の時刻、他は時間幅の後の時刻にする"],
#   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒(int64)", "horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"end_ms": "正解の終わりのUTCエポックミリ秒"}
# }
def label_end_ms(ts_ms: np.ndarray, horizon_min: int) -> np.ndarray:
    if horizon_min == EOD_HORIZON:
        return next_close_all(ts_ms)
    return ts_ms + horizon_min * MINUTE_MS


# {
#   "責務": {"stop_basis_min": "損切りの幅のATRに使う足の分を返す"},
#   "処理": ["当日の終わりまでは240分、他は時間幅と同じ分にする"],
#   "引数": {"horizon_min": "予想の時間幅(分)"},
#   "戻り値": {"basis_min": "まとめる足の分"},
#   "補足": ["1440分の足はUTCの0時で区切られ、全部の分がそろわないので使いません"]
# }
def stop_basis_min(horizon_min: int) -> int:
    return _EOD_STOP_BASIS_MIN if horizon_min == EOD_HORIZON else horizon_min


# {
#   "責務": {"SessionRule": "資産の種類ごとの、取引日、全決済、建てない時間帯、予想の窓を決める"},
#   "フィールド": {
#     "exchange": "株式の取引所。Noneなら、FXと暗号資産の規則(このモジュールの関数)",
#     "no_entry_open_min": "場の始めの、新しく建てない分",
#     "close_all_before_close_min": "引けの何分前に全決済するか",
#     "eod_min_remaining_min": "当日の終わりまでの予想に必要な、全決済までの分"
#   },
#   "補足": [
#     "取引所があれば、取引日は現地の日付、全決済は引けの前です",
#     "建てないのは、場の始めと全決済の後、時間外、休場です",
#     "半日の立会は、その日の引けを基準にします。昼休みは建てない時間帯です",
#     "時刻の引数は、整数にも整数の配列にも使えます"
#   ]
# }
@dataclass(frozen=True)
class SessionRule:
    exchange: Exchange | None = None
    no_entry_open_min: int = 5
    close_all_before_close_min: int = 10
    eod_min_remaining_min: int = 60

    # {
    #   "責務": {"min_day_bars": "前の取引日とみなす足の本数を返す"},
    #   "処理": ["取引所がなければ360、あれば300"],
    #   "引数": {},
    #   "戻り値": {"count": "本数"}
    # }
    @property
    def min_day_bars(self) -> int:
        return _FX_MIN_DAY_BARS if self.exchange is None else _EQUITY_MIN_DAY_BARS

    # {
    #   "責務": {"open_day_min": "市場が開いた日とみなす、予想する時刻の分の合計を返す"},
    #   "処理": ["取引所がなければ360、あれば120"],
    #   "引数": {},
    #   "戻り値": {"minutes": "分"}
    # }
    @property
    def open_day_min(self) -> int:
        return _FX_OPEN_DAY_MIN if self.exchange is None else _EQUITY_OPEN_DAY_MIN

    # {
    #   "責務": {"trading_day": "時刻を、取引日の番号にする"},
    #   "処理": ["取引所があれば現地の日付、なければ日本時間7時区切りにする"],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒"},
    #   "戻り値": {"day": "日の番号"}
    # }
    def trading_day(self, ts_ms):
        if self.exchange is None:
            return trading_day(ts_ms)
        return self.exchange.local_day(ts_ms)

    # {
    #   "責務": {"next_close_all": "指定の時刻より後の、最初の全決済の時刻を返す"},
    #   "処理": [
    #     "立会のある日の、引けの前の時刻を前もって求める",
    #     "時刻より後の最初のものを選ぶ。全決済の時刻ちょうどは、次の日にする"
    #   ],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒"},
    #   "戻り値": {"close_ms": "全決済の時刻のUTCエポックミリ秒"}
    # }
    def next_close_all(self, ts_ms):
        if self.exchange is None:
            return next_close_all(ts_ms)
        values = np.asarray(ts_ms, dtype=np.int64)
        if values.size == 0:
            return values.copy()
        days = self.exchange.local_day(values)
        # 休場が続いても届くように、10日先まで求める
        candidates = np.arange(int(days.min()), int(days.max()) + 11, dtype=np.int64)
        candidates = candidates[self.exchange.is_trading_day(candidates)]
        closes = self.exchange.close_ms_of_day(candidates) - (
            self.close_all_before_close_min * MINUTE_MS
        )
        found = closes[np.searchsorted(closes, values, side="right")]
        return int(found) if np.ndim(ts_ms) == 0 else found

    # {
    #   "責務": {"no_entry": "新しく建てない時間帯かを判定する"},
    #   "処理": [
    #     "取引所がなければ3時から7時の前",
    #     "あれば、時間外、場の始め、全決済の後を建てない時間帯にする"
    #   ],
    #   "引数": {"ts_ms": "UTCのエポックミリ秒"},
    #   "戻り値": {"closed": "建てない時間帯ならTrue"}
    # }
    def no_entry(self, ts_ms):
        if self.exchange is None:
            return no_entry(ts_ms)
        values = np.asarray(ts_ms, dtype=np.int64)
        day = self.exchange.local_day(values)
        started = values - self.exchange.open_ms(day) >= self.no_entry_open_min * MINUTE_MS
        before_close_all = (
            values
            < self.exchange.close_ms_of_day(day) - self.close_all_before_close_min * MINUTE_MS
        )
        result = ~(self.exchange.is_open(values) & started & before_close_all)
        return result.item() if np.ndim(ts_ms) == 0 else result

    # {
    #   "責務": {"prediction_window": "時間幅ごとに、予想する予測の時刻かを判定する"},
    #   "処理": [
    #     "取引所がなければ、このモジュールのprediction_window",
    #     "あれば、建てない時間帯を除き、全決済までの残りが時間幅以上の時刻にする",
    #     "当日の終わりまでの時間幅は、残りの分を設定で決める"
    #   ],
    #   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒", "horizon_min": "予想の時間幅(分)"},
    #   "戻り値": {"window": "予想する時刻ならTrue"}
    # }
    def prediction_window(self, ts_ms, horizon_min: int):
        if self.exchange is None:
            return prediction_window(ts_ms, horizon_min)
        minimum = self.eod_min_remaining_min if horizon_min == EOD_HORIZON else horizon_min
        values = np.asarray(ts_ms, dtype=np.int64)
        enough = self.next_close_all(values) - values >= minimum * MINUTE_MS
        result = enough & ~np.asarray(self.no_entry(values))
        return result.item() if np.ndim(ts_ms) == 0 else result

    # {
    #   "責務": {"stop_basis_min": "損切りの幅のATRに使う足の分を返す"},
    #   "処理": ["取引所がなければ、モジュールのstop_basis_min", "あれば、時間幅と60分の小さい方"],
    #   "引数": {"horizon_min": "予想の時間幅(分)"},
    #   "戻り値": {"basis_min": "まとめる足の分"}
    # }
    def stop_basis_min(self, horizon_min: int) -> int:
        if self.exchange is None:
            return stop_basis_min(horizon_min)
        return min(horizon_min, _EQUITY_STOP_BASIS_MAX_MIN)

    # {
    #   "責務": {"label_end_ms": "予測の時刻ごとに、正解の終わりの時刻を返す"},
    #   "処理": ["当日の終わりまでは次の全決済の時刻、他は時間幅の後の時刻にする"],
    #   "引数": {"ts_ms": "予測の時刻のUTCエポックミリ秒", "horizon_min": "予想の時間幅(分)"},
    #   "戻り値": {"end_ms": "正解の終わりのUTCエポックミリ秒"}
    # }
    def label_end_ms(self, ts_ms, horizon_min: int):
        if self.exchange is None:
            return label_end_ms(ts_ms, horizon_min)
        if horizon_min == EOD_HORIZON:
            return self.next_close_all(ts_ms)
        return ts_ms + horizon_min * MINUTE_MS


# FXと暗号資産の規則。既存の関数と同じ結果を返す
FX_CRYPTO_RULE = SessionRule()


# {
#   "責務": {"rule_for": "取引先の名前から、取引日と全決済の規則を返す"},
#   "処理": ["株式の取引先は、設定と取引所から規則を作る", "他の取引先はFXと暗号資産の規則にする"],
#   "引数": {
#     "venue": "取引先の名前", "exchanges": "取引所の名前から取引所への表",
#     "sessions": "予測の設定のsessions"
#   },
#   "戻り値": {"rule": "規則"},
#   "エラー": {"ValueError": "株式の取引先なのに設定がない"}
# }
def rule_for(venue: str, exchanges: dict[str, Exchange], sessions: dict[str, dict[str, int]]):
    if venue not in VENUE_EXCHANGE:
        return FX_CRYPTO_RULE
    if venue not in sessions:
        raise ValueError(f"取引日の設定がありません: {venue}")
    return SessionRule(exchanges[VENUE_EXCHANGE[venue]], **sessions[venue])


# {
#   "責務": {"rule_of": "価格の取得元と銘柄から、取引日と全決済の規則を返す"},
#   "処理": ["取得元と銘柄から取引先の名前を決め、rule_forで規則にする"],
#   "引数": {
#     "source": "価格の取得元", "symbol": "銘柄",
#     "exchanges": "取引所の名前から取引所への表。FXと暗号資産だけなら省略できる",
#     "sessions": "予測の設定のsessions"
#   },
#   "戻り値": {"rule": "規則"},
#   "エラー": {"ValueError": "株式の取引先なのに、取引所か取引日の設定がない"}
# }
def rule_of(
    source: str,
    symbol: str,
    exchanges: Mapping[str, Exchange] | None = None,
    sessions: Mapping[str, Mapping[str, int]] | None = None,
) -> SessionRule:
    venue = trading_venue(source, symbol)
    if venue not in VENUE_EXCHANGE:
        return FX_CRYPTO_RULE
    exchanges = exchanges or {}
    if VENUE_EXCHANGE[venue] not in exchanges:
        raise ValueError(f"取引所の指定がありません: {venue}")
    return rule_for(venue, dict(exchanges), dict(sessions or {}))
