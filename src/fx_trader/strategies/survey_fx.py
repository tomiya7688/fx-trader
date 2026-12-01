# ruff: noqa: E501
# {
#   "責務": {"survey_fx": "調査で見つけた為替(円クロス)の手法を、FXCMの1分足の買値・売値で試す。費用は実際の売買の価格差(買いはask、売りはbid)で入る"},
#   "補足": [
#     "[S09] 東京の仲値(9:55 JST=00:55 UTC)の前にドルが上がり、後に戻る(Krohn他、Ito-Yamada)",
#     "[S10] 指標発表(FOMC、雇用統計、CPI、日銀)の直後の動きの続きか戻りか",
#     "評価用です。運用には使いません"
#   ]
# }
import numpy as np
import pandas as pd

from fx_trader.strategies.survey_common import Trades

MIN = 60_000


# {
#   "責務": {"_px": "時刻の列に対する足の終値を返す(足の始まりが一致するもの)"},
#   "引数": {"s": "Series", "t": "時刻の配列"},
#   "戻り値": {"v": "配列(無ければnan)"}
# }
def _px(s: pd.Series, t: np.ndarray) -> np.ndarray:
    return s.reindex(t).to_numpy()


# {
#   "責務": {"fix_trades": "[S09]毎営業日、入りの時刻(UTC分)から出の時刻まで、買いか売りを建てる。買いはask、売りはbidで入り、反対で出る"},
#   "引数": {"gotobi": "Trueなら五十日(日本時間の日付が5の倍数、または土日の翌5の倍数の前の金曜)だけ、Falseならそれ以外、Noneなら全日", "shift": "出の日本時間の日付が、入りの日の何日後か", "fx": "bid、ask列のDataFrame", "in_min": "入りのUTC0時からの分", "out_min": "出の分(翌日にまたがる時は1440を足す)", "side": "+1買い、-1売り"},
#   "戻り値": {"trades": "Trades"}
# }
def fix_trades(
    fx: pd.DataFrame,
    in_min: int,
    out_min: int,
    side: int,
    gotobi: bool | None = None,
    shift: int = 0,
) -> Trades:
    day0 = (fx.index[0] // 86_400_000) * 86_400_000
    days = np.arange(day0, fx.index[-1], 86_400_000)
    dow = ((days // 86_400_000) + 3) % 7  # 0=月
    days = days[dow < 5]
    if gotobi is not None:
        jst_day = pd.to_datetime(days + shift * 86_400_000, unit="ms").day.to_numpy()
        is_g = (jst_day % 5 == 0) | ((dow[dow < 5] == 4) & ((jst_day + 1) % 5 == 0))
        is_g = is_g | ((dow[dow < 5] == 4) & ((jst_day + 2) % 5 == 0))
        days = days[is_g == gotobi]
    t_in = days + in_min * MIN
    t_out = days + out_min * MIN
    if side > 0:
        pi, po = _px(fx["ask"], t_in), _px(fx["bid"], t_out)
        r = (po / pi - 1) * 1e4
    else:
        pi, po = _px(fx["bid"], t_in), _px(fx["ask"], t_out)
        r = (pi / po - 1) * 1e4
    ok = np.isfinite(r)
    # 売買の価格差は含まれる。費用前は中値で測る
    mid = (fx["bid"] + fx["ask"]) / 2
    g = side * (_px(mid, t_out) / _px(mid, t_in) - 1) * 1e4
    return Trades(t_in[ok], np.full(ok.sum(), side), np.abs(g[ok]) * 0 + 1.0, r[ok], g[ok])


# {
#   "責務": {"event_trades": "[S10]指標の発表の後、first分の動きの向きへ(sign=+1)か逆へ(sign=-1)、遅れ1分で入り、hold分保有する"},
#   "引数": {"fx": "DataFrame", "events": "発表時刻(ミリ秒)", "first": "測る分数", "hold": "保有分", "sign": "向き"},
#   "戻り値": {"trades": "Trades"}
# }
def event_trades(fx: pd.DataFrame, events: np.ndarray, first=5, hold=30, sign=1) -> Trades:
    mid = (fx["bid"] + fx["ask"]) / 2
    t0 = events - MIN  # 発表の直前の足の終値(=発表の時刻の価格)
    t1 = events + (first - 1) * MIN
    move = np.log(_px(mid, t1) / _px(mid, t0)) * 1e4
    dirn = np.sign(move) * sign
    t_in = events + first * MIN  # 動きを測り終えた足の終わり。さらに1分の遅れ
    t_out = t_in + hold * MIN
    ask_in, bid_in = _px(fx["ask"], t_in), _px(fx["bid"], t_in)
    ask_out, bid_out = _px(fx["ask"], t_out), _px(fx["bid"], t_out)
    long_r = (bid_out / ask_in - 1) * 1e4
    short_r = (bid_in / ask_out - 1) * 1e4
    net = np.where(dirn > 0, long_r, short_r)
    g = dirn * (_px(mid, t_out) / _px(mid, t_in) - 1) * 1e4
    ok = np.isfinite(net) & (dirn != 0)
    return Trades(t_in[ok], dirn[ok].astype(int), np.abs(move[ok]), net[ok], g[ok])
