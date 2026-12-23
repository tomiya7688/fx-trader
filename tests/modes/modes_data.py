# {
#   "責務": {"modes_data": "運用モードのテストで使う、手計算できる時刻と記録を作る"},
#   "補足": ["取引日の番号dは、日本時間の7時から翌日7時までを表します。dの7時はUTCの22時です"]
# }
from dataclasses import replace
from datetime import date

from fx_trader.ledger.records import ModeChange, Prediction, Trade, judge_outcome
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.promotion import FrozenSeries, Holdout, ModeData
from fx_trader.predict.sessions import trading_day

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
# 2026-11-30(月)の取引日の番号
D0 = int(trading_day(1_796_000_000_000))
SYMBOL = "USD_JPY"
VERSION = "v1"


# {
#   "責務": {"at": "取引日dの、日本時間7時からの時間後の時刻を返す"},
#   "引数": {"day": "取引日の番号", "hours": "7時からの時間"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def at(day: int, hours: float = 3) -> int:
    return int(day * DAY_MS - 2 * HOUR_MS + hours * HOUR_MS)


# {
#   "責務": {"cfg": "テスト用の設定を作る。指定した項目だけ上書きする"},
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"config": "設定"}
# }
def cfg(**changes) -> ModesConfig:
    return ModesConfig(**changes)


# {
#   "責務": {"trade": "取引を1件作る。決済は取引日dの、7時からhours時間後"},
#   "引数": {
#     "day": "決済の取引日", "pnl": "損益(円)", "account": "口座", "symbol": "銘柄",
#     "seq": "番号", "hours": "7時からの時間", "version": "予測の版"
#   },
#   "戻り値": {"trade": "取引"}
# }
def trade(day, pnl, account="virtual", symbol=SYMBOL, seq=0, hours=3, version=VERSION):
    exit_ms = at(day, hours)
    return Trade(
        f"t-{account}-{symbol}-{day}-{seq}-{hours}",
        account,
        "fx",
        symbol,
        "buy",
        1000.0,
        1.0,
        exit_ms - HOUR_MS // 2,
        exit_ms,
        150.0,
        150.0,
        0.0,
        float(pnl),
        "horizon",
        f"{exit_ms - HOUR_MS // 2}|{symbol}|15|{version}",
        None,
    )


# {
#   "責務": {"result": "予測と結果の組を作る"},
#   "引数": {
#     "day": "予測の取引日", "hit": "当たりならTrue。外れはFalse。変化なしはNone",
#     "prob_up": "上がる見込み", "seq": "番号", "symbol": "銘柄", "version": "版"
#   },
#   "戻り値": {"pair": "(予測, 結果)"}
# }
def result(day, hit, prob_up=0.75, seq=0, symbol=SYMBOL, version=VERSION):
    ts = at(day, 2) + seq * 1000
    made = Prediction(ts, symbol, 15, version, 1, prob_up, 0.25, -0.125, 0.5, 0.5, 150.0, 0.0625)
    if hit is None:
        end = 150.0
    else:
        end = 151.0 if hit else 149.0
    return made, judge_outcome(made, end, ts + 900_000)


# {
#   "責務": {"results"},
#   "引数": {
#     "day": "取引日", "hits": "当たりの件数", "misses": "外れの件数", "kwargs": "resultへ渡す値"
#   },
#   "戻り値": {"pairs": "予測と結果の組の一覧"}
# }
def results(day, hits, misses, **kwargs):
    flags = [True] * hits + [False] * misses
    return [result(day, flag, seq=seq, **kwargs) for seq, flag in enumerate(flags)]


# {
#   "責務": {"winning_trades": "勝ち(+100円)と負け(-50円)の取引を、日ごとに作る"},
#   "引数": {
#     "days": "決済の取引日", "per_day": "1日の件数", "wins": "1日の勝ちの件数",
#     "kwargs": "tradeへ渡す値"
#   },
#   "戻り値": {"trades": "取引の一覧。1日に勝ちがwins件、残りが負けで、1日の合計は+400円(既定)"}
# }
def winning_trades(days, per_day=10, wins=6, **kwargs):
    return [
        trade(day, 100 if i < wins else -50, seq=i, **kwargs)
        for day in days
        for i in range(per_day)
    ]


# {
#   "責務": {"open_every_day": "全部の日が開いている市場の、開いた日の関数を返す"},
#   "戻り値": {"open_days": "(銘柄, 始めの日, 終わりの日)から日の一覧を返す関数"}
# }
def open_every_day():
    return lambda symbol, first, last: list(range(first, last + 1))


# {
#   "責務": {"change": "モード変更の記録を作る"},
#   "引数": {"ts_ms": "時刻", "scope": "対象", "mode": "モード", "reason": "理由"},
#   "戻り値": {"change": "記録"}
# }
def change(ts_ms, scope, mode, reason):
    return ModeChange(ts_ms, scope, mode, reason)


# {
#   "責務": {"series_days": "C3の登録列に使う、合成の取引日の番号(暦年で指定した期間の全部の日)"},
#   "引数": {"first": "始めの日(date)", "last": "終わりの日(date)"},
#   "戻り値": {"days": "取引日の番号の一覧"}
# }
def series_days(first=date(2023, 1, 1), last=date(2025, 12, 31)) -> list[int]:
    epoch = date(1970, 1, 1)
    return list(range((first - epoch).days, (last - epoch).days + 1))


# C2は1年以上の仮想取引、C3は暦の3年以上の登録列で判定する。
# 仮想取引(2口座、1日1件ずつ)と、その後の確認期間(C9)、版の登録列を作る
SPAN = 1095
HOLDOUT = 60
ELIGIBLE_NOW = at(D0 + 1 + SPAN + HOLDOUT, 3)


# {
#   "責務": {"long_data": "昇格の条件を満たす、仮想取引と確認期間の結果と版の登録列を作る"},
#   "引数": {"first": "評価の始めの取引日", "version": "固定した版"},
#   "戻り値": {"data": "成績の元。試行の数と分散は登録台帳の代わりに入れる"}
# }
def long_data(first=D0 + 1, version=VERSION):
    last = first + SPAN - 1
    trades = []
    paper = []
    for day in range(first, last + 1):
        pnl = 100 + (day % 7) * 10
        trades.append(trade(day, pnl, seq=0, version=version))
        paper.append(replace(trade(day, pnl + 5, seq=1, version=version), account_id="paper"))
    held_first, held_last = last + 1, last + HOLDOUT
    held = [trade(day, 120, seq=0, version=version) for day in range(held_first, held_last + 1)]
    holdout = Holdout(version, held_first, held_last, held)
    series = {day: 100.0 + (day % 7) * 10 for day in series_days()}
    return ModeData(
        trades,
        [],
        open_every_day(),
        trials=10,
        var_sr=0.01,
        holdouts={SYMBOL: holdout},
        paper_trades=paper,
        frozen={SYMBOL: FrozenSeries(version, series)},
    )
