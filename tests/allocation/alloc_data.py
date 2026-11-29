# {
#   "責務": {"alloc_data": "配分の見直しのテストで使う、手計算できる時刻と記録を作る"},
#   "補足": ["取引日の番号dは、日本時間の7時から翌日7時までを表します。dの7時はUTCの22時です"]
# }
from fx_trader.allocation.config import AllocationConfig
from fx_trader.ledger.records import Prediction, Trade, judge_outcome
from fx_trader.predict.sessions import trading_day

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
D0 = int(trading_day(1_796_000_000_000))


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
def cfg(**changes) -> AllocationConfig:
    base = {
        "kinds": {"fx": ("USD_JPY", "EUR_JPY", "GBP_JPY"), "crypto": ("BTC", "ETH")},
    }
    return AllocationConfig(**(base | changes))


# {
#   "責務": {"trade": "取引を1件作る。決済は取引日dの、7時からhours時間後"},
#   "引数": {
#     "symbol": "銘柄", "day": "決済の取引日", "pnl": "損益(円)", "seq": "番号",
#     "hours": "7時からの時間", "account": "口座", "account_id": "口座の識別子"
#   },
#   "戻り値": {"trade": "取引"}
# }
def trade(symbol, day, pnl, seq=0, hours=3, account="virtual", account_id="main"):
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
        None,
        None,
        account_id,
    )


# {
#   "責務": {"trades": "同じ損益の取引を、件数だけ作る"},
#   "引数": {
#     "symbol": "銘柄", "pnl": "1件の損益", "count": "件数", "last_day": "最後の決済の取引日",
#     "spread_days": "件数を何日に分けるか。省略すると1件ずつ別の日"
#   },
#   "戻り値": {"trades": "取引の一覧。日は last_day から前へ並べる"}
# }
def trades(symbol, pnl, count, last_day, spread_days=None):
    days = spread_days or count
    return [
        trade(symbol, last_day - (n % days), pnl, seq=n, hours=1 + (n // days))
        for n in range(count)
    ]


# {
#   "責務": {"pair": "予測と結果の組を作る。結果が分かった時刻は予測の15分後"},
#   "引数": {
#     "symbol": "銘柄", "day": "予測の取引日", "hit": "当たりならTrue", "seq": "番号",
#     "account_id": "口座の識別子"
#   },
#   "戻り値": {"pair": "(予測, 結果)"}
# }
def pair(symbol, day, hit, seq=0, account_id="main"):
    ts = at(day, 2) + seq * 1000
    made = Prediction(
        ts, symbol, 15, "v1", 1, 0.75, 0.25, -0.125, 0.5, 0.5, 150.0, 0.0625, account_id
    )
    return made, judge_outcome(made, 151.0 if hit else 149.0, ts + 900_000)
