# {
#   "責務": {"modes.emergency": "緊急停止にする異常(価格が届かない、注文の失敗の連続)を見つける"},
#   "補足": [
#     "判定だけを行います。緊急停止にするのは ModeManager.emergency です",
#     "建玉の不一致、注文と逆指値と決済の結果が確認できない異常は、",
#     "trading.trader.Trader が検知します",
#     "その結果は ModeManager.sync_emergency が取り込みます",
#     "利用者の停止操作は ModeManager.user_stop です"
#   ]
# }
from collections.abc import Callable, Sequence

from fx_trader.ledger.records import Order
from fx_trader.modes.config import ModesConfig
from fx_trader.trading.risk import in_maintenance

_MINUTE_MS = 60_000


# {
#   "責務": {"price_gap": "取引時間中に、価格が一定の秒数以上届かないかを判定する"},
#   "処理": [
#     "最後の価格からの時間が設定の秒数未満なら、異常ではない",
#     "直近の設定の秒数の間ずっと、市場が開いていて、業者のメンテナンスでもないかを調べる",
#     "どこかで閉じていたなら、価格が戻るまで待つ。異常にしない"
#   ],
#   "引数": {
#     "config": "設定", "venue": "取引先(gmo_fx、gmo_crypto、bitflyer)",
#     "last_quote_ms": "最後に価格が届いた時刻", "now_ms": "今の時刻",
#     "open_at": "時刻に、その銘柄の市場が開いているかを返す関数。週末と休日を含む"
#   },
#   "戻り値": {"gap": "緊急停止にする異常ならTrue"}
# }
def price_gap(
    config: ModesConfig,
    venue: str,
    last_quote_ms: int,
    now_ms: int,
    open_at: Callable[[int], bool],
) -> bool:
    span = config.price_gap_s * 1000
    if now_ms - last_quote_ms < span:
        return False
    points = [*range(now_ms - span, now_ms, _MINUTE_MS), now_ms]
    return all(open_at(ts) and not in_maintenance(venue, ts, 0) for ts in points)


# {
#   "責務": {"consecutive_failures": "実口座の注文の、新しいほうから続く失敗の数を返す"},
#   "処理": [
#     "実口座の注文を、番号ごとに最後の状態にして、最後の状態になった順に並べる",
#     "新しいほうから、拒否が続く数を数える。拒否でない状態が出たら止める"
#   ],
#   "引数": {"orders": "注文の状態の履歴(追記の順)"},
#   "戻り値": {"count": "失敗の連続の数"}
# }
def consecutive_failures(orders: Sequence[Order]) -> int:
    latest: dict[str, Order] = {}
    for item in orders:
        if item.account == "real":
            latest.pop(item.order_id, None)
            latest[item.order_id] = item
    count = 0
    for item in reversed(list(latest.values())):
        if item.state != "rejected":
            break
        count += 1
    return count


# {
#   "責務": {"order_failures_exceeded": "注文の失敗の連続が上限に達したかを返す"},
#   "引数": {"config": "設定", "orders": "注文の状態の履歴"},
#   "戻り値": {"exceeded": "緊急停止にする異常ならTrue"}
# }
def order_failures_exceeded(config: ModesConfig, orders: Sequence[Order]) -> bool:
    return consecutive_failures(orders) >= config.order_failure_limit


# {
#   "責務": {"stale_quote": "気配が古すぎて、その合図で新規を建ててはいけないかを返す"},
#   "処理": ["今の時刻と気配の時刻の差が、設定の秒数を超えたら真にする"],
#   "引数": {"config": "設定", "quote_ts_ms": "気配の時刻", "now_ms": "今の時刻"},
#   "戻り値": {"stale": "古ければTrue。緊急停止にはしない(price_gapは60秒のまま実口座を守る)"},
#   "補足": ["数秒保有では、数秒の気配の遅れで合図が無効になるため、緊急停止より短い基準を、合図ごとに当てます"]
# }
def stale_quote(config: ModesConfig, quote_ts_ms: int, now_ms: int) -> bool:
    return now_ms - quote_ts_ms > config.signal_stale_s * 1000
