# {
#   "責務": {"trials": "最終確認の期間の境目を固定し、期間を1回だけ使う決まりを守らせる"},
#   "補足": [
#     "境目と使用の記録は、取得元や試行によらず、市場と時間幅の組で1つです",
#     "最後の足が古いデータでは、境目を作ることも動かすこともしません",
#     "試行の記録は、Storeのsave_trialとtrialsを使います"
#   ]
# }
import time
from collections.abc import Callable

from fx_trader.storage import Store

_DAY_MS = 86_400_000
# 最後の足が現在よりこれを超えて古いデータでは、境目を作らず、動かさない
_STALE_AFTER_MS = 14 * _DAY_MS
# 使用の記録がない境目は、候補がこれを超えて新しい場合だけ進める
_MOVE_AFTER_MS = 30 * _DAY_MS
# 同じ市場の別の銘柄名。ここにない銘柄は、大文字にした名前を市場の名前にする
_MARKETS = {
    "BTC": "BTC_JPY",
    "FX_BTC_JPY": "BTC_JPY",
    "ETH": "ETH_JPY",
    "FX_ETH_JPY": "ETH_JPY",
}


# {
#   "責務": {"HoldoutUsed": "使えない版か期間で最終確認をしようとしたことを表す例外"},
#   "フィールド": {}
# }
class HoldoutUsed(Exception):
    pass


# {
#   "責務": {"NotEnoughHistory": "最初の境目の前の開発の期間が足りないことを表す例外"},
#   "フィールド": {}
# }
class NotEnoughHistory(Exception):
    pass


# {
#   "責務": {"StaleHistory": "境目が未保存で、データが古いので境目を作れないことを表す例外"},
#   "フィールド": {}
# }
class StaleHistory(Exception):
    pass


# {
#   "責務": {"market_key": "銘柄名を、最終確認の決まりで使う市場の名前にする"},
#   "処理": ["前後の空白を除いて大文字にする", "同じ市場の別の名前を1つにそろえる"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"market": "市場の名前"},
#   "エラー": {"ValueError": "銘柄が空"}
# }
def market_key(symbol: str) -> str:
    name = symbol.strip().upper()
    if not name:
        raise ValueError("銘柄が空です")
    return _MARKETS.get(name, name)


# {
#   "責務": {"holdout_start": "市場と時間幅の組の、最終確認の期間の開始を返す"},
#   "処理": [
#     "最後の時刻が未来でないか調べる",
#     "最後の時刻から最終確認の日数を引いて、境目の候補にする",
#     "最後の時刻が現在より14日を超えて古ければ、保存した境目を変えずに返す",
#     "初回は、候補の前の開発の期間が足りる場合だけ保存する",
#     "使用の記録がなく、候補が境目より30日を超えて新しければ、候補に進めて保存する",
#     "境目より後まで使い済みなら、使った期間の終わりと候補の後の方に進めて保存する",
#     "境目を保存した場合は、前の値と新しい値を知らせる"
#   ],
#   "引数": {
#     "store": "保存先", "symbol": "銘柄", "horizon_min": "予想の時間幅(分)",
#     "first_ts_ms": "手元のデータの最初の予測の時刻",
#     "last_ts_ms": "手元のデータの最後の予測の時刻", "holdout_days": "最終確認用の日数",
#     "development_days": "境目の前に必要な日数。学習、補正、検証の日数の合計",
#     "now_ms": "データが古いか調べる現在の時刻",
#     "on_change": "境目を保存した場合に、前の値(初回はNone)と新しい値を受け取る関数"
#   },
#   "戻り値": {"start_ms": "この時刻以上の行が最終確認用"},
#   "副作用": {"データベース": "境目を保存する"},
#   "エラー": {
#     "ValueError": "銘柄が空、または最後の時刻が未来",
#     "NotEnoughHistory": "境目が未保存で、最初の時刻から候補までが必要な日数より短い",
#     "StaleHistory": "境目が未保存で、最後の時刻が現在より14日を超えて古い"
#   },
#   "補足": [
#     "境目は後ろに戻しません",
#     "開発の期間の長さは、最初の境目を保存する時だけ調べます",
#     "進めた直後は、最終確認用のデータが指定の日数より短いか、ないことがあります"
#   ]
# }
def holdout_start(
    store: Store,
    symbol: str,
    horizon_min: int,
    *,
    first_ts_ms: int,
    last_ts_ms: int,
    holdout_days: int,
    development_days: int,
    now_ms: int,
    on_change: Callable[[int | None, int], None] | None = None,
) -> int:
    market = market_key(symbol)
    if last_ts_ms > _now_ms():
        raise ValueError(f"最後の時刻が未来です: {last_ts_ms}")
    # numpyの整数はJSONとSQLiteに渡せないので、intにする
    candidate = int(last_ts_ms) - int(holdout_days) * _DAY_MS
    # 最初の境目は後で戻せないので、この時刻より前の候補は保存しない
    earliest = int(first_ts_ms) + int(development_days) * _DAY_MS
    # 取り込みの途中の古いデータで、境目を固定したり動かしたりしない
    fresh = int(now_ms) - int(last_ts_ms) <= _STALE_AFTER_MS
    previous, start_ms = store.advance_holdout_boundary(
        market,
        int(horizon_min),
        candidate,
        earliest,
        fresh=fresh,
        move_after_ms=_MOVE_AFTER_MS,
    )
    if start_ms is None:
        if not fresh:
            raise StaleHistory(
                f"最後の足が現在より{_STALE_AFTER_MS // _DAY_MS}日を超えて古いので、"
                f"最終確認の境目を作れません: {market} {horizon_min}分。"
                "最新の足がある取得元(FXは gmo_fx)で先に学習する必要があります"
            )
        raise NotEnoughHistory(
            f"最終確認の期間の前に{development_days}日分のデータがありません:"
            f" {market} {horizon_min}分"
        )
    if on_change is not None and start_ms != previous:
        on_change(previous, start_ms)
    return start_ms


# {
#   "責務": {"_now_ms": "現在の時刻を返す"},
#   "処理": ["システムの時刻をミリ秒にする"],
#   "引数": {},
#   "戻り値": {"now_ms": "UTCのエポックミリ秒"}
# }
def _now_ms() -> int:
    return time.time_ns() // 1_000_000


# {
#   "責務": {"use_holdout": "版の最終確認に期間を使うことを記録する。2回目は拒否する"},
#   "処理": [
#     "版と銘柄が空でなく、期間が空でなく、終わりが現在の1日後以内か調べる",
#     "版が未使用で、期間が保存した境目以降に始まり、使用済みの期間すべての後なら記録する",
#     "期間が境目より前に始まるために断る場合は、再学習が必要と知らせる"
#   ],
#   "引数": {
#     "store": "保存先", "version": "確認する版", "symbol": "銘柄",
#     "horizon_min": "予想の時間幅(分)", "period_start_ms": "期間の開始(含む)",
#     "period_end_ms": "期間の終了(含まない)"
#   },
#   "戻り値": [],
#   "副作用": {"データベース": "使った版と期間を追加する"},
#   "エラー": {
#     "ValueError": "版か銘柄が空、開始が終了以上、または終了が現在の1日後より後",
#     "HoldoutUsed": "版が使い済み、境目が未保存、期間が境目か使用済みの期間の終わりより前に始まる"
#   },
#   "補足": ["先にholdout_startを呼んで、市場と時間幅の境目を保存します"]
# }
def use_holdout(
    store: Store,
    version: str,
    symbol: str,
    horizon_min: int,
    period_start_ms: int,
    period_end_ms: int,
) -> None:
    name = version.strip()
    if not name:
        raise ValueError("版が空です")
    market = market_key(symbol)
    if period_start_ms >= period_end_ms:
        raise ValueError(f"期間が空です: {period_start_ms}から{period_end_ms}")
    if period_end_ms > _now_ms() + _DAY_MS:
        raise ValueError(f"期間の終わりが現在の1日後より後です: {period_end_ms}")
    # numpyの整数はSQLiteに渡せないので、intにする
    claimed = store.claim_holdout(
        name, market, int(horizon_min), int(period_start_ms), int(period_end_ms)
    )
    if not claimed:
        message = f"最終確認に使えない版か期間です: {name} {market} {horizon_min}分"
        boundary = store.holdout_boundary(market, int(horizon_min))
        if boundary is not None and period_start_ms < boundary:
            message += (
                "。最終確認の期間が現在の境目より前に始まります。"
                "この版より後に境目が進んでいるので、再学習が必要です"
            )
        raise HoldoutUsed(message)
