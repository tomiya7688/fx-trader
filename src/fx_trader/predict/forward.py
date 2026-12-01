# {
#   "責務": {"forward": "版と判定の決まりを固定して、その後の価格で1回だけ判定する"},
#   "処理": [
#     "固定する時に、確かめる開始と必要な取引の数を記録する",
#     "必要な数に達するまでは途中の値だけを返し、達した後の最初の実行で判定して記録する"
#   ],
#   "補足": [
#     "多くの版から後で選んだ版は、良く見える方向に偏ります。固定した後の価格で確かめます",
#     "最終確認の期間は使ったことにしません。注文は送らず、版のファイルも変えません"
#   ]
# }
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fx_trader.market_hours import Exchange
from fx_trader.predict.evaluate import score_period
from fx_trader.predict.registry import load_meta
from fx_trader.storage import Store

FREEZE_KIND = "freeze"
CHECK_KIND = "forward_check"
# 通過に必要な、日ごとの損益のt値
PASS_T = 2.0
_DAY_MS = 86_400_000


# {
#   "責務": {"ForwardCheckRejected": "固定か確かめができないことを表す。何も記録しない"},
#   "フィールド": {}
# }
class ForwardCheckRejected(ValueError):
    pass


# {
#   "責務": {"daily_t": "日ごとの損益の平均が0からどれだけ離れているかのt値を返す"},
#   "処理": ["平均を標準偏差で割り、日の数の平方根を掛ける"],
#   "引数": {"daily": "(日の番号, 損益)の一覧"},
#   "戻り値": {"t": "t値。日が2未満か、ばらつきがなければ0"}
# }
def daily_t(daily: Sequence[Sequence[float]]) -> float:
    values = [value for _, value in daily]
    if len(values) < 2:
        return 0.0
    deviation = statistics.stdev(values)
    if not deviation > 0:
        return 0.0
    return statistics.fmean(values) / deviation * len(values) ** 0.5


# {
#   "責務": {"_found": "版の、指定の種類の記録を探す"},
#   "引数": {"store": "保存先", "kind": "試行の種類", "version": "版"},
#   "戻り値": {"record": "最初の記録。なければNone"}
# }
def _found(store: Store, kind: str, version: str) -> dict[str, Any] | None:
    return next(
        (
            record
            for record in store.trials()
            if record.get("kind") == kind and record.get("version") == version
        ),
        None,
    )


# {
#   "責務": {"freeze_version": "版と、確かめる開始と、必要な取引の数を記録して固定する"},
#   "処理": [
#     "版が読めることと、固定していないことを調べる",
#     "開始が、版の最終確認の境目以後で、固定する日の0時(UTC)以後であることを調べる",
#     "試行として記録する"
#   ],
#   "引数": {
#     "store": "保存先", "root": "模型の保存先", "version": "固定する版",
#     "since_ms": "確かめる開始", "min_trades": "判定に必要な取引の数", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"record": "記録した内容"},
#   "副作用": {"データベース": "試行を1件保存する"},
#   "エラー": {"ForwardCheckRejected": "版がない、固定済み、条件が不正"}
# }
def freeze_version(
    store: Store,
    root: Path,
    version: str,
    *,
    since_ms: int,
    min_trades: int,
    now_ms: int,
) -> dict[str, Any]:
    try:
        meta = load_meta(Path(root), version)
    except (OSError, ValueError) as error:
        raise ForwardCheckRejected(f"版を読めません: {version} ({error})") from error
    if _found(store, FREEZE_KIND, version) is not None:
        raise ForwardCheckRejected(f"この版は固定済みです: {version}")
    if min_trades < 1:
        raise ForwardCheckRejected("判定に必要な取引の数は1以上にします")
    if since_ms < int(meta["holdout_start"]):
        raise ForwardCheckRejected("開始は、版の最終確認の境目以後にします")
    # 結果を見てから開始を選べないように、固定する日より前の価格は使わない
    if since_ms < now_ms - now_ms % _DAY_MS:
        raise ForwardCheckRejected("開始は、固定する日より前にできません")
    record = {
        "kind": FREEZE_KIND,
        "status": "ok",
        "reason": None,
        "version": version,
        "symbol": meta["symbol"],
        "horizon_min": meta["horizon_min"],
        "source": meta["source"],
        "decision": meta["decision"],
        "since_ms": int(since_ms),
        "min_trades": int(min_trades),
        "frozen_ms": int(now_ms),
    }
    store.save_trial(record)
    return record


# {
#   "責務": {"forward_check": "固定した版を、固定した開始からの価格で確かめる"},
#   "処理": [
#     "判定の記録があれば、そのまま返す。計算し直さない",
#     "固定した開始から今までを採点する",
#     "取引が必要な数に足りなければ、途中の値を返して記録しない",
#     "足りれば、費用を引いた損益の合計がプラスで、日のt値が2以上かを判定して記録する"
#   ],
#   "引数": {
#     "store": "保存先", "root": "模型の保存先", "version": "固定した版", "now_ms": "現在の時刻",
#     "fx_holidays": "FXの休日(MM-DD)", "exchanges": "取引所の表。株式の版に必要",
#     "macro_store": "外部市場の日足の保存先"
#   },
#   "戻り値": {"record": "statusがpendingは途中、okは判定。取引の数、損益の合計、t値を持つ"},
#   "副作用": {"データベース": "判定した時だけ試行を1件保存する"},
#   "エラー": {"ForwardCheckRejected": "固定していない、データが足りず採点できない"}
# }
def forward_check(
    store: Store,
    root: Path,
    version: str,
    *,
    now_ms: int,
    fx_holidays: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
) -> dict[str, Any]:
    frozen = _found(store, FREEZE_KIND, version)
    if frozen is None:
        raise ForwardCheckRejected(f"この版は固定していません: {version}")
    judged = _found(store, CHECK_KIND, version)
    if judged is not None:
        return judged
    try:
        scored = score_period(
            store,
            root,
            version,
            period_start_ms=frozen["since_ms"],
            now_ms=now_ms,
            fx_holidays=fx_holidays,
            exchanges=exchanges,
            macro_store=macro_store,
        )
    except (OSError, ValueError) as error:
        raise ForwardCheckRejected(
            f"まだ採点できません(固定した開始からのデータで調べます): {error}"
        ) from error
    results = scored["results"]
    trades = results["trades"]
    record = scored | {
        "kind": CHECK_KIND,
        "since_ms": frozen["since_ms"],
        "min_trades": frozen["min_trades"],
        "trades": trades["count"],
        "total_pnl_rate": trades["total_pnl_rate"],
        "daily_t": daily_t(results["daily"]["daily"]),
    }
    if record["trades"] < frozen["min_trades"]:
        return record | {"status": "pending"}
    record["passed"] = record["total_pnl_rate"] > 0 and record["daily_t"] >= PASS_T
    store.save_trial(record)
    return record
