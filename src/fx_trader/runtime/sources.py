# {
#   "責務": {"runtime.sources": "運転に差し替える部品の、保存した気配と版を使う実装を作る"},
#   "補足": [
#     "気配は記録が保存したものを読みます。予測は版を読み込んで作ります",
#     "どの部品も、作れない時は例外ではなくNoneを返します(分からない値で建てないため)"
#   ]
# }
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.modes.promotion_ledger import ledger_version_of
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.models import Prediction
from fx_trader.predict.registry import load_meta, predict_latest
from fx_trader.predict.series import load_series
from fx_trader.predict.sessions import stop_basis_min
from fx_trader.runtime.types import FetchQuotes, Target
from fx_trader.storage import Store

_logger = logging.getLogger(__name__)

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
# スプレッドの境目に使う、過去の日数と、境目を決めるのに必要な気配の数
_SPREAD_LOOKBACK_DAYS = 14
_SPREAD_MIN_SAMPLES = 100
# 上位10%の境目
_SPREAD_PERCENTILE = 90.0
# ATRを求めるために読む足の長さ。240分の足の14本が入る長さにする
_ATR_HISTORY_MS = 5 * _DAY_MS


# {
#   "責務": {"store_quote_feed": "保存した気配を期間で読む関数を作る"},
#   "引数": {"store": "価格の保存先"},
#   "戻り値": {"fetch": "(取得元, 銘柄, 開始, 終了)から気配を返す関数"}
# }
def store_quote_feed(store: Store) -> FetchQuotes:
    return store.quotes


# {
#   "責務": {
#     "spread_limit_from_quotes": "同じ時間帯の過去のスプレッドの上位10%の境目を返す関数を作る"
#   },
#   "処理": [
#     "時刻を含む1時間と同じ時間帯の、過去の日の気配を読む(その時刻より後は読まない)",
#     "気配の数が足りなければNone、足りれば上位10%の境目にする",
#     "同じ1時間の結果は覚えて、読み直さない"
#   ],
#   "引数": {
#     "fetch": "気配を読む関数", "lookback_days": "遡る日数", "min_samples": "必要な気配の数"
#   },
#   "戻り値": {"limit": "(対象, 時刻)から境目(価格差)を返す関数。分からなければNone"},
#   "補足": ["週末などで気配がない日は数えません。FXの週末は日数に含まれ、気配が少なくなります"]
# }
def spread_limit_from_quotes(
    fetch: FetchQuotes,
    lookback_days: int = _SPREAD_LOOKBACK_DAYS,
    min_samples: int = _SPREAD_MIN_SAMPLES,
) -> Callable[[Target, int], float | None]:
    cache: dict[tuple[str, str, int], float | None] = {}

    # {
    #   "責務": {"limit": "時刻を含む1時間の、過去の日の同じ時間帯から境目を求める"},
    #   "引数": {"target": "対象", "ts_ms": "時刻"},
    #   "戻り値": {"limit": "境目(価格差)。気配が足りなければNone"}
    # }
    def limit(target: Target, ts_ms: int) -> float | None:
        hour = ts_ms - ts_ms % _HOUR_MS
        key = (target.source, target.symbol, hour)
        if key not in cache:
            samples: list[float] = []
            for days in range(1, lookback_days + 1):
                start = hour - days * _DAY_MS
                for quote in fetch(target.source, target.symbol, start, start + _HOUR_MS):
                    samples.append(float(quote.ask - quote.bid))
            cache[key] = (
                float(np.percentile(samples, _SPREAD_PERCENTILE))
                if len(samples) >= min_samples
                else None
            )
        return cache[key]

    return limit


# {
#   "責務": {"atr_from_store": "保存した足から、時間幅の足のATRを返す関数を作る"},
#   "処理": [
#     "終わった足を5日分読み、損切りの幅と同じ足の分でまとめたATRの最後の値を返す",
#     "足がない、仮定のスプレッドが必要、ATRがまだない場合はNone"
#   ],
#   "引数": {"store": "価格の保存先"},
#   "戻り値": {"atr": "(対象, 時刻)からATR(価格差)を返す関数"}
# }
def atr_from_store(store: Store) -> Callable[[Target, int], float | None]:
    # {
    #   "責務": {"atr": "時刻までに終わった足から、ATRを求める"},
    #   "引数": {"target": "対象", "now_ms": "現在の時刻"},
    #   "戻り値": {"atr": "ATR(価格差)。求められなければNone"}
    # }
    def atr(target: Target, now_ms: int) -> float | None:
        try:
            series = load_series(
                store,
                target.source,
                target.symbol,
                now_ms - _ATR_HISTORY_MS,
                now_ms - MINUTE_MS + 1,
                None,
                prefer_quotes=True,
            )
        except ValueError:
            return None
        if not len(series.ts_ms):
            return None
        value = float(stop_widths(series, stop_basis_min(target.horizon_min), 1.0)[-1])
        return value if np.isfinite(value) and value > 0 else None

    return atr


# {
#   "責務": {"predict_from_registry": "保存した版で最新の予測を作る関数を作る"},
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先"
#   },
#   "戻り値": {"predict": "(対象, 現在の時刻)から予測を返す関数。作れなければNone"}
# }
def predict_from_registry(
    store: Store, root: Path, macro_store: Store | None = None
) -> Callable[[Target, int], Prediction | None]:
    # {
    #   "責務": {"predict": "対象の版で、最新の予測を作る"},
    #   "引数": {"target": "対象", "now_ms": "現在の時刻"},
    #   "戻り値": {"prediction": "予測。作れなければNone"},
    #   "エラー": {"ModelMismatch": "版が今のコードと合わない", "FileNotFoundError": "版がない"}
    # }
    def predict(target: Target, now_ms: int) -> Prediction | None:
        return predict_latest(store, root, target.version, now_ms, macro_store=macro_store)

    return predict


# {
#   "責務": {"targets_from_versions": "採用した版の名前から、運転の対象を作る"},
#   "処理": ["版の情報だけを読み、入力の銘柄と取得元、時間幅、予測の間隔を取り出す"],
#   "引数": {"root": "模型の保存先", "versions": "版の名前の一覧"},
#   "戻り値": {"targets": "対象の一覧(版の順)"},
#   "エラー": {"FileNotFoundError": "版がない", "ValueError": "版の情報の項目が足りない"}
# }
def targets_from_versions(root: Path, versions: Sequence[str]) -> list[Target]:
    targets = []
    for version in versions:
        meta = load_meta(root, version)
        try:
            inputs = meta["input"]
            targets.append(
                Target(
                    inputs["symbol"],
                    inputs["source"],
                    version,
                    int(meta["horizon_min"]),
                    int(meta["step_min"]),
                )
            )
        except (KeyError, TypeError) as error:
            raise ValueError(f"版の情報の項目が足りません: {version}: {error!r}") from error
    return targets


# {
#   "責務": {"ledger_ids_from_versions": "運用の版の名前から、登録台帳の版IDへの対応を作る"},
#   "処理": [
#     "版ごとに模型の情報を読み、登録と判定で同じ関数により版IDを作る",
#     "情報が読めない、設計の項目が無い版は対応に入れず、警告を出す(その版は確認期間を使えない)"
#   ],
#   "引数": {"root": "模型の保存先", "versions": "版の名前の一覧"},
#   "戻り値": {"ids": "版の名前から台帳の版IDへの辞書"}
# }
def ledger_ids_from_versions(root: Path, versions: Sequence[str]) -> dict[str, str]:
    ids: dict[str, str] = {}
    for version in versions:
        try:
            ids[version] = ledger_version_of(load_meta(root, version))
        except (OSError, ValueError) as error:
            _logger.warning(
                "台帳の版IDを作れません。この版は確認期間を使えません: %s: %s", version, error
            )
    return ids
