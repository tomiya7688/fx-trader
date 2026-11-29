# {
#   "責務": {"external": "設定の戦略の名前から、方針externalの口座に差す戦略のオブジェクトを作る"},
#   "補足": [
#     "GeneratedStrategy は runtime.accounts.ExternalStrategy を満たし、direction_now を包みます",
#     "戦略に渡す足は、予測の時刻より前に始まった確定した1分足だけです",
#     "randomの乱数は、口座の種、予測の時刻、銘柄から作ります。呼ぶ順や読む足の長さに依りません",
#     "実口座へ流しません。このモジュールは trading の口座と業者の部品を読み込みません"
#   ]
# }
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series, load_series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.runtime.accounts import AccountSpec, StrategyView
from fx_trader.storage import Store
from fx_trader.strategies.signals import (
    STRATEGIES,
    StrategySettings,
    direction_now,
    strategy_settings_from,
)

_DAY_MS = 86_400_000
# 戦略に渡す足を読む日数の初期値。前の取引日の高値と安値、240分の変化が入る長さ
DEFAULT_LOOKBACK_DAYS = 4
# 予測の時刻から、戦略に渡す足を返す関数の型
SeriesProvider = Callable[[StrategyView], Series]


# {
#   "責務": {"GeneratedStrategy": "名前の生成戦略で、予測の時刻に建てる向きを返す"},
#   "フィールド": {
#     "name": "戦略の名前(記録の予測の版になる)", "series_of": "確定した足を返す関数",
#     "settings": "戦略の設定",
#     "step_pinned": "Trueなら設定のstep_minを使い、Falseなら対象の予測の間隔",
#     "seed": "randomの乱数の種", "rule": "取引日の規則"
#   }
# }
class GeneratedStrategy:
    # {
    #   "責務": {"__init__": "名前、足の提供元、設定を持つ"},
    #   "引数": {
    #     "name": "STRATEGIESの名前", "series_of": "確定した足を返す関数", "settings": "設定",
    #     "step_pinned": "設定のstep_minを固定するか", "seed": "乱数の種", "rule": "規則"
    #   },
    #   "戻り値": [],
    #   "エラー": {"ValueError": "知らない戦略"}
    # }
    def __init__(
        self,
        name: str,
        series_of: SeriesProvider,
        settings: StrategySettings,
        step_pinned: bool,
        seed: int,
        rule: SessionRule,
    ) -> None:
        if name not in STRATEGIES:
            raise ValueError(f"知らない戦略です: {name!r}")
        self.name = name
        self.series_of = series_of
        self.settings = settings
        self.step_pinned = step_pinned
        self.seed = seed
        self.rule = rule

    # {
    #   "責務": {"entry_direction": "予測の時刻に建てる向きを返す"},
    #   "処理": [
    #     "確定した足を読み、予測の時刻より後の足は使わない",
    #     "randomは、直近1回分の足と、種・時刻・銘柄から作った乱数で決める",
    #     "direction_now の向きを返す"
    #   ],
    #   "引数": {"view": "対象の値"},
    #   "戻り値": {"direction": "買いが1、売りが-1、建てないは0"}
    # }
    def entry_direction(self, view: StrategyView) -> int:
        settings = self.settings
        if not self.step_pinned:
            settings = replace(settings, step_min=view.step_min)
        series = _before(self.series_of(view), view.ts_ms)
        rng = None
        if self.name == "random":
            # 読む足の長さに依らないよう、直近の1回分だけにする
            series = _since(series, view.ts_ms - settings.step_min * MINUTE_MS)
            rng = np.random.default_rng(
                [self.seed, view.ts_ms, zlib.crc32(view.symbol.encode("utf-8"))]
            )
        return direction_now(self.name, series, settings, self.rule, rng)


# {
#   "責務": {"make_strategy": "戦略の名前から、戦略のオブジェクトを作る(ファクトリ)"},
#   "処理": [
#     "設定がStrategySettingsなら、その値を全部使う(step_minも固定)",
#     "設定が対応(設定ファイルの表)なら、初期値に上書きし、step_minを書いた時だけ固定する"
#   ],
#   "引数": {
#     "name": "STRATEGIESの名前", "series_of": "確定した足を返す関数",
#     "settings": "StrategySettings、上書きの対応、またはNone", "seed": "乱数の種",
#     "rule": "取引日の規則"
#   },
#   "戻り値": {"strategy": "GeneratedStrategy"},
#   "エラー": {"ValueError": "知らない戦略、設定の項目か値が不正"}
# }
def make_strategy(
    name: str,
    series_of: SeriesProvider,
    *,
    settings: StrategySettings | Mapping[str, float] | None = None,
    seed: int = 0,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> GeneratedStrategy:
    if isinstance(settings, StrategySettings):
        made, pinned = settings, True
    else:
        values = dict(settings or {})
        made, pinned = strategy_settings_from(values), "step_min" in values
    return GeneratedStrategy(name, series_of, made, pinned, seed, rule)


# {
#   "責務": {"build_strategies": "口座の設定の一覧から、戦略の名前がある口座の戦略を作る"},
#   "引数": {
#     "specs": "口座の設定の一覧", "series_of": "確定した足を返す関数", "rule": "取引日の規則"
#   },
#   "戻り値": {"strategies": "口座の識別子から戦略への辞書。戦略の名前がない口座は含まない"}
# }
def build_strategies(
    specs: Sequence[AccountSpec],
    series_of: SeriesProvider,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> dict[str, GeneratedStrategy]:
    return {
        spec.account_id: make_strategy(
            spec.strategy,
            series_of,
            settings=spec.strategy_settings,
            seed=spec.seed,
            rule=rule,
        )
        for spec in specs
        if spec.strategy is not None
    }


# {
#   "責務": {"series_from_store"},
#   "処理": [
#     "予測の時刻より前に始まった、直近の日数の1分足を、保存した足から読む",
#     "足が読めない(仮定のスプレッドが要る)時は、長さ0の足にする"
#   ],
#   "引数": {"store": "価格の保存先", "lookback_days": "読む日数"},
#   "戻り値": {"series_of": "対象の値から中値の足を返す関数"}
# }
def series_from_store(store: Store, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> SeriesProvider:
    # {
    #   "責務": {"series_of": "予測の時刻までの確定した足を読む"},
    #   "引数": {"view": "対象の値"},
    #   "戻り値": {"series": "中値の足。なければ長さ0"}
    # }
    def series_of(view: StrategyView) -> Series:
        try:
            return load_series(
                store,
                view.source,
                view.symbol,
                view.ts_ms - lookback_days * _DAY_MS,
                view.ts_ms,
                None,
                prefer_quotes=True,
            )
        except ValueError:
            return _empty()

    return series_of


# {
#   "責務": {"_before": "指定の時刻より前に始まった足だけを返す"},
#   "引数": {"series": "足", "ts_ms": "時刻"},
#   "戻り値": {"part": "足"}
# }
def _before(series: Series, ts_ms: int) -> Series:
    return _slice(series, 0, int(np.searchsorted(series.ts_ms, ts_ms)))


# {
#   "責務": {"_since": "指定の時刻以後に始まった足だけを返す"},
#   "引数": {"series": "足", "ts_ms": "時刻"},
#   "戻り値": {"part": "足"}
# }
def _since(series: Series, ts_ms: int) -> Series:
    return _slice(series, int(np.searchsorted(series.ts_ms, ts_ms)), len(series.ts_ms))


# {
#   "責務": {"_slice": "足の位置の範囲を返す"},
#   "引数": {"series": "足", "start": "開始の位置", "stop": "終了の位置(含まない)"},
#   "戻り値": {"part": "足"}
# }
def _slice(series: Series, start: int, stop: int) -> Series:
    return Series(
        *(
            getattr(series, name)[start:stop]
            for name in ("ts_ms", "open", "high", "low", "close", "spread")
        )
    )


# {
#   "責務": {"_empty": "長さ0の足を返す"},
#   "戻り値": {"series": "足"}
# }
def _empty() -> Series:
    return Series(np.empty(0, dtype=np.int64), *(np.empty(0) for _ in range(5)))
