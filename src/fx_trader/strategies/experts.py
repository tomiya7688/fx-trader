# {
#   "責務": {"experts": "生成戦略を、合算に渡す予想役にする"},
#   "補足": [
#     "予想は 向き × 損切りの幅 × 場面ごとの確定済みの平均の動き です",
#     "動きは損切りの幅の単位で、0以下なら予想しません",
#     "平均の動きは、決済の時刻が予測の時刻以前の取引だけから求めます。未来を使いません",
#     "動きは費用を含むので、合算後の判定で費用を再び引きます。保守的な側の誤差です",
#     "randomは向きに意味がないので、予想役にしません"
#   ]
# }
from collections.abc import Mapping, Sequence

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.blend import SCENE_COUNT
from fx_trader.predict.evaluate import stop_widths
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule
from fx_trader.strategies.records import StrategyTrade, make_trades
from fx_trader.strategies.runs import RunSettings, run_strategy
from fx_trader.strategies.signals import STRATEGIES, generate_signals
from fx_trader.strategies.tables import scenes_of

# 予想役の群の名前
GENERATED_GROUP = "generated"
# 件数が少ない場面を全場面に近づける件数
DEFAULT_SHRINK = 100


# {
#   "責務": {"generated_forecasts": "戦略ごとの合図の行に、確定済みの取引から予想を作る"},
#   "処理": [
#     "戦略ごとに、取引を決済の時刻の順に並べ、場面ごとの動きの累計を作る",
#     "行ごとに、決済の時刻が行の時刻以下の取引の累計から、場面の平均と全場面の平均を求める",
#     "件数÷(件数+shrink)の重みで混ぜ、合図の行だけ 向き×損切りの幅×max(平均,0) にする"
#   ],
#   "引数": {
#     "names": "戦略の名前(出力の列の順)", "trades": "生成戦略の取引",
#     "signals": "戦略ごとの(予測の時刻, 向き)", "ts_ms": "行の予測の時刻(昇順)",
#     "scene": "行の場面の番号", "stop_width": "行の損切りの幅", "shrink": "近づける件数"
#   },
#   "戻り値": {
#     "forecasts": "行×戦略の期待値(価格差)。",
#     "nan": "合図がない行、確定済みの取引がない行、平均が0以下の行"
#   }
# }
def generated_forecasts(
    names: Sequence[str],
    trades: Sequence[StrategyTrade],
    signals: Mapping[str, tuple[np.ndarray, np.ndarray]],
    ts_ms: np.ndarray,
    scene: np.ndarray,
    stop_width: np.ndarray,
    shrink: float = DEFAULT_SHRINK,
) -> np.ndarray:
    out = np.full((len(ts_ms), len(names)), np.nan)
    for column, name in enumerate(names):
        mine = sorted((t for t in trades if t.strategy == name and t.scene >= 0), key=_exit)
        times, directions = signals.get(name, (np.empty(0, dtype=np.int64), np.empty(0)))
        if not mine or not len(times):
            continue
        exits = np.array([t.exit_ms for t in mine], dtype=np.int64)
        # 取引ごとに、場面の列に動きを足した、累計の表。先頭は空
        moves = np.zeros((len(mine) + 1, SCENE_COUNT))
        counts = np.zeros((len(mine) + 1, SCENE_COUNT))
        for number, item in enumerate(mine, start=1):
            moves[number] = moves[number - 1]
            counts[number] = counts[number - 1]
            moves[number, item.scene] += item.move_stops
            counts[number, item.scene] += 1
        at = np.searchsorted(times, ts_ms)
        found = (at < len(times)) & (times[np.minimum(at, len(times) - 1)] == ts_ms)
        known = np.searchsorted(exits, ts_ms, side="right")
        for row in np.flatnonzero(found):
            total_count = counts[known[row]].sum()
            if not total_count:
                continue
            overall = moves[known[row]].sum() / total_count
            code = int(scene[row])
            own = counts[known[row], code]
            weight = own / (own + shrink) if own + shrink > 0 else 0.0
            own_mean = moves[known[row], code] / own if own else 0.0
            mean = weight * own_mean + (1 - weight) * overall
            if mean > 0:
                out[row, column] = directions[at[row]] * stop_width[row] * mean
    return out


# {
#   "責務": {"generated_experts": "価格から戦略の取引を作り、行ごとの予想役の期待値を求める"},
#   "処理": [
#     "戦略ごとに、模擬の取引を作る",
#     "場面と取引の記録を作る",
#     "合図の行に、確定済みの取引から予想を作る"
#   ],
#   "引数": {
#     "series": "最終確認の境目より前で切った1分足", "names": "戦略の名前",
#     "settings": "模擬の条件", "rule": "規則", "symbol": "銘柄", "source": "取得元",
#     "ts_ms": "行の予測の時刻", "scene": "行の場面", "stop_width": "行の損切りの幅"
#   },
#   "戻り値": {"result": "(予想役の名前の列(gen:戦略名), 行×戦略の期待値, 取引の記録)"},
#   "エラー": {"ValueError": "randomを含む、知らない戦略"}
# }
def generated_experts(
    series: Series,
    names: Sequence[str],
    settings: RunSettings,
    rule: SessionRule = FX_CRYPTO_RULE,
    *,
    symbol: str,
    source: str,
    ts_ms: np.ndarray,
    scene: np.ndarray,
    stop_width: np.ndarray,
    shrink: float = DEFAULT_SHRINK,
) -> tuple[tuple[str, ...], np.ndarray, list[StrategyTrade]]:
    for name in names:
        if name not in STRATEGIES or name == "random":
            raise ValueError(f"予想役にできない戦略です: {name!r}")
    stop = stop_widths(series, rule.stop_basis_min(settings.horizon_min), settings.atr_multiple)
    scene_ts, scene_codes_ = scenes_of(series, settings.strategy.step_min, rule)
    records: list[StrategyTrade] = []
    signals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in names:
        trades = run_strategy(name, series, settings, rule, stop=stop)
        records += make_trades(
            trades,
            series,
            stop,
            strategy=name,
            run=0,
            symbol=symbol,
            source=source,
            horizon_min=settings.horizon_min,
            scene_ts=scene_ts,
            scene_codes=scene_codes_,
        )
        found = generate_signals(name, series, settings.strategy, rule)
        positions = np.array([p for p, _ in found], dtype=np.int64)
        signals[name] = (
            series.ts_ms[positions] + MINUTE_MS,
            np.array([d for _, d in found], dtype=np.int64),
        )
    forecasts = generated_forecasts(names, records, signals, ts_ms, scene, stop_width, shrink)
    return tuple(f"gen:{name}" for name in names), forecasts, records


# {
#   "責務": {"_exit": "取引の決済の時刻を返す。並べ替えの鍵"},
#   "引数": {"item": "取引"},
#   "戻り値": {"exit_ms": "決済の時刻"}
# }
def _exit(item: StrategyTrade) -> int:
    return item.exit_ms
