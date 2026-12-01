# {
#   "責務": {
#     "leadlag": "Binanceの約定の動きが先に出て、GMOの約定が遅れて動く型の評価用の戦略を持つ"
#   },
#   "補足": [
#     "合図は、Binanceの動きが直近の変動のsigma_mult倍を超えた時の向きです",
#     "binance_lead_1m: 1分足で、約定の遅れ(delay_bars分)を入れてGMOの足で入り、hold_bars分で出る",
#     "binance_lead_ticks: 秒単位の約定で、GMOの次の約定の向きの価格で入る(買いは買い手の約定)",
#     "費用(スプレッドと手数料)を引いた後を、diagnoseと同じ関門(Judge、試した数の補正)で判定します",
#     "評価用です。リアルタイムの運用(Binanceの受信、判断、GMOの発注)は未実装です",
#     "設計は docs/features/capitulation-leadlag.md です"
#   ]
# }
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.config import GuardConfig
from fx_trader.predict.diagnose_stages import Judge, is_edge, summarize
from fx_trader.predict.series import Series
from fx_trader.sources.gmo_trades import Trades
from fx_trader.storage import Store

# 試行の種類。診断(diagnose)とは別に数える
LEADLAG_KIND = "leadlag"
# 取引所(現物)の1回の約定にかかる手数料の割合(設定のgmo_cryptoの値)。呼ぶ側が上書きする
DEFAULT_FEE_RATE = 0.0005
_DAY_S = 86_400
_MIN_TRADES = 150
_MIN_MONTHS = 3


# {
#   "責務": {"LeadLagSettings": "先行遅行の評価の設定(値は仮置き。結果を見て選ばない)"},
#   "フィールド": {
#     "window_bars": "動きを見る窓(分か秒)", "sigma_mult": "合図に必要な、変動の倍数",
#     "sigma_bars": "変動を求める過去の本数(1分足の時のみ。直前のこの本数)",
#     "delay_bars": "合図が出てから入るまでの遅れ(1分足は分、秒の約定は秒)",
#     "hold_bars": "持つ長さ(1分足は分、秒の約定は秒)", "fee_rate": "片道の手数料の割合"
#   }
# }
@dataclass(frozen=True)
class LeadLagSettings:
    window_bars: int = 1
    sigma_mult: float = 3.0
    sigma_bars: int = 1440
    delay_bars: int = 1
    hold_bars: int = 1
    fee_rate: float = DEFAULT_FEE_RATE

    # {
    #   "責務": {"key": "検定の鍵に付ける、設定の文字列を返す"},
    #   "戻り値": {"text": "同じ設定なら同じ文字列"}
    # }
    def key(self) -> str:
        return (
            f"w{self.window_bars}|k{self.sigma_mult:g}|sb{self.sigma_bars}"
            f"|d{self.delay_bars}|h{self.hold_bars}|fee{self.fee_rate:g}"
        )


# {
#   "責務": {"load_binance_series": "Binanceの現物の1分足(spot_klines_1m)を、足の配列にして読む"},
#   "引数": {
#     "db_path": "binance.sqlite3の場所", "symbol": "BTCUSDTなど", "start_ms": "開始(含む)",
#     "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"series": "足。スプレッドは0。なければ長さ0"}
# }
def load_binance_series(db_path: Path, symbol: str, start_ms: int, end_ms: int) -> Series:
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT ts_ms, open, high, low, close FROM spot_klines_1m "
            "WHERE symbol=? AND ts_ms>=? AND ts_ms<? ORDER BY ts_ms",
            (symbol, start_ms, end_ms),
        ).fetchall()
    data = np.asarray(rows, dtype=np.float64).reshape(-1, 5)
    return Series(
        data[:, 0].astype(np.int64), data[:, 1], data[:, 2], data[:, 3], data[:, 4],
        np.zeros(len(data)),
    )  # fmt: skip


# {
#   "責務": {"_dense": "足を、分ごとの密な配列(欠けはnan)にする"},
#   "引数": {"series": "足", "base": "先頭の分(ms)", "size": "分の数"},
#   "戻り値": {"open": "始値", "close": "終値", "spread": "スプレッド"}
# }
def _dense(series: Series, base: int, size: int):
    slot = (series.ts_ms - base) // MINUTE_MS
    inside = (slot >= 0) & (slot < size)
    out = []
    for values in (series.open, series.close, series.spread):
        dense = np.full(size, np.nan)
        dense[slot[inside]] = values[inside]
        out.append(dense)
    return tuple(out)


# {
#   "責務": {"_past_sigma": "各分の直前のsigma_bars本の1分の動き(対数)の標準偏差を返す"},
#   "処理": ["累積和で、有効な動きだけの平均と分散を求める", "現在の分の動きは含めない"],
#   "引数": {"close": "終値(欠けはnan)", "bars": "本数"},
#   "戻り値": {"sigma": "各分の標準偏差。有効な動きが半分未満ならnan"}
# }
def _past_sigma(close: np.ndarray, bars: int) -> np.ndarray:
    move = np.diff(np.log(close), prepend=np.nan)
    good = np.isfinite(move)
    value = np.where(good, move, 0.0)
    total, square, count = (np.cumsum(x) for x in (value, value**2, good.astype(float)))

    def window(cum: np.ndarray) -> np.ndarray:
        shifted = np.r_[0.0, cum][: len(cum)]  # 直前までの累計
        older = np.r_[np.zeros(bars), shifted][: len(cum)]
        return shifted - older

    n, s, q = window(count), window(total), window(square)
    var = (q - s * s / np.maximum(n, 1)) / np.maximum(n - 1, 1)
    return np.where(n >= bars // 2, np.sqrt(np.maximum(var, 0.0)), np.nan)


# {
#   "責務": {"lead_lag_trades_1m": "Binanceの1分足の合図で、遅れ付きでGMOの足で入り出る損益"},
#   "処理": [
#     "窓の動きがsigma_mult×直前の変動×√窓 を超えた分を合図にし、向きは動きの符号",
#     "合図の分が終わった時刻から、delay_bars分あとに始まるGMOの足の始値で入る(0なら直後の足)",
#     "hold_bars分あとの足の終値で出る。持っている間の合図は見送る",
#     "費用は、入りと出のスプレッドの半分ずつと、片道の手数料×2"
#   ],
#   "引数": {"lead": "Binanceの1分足", "follow": "GMOの1分足", "settings": "設定"},
#   "戻り値": {
#     "ts_ms": "入った足の開始", "gross_bp": "費用前(向きを揃えた)", "cost_bp": "費用",
#     "signals": "合図の数(見送りを含む)"
#   },
#   "補足": ["未来の足は、合図を作る時に使いません(窓の終わりまで)。入りと出は合図より後の足です"]
# }
def lead_lag_trades_1m(
    lead: Series, follow: Series, settings: LeadLagSettings
) -> dict[str, np.ndarray | int]:
    empty = {
        "ts_ms": np.empty(0, np.int64),
        "gross_bp": np.empty(0),
        "cost_bp": np.empty(0),
        "signals": 0,
    }
    if not len(lead.ts_ms) or not len(follow.ts_ms):
        return empty
    base = int(max(lead.ts_ms[0], follow.ts_ms[0]))
    end = int(min(lead.ts_ms[-1], follow.ts_ms[-1]))
    size = (end - base) // MINUTE_MS + 1
    if size <= settings.window_bars + 2:
        return empty
    _, lead_close, _ = _dense(lead, base, size)
    follow_open, follow_close, follow_spread = _dense(follow, base, size)
    w = settings.window_bars
    move = np.full(size, np.nan)
    move[w:] = np.log(lead_close[w:] / lead_close[:-w])
    sigma = _past_sigma(lead_close, settings.sigma_bars) * np.sqrt(w)
    with np.errstate(invalid="ignore"):
        hit = np.abs(move) > settings.sigma_mult * sigma
    signals = np.flatnonzero(hit & np.isfinite(move))
    ts, gross, cost = [], [], []
    free_from = -1
    for t in signals:
        enter = t + 1 + settings.delay_bars
        leave = enter + settings.hold_bars - 1
        if t < free_from or leave >= size:
            continue
        price_in, price_out = follow_open[enter], follow_close[leave]
        if not (np.isfinite(price_in) and np.isfinite(price_out)):
            continue
        sign = np.sign(move[t])
        spread = np.nan_to_num(follow_spread[enter]) / 2 + np.nan_to_num(follow_spread[leave]) / 2
        ts.append(base + enter * MINUTE_MS)
        gross.append(sign * np.log(price_out / price_in) * 1e4)
        cost.append(spread / price_in * 1e4 + 2 * settings.fee_rate * 1e4)
        free_from = leave + 1
    return {
        "ts_ms": np.asarray(ts, np.int64), "gross_bp": np.asarray(gross),
        "cost_bp": np.asarray(cost), "signals": int(len(signals)),
    }  # fmt: skip


# {
#   "責務": {"lead_lag_trades_ticks": "Binanceの約定の合図で、GMOの次の約定の価格で入り出る損益"},
#   "処理": [
#     "Binanceの約定を1秒ごとの最後の値にし、窓(秒)の動きが3σ超の秒を合図にする",
#     "合図からdelay_bars秒後以降のGMOの約定で入る。買いは買い手の約定、売りは売り手の約定の価格",
#     "入ってからhold_bars秒後以降の、反対側の約定の価格で出る。5秒以上待つ場合は見送る",
#     "費用は片道の手数料×2(スプレッドは約定の向きの価格に含まれる)"
#   ],
#   "引数": {"lead": "Binanceの約定(buyは使わない)", "follow": "GMOの約定", "settings": "設定"},
#   "戻り値": {"ts_ms": "入った時刻", "gross_bp": "費用前", "cost_bp": "費用", "signals": "合図数"},
#   "補足": ["scripts/research/ll3.pyのtradeと同じ手順です(合図の標準偏差は全期間のもの)"]
# }
def lead_lag_trades_ticks(
    lead: Trades, follow: Trades, settings: LeadLagSettings
) -> dict[str, np.ndarray | int]:
    empty = {
        "ts_ms": np.empty(0, np.int64),
        "gross_bp": np.empty(0),
        "cost_bp": np.empty(0),
        "signals": 0,
    }
    if not len(lead.t_s) or not len(follow.t_s):
        return empty
    t0 = int(max(lead.t_s[0], follow.t_s[0])) + 1
    t1 = int(min(lead.t_s[-1], follow.t_s[-1])) - 1
    size = t1 - t0
    w = settings.window_bars
    if size <= w + 2:
        return empty
    slot = (lead.t_s - t0).astype(int)
    inside = (slot >= 0) & (slot < size)
    last = np.full(size, np.nan)
    last[slot[inside]] = np.log(lead.price[inside])
    valid = np.isfinite(last)
    index = np.maximum.accumulate(np.where(valid, np.arange(size), -1))
    filled = np.where(index >= 0, last[np.clip(index, 0, None)], np.nan)
    move = np.full(size, np.nan)
    move[w:] = filled[w:] - filled[:-w]
    spread = np.nanstd(move)
    sig = np.where(np.abs(move) > settings.sigma_mult * spread, np.sign(move), 0.0)
    sides = {
        1: (follow.t_s[follow.buy], follow.price[follow.buy]),
        -1: (follow.t_s[~follow.buy], follow.price[~follow.buy]),
    }
    ts, gross = [], []
    free_from = -1
    pause = settings.hold_bars + settings.delay_bars + 5
    for i in np.flatnonzero(sig != 0):
        if i < w + 1 or i - free_from < pause and free_from >= 0:
            continue
        direction = int(sig[i])
        arrive = t0 + i + settings.delay_bars
        times, prices = sides[direction]
        k = np.searchsorted(times, arrive)
        if k >= len(times) or times[k] - arrive > 5:
            continue
        leave = times[k] + settings.hold_bars
        out_times, out_prices = sides[-direction]
        m = np.searchsorted(out_times, leave)
        if m >= len(out_times) or out_times[m] - leave > 5:
            continue
        ts.append(int(arrive * 1000))
        gross.append(np.log(out_prices[m] / prices[k]) * direction * 1e4)
        free_from = i
    gross_array = np.asarray(gross)
    return {
        "ts_ms": np.asarray(ts, np.int64), "gross_bp": gross_array,
        "cost_bp": np.full(len(gross_array), 2 * settings.fee_rate * 1e4),
        "signals": int(np.count_nonzero(sig)),
    }  # fmt: skip


# 評価用の戦略の登録。名前から、(先行の入力, 追う側の入力, 設定)を受けて取引を返す関数
LEADLAG_STRATEGIES: dict[str, Callable[..., dict[str, np.ndarray | int]]] = {
    "binance_lead_1m": lead_lag_trades_1m,
    "binance_lead_ticks": lead_lag_trades_ticks,
}


# {
#   "責務": {"planned_key": "今回の検定の鍵を返す(同じ条件なら同じ鍵)"},
#   "引数": {"strategy": "戦略の名前", "symbol": "銘柄", "settings": "設定"},
#   "戻り値": {"key": "鍵"}
# }
def planned_key(strategy: str, symbol: str, settings: LeadLagSettings) -> str:
    return f"{LEADLAG_KIND}|{strategy}|{symbol}|{settings.key()}"


# {
#   "責務": {"prior_leadlag_keys": "記録済みの先行遅行の試行から、検定した鍵を集める"},
#   "引数": {"trials": "store.trials()の一覧"},
#   "戻り値": {"keys": "鍵の集合"}
# }
def prior_leadlag_keys(trials: Sequence[Mapping[str, Any]]) -> set[str]:
    found: set[str] = set()
    for record in trials:
        if record.get("kind") == LEADLAG_KIND and record.get("status") == "ok":
            found.update(str(key) for key in record.get("trial_keys") or [])
    return found


# {
#   "責務": {"evaluate_lead_lag": "取引の損益を、試した数で補正した関門で評価する"},
#   "処理": [
#     "今回の鍵と記録済みの鍵から、試した数Nを決める",
#     "費用後の平均、月ごとのt値、補正した下限(Judge)を求め、優位の有無を判定する"
#   ],
#   "引数": {
#     "strategy": "戦略の名前", "symbol": "銘柄", "settings": "設定", "trades": "取引",
#     "guard": "関門の設定", "prior_keys": "記録済みの鍵", "min_trades": "取引数の下限"
#   },
#   "戻り値": {"result": "strategy、symbol、settings、summary、trial_keys、trial_count、edge"}
# }
def evaluate_lead_lag(
    strategy: str,
    symbol: str,
    settings: LeadLagSettings,
    trades: Mapping[str, Any],
    *,
    guard: GuardConfig | None = None,
    prior_keys: Sequence[str] | set[str] = (),
    min_trades: int = _MIN_TRADES,
) -> dict[str, Any]:
    guard = guard or GuardConfig()
    key = planned_key(strategy, symbol, settings)
    count = max(1, len(set(prior_keys) | {key}))
    judge = Judge(guard, count)
    ts = np.asarray(trades["ts_ms"])
    summary = None
    if len(ts):
        month = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(int)
        summary = summarize(
            np.asarray(trades["gross_bp"]), np.asarray(trades["cost_bp"]), month, judge, _MIN_MONTHS
        )
    return {
        "strategy": strategy, "symbol": symbol, "settings": asdict(settings),
        "signals": int(trades["signals"]), "summary": summary, "trial_keys": [key],
        "trial_count": count, "z": judge.z, "edge": is_edge(summary, min_trades),
    }  # fmt: skip


# {
#   "責務": {"record_lead_lag": "評価の結果を、試行として保存する(試した数に数える)"},
#   "引数": {"store": "保存先", "result": "evaluate_lead_lagの結果", "now_ms": "現在のUTCミリ秒"},
#   "戻り値": {"id": "試行の番号"},
#   "副作用": {"データベース": "試行を1件追加する"}
# }
def record_lead_lag(store: Store, result: Mapping[str, Any], now_ms: int) -> int:
    return store.save_trial(
        {
            "kind": LEADLAG_KIND, "status": "ok", "reason": None, "now_ms": now_ms,
            "symbol": result["symbol"], "strategy": result["strategy"],
            "trial_keys": result["trial_keys"], "tried": result["trial_count"],
            "conditions": result["settings"], "summary": result["summary"],
            "confirm_used": False, "holdout_used": False,
        }
    )  # fmt: skip
