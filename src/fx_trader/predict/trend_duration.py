# {
#   "責務": {"trend_duration": "流れの向き・経過した長さ・速さを判断時点までの価格から出し、残りの長さとペースの継続を過去の似た流れから見積もる"},
#   "処理": [
#     "向きは、lag本前の対数価格との符号で決める（context.pyの_run_ageと同じ切り方）",
#     "速さは、流れの始まりからの変化を経過の本数と荒さ（1本の変化の平均）で割る",
#     "過去の流れは判断時点より前の価格だけで切り、終わらない流れは打ち切りとして数える",
#     "残りの長さは、同じ向き・同じ速さの流れのKaplan-Meier生存から条件付きで求める",
#     "ペースの継続は、同じ条件の流れで、今の速さの一定割合を下回るまでの時間の生存から求める"
#   ],
#   "補足": [
#     "判断時点より後の価格は読みません（引数のcloseは時刻tまでを使います）",
#     "始まりが観測できない先頭の流れは学習から外します（truncated）",
#     "合成データだけで検証します。実データの測定は未実施です"
#   ]
# }
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


# {
#   "責務": {"TrendConfig": "流れの見方の固定値を持つ。評価で調整せず、事前に決めた値を使う"},
#   "フィールド": {
#     "lag": "向きを決める対数価格の差の本数",
#     "scale_window": "荒さ（1本の対数変化の平均の大きさ）を測る本数",
#     "horizon": "ペースが続くかを見る本数",
#     "rho": "ペースが崩れたと見なす速さの比（今の速さのこの倍を下回ると崩れ）",
#     "band": "似た流れと見なす速さの許容幅（今の速さに対する比）",
#     "min_ref": "見積もりに必要な似た流れの最少数",
#     "cap": "残りの長さの合計に使う本数の上限"
#   }
# }
@dataclass(frozen=True)
class TrendConfig:
    lag: int = 60
    scale_window: int = 240
    horizon: int = 60
    rho: float = 0.5
    band: float = 0.25
    min_ref: int = 30
    cap: int = 2000


DEFAULT_CONFIG = TrendConfig()


# {
#   "責務": {"TrendState": "判断時点の流れの向き・経過・速さを持つ"},
#   "フィールド": {
#     "direction": "向き（1上昇、-1下落、0なし）",
#     "age": "今の向きが続いた本数",
#     "speed": "速さ（1本あたりの変化を荒さで割った値。向きの方向に正）",
#     "truncated": "流れの始まりが先頭の制限と同じで、始まりを観測できていない"
#   }
# }
@dataclass(frozen=True)
class TrendState:
    direction: int
    age: int
    speed: float
    truncated: bool


# {
#   "責務": {"Flow": "向きが同じ区間1つ（判断時点より前に切れたものと、続いているもの）を持つ"},
#   "フィールド": {
#     "direction": "向き（1または-1）",
#     "start": "最初の足の位置",
#     "end": "向きが変わった最初の足の位置。続いている時はNone",
#     "truncated": "始まりが先頭の制限と同じ（始まりを観測できていない）"
#   }
# }
@dataclass(frozen=True)
class Flow:
    direction: int
    start: int
    end: int | None
    truncated: bool

    @property
    def ended(self) -> bool:
        return self.end is not None


# {
#   "責務": {"TrendEstimate": "判断時点の流れの状態と、残りの長さ・ペースの継続の見積もりを持つ"},
#   "フィールド": {
#     "direction": "向き", "age": "経過の本数", "speed": "速さ",
#     "n_ref": "似た流れの数（今の速さに近いもの）",
#     "rem_mean": "残りの長さの期待値（本数、上限つき）。足りない時はNaN",
#     "rem_median": "残りの長さの中央値（本数）。足りない時はNaN",
#     "p_hold": "今のペースが次のhorizon本の間続く確率（今の速さのrho倍を下回らない）",
#     "base_hold": "速さを見ない基準のペース継続の確率",
#     "base_rem": "基準：全体の完了した流れの長さの中央値（経過によらない定数）",
#     "base_rem_age": "基準（経過の長さ版）：経過age以上続いた完了した流れの、残り（長さ−経過）の中央値。速さは見ない"
#   }
# }
@dataclass(frozen=True)
class TrendEstimate:
    direction: int
    age: int
    speed: float
    n_ref: int
    rem_mean: float
    rem_median: float
    p_hold: float
    base_hold: float
    base_rem: float
    base_rem_age: float


# {
#   "責務": {"_log": "価格を対数にする"},
#   "引数": {"close": "価格の列"},
#   "戻り値": {"logc": "対数価格。価格が0以下は扱わない"}
# }
def _log(close) -> np.ndarray:
    return np.log(np.asarray(close, dtype=float))


# {
#   "責務": {"_scale": "各足で、直近window本の1本の対数変化の平均の大きさを返す（荒さ）"},
#   "処理": [
#     "1本ごとの対数変化の絶対値を累積和にする",
#     "各足の直近window本の平均を求める（先頭の足は直前の本数だけで平均する）",
#     "平均が0の足はNaNにする"
#   ],
#   "引数": {"logc": "対数価格", "window": "平均を取る本数"},
#   "戻り値": {"scale": "足ごとの荒さ。先頭はNaN"}
# }
def _scale(logc: np.ndarray, window: int) -> np.ndarray:
    n = len(logc)
    scale = np.full(n, np.nan)
    if n < 2:
        return scale
    step = np.abs(np.diff(logc))
    csum = np.concatenate(([0.0], np.cumsum(step)))
    j = np.arange(1, n)
    lo = np.maximum(0, j - window)
    scale[1:] = (csum[j] - csum[lo]) / (j - lo)
    scale[scale <= 0] = np.nan
    return scale


# {
#   "責務": {"_signs": "lag本前の対数価格との符号（向き）を足ごとに返す"},
#   "処理": ["lag本目までは0（向きなし）とし、それ以降は対数価格の差の符号にする"],
#   "引数": {"logc": "対数価格", "lag": "差を取る本数"},
#   "戻り値": {"sgn": "向き（-1、0、1）の列"}
# }
def _signs(logc: np.ndarray, lag: int) -> np.ndarray:
    sgn = np.zeros(len(logc), dtype=int)
    if len(logc) > lag:
        sgn[lag:] = np.sign(logc[lag:] - logc[:-lag]).astype(int)
    return sgn


# {
#   "責務": {"_run_age": "同じ向きが続いた本数を足ごとに数える（context.pyの_run_ageと同じ定義）"},
#   "引数": {"sign": "向きの列"},
#   "戻り値": {"age": "今の向きが始まってからの本数（向きが0なら0）"}
# }
def _run_age(sign: np.ndarray) -> np.ndarray:
    at = np.arange(len(sign))
    changed = np.concatenate(([True], sign[1:] != sign[:-1]))
    start = np.maximum.accumulate(np.where(changed, at, 0))
    return np.where(sign != 0, at - start + 1, 0)


# {
#   "責務": {"_flows": "向きが0でない区間を、判断時点までの足で切って返す"},
#   "処理": [
#     "lag本目以降の向きを、向きが変わるところで区間に分ける",
#     "向きが0の区間は除く",
#     "区間の終わりが判断時点より前にあれば終わったもの、無ければ続いているものとする"
#   ],
#   "引数": {"sgn": "向きの列（判断時点まで）", "lag": "向きの先頭の位置", "t": "判断時点の足"},
#   "戻り値": {"flows": "Flowの列（時間順）"}
# }
def _flows(sgn: np.ndarray, lag: int, t: int) -> list[Flow]:
    seg = sgn[lag : t + 1]
    if len(seg) == 0:
        return []
    change = np.flatnonzero(seg[1:] != seg[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(seg)]))
    flows: list[Flow] = []
    for a, b in zip(starts, ends, strict=True):
        direction = int(seg[a])
        if direction == 0:
            continue
        start = lag + int(a)
        end = lag + int(b) if b < len(seg) else None
        flows.append(Flow(direction=direction, start=start, end=end, truncated=start == lag))
    return flows


# {
#   "責務": {"flows_until": "判断時点tまでの価格だけから、1銘柄の向きの区間を返す"},
#   "処理": ["closeのうち時刻tまでを使い、区間に切る"],
#   "引数": {"close": "価格の列（tより後は読まない）", "t": "判断時点の足", "cfg": "流れの見方の固定値"},
#   "戻り値": {"flows": "Flowの列"}
# }
def flows_until(close, t: int, cfg: TrendConfig = DEFAULT_CONFIG) -> list[Flow]:
    logc = _log(np.asarray(close, dtype=float)[: t + 1])
    return _flows(_signs(logc, cfg.lag), cfg.lag, t)


# {
#   "責務": {"trend_state": "判断時点の流れの向き・経過・速さを返す（時刻tまでの価格だけを使う）"},
#   "処理": [
#     "向きと経過を、_run_ageの定義で出す",
#     "速さは、流れの始まりから今までの変化を経過で割り、荒さで割る"
#   ],
#   "引数": {"close": "価格の列（tより後は読まない）", "t": "判断時点の足", "cfg": "流れの見方の固定値"},
#   "戻り値": {"state": "TrendState。向きが0なら速さはNaN"}
# }
# {
#   "責務": {"direction_and_age": "全時点の向きと経過を、先頭から1回の計算で出す（取引の模擬用）"},
#   "処理": [
#     "各時点の向きは lag 本前との符号で決める（trend_state と同じ）",
#     "各時点の経過は今の向きが続いた本数（trend_state と同じ、未来の足を読まない）"
#   ],
#   "引数": {"close": "終値の列", "cfg": "流れの固定値"},
#   "戻り値": {"direction": "時点ごとの向き（整数の配列）", "age": "時点ごとの経過（整数の配列、向きが0の時は0）"}
# }
def direction_and_age(close, cfg: TrendConfig = DEFAULT_CONFIG) -> tuple[np.ndarray, np.ndarray]:
    logc = _log(close)
    sgn = _signs(logc, cfg.lag)
    return sgn, _run_age(sgn)


def trend_state(close, t: int, cfg: TrendConfig = DEFAULT_CONFIG) -> TrendState:
    logc = _log(np.asarray(close, dtype=float)[: t + 1])
    sgn = _signs(logc, cfg.lag)
    direction = int(sgn[t])
    if direction == 0:
        return TrendState(direction=0, age=0, speed=float("nan"), truncated=False)
    age = int(_run_age(sgn)[t])
    scale = _scale(logc, cfg.scale_window)[t]
    speed = direction * (logc[t] - logc[t - age]) / age / scale
    return TrendState(
        direction=direction,
        age=age,
        speed=float(speed),
        truncated=(t - age + 1) == cfg.lag,
    )


# {
#   "責務": {"km_survival": "打ち切りのある長さから、Kaplan-Meierの生存関数の階段を作る"},
#   "処理": [
#     "終わりのあった長さの値ごとに、リスク集合の数と終わりの数から生存を掛け合わせる",
#     "打ち切りは、リスク集合の数にだけ数える"
#   ],
#   "引数": {"durations": "長さ（本数）", "events": "終わったならTrue、打ち切りならFalse"},
#   "戻り値": {"times": "終わりのあった長さの昇順の値", "surv": "その時点の生存関数の値"}
# }
def km_survival(durations, events) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(durations, dtype=float)
    e = np.asarray(events, dtype=bool)
    times = np.unique(d[e])
    surv = np.empty(times.size)
    s = 1.0
    for i, u in enumerate(times):
        risk = np.count_nonzero(d >= u)
        dead = np.count_nonzero(e & (d == u))
        s *= 1.0 - dead / risk
        surv[i] = s
    return times, surv


# {
#   "責務": {"_km_at": "生存関数の値を任意の時刻で返す"},
#   "引数": {"times": "階段の時刻", "surv": "階段の値", "x": "求める時刻（配列またはスカラー）"},
#   "戻り値": {"value": "xの時点の生存（xより前に終わりが無ければ1）"}
# }
def _km_at(times: np.ndarray, surv: np.ndarray, x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if times.size == 0:
        return np.ones_like(x)
    idx = np.searchsorted(times, x, side="right") - 1
    return np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)


# {
#   "責務": {"_remaining_stats": "経過がageの流れの残りの長さの期待値と中央値を、打ち切りつきの生存から返す"},
#   "処理": [
#     "経過a-1まで生き残った流れに条件付けた生存の比 S(a+k)/S(a-1) を、k=0からcap-1まで求める",
#     "その合計を期待値、比が0.5以下になる最初のkを中央値にする（上限で切れた分は含めない）"
#   ],
#   "引数": {"durations": "長さ", "events": "終わりの有無", "age": "今の経過（1以上）", "cap": "合計の上限"},
#   "戻り値": {"stats": "(期待値, 中央値)。足りない時はNaN"}
# }
def _remaining_stats(durations, events, age: int, cap: int) -> tuple[float, float]:
    times, surv = km_survival(durations, events)
    denom = float(_km_at(times, surv, age - 1))
    if not denom > 0:
        return float("nan"), float("nan")
    k = np.arange(cap)
    ratio = _km_at(times, surv, age + k) / denom
    below = np.flatnonzero(ratio <= 0.5)
    median = float(below[0]) if below.size else float("nan")
    return float(ratio.sum()), median


# {
#   "責務": {"remaining_from_flows": "経過ageの残りの長さの期待値（本数、上限つき）を返す"},
#   "引数": {"durations": "長さ", "events": "終わりの有無", "age": "今の経過", "cap": "上限"},
#   "戻り値": {"mean": "期待値。足りない時はNaN"}
# }
def remaining_from_flows(durations, events, age: int, cap: int) -> float:
    return _remaining_stats(durations, events, age, cap)[0]


# {
#   "責務": {"_break_time": "1つの流れで、基準の時点からペースが崩れるまでの本数と、崩れたかを返す"},
#   "処理": [
#     "基準の時点の次の足から、観測できた範囲で速さが今の速さのrho倍を下回る最初の足を探す",
#     "見つからず流れが終わっていれば、終わった足（向きが変わった足）を崩れとする",
#     "どちらも無ければ打ち切りとし、観測できた本数を返す"
#   ],
#   "引数": {
#     "logc": "対数価格", "scale": "荒さ", "f": "流れ", "t_a": "基準の足", "obs_end": "観測できた終わりの次の足",
#     "d": "向き", "v": "今の速さ", "rho": "崩れの比"
#   },
#   "戻り値": {"time": "基準からの本数", "event": "崩れたならTrue"}
# }
def _break_time(logc, scale, f: Flow, t_a: int, obs_end: int, d: int, v: float, rho: float):
    js = np.arange(t_a + 1, obs_end)
    if js.size:
        own = d * (logc[js] - logc[f.start - 1]) / (js - f.start + 1) / scale[js]
        hit = np.flatnonzero(own < rho * v)
        if hit.size:
            return float(js[hit[0]] - t_a), True
    if f.end is not None:
        return float(f.end - t_a), True
    return float(obs_end - 1 - t_a), False


# {
#   "責務": {"_reference": "今の向き・速さに近い過去の流れを集め、残りの長さとペースの崩れの記録を返す"},
#   "処理": [
#     "判断時点より前に始まった、同じ向きの区間だけを使う",
#     "始まりが先頭の制限と同じ区間は除く",
#     "判断時点で続いている目標銘柄の区間は、自分自身なので除く",
#     "経過aの時点の速さが今の速さに近いもの（bandがTrueの時）を選ぶ",
#     "残りの長さ（観測された長さ）と、ペースの崩れの時間を集める"
#   ],
#   "引数": {
#     "closes": "銘柄ごとの価格", "target": "今の銘柄の位置", "t": "判断時点", "cfg": "固定値",
#     "d": "向き", "a": "今の経過", "v": "今の速さ", "band": "速さで絞るか"
#   },
#   "戻り値": {"refs": "(長さ, 終わったか, ペースの崩れまでの本数, 崩れたか)の4つの配列"}
# }
def _reference(closes, target, t, cfg, d, a, v, band):
    dur: list[float] = []
    ev: list[bool] = []
    bt: list[float] = []
    be: list[bool] = []
    for i, c in enumerate(closes):
        logc = _log(np.asarray(c, dtype=float)[: t + 1])
        sgn = _signs(logc, cfg.lag)
        scale = _scale(logc, cfg.scale_window)
        for f in _flows(sgn, cfg.lag, t):
            if f.direction != d or f.truncated:
                continue
            if i == target and f.end is None:
                continue
            obs_end = f.end if f.end is not None else t + 1
            if obs_end - f.start < a:
                continue
            t_a = f.start + a - 1
            s_a = d * (logc[t_a] - logc[f.start - 1]) / a / scale[t_a]
            if not np.isfinite(s_a):
                continue
            if band and abs(s_a - v) > cfg.band * abs(v):
                continue
            dur.append(float(obs_end - f.start))
            ev.append(f.end is not None)
            time, event = _break_time(logc, scale, f, t_a, obs_end, d, v, cfg.rho)
            bt.append(time)
            be.append(event)
    return (
        np.asarray(dur, dtype=float),
        np.asarray(ev, dtype=bool),
        np.asarray(bt, dtype=float),
        np.asarray(be, dtype=bool),
    )


# {
#   "責務": {"_completed_median": "全銘柄で、判断時点より前に終わった流れの長さの中央値（基準）を返す"},
#   "処理": ["向きに関係なく、先頭の制限を除いた終わった流れの長さを集めて中央値を取る"],
#   "引数": {"closes": "銘柄ごとの価格", "t": "判断時点", "cfg": "固定値"},
#   "戻り値": {"median": "中央値。流れが無ければNaN"}
# }
def _completed_lengths(closes, t, cfg) -> list[int]:
    lengths = []
    for c in closes:
        for f in flows_until(c, t, cfg):
            if f.ended and not f.truncated:
                lengths.append(f.end - f.start)
    return lengths


# {
#   "責務": {"_completed_median": "判断時点までに完了した流れの長さの中央値（全体の基準）を返す"},
#   "処理": ["_completed_lengths の長さの中央値を取る。無ければNaN"],
#   "引数": {"closes": "銘柄ごとの価格（tより後は読まない）", "t": "判断時点の足", "cfg": "流れの見方の固定値"},
#   "戻り値": {"median": "中央値（本数）。無ければNaN"}
# }
def _completed_median(closes, t, cfg) -> float:
    lengths = _completed_lengths(closes, t, cfg)
    return float(np.median(lengths)) if lengths else float("nan")


# {
#   "責務": {"completed_age_median": "経過age以上続いた完了した流れの、残りの長さ（長さ−age）の中央値を返す（速さは見ない）"},
#   "処理": [
#     "長さがage以上の流れだけを選ぶ",
#     "選んだ流れの長さからageを引き、その中央値を取る"
#   ],
#   "引数": {"lengths": "完了した流れの長さ（本数）の列", "age": "判断時点の経過（本数）"},
#   "戻り値": {"median": "残りの長さの中央値（本数）。該当する流れが無ければNaN"}
# }
def completed_age_median(lengths, age: int) -> float:
    rem = [L - age for L in lengths if L >= age]
    return float(np.median(rem)) if rem else float("nan")


# {
#   "責務": {"estimate": "判断時点tの流れの状態と、残りの長さ・ペースの継続を過去の似た流れから見積もる"},
#   "処理": [
#     "判断時点の向き・経過・速さを出す。速さが正でなければ見積もらない",
#     "似た流れ（同じ向き・同じ経過での速さが今の速さに近い）を集める",
#     "残りの長さは条件付きの生存の期待値と中央値、ペースの継続は今の速さのrho倍を下回るまでの生存",
#     "基準として、速さを見ないペース継続と、全体の完了した流れの中央値を返す"
#   ],
#   "引数": {
#     "closes": "銘柄ごとの価格（tより後は読まない）", "target": "見積もる銘柄の位置",
#     "t": "判断時点の足", "cfg": "流れの見方の固定値"
#   },
#   "戻り値": {"estimate": "TrendEstimate。似た流れが足りない時は見積もりがNaN"}
# }
def estimate(closes, target: int, t: int, cfg: TrendConfig = DEFAULT_CONFIG) -> TrendEstimate:
    state = trend_state(closes[target], t, cfg)
    nan = float("nan")
    lengths = _completed_lengths(closes, t, cfg)
    base_rem = float(np.median(lengths)) if lengths else nan
    base_rem_age = completed_age_median(lengths, state.age) if state.direction != 0 else nan
    if state.direction == 0 or not state.speed > 0:
        return TrendEstimate(
            state.direction, state.age, state.speed, 0, nan, nan, nan, nan, base_rem, base_rem_age
        )
    d, a, v = state.direction, state.age, state.speed

    dur, ev, bt, be = _reference(closes, target, t, cfg, d, a, v, band=True)
    n_ref = int(dur.size)
    rem_mean, rem_median, p_hold = nan, nan, nan
    if n_ref >= cfg.min_ref:
        rem_mean, rem_median = _remaining_stats(dur, ev, a, cfg.cap)
        times, surv = km_survival(bt, be)
        p_hold = float(_km_at(times, surv, cfg.horizon))

    _, _, bt_all, be_all = _reference(closes, target, t, cfg, d, a, v, band=False)
    base_hold = nan
    if bt_all.size >= cfg.min_ref:
        times, surv = km_survival(bt_all, be_all)
        base_hold = float(_km_at(times, surv, cfg.horizon))

    return TrendEstimate(
        d, a, v, n_ref, rem_mean, rem_median, p_hold, base_hold, base_rem, base_rem_age
    )


# {
#   "責務": {"evaluate": "各銘柄の判断時点で見積もりを作り、後の実際の値と比べる記録を返す（基準と比較する評価）"},
#   "処理": [
#     "判断時点は、流れが続いている足を一定の間隔で選ぶ",
#     "見積もりは判断時点までの価格だけで作る",
#     "実際の残りの長さとペースの崩れは、判断時点より後の価格で採点だけに使う",
#     "流れが全データの終わりまで続く時は、残りの長さを打ち切りとして記録から外す"
#   ],
#   "引数": {"closes": "銘柄ごとの価格（同じ長さ）", "cfg": "固定値", "step": "判断時点の間隔（本数）"},
#   "戻り値": {"records": "判断ごとの辞書の列（pred_rem、base_rem、real_rem、pred_hold、base_hold、real_hold 等）"}
# }
def evaluate(closes, cfg: TrendConfig = DEFAULT_CONFIG, step: int = 10) -> list[dict]:
    n = min(len(c) for c in closes)
    records: list[dict] = []
    for i, c in enumerate(closes):
        logc = _log(np.asarray(c, dtype=float)[:n])
        sgn = _signs(logc, cfg.lag)
        age_full = _run_age(sgn)
        scale_full = _scale(logc, cfg.scale_window)
        for t in range(cfg.lag + 1, n - cfg.horizon - 1, step):
            d = int(sgn[t])
            if d == 0:
                continue
            est = estimate(closes, i, t, cfg)
            if not np.isfinite(est.speed) or not est.speed > 0:
                continue
            # 残りの本数は、t+1 から向きが変わる足 e の手前までの本数（= e-t-1）
            later = np.flatnonzero(sgn[t + 1 :] != d)
            real_rem = float(later[0]) if later.size else float("nan")
            s = t - int(age_full[t]) + 1
            js = np.arange(t + 1, t + cfg.horizon + 1)
            own = d * (logc[js] - logc[s - 1]) / (js - s + 1) / scale_full[js]
            broke = bool(np.any(sgn[js] != d) or np.any(own < cfg.rho * est.speed))
            records.append(
                {
                    "series": i,
                    "t": t,
                    "direction": d,
                    "age": est.age,
                    "speed": est.speed,
                    "n_ref": est.n_ref,
                    "pred_rem": est.rem_mean,
                    "base_rem": est.base_rem,
                    "base_rem_age": est.base_rem_age,
                    "real_rem": real_rem,
                    "pred_hold": est.p_hold,
                    "base_hold": est.base_hold,
                    "real_hold": float(not broke),
                }
            )
    return records


# {
#   "責務": {"summarize": "評価の記録を、残りの長さの誤差とペース継続の確率の誤差（Brier）にまとめる"},
#   "処理": [
#     "残りの長さは、実際の値が分かり見積もりがある点だけで平均絶対誤差を比べる",
#     "ペース継続は、見積もりと基準がある点だけでBrierを比べる",
#     "実際の値が分からない点は打ち切り（censored）、見積もりが無い点は見積もり不能（no_estimate）として数える。3つは重ならない"
#   ],
#   "引数": {"records": "evaluateの戻り値"},
#   "戻り値": {"summary": "n、censored、no_estimate、mae_model、mae_baseline、brier_model、brier_base を持つ辞書"}
# }
def summarize(records: Sequence[dict]) -> dict:
    rem = [r for r in records if np.isfinite(r["real_rem"]) and np.isfinite(r["pred_rem"])]
    censored = sum(1 for r in records if not np.isfinite(r["real_rem"]))
    no_estimate = sum(
        1 for r in records if np.isfinite(r["real_rem"]) and not np.isfinite(r["pred_rem"])
    )
    hold = [r for r in records if np.isfinite(r["pred_hold"]) and np.isfinite(r["base_hold"])]
    mae_model = (
        float(np.mean([abs(r["pred_rem"] - r["real_rem"]) for r in rem])) if rem else float("nan")
    )
    mae_base = (
        float(np.mean([abs(r["base_rem"] - r["real_rem"]) for r in rem])) if rem else float("nan")
    )
    brier_model = (
        float(np.mean([(r["pred_hold"] - r["real_hold"]) ** 2 for r in hold]))
        if hold
        else float("nan")
    )
    brier_base = (
        float(np.mean([(r["base_hold"] - r["real_hold"]) ** 2 for r in hold]))
        if hold
        else float("nan")
    )
    return {
        "n": len(rem),
        "censored": censored,
        "no_estimate": no_estimate,
        "mae_model": mae_model,
        "mae_baseline": mae_base,
        "brier_model": brier_model,
        "brier_base": brier_base,
    }


# 版9の列の名前。順番は学習の列の順番と同じ(向きと速さの積、経過、残りの長さの中央値、ペースの継続)
TREND_COLUMNS = ("dir_speed", "age", "rem_median", "p_hold")


# {
#   "責務": {"_ffill": "欠けを、より前の値で埋める(後の値は使わない)"},
#   "処理": ["NaNの位置を、直前の有限の値で置き換える。先頭のNaNは残す"],
#   "引数": {"x": "1銘柄の価格の列"},
#   "戻り値": {"filled": "同じ長さの列。先頭の欠けはNaNのまま"}
# }
def _ffill(x: np.ndarray) -> np.ndarray:
    idx = np.where(np.isfinite(x), np.arange(len(x)), 0)
    filled = x[np.maximum.accumulate(idx)].astype(float)
    filled[~np.isfinite(x) & (np.maximum.accumulate(np.isfinite(x)) == 0)] = np.nan
    return filled


# {
#   "責務": {"trend_columns": "判断時点ごと・銘柄ごとに、版9の流れの列（TREND_COLUMNS）を作る"},
#   "処理": [
#     "全銘柄の価格がそろう最初の足からだけ使い、それより前の判断時点は欠けにする",
#     "欠けは直前の価格で埋める。判断時点tの見積もりは、tまでの価格だけで作る",
#     "判断時点tの銘柄の価格が欠けなら、その銘柄の列は欠けにする",
#     "判断時点は0,step,2×step,…の足にする（計算量の上限のため間引く）"
#   ],
#   "引数": {
#     "close": "時刻×銘柄の終値（欠けはNaN）",
#     "cfg": "流れの見方の固定値（1時間足の登録値）",
#     "step": "判断時点の間隔（本数）"
#   },
#   "戻り値": {"values": "判断時点×銘柄×列（TREND_COLUMNSの順）。見積もりが足りない時はNaN"}
# }
def trend_columns(close, cfg: TrendConfig, step: int) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    n, n_sym = close.shape
    decisions = list(range(0, n, step))
    out = np.full((len(decisions), n_sym, len(TREND_COLUMNS)), np.nan)
    ready = np.all(np.isfinite(close), axis=1)
    if not ready.any():
        return out
    first = int(np.argmax(ready))
    filled = [_ffill(close[first:, s]) for s in range(n_sym)]
    for d, t in enumerate(decisions):
        if t < first:
            continue
        for s in range(n_sym):
            if not np.isfinite(close[t, s]):
                continue
            est = estimate(filled, s, t - first, cfg)
            out[d, s] = (est.direction * est.speed, est.age, est.rem_median, est.p_hold)
    return out
