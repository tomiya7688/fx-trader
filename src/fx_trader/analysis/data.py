# ruff: noqa: E501
# {
#   "責務": {"data": "分析の入力(取引の一覧、予測のnpz)を、共通の列の束 Trades と PredSet に読み込む"},
#   "補足": ["損益の単位はbp。時刻はUTCミリ秒です", "日ごとの損益だけのCSV(stream,day,pnl_bp)も読めますが、時刻の分析は飛ばします"]
# }
import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fx_trader.analysis.core import DAY_MS, HOUR_MS, top_mask

_TS_MS = ("ts_ms", "time_ms")
_TS_S = ("ts_s", "ts", "time_s", "timestamp")
_SYM = ("sym", "symbol", "銘柄")
_SIDE = ("side", "direction", "向き")
_CONF = ("conf", "confidence", "prob", "p", "自信")
_NET = ("pnl_bp", "net_bp", "net", "pnl")
_GROSS = ("gross_bp", "gross")
_COST = ("cost_bp", "cost")
_METHOD = ("method", "stream", "手法")
_OPTIONAL = ("hold_s", "mae_bp", "mfe_bp", "lag", "vol", "trend", "event_min")


# {
#   "責務": {"Trades": "取引(または日ごとの記録)の列の束。列は同じ長さのnumpy配列"},
#   "フィールド": {
#     "ts_ms": "UTCミリ秒", "sym": "銘柄", "method": "手法・流れの名前", "side": "向き(+1/-1。無ければnan)",
#     "conf": "向きが当たる確率(無ければnan)", "gross": "費用前の損益bp", "cost": "費用bp(無ければnan)",
#     "net": "費用後の損益bp", "hold_s": "保有秒", "mae": "最大逆行bp", "mfe": "最大順行bp",
#     "lag": "約定遅れ(秒など。無ければnan)", "extra": "場面の数値列(vol, trend, event_min)", "time_resolved": "時刻が取引の時刻か"
#   }
# }
@dataclass
class Trades:
    ts_ms: np.ndarray
    sym: np.ndarray
    method: np.ndarray
    side: np.ndarray
    conf: np.ndarray
    gross: np.ndarray
    cost: np.ndarray
    net: np.ndarray
    hold_s: np.ndarray
    mae: np.ndarray
    mfe: np.ndarray
    lag: np.ndarray
    extra: dict = field(default_factory=dict)
    time_resolved: bool = True

    # {
    #   "責務": {"__len__": "取引の件数を返す"},
    #   "引数": {},
    #   "戻り値": {"n": "件数"}
    # }
    def __len__(self) -> int:
        return len(self.net)

    # {
    #   "責務": {"select": "条件(真偽配列)に合う取引だけの新しい束を返す"},
    #   "引数": {"mask": "真偽の配列"},
    #   "戻り値": {"trades": "絞った Trades"}
    # }
    def select(self, mask) -> Trades:
        m = np.asarray(mask, dtype=bool)
        kw = {k: getattr(self, k)[m] for k in (
            "ts_ms", "sym", "method", "side", "conf", "gross", "cost", "net", "hold_s", "mae", "mfe", "lag"
        )}  # fmt: skip
        return Trades(
            extra={k: v[m] for k, v in self.extra.items()}, time_resolved=self.time_resolved, **kw
        )


# {
#   "責務": {"make_trades": "列を揃えて Trades を作る。無い列はnan、netが無ければ gross-cost で補う"},
#   "引数": {"ts_ms": "時刻", "net": "費用後損益(任意)", "gross": "費用前(任意)", "cost": "費用(任意)", "その他": "任意の列"},
#   "戻り値": {"trades": "Trades"}
# }
def make_trades(ts_ms, sym=None, method=None, side=None, conf=None, gross=None, cost=None, net=None,
                hold_s=None, mae=None, mfe=None, lag=None, extra=None, time_resolved=True) -> Trades:  # fmt: skip
    ts = np.asarray(ts_ms, dtype=np.int64)
    n = len(ts)

    # {
    #   "責務": {"col": "任意の列を長さnの配列にする。無ければnan埋め"},
    #   "引数": {"x": "列かNone", "dtype": "型"},
    #   "戻り値": {"a": "配列"}
    # }
    def col(x, dtype=float):
        return np.full(n, np.nan) if x is None else np.asarray(x, dtype=dtype)

    gross_a, cost_a, net_a = col(gross), col(cost), col(net)
    if net is None and gross is not None and cost is not None:
        net_a = gross_a - cost_a
    if gross is None and net is not None and cost is not None:
        gross_a = net_a + cost_a
    if cost is None and gross is not None and net is not None:
        cost_a = gross_a - net_a
    if np.isnan(net_a).all():
        raise ValueError("損益(pnl_bp または gross_bp と cost_bp)の列が必要です")
    sym_a = np.full(n, "ALL") if sym is None else np.asarray(sym).astype(str)
    meth_a = sym_a.copy() if method is None else np.asarray(method).astype(str)
    return Trades(ts, sym_a, meth_a, col(side), col(conf), gross_a, cost_a, net_a, col(hold_s), col(mae),
                  col(mfe), col(lag), {k: np.asarray(v, dtype=float) for k, v in (extra or {}).items()},
                  time_resolved)  # fmt: skip


# {
#   "責務": {"_pick": "候補の列名のうち最初に見つかったものを返す"},
#   "引数": {"cols": "列名の集合", "names": "候補"},
#   "戻り値": {"name": "見つかった列名。無ければNone"}
# }
def _pick(cols, names):
    for n in names:
        if n in cols:
            return n
    return None


# {
#   "責務": {"_side_value": "向きの文字列を+1/-1にする"},
#   "引数": {"s": "文字列(1, -1, buy, sell, long, short)"},
#   "戻り値": {"v": "+1か-1。不明はnan"}
# }
def _side_value(s: str) -> float:
    t = s.strip().lower()
    if t in ("1", "+1", "buy", "long", "up", "買い", "買"):
        return 1.0
    if t in ("-1", "sell", "short", "down", "売り", "売"):
        return -1.0
    try:
        v = float(t)
        return 1.0 if v > 0 else -1.0 if v < 0 else float("nan")
    except ValueError:
        return float("nan")


# {
#   "責務": {"load_trades_csv": "取引のCSVを読む。時刻(ts_ms/ts_s)、sym、side、conf、pnl_bp(またはgross_bp,cost_bp)、hold_s、mae_bp、mfe_bp、lag、method(またはstream)、vol、trend、event_min を扱う"},
#   "引数": {"path": "CSVのパス"},
#   "戻り値": {"trades": "Trades"},
#   "エラー": {"ValueError": "時刻(または day)と損益の列が無い"},
#   "補足": ["stream,day,pnl_bp の日ごとの形式は、時刻を日の正午に置き time_resolved=False にします"]
# }
def load_trades_csv(path: Path) -> Trades:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSVが空です")
    cols = set(rows[0].keys())

    # {
    #   "責務": {"num": "CSVの列を数値の配列にする。空欄は既定値"},
    #   "引数": {"name": "列名", "default": "空欄の値"},
    #   "戻り値": {"a": "浮動小数の配列"}
    # }
    def num(name, default=np.nan):
        return np.array(
            [float(r[name]) if r[name] not in ("", None) else default for r in rows], dtype=float
        )

    tm, ts_ = _pick(cols, _TS_MS), _pick(cols, _TS_S)
    resolved = True
    if tm:
        ts = num(tm).astype(np.int64)
    elif ts_:
        ts = (num(ts_) * 1000).astype(np.int64)
    elif "day" in cols:
        ts = (
            num("day").astype(np.int64) * DAY_MS + 10 * HOUR_MS
        )  # 取引日の中ほど。(ts+2h)//日 が day に戻る
        resolved = False
    else:
        raise ValueError("時刻の列(ts_ms, ts_s, または day)がありません")
    nm, gm, cm = _pick(cols, _NET), _pick(cols, _GROSS), _pick(cols, _COST)
    sm, mm = _pick(cols, _SYM), _pick(cols, _METHOD)
    side_n, conf_n = _pick(cols, _SIDE), _pick(cols, _CONF)
    side = np.array([_side_value(r[side_n]) for r in rows]) if side_n else None
    conf = num(conf_n) if conf_n else None
    if "p_up" in cols and side is not None:
        pu = num("p_up")
        conf = np.where(side > 0, pu, 1 - pu)
    extra = {k: num(k) for k in ("vol", "trend", "event_min") if k in cols}
    opt = {k: num(k) for k in ("hold_s", "mae_bp", "mfe_bp", "lag") if k in cols}
    sym = np.array([r[sm] for r in rows]) if sm else None
    # 手法の名前: method/stream が優先。なければ銘柄
    method = np.array([r[mm] for r in rows]) if mm else sym
    return make_trades(
        ts, sym=sym, method=method, side=side, conf=conf,
        gross=num(gm) if gm else None, cost=num(cm) if cm else None, net=num(nm) if nm else None,
        hold_s=opt.get("hold_s"), mae=opt.get("mae_bp"), mfe=opt.get("mfe_bp"), lag=opt.get("lag"),
        extra=extra, time_resolved=resolved,
    )  # fmt: skip


# {
#   "責務": {"PredSet": "予測1手法分。確率p(上がる確率)、結果Y(先のリターン、割合)、時刻、銘柄を、銘柄・時刻の昇順に並べて持つ"},
#   "フィールド": {"name": "手法名", "p": "上がる確率", "y": "先のリターン(割合)", "t": "ミリ秒", "s": "銘柄", "step_ms": "行の間隔(中央値)"}
# }
@dataclass
class PredSet:
    name: str
    p: np.ndarray
    y: np.ndarray
    t: np.ndarray
    s: np.ndarray
    step_ms: int


# {
#   "責務": {"load_pred_npz": "予測のnpz(Y, T, S と、確率の列 logit, gbm など)を読み、手法ごとの PredSet を返す"},
#   "引数": {"path": "npzのパス", "methods": "使う列名の配列(Noneなら Y,T,S 以外の浮動小数の列すべて)"},
#   "戻り値": {"sets": "PredSet の配列。確率が欠測(nan)の行は除く"},
#   "エラー": {"ValueError": "Y, T, S が無い、または確率の列が無い"}
# }
def load_pred_npz(path: Path, methods=None) -> list[PredSet]:
    d = np.load(path, allow_pickle=False)
    for k in ("Y", "T", "S"):
        if k not in d.files:
            raise ValueError(f"npzに {k} がありません")
    y, t, s = d["Y"].astype(float), d["T"].astype(np.int64), d["S"].astype(str)
    names = methods or [
        k
        for k in d.files
        if k not in ("Y", "T", "S") and d[k].dtype.kind == "f" and d[k].shape == y.shape
    ]
    if not names:
        raise ValueError("確率の列(logit, gbm など)がありません")
    order = np.lexsort((t, s))
    y, t, s = y[order], t[order], s[order]
    out = []
    for nm in names:
        p = d[nm].astype(float)[order]
        ok = np.isfinite(p) & np.isfinite(y)
        out.append(PredSet(nm, p[ok], y[ok], t[ok], s[ok], _median_step(t[ok], s[ok])))
    return out


# {
#   "責務": {"_median_step": "同じ銘柄の隣り合う行の時刻差の中央値を返す"},
#   "引数": {"t": "時刻", "s": "銘柄(銘柄・時刻の順に整列済み)"},
#   "戻り値": {"step_ms": "中央値(ミリ秒)"}
# }
def _median_step(t, s) -> int:
    if len(t) < 2:
        return 1
    d = np.diff(t)[s[1:] == s[:-1]]
    return int(np.median(d)) if len(d) else 1


# {
#   "責務": {"horizon_from_name": "ファイル名の末尾の数(足の本数)から先の時間幅(分)を推定する。5分足×本数"},
#   "引数": {"path": "npzのパス", "default": "推定できない時の分"},
#   "戻り値": {"minutes": "時間幅(分)"}
# }
def horizon_from_name(path: Path, default: float = 60.0) -> float:
    m = re.search(r"_(\d+)$", Path(path).stem)
    return float(int(m.group(1)) * 5) if m else default


# {
#   "責務": {"scene_proxies": "予測の行から、その時刻に確定済みの過去の結果だけで、値動きの水準(vol)と流れの強さ(trend)を作る"},
#   "処理": ["先の時間幅hに必要な行数kを求め、k行前の結果までを既知とする", "既知の直近8本の|Y|の平均をvol、合計の絶対値÷|Y|の合計をtrendにする"],
#   "引数": {"ps": "PredSet", "horizon_min": "先の時間幅(分)", "window": "見る本数"},
#   "戻り値": {"result": "(vol, trend)。足りない行はnan"}
# }
def scene_proxies(ps: PredSet, horizon_min: float, window: int = 8):
    n = len(ps.y)
    k = max(1, int(np.ceil(horizon_min * 60_000 / max(ps.step_ms, 1))))
    vol = np.full(n, np.nan)
    trend = np.full(n, np.nan)
    for sym in np.unique(ps.s):
        idx = np.nonzero(ps.s == sym)[0]
        y = ps.y[idx]
        m = len(y)
        if m < k + window:
            continue
        known = np.full(m, np.nan)
        known[k:] = y[: m - k]  # 行iで確定済みの最新はi-k行目
        w = np.lib.stride_tricks.sliding_window_view(
            np.concatenate([np.full(window - 1, np.nan), known]), window
        )
        a = np.abs(w).sum(1)
        v = np.abs(w).mean(1)
        tr = np.abs(w.sum(1)) / np.where(a > 0, a, np.nan)
        vol[idx], trend[idx] = v, tr
    return vol, trend


# {
#   "責務": {"preds_to_trades": "予測を取引にする。自信(|p-0.5|)が上位 coverage の割合だけ、確率の向きに建て、費用を引く"},
#   "引数": {"ps": "PredSet", "coverage": "建てる割合(0〜1)", "cost_bp": "往復の費用bp", "horizon_min": "保有する分", "events": "イベント時刻(ミリ秒)の配列かNone", "event_window_min": "前後の窓(分)"},
#   "戻り値": {"trades": "Trades"},
#   "補足": ["閾値は全標本の自信の分位点で決めます(後知恵を含む。診断用)"]
# }
def preds_to_trades(ps: PredSet, coverage: float, cost_bp: float, horizon_min: float,
                    events=None) -> Trades:  # fmt: skip
    conf_abs = np.abs(ps.p - 0.5)
    m = top_mask(conf_abs, coverage) & (ps.p != 0.5)
    side = np.where(ps.p > 0.5, 1.0, -1.0)
    gross = side * ps.y * 1e4
    vol, trend = scene_proxies(ps, horizon_min)
    extra = {"vol": vol[m], "trend": trend[m]}
    if events is not None:
        extra["event_min"] = event_offset_min(ps.t[m], events)
    return make_trades(
        ps.t[m], sym=ps.s[m], method=np.array([f"{ps.name}:{x}" for x in ps.s[m]]), side=side[m],
        conf=np.maximum(ps.p, 1 - ps.p)[m], gross=gross[m], cost=np.full(int(m.sum()), cost_bp),
        hold_s=np.full(int(m.sum()), horizon_min * 60.0), extra=extra,
    )  # fmt: skip


# {
#   "責務": {"event_offset_min": "各時刻から最も近いイベントまでの符号つき分(時刻-イベント。負は前)を返す"},
#   "引数": {"ts_ms": "時刻", "events": "イベント時刻(ミリ秒)の配列"},
#   "戻り値": {"minutes": "符号つき分。イベントが無ければnan"}
# }
def event_offset_min(ts_ms, events) -> np.ndarray:
    ev = np.sort(np.asarray(events, dtype=np.int64))
    ts = np.asarray(ts_ms, dtype=np.int64)
    if len(ev) == 0:
        return np.full(len(ts), np.nan)
    i = (
        np.clip(np.searchsorted(ev, ts), 1, len(ev) - 1)
        if len(ev) > 1
        else np.zeros(len(ts), dtype=int)
    )
    cand = np.stack([ev[np.clip(i - 1, 0, len(ev) - 1)], ev[i]])
    d = ts[None, :] - cand
    j = np.argmin(np.abs(d), axis=0)
    return d[j, np.arange(len(ts))] / 60_000.0


# {
#   "責務": {"load_events": "イベント時刻のファイル(1行1つ。秒またはミリ秒)を読む"},
#   "引数": {"path": "ファイル"},
#   "戻り値": {"events": "ミリ秒の配列"}
# }
def load_events(path: Path) -> np.ndarray:
    vals = [float(x.split(",")[0]) for x in Path(path).read_text().split() if x.strip()]
    a = np.array(vals)
    return np.where(a < 1e11, a * 1000, a).astype(np.int64)
