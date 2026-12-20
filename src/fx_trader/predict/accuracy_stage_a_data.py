"""予想の精度の段階A: データの読み込み・12足・特徴・銘柄ごとの全組の実行。

設計(事前登録): docs/verification/20261215-prediction-accuracy-preregistration.md
核(歩進・当たり・検定・補正)は accuracy_stage_a.py。この部品は、そこへ渡す入力を作って回す。

守ること:
- 保留(2026-08-29以降)は読まない。問い合わせの終わりを保留の始めで切り、足の終わりが保留以後のものは捨て、
  評価の入口でも guard_period を通す。
- 特徴は、足の終わりまでに分かる値だけで作る(行を後ろから書き換えても前の行は変わらない)。
- ネットワークには出ない。データベースは読み取り専用で開く。
"""

from __future__ import annotations

import json
import math
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict.accuracy_stage_a_store import (
    save_compact_predictions,
    save_prediction_rows,
)
from fx_trader.predict.features import (
    _group_columns,
    _indicator_columns,
    _time_columns,
    ordered_groups,
)
from fx_trader.predict.series import Series, load_series
from fx_trader.predict.sessions import FX_CRYPTO_RULE
from fx_trader.storage import Store

SCOREBOARD_TOML = Path(__file__).resolve().parents[3] / "config" / "scoreboard.toml"
DEFAULT_DB = "F:/fx_trader/data/fx_trader.sqlite3"
_DAY_MS = 86_400_000
# 分で区切る足: 足の長さ(分)とUTCからのずらし(分)。日足は日本時間の日付(段階1の走査と同じ)
MINUTE_FRAMES = {
    "1m": (1, 0), "5m": (5, 0), "15m": (15, 0), "1h": (60, 0), "4h": (240, 0),
    "12h": (720, 0), "1d": (1440, 540),
}  # fmt: skip
# 暦で区切る足(UTC)。1週は月曜0時始まり。値は月の数(1週はNone)
CALENDAR_FRAMES = {"1w": None, "1M": 1, "1Q": 3, "6M": 6, "1Y": 12}
MIN_FILL = 0.5  # 分で区切る足として認める、含まれる分の割合(段階1の走査と同じ)
# 先に基本の列として使う、足の本数での変化率の窓
_RET_BARS = (1, 3, 12)
BASE_NAMES = (
    *(f"ret_{k}" for k in _RET_BARS),
    "ma_cross", "macd_hist", "adx", "rsi", "stoch", "bollinger", "donchian", "atr_rate",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
)  # fmt: skip


# {
#   "責務": {"asset_config": "config/scoreboard.toml の資産の取得元と銘柄を返す(直書きしない)"},
#   "処理": ["設定ファイルを読む", "[markets.<asset>] の source と symbols を取り出す"],
#   "引数": {"asset": "fx または crypto", "path": "設定ファイル(省略で既定)"},
#   "戻り値": {"cfg": "source と symbols(タプル)"},
#   "エラー": {"KeyError": "知らない資産"}
# }
def asset_config(asset: str, path: Path | None = None) -> dict:
    if asset not in sa.PERIOD_START:
        raise KeyError(asset)
    with open(path or SCOREBOARD_TOML, "rb") as f:
        market = tomllib.load(f)["markets"][asset]
    return {"source": market["source"], "symbols": tuple(market["symbols"])}


# {
#   "責務": {"load_series_for_stage_a": "銘柄の1分足を、事前登録の期間(始め〜保留の前)だけ読む"},
#   "処理": [
#     "問い合わせの範囲を [資産の期間の始め, 保留の始め) にする",
#     "既存の load_series で中値の系列にする(スプレッドは使わないので0を仮定)",
#     "読んだ時刻に guard_period を通す",
#     "1行も無ければ None"
#   ],
#   "引数": {"store": "読み取り専用のStore", "source": "取得元", "symbol": "銘柄", "asset": "fx|crypto"},
#   "戻り値": {"series": "Series。データが無ければ None"},
#   "エラー": {"HoldoutError": "保留の行が混じった(通常は起きない)"}
# }
def load_series_for_stage_a(store: Store, source: str, symbol: str, asset: str) -> Series | None:
    series = load_series(
        store, source, symbol, sa.period_start_ms(asset), sa.HOLDOUT_MS,
        assumed_spread=lambda _ts: 0.0,
    )  # fmt: skip
    if len(series.ts_ms) == 0:
        return None
    sa.guard_period(series.ts_ms, asset)
    return series


# {
#   "責務": {"_calendar_period": "暦で区切る足の、各分が入る期間の番号と、番号ごとの始め・終わりの時刻を返す"},
#   "処理": ["1週は月曜0時(UTC)始まりの7日", "月・四半期・半年・年は、1970年1月からの月数を期間の月数で割る"],
#   "引数": {"ts": "分の開始(ms)", "frame": "1w|1M|1Q|6M|1Y"},
#   "戻り値": {"key,start,end": "期間の番号、番号から始め(ms)を出す関数、終わり(ms)を出す関数"}
# }
def _calendar_period(ts: np.ndarray, frame: str):
    months = CALENDAR_FRAMES[frame]
    if months is None:
        key = (ts // _DAY_MS + 3) // 7

        def start(k):
            return (np.asarray(k) * 7 - 3) * _DAY_MS

        def end(k):
            return (np.asarray(k) * 7 + 4) * _DAY_MS

        return key, start, end
    month_index = ts.astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64)
    key = month_index // months

    def month_ms(m):
        return (
            np.asarray(m, dtype=np.int64)
            .astype("datetime64[M]")
            .astype("datetime64[ms]")
            .astype(np.int64)
        )

    return (
        key,
        lambda k: month_ms(np.asarray(k) * months),
        lambda k: month_ms((np.asarray(k) + 1) * months),
    )


# {
#   "責務": {"frame_bars": "1分足を、12足の1つに集約する(足の終わりが判断の時刻)"},
#   "処理": [
#     "分で区切る足は、時刻にずらしを足して足の長さで割り、同じ番号の連続を1本にする。含まれる分が半分未満の足は作らない",
#     "暦で区切る足は、期間の番号で1本にする。最初と最後の期間は欠けているかもしれないので捨てる",
#     "足の終わりが保留の始め以後の足は捨てる"
#   ],
#   "引数": {"series": "1分足", "frame": "FRAMESの1つ"},
#   "戻り値": {"bars": "t_start,t_end(ms),o(足の中で最初に観測した分の始値。先頭の分が欠けた足では足の始値と違う),h,l,c,last(足の最後の分の位置),n(含まれる分の数),exp(期待の分の数。暦の足は-1)"},
#   "エラー": {"KeyError": "知らない足"}
# }
def frame_bars(series: Series, frame: str) -> dict:
    ts = series.ts_ms
    if frame in MINUTE_FRAMES:
        step_min, off_min = MINUTE_FRAMES[frame]
        step, off = step_min * MINUTE_MS, off_min * MINUTE_MS
        key = (ts + off) // step
        starts_ms = lambda k: np.asarray(k) * step - off  # noqa: E731
        ends_ms = lambda k: (np.asarray(k) + 1) * step - off  # noqa: E731
    elif frame in CALENDAR_FRAMES:
        key, starts_ms, ends_ms = _calendar_period(ts, frame)
    else:
        raise KeyError(frame)
    empty = {
        "t_start": np.empty(0, np.int64), "t_end": np.empty(0, np.int64), "o": np.empty(0),
        "h": np.empty(0), "l": np.empty(0), "c": np.empty(0),
        "last": np.empty(0, np.int64), "n": np.empty(0, np.int64), "exp": np.empty(0, np.int64),
    }  # fmt: skip
    if len(ts) == 0:
        return empty
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    last = np.r_[first[1:], len(ts)] - 1
    n = last - first + 1
    if frame in MINUTE_FRAMES:
        keep = n >= max(1, math.ceil(MIN_FILL * MINUTE_FRAMES[frame][0]))
    else:
        keep = np.ones(len(first), bool)
        keep[[0, -1]] = False  # 最初と最後の期間は、全体が揃っているか分からない
    t_end = ends_ms(key[first])
    keep &= t_end < sa.HOLDOUT_MS
    first, last, n, t_end = first[keep], last[keep], n[keep], t_end[keep]
    if len(first) == 0:
        return empty
    seg = np.flatnonzero(keep)
    all_first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    return {
        "t_start": np.asarray(starts_ms(key[first]), dtype=np.int64),
        "t_end": np.asarray(t_end, dtype=np.int64),
        "o": series.open[first],
        "h": np.maximum.reduceat(series.high, all_first)[seg],
        "l": np.minimum.reduceat(series.low, all_first)[seg],
        "c": series.close[last],
        "last": last.astype(np.int64),
        "n": n.astype(np.int64),
        # 期待の1分本数(分で区切る足だけ。暦の足は-1で、欠けの判定ができない)
        "exp": np.full(
            len(seg), MINUTE_FRAMES[frame][0] if frame in MINUTE_FRAMES else -1, np.int64
        ),
    }


# {
#   "責務": {"base_features": "足の本数で数える基本の列(版4の基本列の読み替え)を作る"},
#   "処理": [
#     "終値の1・3・12本前との変化率",
#     "足の高安終値から既存の指標(移動平均の差、MACD、ADX、RSI、ストキャスティクス、ボリンジャー、ドンチャン、ATR率)",
#     "足の終わりの時刻(日本時間)の時刻・曜日の周期の値"
#   ],
#   "引数": {"bars": "frame_barsの結果"},
#   "戻り値": {"x,names": "(足の数,列の数)のfloat64、列の名前"}
# }
def base_features(bars: dict) -> tuple[np.ndarray, tuple[str, ...]]:
    n = len(bars["t_end"])
    if n == 0:
        return np.empty((0, len(BASE_NAMES))), BASE_NAMES
    close = bars["c"]
    cols = []
    for k in _RET_BARS:
        v = np.full(n, np.nan)
        v[k:] = close[k:] / close[:-k] - 1
        cols.append(v)
    view = Series(bars["t_start"], bars["o"], bars["h"], bars["l"], close, np.zeros(n))
    cols.extend(np.asarray(c, dtype=float) for c in _indicator_columns(view))
    cols.extend(np.asarray(c, dtype=float) for c in _time_columns(bars["t_end"]))
    return np.column_stack(cols), BASE_NAMES


# {
#   "責務": {"group_features": "特徴の群1つの列を、各足の終わりまでに分かる値だけで作る"},
#   "処理": [
#     "各足の最後の分の位置と、その分の終わりの時刻を、既存の群の作り方へ渡す",
#     "群の列はFEATURE_GROUPSの順。作れない値はNaN(行は残す)"
#   ],
#   "引数": {"series": "1分足", "bars": "frame_barsの結果", "group": "FEATURE_GROUPSの名前(macro以外)"},
#   "戻り値": {"x": "(足の数,群の列数)のfloat64"},
#   "エラー": {"ValueError": "知らない群、またはmacro(外部市場の系列を読んでいない)"}
# }
def group_features(series: Series, bars: dict, group: str) -> np.ndarray:
    (group,) = ordered_groups([group])
    if group == "macro":
        raise ValueError(
            "macroは外部市場の系列が要ります。系列なしの組は「データなし」と記録します"
        )
    n = len(bars["t_end"])
    if n == 0:
        return np.empty((0, len(sa.FEATURE_GROUPS[group])))
    index = bars["last"]
    ts = series.ts_ms[index] + MINUTE_MS
    cols = [
        np.asarray(c, dtype=float)
        for c in _group_columns(series, index, ts, (group,), FX_CRYPTO_RULE)
    ]
    return np.column_stack(cols)


# {
#   "責務": {"run_cell": "予想器1つ(持ち方 x 足 x 群)を歩進で測り、基準との差を検定する"},
#   "処理": [
#     "足の終わりの時刻に guard_period",
#     "足の本数が最少未満なら、評価せず「本数不足」",
#     "特徴が全部欠けなら「特徴なし」、評価できた行が無ければ「評価行なし」(本数不足と区別する)",
#     "区分は evaluate_class、値は evaluate_level。当たりを基準3つの当たりと比べる(judge_cell)",
#     "対数損失の平均(区分)と平均絶対誤差(値)を併記する(判定には使わない)"
#   ],
#   "引数": {
#     "rep": "bin2|bin3|bin7|logret|level", "bars": "frame_barsの結果", "x": "特徴", "asset": "fx|crypto",
#     "n_bars": "足の本数", "min_bars/min_train/min_half": "登録の最少本数など", "method": "hac|bootstrap",
#     "boot": "再抽出の回数", "seed": "乱数の種",
#     "pred_sink": "評価結果と足を受け取り、予想を保存する関数。Noneなら保存しない"
#   },
#   "戻り値": {"cell": "status,reason,judge_cellの項目,n_bars,n_eval,logloss,mae"},
#   "エラー": {"HoldoutError": "足の終わりが保留以後"}
# }
def run_cell(
    rep: str,
    bars: dict,
    x,
    asset: str,
    n_bars: int,
    min_bars: int = sa.MIN_BARS,
    min_train: int = 200,
    min_half: int = sa.MIN_HALF,
    method: str = "hac",
    boot: int = 2000,
    seed: int = 0,
    pred_sink: Callable[[dict, dict], None] | None = None,
) -> dict:
    sa.guard_period(bars["t_end"], asset)
    extra = {"n_bars": int(n_bars), "n_eval": 0}
    if n_bars < min_bars:
        cell = sa.judge_cell(np.empty(0), np.empty(0), {}, n_bars, min_rows=min_bars)
        return {**cell, **extra}
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all(axis=1).any():
        return {"status": "特徴なし", "reason": "全行で特徴が欠けている", **extra}
    if rep == "level":
        res = sa.evaluate_level(bars["c"], bars["t_end"], x, min_train=min_train, asset=asset)
        gain, tail = res["hit"], sa.mean_abs_error(res["abs_err"], res["rel_err"])
    else:
        res = sa.evaluate_class(rep, bars["c"], bars["t_end"], x, min_train=min_train, asset=asset)
        gain = res["hit"]
        ll = res["logloss"]
        tail = {"logloss": float(ll.mean()) if len(ll) else math.nan}
    if len(res["t"]) == 0:
        return {"status": "評価行なし", "reason": "歩進で評価できた行が0", **extra}
    if pred_sink is not None:
        pred_sink(res, bars)  # 予想を1行ずつ保存する(測定の値は変えない)
    cell = sa.judge_cell(
        res["t"], gain, res["base_hit"], n_bars, min_rows=min_bars, min_half=min_half,
        method=method, boot=boot, seed=seed,
    )  # fmt: skip
    return {**cell, **extra, "n_eval": int(len(res["t"])), **tail}


# {
#   "責務": {"_make_sink": "1組の予想を保存する関数を作る(保存先がNoneならNone)"},
#   "処理": ["保存先がNoneならNoneを返す", "あれば save_prediction_rows を呼ぶ関数を返す"],
#   "引数": {"pred_dir": "保存先フォルダ", "key": "asset,symbol,frame,rep,group", "pred_format": "jsonl(既定)またはcompact(npz)"},
#   "戻り値": {"sink": "(評価結果, 足)を受け取る関数、またはNone"}
# }
def _make_sink(pred_dir, key: dict, pred_format: str = "jsonl"):
    if pred_dir is None:
        return None
    save = save_compact_predictions if pred_format == "compact" else save_prediction_rows
    return lambda res, bars: save(pred_dir, key, res, bars)


# {
#   "責務": {"run_symbol_cells": "1銘柄の全組(足 x 群 x 持ち方)を回し、判定(補正)はせずセルの結果だけ返す"},
#   "処理": [
#     "足ごとに足と基本の列を作る。足の本数が最少未満なら特徴を作らず、全組を本数不足にする",
#     "群ごとに群の列を作る。macroは系列を読んでいないので、全組を「データなし」にする",
#     "持ち方ごとに run_cell。結果へ足・持ち方・群を付ける"
#   ],
#   "引数": {
#     "series": "1分足", "asset": "fx|crypto", "symbol": "銘柄", "frames/reps/groups": "回す組",
#     "min_bars/min_train/min_half/method/boot/seed": "run_cellと同じ",
#     "pred_dir": "予想を保存するフォルダ。Noneなら保存しない", "pred_format": "jsonl(既定)またはcompact(npz)"
#   },
#   "戻り値": {"res": "asset,symbol,n_cells,frame_bars(足ごとの本数),cells(補正前のセル)"}
# }
def run_symbol_cells(
    series: Series,
    asset: str,
    symbol: str,
    frames: Iterable[str] = sa.FRAMES,
    reps: Iterable[str] = sa.REPS,
    groups: Iterable[str] = tuple(sa.FEATURE_GROUPS),
    min_bars: int = sa.MIN_BARS,
    min_train: int = 200,
    min_half: int = sa.MIN_HALF,
    method: str = "hac",
    boot: int = 2000,
    seed: int = 0,
    pred_dir=None,
    pred_format: str = "jsonl",
) -> dict:
    reps, groups = tuple(reps), tuple(groups)
    cells: list[dict] = []
    n_by_frame: dict[str, int] = {}
    for frame in frames:
        bars = frame_bars(series, frame)
        n_bars = len(bars["t_end"])
        n_by_frame[frame] = n_bars
        enough = n_bars >= min_bars
        base = base_features(bars)[0] if enough else None
        for group in groups:
            gx = None
            if enough and group != "macro":
                gx = np.column_stack([base, group_features(series, bars, group)])
            for rep in reps:
                key = {"asset": asset, "symbol": symbol, "frame": frame, "rep": rep, "group": group}
                if enough and group == "macro":
                    cell = {
                        "status": "データなし", "reason": "macroの外部市場の系列を読んでいない",
                        "n_bars": n_bars, "n_eval": 0,
                    }  # fmt: skip
                else:
                    cell = run_cell(
                        rep,
                        bars,
                        gx,
                        asset,
                        n_bars,
                        min_bars,
                        min_train,
                        min_half,
                        method,
                        boot,
                        seed,
                        pred_sink=_make_sink(pred_dir, key, pred_format),
                    )
                cells.append({**key, **cell})
    return {
        "asset": asset,
        "symbol": symbol,
        "n_cells": len(cells),
        "frame_bars": n_by_frame,
        "cells": cells,
    }


# {
#   "責務": {"run_symbol": "1銘柄だけの診断用。セルを回し、その銘柄の組だけで補正する(段階Aの本番の補正は run_stage_a が全体で1回)"},
#   "処理": ["run_symbol_cells でセルを作る", "そのセルだけを family_decision(分母3,720)へ渡す"],
#   "引数": {"series": "1分足", "asset": "fx|crypto", "symbol": "銘柄", "他": "run_symbol_cellsと同じ"},
#   "戻り値": {"res": "asset,symbol,n_cells,frame_bars,family(family_decisionの結果)"}
# }
def run_symbol(*args, **kwargs) -> dict:
    res = run_symbol_cells(*args, **kwargs)
    cells = res.pop("cells")
    return {**res, "family": sa.family_decision(cells, n_family=sa.N_FAMILY)}


# {
#   "責務": {"_json_default": "numpyの値をJSONにできる型にする"},
#   "引数": {"o": "JSONにできないオブジェクト"},
#   "戻り値": {"v": "Pythonの値"},
#   "エラー": {"TypeError": "対応しない型"}
# }
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# {
#   "責務": {"run_stage_a": "資産(FX・暗号資産)の全銘柄を回し、補正を全資産で1回だけ掛けて結果をJSONに書く(測定の実行口。ネットワークには出ない)"},
#   "処理": [
#     "資産が文字列なら1つの一覧として扱う",
#     "データベースを読み取り専用で開き、資産ごとに設定の取得元と銘柄を使う",
#     "データが無い銘柄は「データなし」と記録して飛ばす",
#     "銘柄ごとに run_symbol_cells でセルを集める(判定しない)",
#     "全資産・全銘柄のセルをまとめて family_decision(分母3,720)へ1回だけ渡す(事前登録: BHは全体で1回)",
#     "補正後のセルを資産・銘柄ごとに戻し、out_path があればJSONに書く"
#   ],
#   "引数": {
#     "db_path": "SQLite", "assets": "資産名の一覧(fx,crypto)。文字列なら1資産",
#     "symbols": "銘柄。資産名→銘柄の辞書、または1資産のときの銘柄列(省略で設定の全部)",
#     "out_path": "JSONの出力先(1つ)", "pred_dir": "予想の保存先フォルダ。Noneなら保存しない", "pred_format": "jsonlまたはcompact", "他": "run_symbolと同じ"
#   },
#   "戻り値": {"res": "assets(資産名→asset,period_start_ms,source,symbols),holdout_ms,params,family(全体の補正の要約)。1資産のときは asset,symbols も同じ内容で持つ"},
#   "副作用": {"ファイル": "out_path にJSONを書く"}
# }
def run_stage_a(
    db_path,
    assets: str | Iterable[str],
    symbols=None,
    frames: Iterable[str] = sa.FRAMES,
    reps: Iterable[str] = sa.REPS,
    groups: Iterable[str] = tuple(sa.FEATURE_GROUPS),
    min_bars: int = sa.MIN_BARS,
    min_train: int = 200,
    min_half: int = sa.MIN_HALF,
    method: str = "hac",
    boot: int = 2000,
    seed: int = 0,
    out_path=None,
    pred_dir=None,
    pred_format: str = "jsonl",
) -> dict:
    # 反復可能オブジェクトは先に1回だけ実体化する(イテレータの消費済みを防ぐ)。資産・銘柄は順序を保って重複を除く
    frames, reps, groups = tuple(frames), tuple(reps), tuple(groups)
    asset_list = list(dict.fromkeys([assets] if isinstance(assets, str) else assets))
    out: dict = {
        "holdout_ms": sa.HOLDOUT_MS,
        "params": {
            "frames": list(frames), "reps": list(reps), "groups": list(groups),
            "min_bars": min_bars, "min_train": min_train, "min_half": min_half,
            "method": method, "boot": boot, "seed": seed,
        },
        "assets": {},
    }  # fmt: skip
    all_cells: list[dict] = []
    with Store.read_only(Path(db_path)) as store:
        for asset in asset_list:
            cfg = asset_config(asset)
            if isinstance(symbols, dict):
                given = symbols.get(asset)
            else:
                given = symbols
            chosen = tuple(dict.fromkeys(given)) if given is not None else cfg["symbols"]
            block: dict = {
                "asset": asset,
                "period_start_ms": sa.period_start_ms(asset),
                "source": cfg["source"],
                "symbols": {},
            }
            out["assets"][asset] = block
            for symbol in chosen:
                series = load_series_for_stage_a(store, cfg["source"], symbol, asset)
                if series is None:
                    block["symbols"][symbol] = {
                        "status": "データなし", "reason": "期間内の1分足が無い",
                    }  # fmt: skip
                    continue
                res = run_symbol_cells(
                    series, asset, symbol, frames, reps, groups, min_bars, min_train, min_half,
                    method, boot, seed, pred_dir, pred_format,
                )  # fmt: skip
                all_cells.extend(res["cells"])
                block["symbols"][symbol] = res
    # 補正は全資産・全銘柄のセルをまとめて1回だけ(分母は登録の3,720)
    decision = sa.family_decision(all_cells, n_family=sa.N_FAMILY)
    pos = 0
    for block in out["assets"].values():
        for res in block["symbols"].values():
            if "cells" not in res:
                continue
            n = len(res["cells"])
            part = decision["cells"][pos : pos + n]
            pos += n
            res["cells"] = part
            res["family"] = {"cells": part, "n_family": decision["n_family"]}
    out["family"] = {k: v for k, v in decision.items() if k != "cells"}
    if len(asset_list) == 1:
        # 1資産の呼び方との互換(同じ内容への別名)
        only = out["assets"][asset_list[0]]
        out["asset"] = only["asset"]
        out["period_start_ms"] = only["period_start_ms"]
        out["source"] = only["source"]
        out["symbols"] = only["symbols"]
    if out_path is not None:
        path = Path(out_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(out, ensure_ascii=False, indent=1, default=_json_default), encoding="utf-8"
        )
    return out
