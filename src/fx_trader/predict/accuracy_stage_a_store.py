"""段階Aの予想の保存と、予想の精度の表。取引の損益は持たない。

設計: docs/features/stage-a-trader.md
1組(銘柄・足・持ち方・特徴の群)ごとに、予想を1行ずつJSONLへ書く。
取引器(fx_trader.trading.stage_a_trader)は、この行から決まった項目だけを読む。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# 取引器が読んでよい項目。答えの区分(y)・当たり(hit)・答えの確率(p_true)は含めない
TRADER_FIELDS = (
    "t_decide", "t_exit", "c0", "c1", "hi1", "lo1", "o1", "n1", "exp1", "ret", "pred_dir", "p_pred",
    "asset", "symbol", "frame", "rep", "group",
)  # fmt: skip


# {
#   "責務": {"prediction_path": "1組の予想の保存先ファイルのパスを返す"},
#   "処理": ["資産・銘柄・足・持ち方・群を _ でつないだ名前に .jsonl を付ける"],
#   "引数": {"pred_dir": "保存先フォルダ", "key": "asset,symbol,frame,rep,group"},
#   "戻り値": {"path": "JSONLのパス"}
# }
def prediction_path(pred_dir, key: dict) -> Path:
    name = "_".join(str(key[k]) for k in ("asset", "symbol", "frame", "rep", "group"))
    return Path(pred_dir) / f"{name}.jsonl"


# {
#   "責務": {"_num": "numpyの値をJSONにできる値にする(NaNはNone)"},
#   "処理": ["floatにしてNaNならNoneを返す"],
#   "引数": {"v": "数値"},
#   "戻り値": {"v": "floatまたはNone"}
# }
def _num(v):
    f = float(v)
    return None if math.isnan(f) else f


# {
#   "責務": {"save_prediction_rows": "評価結果から、予想を1行ずつJSONLに保存する"},
#   "処理": [
#     "行iは足iの終わりの時刻に判断し、足i+1の終わりに決済する",
#     "判断時の終値c0、次の足の始値o1(建値)・観測した分の本数n1・期待の本数exp1、決済時の終値c1、足i+1の高値hi1・安値lo1、実際の対数の変化retを持つ",
#     "予想は向きpred_dirと、予想した区分の確率p_pred(値の予想ではNone。予想した変化pred_ret)",
#     "精度の表のために区分の予想pred・答えy・答えの確率p_trueも持つ(取引器は読まない)"
#   ],
#   "引数": {"pred_dir": "保存先フォルダ", "key": "asset,symbol,frame,rep,group", "res": "evaluate_class/evaluate_levelの結果", "bars": "frame_barsの結果"},
#   "戻り値": {"n": "書いた行数"},
#   "副作用": {"ファイル": "pred_dir の下にJSONLを書く(上書き)"}
# }
def save_prediction_rows(pred_dir, key: dict, res: dict, bars: dict) -> int:
    rows = np.asarray(res["rows"], dtype=np.int64)
    path = prediction_path(pred_dir, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_class = "p_pred" in res
    with path.open("w", encoding="utf-8") as f:
        for j, i in enumerate(rows):
            row = {
                **{k: key[k] for k in ("asset", "symbol", "frame", "rep", "group")},
                "t_decide": int(bars["t_end"][i]),
                "t_exit": int(bars["t_end"][i + 1]),
                "c0": float(bars["c"][i]),
                "c1": float(bars["c"][i + 1]),
                "hi1": float(bars["h"][i + 1]),
                "lo1": float(bars["l"][i + 1]),
                "o1": float(bars["o"][i + 1]),
                "n1": int(bars["n"][i + 1]),
                "exp1": int(bars["exp"][i + 1]),
                "ret": _num(res["ret"][j]),
                "pred_dir": int(res["pred_dir"][j]),
                "hit": _num(res["hit"][j]),
            }
            if is_class:
                row.update(
                    p_pred=_num(res["p_pred"][j]), pred=int(res["pred"][j]), y=int(res["y"][j]),
                    p_true=_num(res["p_true"][j]),
                )  # fmt: skip
            else:
                row.update(p_pred=None, pred_ret=_num(res["pred_ret"][j]))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return int(len(rows))


# {
#   "責務": {"read_prediction_rows": "保存した予想のJSONLを読む"},
#   "処理": ["1行ずつJSONとして読み、空行は飛ばす"],
#   "引数": {"path": "JSONLのパス"},
#   "戻り値": {"rows": "辞書の並び"}
# }
def read_prediction_rows(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# {
#   "責務": {"accuracy_table": "予想の精度の表を作る(円の項目は持たない)"},
#   "処理": ["銘柄・足・持ち方・群ごとに件数・当たり割合・対数損失(区分の予想のみ)を出す"],
#   "引数": {"rows": "read_prediction_rowsの結果"},
#   "戻り値": {"table": "辞書の並び(asset,symbol,frame,rep,group,n,hit_rate,logloss)"}
# }
def accuracy_table(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(
            tuple(r[k] for k in ("asset", "symbol", "frame", "rep", "group")), []
        ).append(r)
    out = []
    for k, rs in sorted(groups.items()):
        pt = [r["p_true"] for r in rs if r.get("p_true") is not None]
        out.append(
            {
                "asset": k[0], "symbol": k[1], "frame": k[2], "rep": k[3], "group": k[4],
                "n": len(rs),
                "hit_rate": float(np.mean([r["hit"] for r in rs])),
                "logloss": float(-np.mean(np.log(np.clip(pt, 1e-15, 1.0)))) if pt else None,
            }
        )  # fmt: skip
    return out


# {
#   "責務": {"save_compact_predictions": "評価結果を、1組1ファイルのコンパクトな配列(npz)で保存する"},
#   "処理": [
#     "判断の時刻t(int64, ms)・予想した区分の確率p(float32, 値の予想はNaN)・向きd(int8)・実際の対数の変化r(float32)を並べる",
#     "圧縮せず書く(1行あたり約17バイト)"
#   ],
#   "引数": {"pred_dir": "保存先フォルダ", "key": "asset,symbol,frame,rep,group", "res": "evaluate_class/evaluate_levelの結果", "bars": "frame_barsの結果"},
#   "戻り値": {"n": "書いた行数"},
#   "副作用": {"ファイル": "pred_dir の下に <組の名前>.npz を書く(上書き)"},
#   "補足": "価格(c0,o1,c1,hi1,lo1)は持たない。取引器へ渡す時は時刻tで1分足から結合する"
# }
def save_compact_predictions(pred_dir, key: dict, res: dict, bars: dict) -> int:
    rows = np.asarray(res["rows"], dtype=np.int64)
    path = Path(pred_dir) / f"{prediction_path(pred_dir, key).stem}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    p = (
        np.asarray(res["p_pred"], dtype=np.float32)
        if "p_pred" in res
        else np.full(n, np.nan, np.float32)
    )
    with path.open("wb") as f:
        np.savez(
            f,
            t=np.asarray(bars["t_end"])[rows].astype(np.int64),
            p=p,
            d=np.asarray(res["pred_dir"]).astype(np.int8),
            r=np.asarray(res["ret"]).astype(np.float32),
        )  # fmt: skip
    return int(n)


# {
#   "責務": {"compact_report": "コンパクト保存のフォルダの総バイト数と、組ごとの行数を数える"},
#   "処理": ["*.npz を1つずつ開いて行数を数え、ファイルの大きさを足す"],
#   "引数": {"pred_dir": "保存先フォルダ"},
#   "戻り値": {"report": "total_bytes(総バイト数)、rows(組の名前→行数)"}
# }
def compact_report(pred_dir) -> dict:
    total, rows = 0, {}
    for f in sorted(Path(pred_dir).glob("*.npz")):
        total += f.stat().st_size
        with np.load(f) as z:
            rows[f.stem] = int(len(z["t"]))
    return {"total_bytes": total, "rows": rows}


# {
#   "責務": {"join_compact_with_bars": "コンパクト保存の予想を足の価格と時刻で結合し、取引器が読む行にする"},
#   "処理": [
#     "判断の時刻tが足の終わりt_endと一致する足iを探し、無い行は捨てて数える",
#     "足i+1が無い行は捨てて数える。足i+1の時刻が足iの時刻+足の長さと一致しない行(週末・欠けた足をまたぐ行)は取引を作らず、n_gap_skippedに数える",
#     "判断時の終値c0は足i、次の足の始値o1・観測本数n1・期待本数exp1・決済の終値c1・高値hi1・安値lo1・決済の時刻は足i+1(直後の足)だけから取る",
#     "足i+2以降は使わない。暦の足(未対応)は足の長さが決まらないため、例外で止める"
#   ],
#   "引数": {"arrays": "load_compactの結果(t,p,d,r)", "bars": "frame_barsの結果", "key": "asset,symbol,frame,rep,group"},
#   "戻り値": {"rows": "取引器の行(TRADER_FIELDSの項目)", "n_dropped": "結合できず捨てた行数(足が無い、足i+1が無い)", "n_gap_skipped": "足i+1が直後でなく取引を作らなかった行数"},
#   "エラー": {"ValueError": "keyのframeが暦の足、または未知の足の時"}
# }
def join_compact_with_bars(arrays: dict, bars: dict, key: dict) -> tuple[list[dict], int, int]:
    # 足の長さは足の表(分で区切る足)から取る。循環importを避けるため関数の中で読む
    from fx_trader.predict.accuracy_stage_a_data import CALENDAR_FRAMES, MINUTE_FRAMES, MINUTE_MS

    frame = key["frame"]
    if frame in CALENDAR_FRAMES or frame not in MINUTE_FRAMES:
        raise ValueError(f"直後の判定ができない足です(暦の足は未対応): {frame}")
    step = MINUTE_FRAMES[frame][0] * MINUTE_MS  # 足の長さ(ms)。直後の足は時刻がこの分だけ後
    t_end = np.asarray(bars["t_end"])
    idx = np.searchsorted(t_end, arrays["t"])
    rows, dropped, gap_skipped = [], 0, 0
    for j, i in enumerate(idx):
        if i + 1 >= len(t_end) or t_end[i] != arrays["t"][j]:
            dropped += 1
            continue
        if int(t_end[i + 1]) - int(t_end[i]) != step:
            gap_skipped += 1  # 週末や欠けた足をまたぐ。次の足の値動きを使わない
            continue
        p = float(arrays["p"][j])
        rows.append(
            {
                **{k: key[k] for k in ("asset", "symbol", "frame", "rep", "group")},
                "t_decide": int(t_end[i]), "t_exit": int(t_end[i + 1]),
                "c0": float(bars["c"][i]), "c1": float(bars["c"][i + 1]),
                "hi1": float(bars["h"][i + 1]), "lo1": float(bars["l"][i + 1]),
                "o1": float(bars["o"][i + 1]), "n1": int(bars["n"][i + 1]), "exp1": int(bars["exp"][i + 1]),
                "ret": float(arrays["r"][j]), "pred_dir": int(arrays["d"][j]),
                "p_pred": None if math.isnan(p) else p,
            }
        )  # fmt: skip
    return rows, dropped, gap_skipped


# {
#   "責務": {"load_compact": "コンパクト保存の1ファイルを読み、配列の辞書で返す"},
#   "処理": ["npzを開いて t,p,d,r を配列にして返す"],
#   "引数": {"path": "npzのパス"},
#   "戻り値": {"arrays": "t,p,d,r"}
# }
def load_compact(path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in ("t", "p", "d", "r")}
