# {
#   "責務": {"trend_duration_run": "流れの長さと速さの予想(trend_duration.py)を実データで測り、基準(速さを見ない継続・全体の中央値)より当たるかを、事前登録の合否で判定する"},
#   "処理": [
#     "config/trend_duration.toml を読み、市場・足・銘柄・固定値・合否の定義を変えずに使う",
#     "FX・暗号資産は1時間足の終値(FXは買値と売値の中値)から、日足は UTC の日の最後の足の終値を作る。株は手元の日足の終値",
#     "end より前の価格だけを使う。同じ時刻に揃った銘柄だけを使う(inner)",
#     "trend_duration.evaluate で判断時点ごとに、予想と基準と実際の値を記録する",
#     "3指標（A 残りの長さ・基準は全体の中央値、B ペース継続、C 残りの長さ・基準は経過の長さ版）の差を、時間ブロックの再標本化(2,000回)で区間にする",
#     "区画(市場×足)×指標の数(3)で Bonferroni 補正し、区間の下限が0を超え件数が足りる時だけ合格とする"
#   ],
#   "補足": [
#     "設計: docs/features/trend-duration.md。条件の正本: config/trend_duration.toml（結果を見た後に変えない）",
#     "1時間足の入力は E:/program_files/soft/claude/tmp/fx_cache（data/fx_trader.sqlite3 の1分足から raw_cache.py が作ったキャッシュ。読み取りのみ）",
#     "株の日足は data/yahoo_aux.sqlite3 を読み取り専用で開く。書き込みはしない",
#     "実行: .venv/Scripts/python.exe scripts/research/trend_duration_run.py --market fx --timeframe h1 (1区画)、--all (全区画と判定)"
#   ]
# }
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.predict.trend_duration import TrendConfig, evaluate, summarize

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config" / "trend_duration.toml"
# data/ は作業コピーに無く（Git管理外）、本体の保存データを読み取り専用で使う
DATA = Path("E:/projects/fx_trader/data")
CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = REPO / "results" / "trend_duration" / "measure.json"


# {
#   "責務": {"load_config": "事前登録の設定ファイルを読む"},
#   "引数": {"path": "設定ファイルのパス"},
#   "戻り値": {"cfg": "設定の辞書"}
# }
def load_config(path: Path = CONFIG) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


# {
#   "責務": {"cut_before": "時刻の列を end より前に絞る。end 以降は読まない"},
#   "処理": ["index が end（この日を含まない）より前の行だけを残す"],
#   "引数": {"s": "時刻を index に持つ価格の Series", "end": "読む最後の日の次の日（YYYY-MM-DD、この日を含まない）"},
#   "戻り値": {"s": "end より前の Series"}
# }
def cut_before(s: pd.Series, end: str) -> pd.Series:
    return s[s.index < pd.Timestamp(end)]


# {
#   "責務": {"hourly_fxcm_mid": "FXの1時間足の中値の終値を、キャッシュの買値と売値から作る"},
#   "処理": [
#     "bid と ask の両方がある時刻だけを使い、終値の平均を中値にする",
#     "end より前だけを残す"
#   ],
#   "引数": {"symbol": "通貨ペア（例 USD_JPY）", "end": "読む最後の日の次の日", "cache": "キャッシュの場所"},
#   "戻り値": {"s": "UTC時刻を index にした中値の終値の Series"}
# }
def hourly_fxcm_mid(symbol: str, end: str, cache: Path = CACHE) -> pd.Series:
    b = np.load(cache / f"fxcm_{symbol}_bid_1h.npz")
    a = np.load(cache / f"fxcm_{symbol}_ask_1h.npz")
    sb = pd.Series(b["c"].astype(float), index=pd.to_datetime(b["t"], unit="ms"))
    sa = pd.Series(a["c"].astype(float), index=pd.to_datetime(a["t"], unit="ms"))
    both = sb.index.intersection(sa.index)
    mid = (sb.loc[both] + sa.loc[both]) / 2
    return cut_before(mid.sort_index(), end)


# {
#   "責務": {"hourly_gmo": "暗号資産の1時間足の約定の終値を、キャッシュから読む"},
#   "処理": ["gmo_crypto の trade の1時間足の終値を UTC 時刻の Series にし、end より前だけを残す"],
#   "引数": {"symbol": "銘柄（例 BTC_JPY）", "end": "読む最後の日の次の日", "cache": "キャッシュの場所"},
#   "戻り値": {"s": "UTC時刻を index にした終値の Series"}
# }
def hourly_gmo(symbol: str, end: str, cache: Path = CACHE) -> pd.Series:
    z = np.load(cache / f"gmo_crypto_{symbol}_trade_1h.npz")
    s = pd.Series(z["c"].astype(float), index=pd.to_datetime(z["t"], unit="ms"))
    return cut_before(s.sort_index(), end)


# {
#   "責務": {"to_daily": "1時間足の終値の Series を、UTC の日ごとの最後の終値にする"},
#   "処理": ["日付(UTC)でまとめ、各日の最後の足の終値を取る"],
#   "引数": {"hourly": "1時間足の終値の Series"},
#   "戻り値": {"daily": "日付を index にした終値の Series"}
# }
def to_daily(hourly: pd.Series) -> pd.Series:
    return hourly.groupby(hourly.index.floor("D")).last()


# {
#   "責務": {"yahoo_daily": "株の日足の終値を、手元の保存から読み取り専用で読む"},
#   "処理": [
#     "yahoo_aux.sqlite3 の日足の行を、開始時刻の昇順に読む（読み取り専用）",
#     "開始時刻の UTC の日付を index にし、end より前だけを残す"
#   ],
#   "引数": {"symbol": "銘柄", "start": "読み始めの日付", "end": "読む最後の日の次の日", "db": "保存先のパス"},
#   "戻り値": {"s": "日付を index にした終値の Series"}
# }
def yahoo_daily(
    symbol: str, start: str, end: str, db: Path = DATA / "yahoo_aux.sqlite3"
) -> pd.Series:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT start_ms, close FROM bars WHERE source='yahoo_1d' AND symbol=? "
            "AND timeframe='1m' AND price_type='trade' AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (symbol, _day_ms(start), _day_ms(end)),
        ).fetchall()
    finally:
        con.close()
    idx = pd.to_datetime(
        [dt.datetime.fromtimestamp(r[0] / 1000, dt.timezone.utc).date() for r in rows]
    )
    return pd.Series([float(r[1]) for r in rows], index=idx).groupby(level=0).last()


# {
#   "責務": {"_day_ms": "日付文字列(YYYY-MM-DD)をUTCのミリ秒にする"},
#   "引数": {"day": "日付文字列"},
#   "戻り値": {"ms": "UTC 0時のミリ秒"}
# }
def _day_ms(day: str) -> int:
    d = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


# {
#   "責務": {"align": "複数の銘柄の価格を、同じ時刻の行だけに揃えて行列にする（外側の結合はしない）"},
#   "処理": ["全銘柄の index の共通部分を取り、欠けや NaN の行を落とす"],
#   "引数": {"series": "銘柄ごとの価格の Series の列"},
#   "戻り値": {"index": "揃えた時刻", "closes": "銘柄ごとの価格の配列（同じ長さ）"}
# }
def align(series: list[pd.Series]):
    common = series[0].index
    for s in series[1:]:
        common = common.intersection(s.index)
    frame = pd.concat([s.loc[common] for s in series], axis=1).dropna()
    return frame.index, [frame.iloc[:, k].to_numpy(dtype=float) for k in range(frame.shape[1])]


# {
#   "責務": {"config_for": "足ごとの固定値を trend_duration の TrendConfig にする"},
#   "引数": {"tf": "足の設定（辞書）"},
#   "戻り値": {"cfg": "TrendConfig"}
# }
def config_for(tf: dict) -> TrendConfig:
    return TrendConfig(
        lag=tf["lag"],
        scale_window=tf["scale_window"],
        horizon=tf["horizon"],
        rho=tf["rho"],
        band=tf["band"],
        min_ref=tf["min_ref"],
        cap=tf["cap"],
    )


# {
#   "責務": {"block_interval": "時間ブロックの再標本化で、差の平均の百分位区間を求める"},
#   "処理": [
#     "各ブロックの差の合計と件数を集める",
#     "ブロックを重複ありで選ぶ再標本を n 回作り、各回の平均を求める",
#     "両側 alpha の百分位区間の下限と上限を取る"
#   ],
#   "引数": {"diff": "各判断の差", "block": "各判断のブロック番号", "n": "再標本の回数", "seed": "乱数の種", "alpha": "両側の有意水準"},
#   "戻り値": {"mean": "点推定", "lower": "区間の下限", "upper": "区間の上限"}
# }
def block_interval(diff: np.ndarray, block: np.ndarray, n: int, seed: int, alpha: float) -> dict:
    if diff.size == 0:
        return {"mean": float("nan"), "lower": float("nan"), "upper": float("nan")}
    ids, inv = np.unique(block, return_inverse=True)
    sums = np.bincount(inv, weights=diff, minlength=ids.size)
    cnts = np.bincount(inv, minlength=ids.size).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, ids.size, size=(n, ids.size))
    boot = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(diff.mean()), "lower": float(lo), "upper": float(hi)}


# {
#   "責務": {"verdict": "1区画の2指標について、事前登録の合否（区間の下限が0を超え件数が足りる）を付ける"},
#   "処理": [
#     "件数（残りの長さの標本・時間ブロック）が足りなければ「件数不足」にし、合否は付けない",
#     "足りれば、区間の下限が0を超える時だけ「合格」、それ以外は「不合格」とする"
#   ],
#   "引数": {"stat": "block_interval の結果", "n": "標本数", "blocks": "時間ブロック数", "min_n": "必要な標本数", "min_blocks": "必要なブロック数"},
#   "戻り値": {"status": "合格・不合格・件数不足"}
# }
def verdict(stat: dict, n: int, blocks: int, min_n: int, min_blocks: int) -> str:
    if n < min_n or blocks < min_blocks:
        return "件数不足"
    return "合格" if stat["lower"] > 0 else "不合格"


# {
#   "責務": {"measure_cell": "1区画（市場×足）の予想と基準を測り、3指標の差の区間と判定を返す"},
#   "処理": [
#     "価格を揃え、evaluate で判断時点ごとの記録を作る",
#     "残りの長さは基準の誤差−予想の誤差、ペースは基準のBrier−予想のBrierを判断ごとに作る",
#     "ブロック番号は足の位置を block_bars で割った値、区間と判定は Bonferroni（K）",
#     "前半と後半の点推定も記録する（合否には使わない）"
#   ],
#   "引数": {"closes": "銘柄ごとの価格の配列", "cfg": "TrendConfig", "step": "判断の間隔", "block_bars": "ブロックの本数", "k": "多重性の数（指標の総数）", "boot": "bootstrap の設定"},
#   "戻り値": {"cell": "件数・区間・判定・件数の内訳を持つ辞書"}
# }
def measure_cell(closes, cfg: TrendConfig, step: int, block_bars: int, k: int, boot: dict) -> dict:
    recs = evaluate(closes, cfg, step=step)
    rem = [
        r
        for r in recs
        if np.isfinite(r["real_rem"]) and np.isfinite(r["pred_rem"]) and np.isfinite(r["base_rem"])
    ]
    hold = [r for r in recs if np.isfinite(r["pred_hold"]) and np.isfinite(r["base_hold"])]
    alpha = boot["alpha"] / k  # Bonferroni: 両側 alpha/K
    d_rem = np.array(
        [abs(r["base_rem"] - r["real_rem"]) - abs(r["pred_rem"] - r["real_rem"]) for r in rem]
    )
    b_rem = np.array([r["t"] // block_bars for r in rem], dtype=int)
    # 指標C: 経過の長さ版の基準。基準が無い点（経過以上の完了した流れが無い）は除く
    rem_age = [r for r in rem if np.isfinite(r["base_rem_age"])]
    d_age = np.array(
        [
            abs(r["base_rem_age"] - r["real_rem"]) - abs(r["pred_rem"] - r["real_rem"])
            for r in rem_age
        ]
    )
    b_age = np.array([r["t"] // block_bars for r in rem_age], dtype=int)
    d_hold = np.array(
        [
            (r["base_hold"] - r["real_hold"]) ** 2 - (r["pred_hold"] - r["real_hold"]) ** 2
            for r in hold
        ]
    )
    b_hold = np.array([r["t"] // block_bars for r in hold], dtype=int)
    st_rem = block_interval(d_rem, b_rem, boot["n"], boot["seed"], alpha)
    st_age = block_interval(d_age, b_age, boot["n"], boot["seed"], alpha)
    st_hold = block_interval(d_hold, b_hold, boot["n"], boot["seed"], alpha)
    n_blocks_rem = int(np.unique(b_rem).size)
    n_blocks_age = int(np.unique(b_age).size)
    n_blocks_hold = int(np.unique(b_hold).size)
    return {
        "summary": summarize(recs),
        "records": len(recs),
        "rem": {
            "diff_mae": st_rem,
            "n": len(rem),
            "blocks": n_blocks_rem,
            "verdict": verdict(st_rem, len(rem), n_blocks_rem, boot["min_n"], boot["min_blocks"]),
        },
        "rem_age": {
            "diff_mae": st_age,
            "n": len(rem_age),
            "blocks": n_blocks_age,
            "verdict": verdict(
                st_age, len(rem_age), n_blocks_age, boot["min_n"], boot["min_blocks"]
            ),
        },
        "hold": {
            "diff_brier": st_hold,
            "n": len(hold),
            "blocks": n_blocks_hold,
            "verdict": verdict(
                st_hold, len(hold), n_blocks_hold, boot["min_n"], boot["min_blocks"]
            ),
        },
    }


# {
#   "責務": {"bootstrap_settings": "設定から bootstrap と判定の固定値を取り出す"},
#   "引数": {"conf": "設定の辞書", "k": "多重性の数"},
#   "戻り値": {"boot": "n・seed・alpha・min_n・min_blocks を持つ辞書"}
# }
def bootstrap_settings(conf: dict, k: int) -> dict:
    return {
        "n": conf["bootstrap_n"],
        "seed": conf["bootstrap_seed"],
        "alpha": conf["alpha"],
        "min_n": conf["min_n"],
        "min_blocks": conf["min_blocks"],
        "k": k,
    }


# {
#   "責務": {"load_market": "市場の銘柄の価格を、足ごとに揃った配列にする"},
#   "処理": [
#     "FX・暗号資産は1時間足を読み、日足が要る時は to_daily で作る",
#     "株は日足を読む",
#     "end より前だけを使う"
#   ],
#   "引数": {"market": "市場の設定", "name": "市場名", "tf_name": "h1 または d1", "end": "読む最後の日の次の日"},
#   "戻り値": {"index": "揃えた時刻", "closes": "銘柄ごとの価格の配列"}
# }
def load_market(market: dict, name: str, tf_name: str, end: str):
    start = market["start"]
    series = []
    for sym in market["symbols"]:
        if name == "fx":
            h = hourly_fxcm_mid(sym, end)
        elif name == "crypto":
            h = hourly_gmo(sym, end)
        else:
            series.append(yahoo_daily(sym, start, end))
            continue
        series.append(h if tf_name == "h1" else to_daily(h))
    return align(series)


# {
#   "責務": {"run_all": "設定の全区画を測り、Bonferroniの K を区画数×指標数（設定の indicators）で決めて判定する"},
#   "処理": [
#     "市場と足の組（区画）を設定から作り、K = 区画数 × 2指標 とする",
#     "区画ごとに価格を揃えて measure_cell を呼ぶ（K = 区画数 × indicators = 3）",
#     "結果を JSON に書く（件数と判定を含む）"
#   ],
#   "引数": {"conf": "設定の辞書", "only": "市場名と足（例 fx:h1）。空なら全部"},
#   "戻り値": {"results": "区画名→結果の辞書"}
# }
def run_all(conf: dict, only: str | None = None) -> dict:
    cells = []
    for name, market in conf["markets"].items():
        for tf_name in market["timeframes"]:
            if only and only != f"{name}:{tf_name}":
                continue
            cells.append((name, tf_name, market))
    k = int(conf["indicators"]) * len(cells)
    boot = bootstrap_settings(conf, k)
    results = {}
    for name, tf_name, market in cells:
        index, closes = load_market(market, name, tf_name, conf["end"])
        cfg_tf = conf["timeframes"][tf_name]
        cell = measure_cell(
            closes, config_for(cfg_tf), cfg_tf["step"], cfg_tf["block_bars"], k, boot
        )
        cell["bars"] = len(index)
        cell["symbols"] = len(closes)
        cell["first"] = str(index[0]) if len(index) else None
        cell["last"] = str(index[-1]) if len(index) else None
        results[f"{name}:{tf_name}"] = cell
    return {
        "version": conf["version"],
        "registered": conf["registered"],
        "end": conf["end"],
        "k": k,
        "cells": results,
    }


# {
#   "責務": {"main": "コマンドラインから設定を読み、区画を測って結果を JSON に書く"},
#   "処理": ["--only で1区画だけ、--all で全区画を測る", "結果を results/trend_duration/measure.json に書く（--out で変更可）"],
#   "引数": {"argv": "コマンドライン引数（省略時は sys.argv）"},
#   "戻り値": {"code": "終了コード（0は成功）"}
# }
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", default=None, help="市場:足（例 fx:h1）")
    p.add_argument("--all", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args(argv)
    if not args.all and not args.only:
        p.error("--all か --only を指定してください")
    conf = load_config(args.config)
    result = run_all(conf, None if args.all else args.only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: v["rem"]["verdict"] + "/" + v["hold"]["verdict"]
                for k, v in result["cells"].items()
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
