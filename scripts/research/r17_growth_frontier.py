"""R17: 稼ぎの天井を、優位・推定誤差・倍率の上限・容量(建玉の滑り)・税・固定費に分けて測る。

既存の日ごとの損益(先行遅行の10銘柄拡大の12組、条件規則2、MXN円キャリー)を読み、
元手10万円の1年後の分布を、定常ブートストラップで出す。新しい探索はしない。
結果は results/analysis/r17_growth_frontier.json に保存する。
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fx_trader.analysis.inference_overfit import (  # noqa: E402
    hac_tstat,
    stationary_bootstrap_indices,
)

CAPITAL_JPY = 100_000
# 目標: 10万円 → 110万円(1年で11倍)。必要な対数の年成長率。
GOAL_LOG = math.log(11.0)
# 先行遅行の測定が最初から引いている往復の滑り(bp)
BASE_SLIP_BP = 1.0


# {"責務": "建玉の大きさごとの往復の滑り(bp)を、容量の測定から読む",
#  "処理": ["容量の結果の6銘柄をまとめた滑りの行を取り出す"],
#  "引数": {"kind": "median または mean"},
#  "戻り値": "(建玉の格子の円, 滑りのbp)の組"}
def load_slip(kind: str) -> tuple[np.ndarray, np.ndarray]:
    d = json.loads((ROOT / "results/sizing/capacity_curve.json").read_text(encoding="utf-8"))
    row = d["compound"][f"move:{kind}:gross"]["slip_row"]
    return np.asarray(d["grid_jpy"], float), np.asarray(row, float)


# {"責務": "日次系列の素の強さ(平均・散らばり・シャープ・HACのt値・ケリー)をまとめる",
#  "処理": ["平均と標準偏差", "HACのt値と標準誤差", "ケリーの倍率とその95%区間", "確認に要る年数"],
#  "引数": {"r": "日次リターン(倍率1、元手比)", "dpy": "1年の日数"},
#  "戻り値": "集計の辞書"}
def summarize(r: np.ndarray, dpy: float) -> dict:
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    t = hac_tstat(r)["t"]
    se = abs(mu / t) if t else sd / math.sqrt(len(r))
    sr = mu / sd * math.sqrt(dpy)
    return {
        "日数": int(len(r)),
        "日の平均bp": mu * 1e4,
        "日の標準偏差bp": sd * 1e4,
        "年率シャープ": sr,
        "HACのt値": t,
        "平均の標準誤差bp": se * 1e4,
        "最悪日%": float(r.min()) * 100,
        "ケリーの倍率": mu / sd**2,
        "ケリーの95%区間": [(mu - 1.96 * se) / sd**2, (mu + 1.96 * se) / sd**2],
        "t=2に要る年数": (2.0 / sr) ** 2 if sr > 0 else None,
    }


# {"責務": "元手10万円の1年後の分布を、推定誤差と建玉の滑りを含めて出す",
#  "処理": ["定常ブートストラップで1年分の日を引く", "経路ごとに平均の推定誤差を足す", "毎日の建玉から追加の滑りを引いて複利で積む", "分位点と確率を数える"],
#  "引数": {"r": "日次リターン(倍率1)", "trades": "日ごとの取引数(無ければNone)", "dpy": "1年の日数", "lev": "倍率", "slip": "(格子, 滑り)の組。Noneなら容量なし", "mean_scale": "優位の残る割合", "se_scale": "推定誤差を足す大きさ(0で足さない)", "n": "経路の数", "seed": "乱数の種"},
#  "戻り値": "分布の要約の辞書"}
def year_distribution(
    r, trades, dpy, lev, slip=None, mean_scale=1.0, se_scale=1.0, n=10000, seed=1
) -> dict:
    horizon = int(round(dpy))
    rng = np.random.default_rng(seed)
    chunks = math.ceil(horizon / len(r))
    idx = np.concatenate(
        [stationary_bootstrap_indices(len(r), 10.0, n, rng) for _ in range(chunks)], axis=1
    )[:, :horizon]
    s = summarize(r, dpy)
    mu, se = float(r.mean()), s["平均の標準誤差bp"] * 1e-4
    shift = (mean_scale - 1.0) * mu + se_scale * se * rng.standard_normal(n)
    equity = np.ones(n)
    peak = np.ones(n)
    low = np.ones(n)
    max_dd = np.zeros(n)
    for day in range(horizon):
        j = idx[:, day]
        ret = r[j] + shift
        if slip is not None:
            notional = equity * CAPITAL_JPY * lev
            extra = np.interp(np.log(np.maximum(notional, 1.0)), np.log(slip[0]), slip[1])
            ret = ret - trades[j] * np.maximum(extra - BASE_SLIP_BP, 0.0) * 1e-4
        equity = equity * np.maximum(1.0 + lev * ret, 0.0)
        peak = np.maximum(peak, equity)
        low = np.minimum(low, equity)
        max_dd = np.maximum(max_dd, 1.0 - equity / peak)
    q = np.quantile(equity, [0.05, 0.5, 0.95]) * CAPITAL_JPY
    return {
        "倍率": lev,
        "1年後の円_5%点": float(q[0]),
        "1年後の円_中央": float(q[1]),
        "1年後の円_95%点": float(q[2]),
        "元本割れの確率": float(np.mean(equity < 1.0)),
        "途中で半分を割る確率": float(np.mean(low < 0.5)),
        "11倍到達の確率": float(np.mean(equity >= 11.0)),
        "最大の落ち込みの中央": float(np.median(max_dd)),
    }


# {"責務": "倍率の上限の下で、流れを足すと年の対数成長がどう変わるかを2通りで返す",
#  "処理": ["資金を分ける場合は平均はそのままで分散だけ1/n", "時間が重ならず資金を使い回せる場合は成長がn倍", "目標に要る本数を出す"],
#  "引数": {"r": "1本の日次リターン(倍率1)", "lev": "倍率の上限", "dpy": "1年の日数"},
#  "戻り値": "本数ごとの辞書"}
def breadth_under_cap(r: np.ndarray, lev: float, dpy: float) -> dict:
    mu, var = float(r.mean()), float(r.var(ddof=1))
    one = (lev * mu - lev**2 * var / 2) * dpy
    rows = {
        f"{n}本": {
            "資金を分ける_1年の倍数": math.exp((lev * mu - lev**2 * var / (2 * n)) * dpy),
            "時間が重ならない_1年の倍数": math.exp(n * one),
        }
        for n in (1, 2, 4, 8)
    }
    ceiling = math.exp(lev * mu * dpy)
    return {
        "倍率": lev,
        "分ける場合の上限の倍数": ceiling,
        "分ける場合に11倍へ届くか": ceiling >= 11.0,
        "重ならない場合に要る本数": math.ceil(GOAL_LOG / one) if one > 0 else None,
        "本数別": rows,
    }


# {"責務": "年の固定費を利益でまかなうのに要る元手を返す",
#  "処理": ["固定費を年の利益率で割る"],
#  "引数": {"multiple": "1年の倍数", "fixed_jpy": "年の固定費(円)"},
#  "戻り値": "要る元手(円)。利益が無ければNone"}
def breakeven_capital(multiple: float, fixed_jpy: float):
    return fixed_jpy / (multiple - 1.0) if multiple > 1.0 else None


# {"責務": "分析の対象の日次系列を集める",
#  "処理": ["10銘柄拡大の3組×4設定を全部読む", "条件規則2の保有60秒と180秒を読み、取引数は取引日に均等に置く", "MXN円キャリーを読み、暦の長さから1年の日数を出す"],
#  "引数": [],
#  "戻り値": "名前ごとの(日次リターン, 取引数, 1年の日数, 選び方の注意)"}
def load_streams() -> dict:
    out = {}
    xl = json.loads((ROOT / "results/flows/xlag_multi_symbol.json").read_text(encoding="utf-8"))
    notes = {
        "all10": "銘柄は選んでいない",
        "original3": "閾値24bpを同じ年の3銘柄の結果を見て選んだ",
        "kept": "同じ334日で平均が正の銘柄だけを残した(標本内の選択)",
    }
    for group, note in notes.items():
        for cfg, v in xl["daily_main"][group].items():
            out[f"拡大_{group}_{cfg}"] = (
                np.asarray(v["yen_per_day"], float) / CAPITAL_JPY,
                np.asarray(v["trades_per_day"], float),
                365.0,
                note,
            )
    ev = json.loads((ROOT / "results/flows/xlag_ev_hold.json").read_text(encoding="utf-8"))
    for name, v in ev["versions"].items():
        if name.startswith(("条件規則2(保有60秒)", "条件規則2(保有180秒)")):
            r = np.asarray(v["daily_lev1_bp"], float) * 1e-4
            active = r != 0
            trades = np.where(active, v["lev1"]["trades"] / active.sum(), 0.0)
            out[name] = (r, trades, 365.0, "規則と保有を結果を見て選んだ。取引数は均等割りの近似")
    rows = list(csv.DictReader((ROOT / "results/fx_em_carry/daily.csv").open(encoding="utf-8")))
    first = dt.date.fromisoformat(rows[0]["day"])
    last = dt.date.fromisoformat(rows[-1]["day"])
    dpy = len(rows) / ((last - first).days / 365.25)
    r = np.asarray([float(x["MXN:filtered"]) for x in rows])
    out["キャリー_MXN(VIX見送り)"] = (r, None, dpy, "容量の滑りは対象外")
    return out


# {"責務": "全部の系列を測って保存し、要点を表示する",
#  "処理": ["系列を読む", "素の強さと分布を出す", "倍率の上限の下の本数と固定費の分岐を出す", "保存して表示する"],
#  "引数": [],
#  "戻り値": []}
def main() -> None:
    slips = {"容量なし": None, "容量_中央値": load_slip("median"), "容量_平均": load_slip("mean")}
    out = {"目標の対数成長": GOAL_LOG, "目標に要る年率シャープ_倍率無制限": math.sqrt(2 * GOAL_LOG)}
    out["系列"] = {}
    for name, (r, trades, dpy, note) in load_streams().items():
        item = {"選び方の注意": note, "1年の日数": dpy, "強さ": summarize(r, dpy)}
        dist = {}
        for label, slip in slips.items():
            if slip is not None and trades is None:
                continue
            for lev in (1.0, 2.0):
                dist[f"{label}|{lev:g}倍"] = year_distribution(r, trades, dpy, lev, slip)
        if trades is not None:
            item["取引数/日"] = float(trades.mean())
            item["1取引の費用後bp"] = float(r.sum() / trades.sum() * 1e4)
            for lev in (1.0, 2.0):
                dist[f"容量_中央値_優位半分|{lev:g}倍"] = year_distribution(
                    r, trades, dpy, lev, slips["容量_中央値"], mean_scale=0.5
                )
        item["分布"] = dist
        item["倍率2の上限の下の本数"] = breadth_under_cap(r, 2.0, dpy)
        out["系列"][name] = item
    out["固定費の分岐の元手円"] = {
        name: {
            key: breakeven_capital(d["1年後の円_中央"] / CAPITAL_JPY, 49_000)
            for key, d in item["分布"].items()
        }
        for name, item in out["系列"].items()
    }
    dst = ROOT / "results/analysis/r17_growth_frontier.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, item in out["系列"].items():
        s = item["強さ"]
        print(
            f"## {name} SR={s['年率シャープ']:.2f} t={s['HACのt値']:.2f} "
            f"K={s['ケリーの倍率']:.1f} {[round(x, 1) for x in s['ケリーの95%区間']]} "
            f"worst={s['最悪日%']:.1f}% n/日={item.get('取引数/日', 0):.2f} "
            f"bp/件={item.get('1取引の費用後bp', 0):.2f}"
        )
        for key, d in item["分布"].items():
            print(
                f"  {key}: {d['1年後の円_5%点']:.0f} / {d['1年後の円_中央']:.0f} / "
                f"{d['1年後の円_95%点']:.0f} 割れ={d['元本割れの確率']:.2f} "
                f"半減={d['途中で半分を割る確率']:.2f} 11倍={d['11倍到達の確率']:.3f} "
                f"DD={d['最大の落ち込みの中央']:.2f}"
            )
        b = item["倍率2の上限の下の本数"]
        print(
            f"  分ける上限={b['分ける場合の上限の倍数']:.2f} 重ならない本数={b['重ならない場合に要る本数']}"
        )


if __name__ == "__main__":
    main()
