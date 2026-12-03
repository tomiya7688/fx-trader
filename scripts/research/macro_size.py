# {
#   "責務": {"macro_size": "予想した翌日の値幅(外部要因あり・なし)で建玉の大きさを変えた版が、一定の大きさの版より、リスクあたりの費用後損益を改善するかを98信号(保有1日、19時の足まで決済)で測る"},
#   "補足": [
#     "事前の仮説(結果を見る前に固定): 逆比例(荒い日は小さく)=リスク均等化でシャープが上がる。比例(荒い日は大きく)=値幅が大きい日に優位が増える信号だけで効く。どちらも平均の建玉は1にそろえる(拡大窓の平均で割る)",
#     "費用は建玉に比例して払う。予想は日dの終値で作り、翌日に使う。平均の建玉をそろえるので、損益の平均の差は荒さとの相関の分だけになる",
#     "判定は、期間(発見・確認・直近)ごとの日の損益の平均・標準偏差・シャープ。3期間とも一定の大きさより改善した信号の数と、中央の変化を出す",
#     "使い方: .venv/Scripts/python.exe scripts/research/macro_size.py --group fx。結果 results/layers/macro_size_{group}.json"
#   ]
# }
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from catalog_run import load_daily, signals
from macro_factory import make_targets, own_state, price_state, transforms
from macro_gate import EXT, MKT, OWN, walk_pred
from macro_map import SPLIT, load_external

OUT = Path(__file__).resolve().parents[2] / "results" / "layers"
# 19時の足までで決済する版の、銘柄ごとの一定の費用(bp)
FLAT = {"USD_JPY": 0.31, "EUR_JPY": 0.27, "GBP_JPY": 0.42, "AUD_JPY": 0.62, "EUR_USD": 0.44}


# {
#   "責務": {"scale": "予想から建玉の大きさを作る。平均が1になるよう拡大窓の平均で割り、0.25〜4に切る"},
#   "引数": {"P": "予想(日x銘柄)", "sign": "-1=逆比例、+1=比例"},
#   "戻り値": {"S": "建玉の大きさ(日x銘柄)。前日までの値で決まる"}
# }
def scale(P: pd.DataFrame, sign: int) -> pd.DataFrame:
    raw = np.exp(sign * P)
    S = raw / raw.expanding(min_periods=300).mean()
    return S.clip(0.25, 4.0)


def stats(day: pd.Series) -> dict | None:
    day = day.dropna()
    if len(day) < 100:
        return None
    sd = float(day.std())
    return {"mean": float(day.mean()), "sd": sd, "sharpe": float(day.mean() / sd * np.sqrt(250))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="fx")
    g = ap.parse_args().group
    split = {k: (pd.Timestamp(a), pd.Timestamp(b)) for k, (a, b) in SPLIT[g].items()}
    o, h, lo, c, _ = load_daily(g, 19)
    wide, _ = load_external(c.index)
    jpy = [s for s in c.columns if s.endswith("_JPY")]
    fam = {}
    for sid in ("VIXCLS", "NFCI", "OVXCLS"):
        fam.update(transforms(wide[sid], sid))
    fam.update(price_state(c, h, lo, jpy))
    FM = pd.DataFrame(fam).replace([np.inf, -np.inf], np.nan)
    sig = signals(o, h, lo, c)
    costs = pd.Series(FLAT)[c.columns].to_numpy()[None, :]
    ret = np.log(c / o) * 1e4
    preds = {k: pd.DataFrame(index=c.index, columns=c.columns, dtype=float) for k in ("ext", "own")}
    for s in c.columns:
        y = make_targets(o[s], h[s], lo[s], c[s])["range1"]
        own = pd.DataFrame(own_state(c[s], h[s], lo[s])).replace([np.inf, -np.inf], np.nan)
        base = pd.concat([FM[list(MKT)], own[list(OWN)]], axis=1)
        preds["own"][s] = walk_pred(base, y)
        preds["ext"][s] = walk_pred(pd.concat([FM[list(EXT)], base], axis=1), y)
    sizes = {"flat": None}
    for k in ("own", "ext"):
        sizes[f"{k}_inv"] = scale(preds[k], -1).shift(1)
        sizes[f"{k}_prop"] = scale(preds[k], +1).shift(1)
    rows = []
    for name, pos in sig.items():
        pos = pos.shift(1).where(lambda x: x != 0)
        for kind, S in sizes.items():
            if S is None:
                size = pos.abs().where(pos.notna())
                net = pos * ret - size * costs
                # 一定の大きさ=1。損益と費用は、建玉1あたり
            else:
                # 予想が無い日は建てない(一定の版と同じ日で比べるため、ここでは除く)
                size = S.where(pos.notna())
                net = pos * S * ret - size.abs() * costs
            row = {"method": name, "size": kind}
            for per, (a, b) in split.items():
                row[per] = stats(net.loc[a:b].mean(axis=1, skipna=True))
            rows.append(row)
    df = pd.DataFrame(rows)
    # 同じ日で比べるため、flatも予想のある日だけに揃える(own基準の有効日)
    summary = {}
    flat = {r["method"]: r for r in rows if r["size"] == "flat"}
    for kind in sizes:
        if kind == "flat":
            continue
        d_sh, allpos, n = {p: [] for p in split}, 0, 0
        for r in rows:
            if r["size"] != kind:
                continue
            f = flat[r["method"]]
            if not all(r[p] and f[p] for p in split):
                continue
            n += 1
            diffs = {p: r[p]["sharpe"] - f[p]["sharpe"] for p in split}
            for p in split:
                d_sh[p].append(diffs[p])
            allpos += int(all(v > 0 for v in diffs.values()))
        summary[kind] = {
            "信号数": n,
            "3期間ともシャープ改善": allpos,
            **{f"{p}の中央差": round(float(np.median(v)), 3) for p, v in d_sh.items()},
            **{f"{p}の改善率": round(float(np.mean(np.array(v) > 0)), 2) for p, v in d_sh.items()},
        }
        print(kind, summary[kind])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"macro_size_{g}.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, default=float),
        encoding="utf-8",
    )
    del df


if __name__ == "__main__":
    main()
