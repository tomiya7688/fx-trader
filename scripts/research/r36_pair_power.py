"""決済日の脚を通貨ごとに分けて、束と比べて判定に要る回数が違うかを測ります(R36)。

価格はローカルの価格データベースを読み取り専用で読みます。2026-08-29以降は使いません。
使い方: python scripts/research/r36_pair_power.py --db <データのあるリポジトリ>/data/fx_trader.sqlite3
    --cache <控えの置き場> --out results/allocation/pair_power.json
設計: docs/features/allocator-forward.md
"""

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.flows import calendar, prices, windows

ROOT = Path(__file__).resolve().parents[2]
EPOCH = dt.date(1970, 1, 1)
CUT = "2026-08-29"
# 期間の名前: (価格の出所, 開始, 終了(含まない), 通貨, 片道の手数料bp)
SPANS = {
    "FXCM 2019-2022": (
        "fxcm",
        "2019-01-01",
        "2023-01-01",
        ("USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"),
        0.0,
    ),
    "GMO 2023-10-28以降": (
        "gmo_fx",
        "2023-10-28",
        CUT,
        ("USD_JPY", "EUR_JPY", "GBP_JPY", "CHF_JPY"),
        0.2,
    ),
}


# {
#   "責務": {"needed_events": "平均が正の流れを、片側の検定で指定の検出力で見分けるのに要る回数を出す"},
#   "処理": ["正規近似で((z_alpha+z_power)×標準偏差÷平均)の2乗を切り上げる"],
#   "引数": {"mean": "1回の平均bp", "sd": "1回の標準偏差bp", "alpha": "片側の水準", "power": "検出力"},
#   "戻り値": ["回数。平均が0以下なら無限大"],
#   "補足": ["回ごとの独立を仮定します。決済日は数日おきです"]
# }
def needed_events(mean: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    if mean <= 0:
        return math.inf
    z = stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)
    return math.ceil((z * sd / mean) ** 2)


# {
#   "責務": {"basket": "日ごとに、そろう通貨の平均を1日1回の値にする"},
#   "処理": ["全部の通貨の日を並べ、日ごとに平均する"],
#   "引数": {"parts": "通貨ごとの(日, 差し引きbp)"},
#   "戻り値": ["日の番号", "束の差し引きbp"]
# }
def basket(parts: dict) -> tuple[np.ndarray, np.ndarray]:
    days = np.concatenate([d for d, _ in parts.values()])
    net = np.concatenate([n for _, n in parts.values()])
    unique, place = np.unique(days, return_inverse=True)
    return unique, np.bincount(place, weights=net) / np.bincount(place)


# {
#   "責務": {"table": "通貨ごとと束を、同じ指標で並べる"},
#   "処理": ["回数、平均、標準偏差、自己相関を考えたt値、勝った割合、最悪、要る回数を出す", "HACの標準誤差と独立の標準誤差の比でばらつきを直した要る回数も出す"],
#   "引数": {"parts": "通貨ごとの(日, 差し引きbp)"},
#   "戻り値": ["行の一覧。最後の行が束"]
# }
def table(parts: dict) -> list[dict]:
    rows = []
    for name, (_, net) in [*parts.items(), ("束", basket(parts))]:
        mean, sd = float(net.mean()), float(net.std(ddof=1))
        t = hac_tstat(net)["t"]
        # 独立を仮定したt値との比が、依存で標準誤差が広がる(縮む)倍率になる
        wider = mean / sd * math.sqrt(net.size) / t if t else 1.0
        rows.append(
            {
                "組": name,
                "回数": int(net.size),
                "平均bp": mean,
                "標準偏差bp": sd,
                "t値(HAC)": t,
                "勝った割合": float((net > 0).mean()),
                "最悪bp": float(net.min()),
                "要る回数": needed_events(mean, sd),
                "要る回数(HAC)": needed_events(mean, sd * abs(wider)),
            }
        )
    return rows


# {
#   "責務": {"mean_correlation": "全部の通貨がそろう日だけで、組の間の相関の平均を出す"},
#   "処理": ["日でそろえ、相関の行列の対角以外を平均する"],
#   "引数": {"parts": "通貨ごとの(日, 差し引きbp)"},
#   "戻り値": ["相関の平均"]
# }
def mean_correlation(parts: dict) -> float:
    wide = pd.concat({p: pd.Series(n, index=d) for p, (d, n) in parts.items()}, axis=1).dropna()
    m = wide.corr().to_numpy()
    return float(m[~np.eye(len(m), dtype=bool)].mean())


# {
#   "責務": {"load": "1つの期間の決済日の、通貨ごとの差し引きを作る"},
#   "処理": ["決済日の暦を作り、9時55分に売って15分後に買い戻す決まりを、買値と売値に当てる"],
#   "引数": {"db": "価格の保存先", "cache": "控えの置き場", "span": "SPANSの1行"},
#   "戻り値": ["通貨ごとの(日, 差し引きbp)"],
#   "副作用": ["控えのファイルを書きます"]
# }
def load(db: Path, cache: Path, span: tuple) -> dict:
    source, first, end, pairs, fee = span
    start, stop = dt.date.fromisoformat(first), dt.date.fromisoformat(end)
    last = stop - dt.timedelta(days=1)
    chosen = calendar.gotobi_days(start, last) | calendar.month_end_days(start, last, "JP")
    days = [d for d in calendar.business_days(start, last, "JP") if d in chosen]
    rule = windows.Rule("settle", "09:55", "Asia/Tokyo", 0, 15, -1)
    ms = [int(dt.datetime.combine(d, dt.time(), dt.UTC).timestamp() * 1000) for d in (start, stop)]
    parts = {}
    for pair in pairs:
        quotes = prices.load_quotes(db, source, pair, ms[0], ms[1], cache)
        got = windows.trades(quotes, rule, days, fee_bp=fee)
        parts[pair] = (np.asarray(got.day), np.asarray(got.net, dtype=float))
    return parts


# {
#   "責務": {"check_basket": "作った束が、公開している流れの列と一致するかを数える"},
#   "処理": ["重なる日の差の最大と、片方にしかない日の数を出す"],
#   "引数": {"parts": "GMOの期間の通貨ごとの値"},
#   "戻り値": ["{重なる日, 差の最大bp, 流れにだけある日, こちらにだけある日}"]
# }
def check_basket(parts: dict) -> dict:
    day, net = basket(parts)
    s = pd.read_csv(ROOT / "results/streams/flow_settlement.csv")
    lo, hi = ((dt.date.fromisoformat(t) - EPOCH).days for t in ("2023-10-28", CUT))
    s = s[(s["day"] >= lo) & (s["day"] < hi)]
    mine = pd.Series(net, index=day)
    theirs = pd.Series(s["pnl_bp"].to_numpy(), index=s["day"].to_numpy())
    both = mine.index.intersection(theirs.index)
    return {
        "重なる日": int(len(both)),
        "差の最大bp": float((mine[both] - theirs[both]).abs().max()),
        "流れにだけある日": int(len(theirs.index.difference(mine.index))),
        "こちらにだけある日": int(len(mine.index.difference(theirs.index))),
    }


# {
#   "責務": {"main": "期間ごとの表と、公開の列との一致を表示して書き出す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["--out を指定した時だけファイルを書きます"]
# }
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="決済日の脚を通貨ごとに分けます")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = {}
    for label, span in SPANS.items():
        parts = load(args.db, args.cache, span)
        out[label] = {"表": table(parts), "組の間の相関の平均": mean_correlation(parts)}
        if span[0] == "gmo_fx":
            out[label]["公開の列との一致"] = check_basket(parts)
        print(label, f"相関の平均{out[label]['組の間の相関の平均']:.2f}")
        for r in out[label]["表"]:
            print(
                f"  {r['組']}: {r['回数']}回 平均{r['平均bp']:+.2f}bp 標準偏差{r['標準偏差bp']:.2f} "
                f"t{r['t値(HAC)']:.2f} 勝ち{r['勝った割合']:.0%} 最悪{r['最悪bp']:.1f} "
                f"要る回数{r['要る回数']}(HAC {r['要る回数(HAC)']})"
            )
        if "公開の列との一致" in out[label]:
            print("  公開の列との一致", out[label]["公開の列との一致"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + chr(10), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
