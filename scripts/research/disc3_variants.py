"""3規則の建て方違い(損切り・利確・保有・大きさ・局面)を全部測り、偶然か本物かを分解する(探索)。

- 建て方: 損切り(なし/60/100/150/250bp)×利確(なし/100/200bp)×保有(全/半分)×大きさ(一定/荒さの逆数)×局面(全/荒れだけ)。5分足の終値で判定(ギャップは終値の損)。
- 偶然か本物かの分析: (1)日でまとめたt値 (2)向きをランダムに反転した帰無(同じ出口規則)の平均の分布での位置
  (3)前半で選んだ建て方が後半でも残るか(歩進) (4)建て方どうしの前半・後半の順位相関 (5)銘柄別の符号。
- 出力: results/discovery/disc3_variants.json
"""

import argparse
import importlib.util
import itertools
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.discovery import forward3 as f3
from fx_trader.discovery.panel import SYMBOLS, T0_MS

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("d3run", HERE / "disc3_forward_run.py")
d3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d3)

STOPS = (None, 60.0, 100.0, 150.0, 250.0)
TPS = (None, 100.0, 200.0)
HOLDS = (1.0, 0.5)
SIZES = ("一定", "荒さの逆数")
REGS = ("全", "荒れだけ")


# {
#   "責務": {"exit_values": "向きを掛けた経路から、損切り・利確・保有の割合を適用した費用前の損益(bp)を返す"},
#   "処理": ["保有の割合で経路を切る", "最初に損切り以下・利確以上になった足で決済(その足の終値)", "なければ最後の足"],
#   "引数": {"path": "(件数,保有)の向き込みの経路", "stop": "損切り(bp。Noneでなし)", "tp": "利確(bp。Noneでなし)", "hold_frac": "保有の割合"},
#   "戻り値": ["件数分の費用前の損益"]
# }
def exit_values(path, stop, tp, hold_frac):
    h = max(1, int(round(path.shape[1] * hold_frac)))
    p = path[:, :h]
    hit = np.zeros(p.shape, dtype=bool)
    if stop is not None:
        hit |= p <= -stop
    if tp is not None:
        hit |= p >= tp
    first = np.where(hit.any(axis=1), hit.argmax(axis=1), h - 1)
    return p[np.arange(len(p)), first]


def day_t(net, day):
    s = pd.Series(net).groupby(day).sum()
    return (
        float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std() > 0 else 0.0
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=Path("config/disc3_forward.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_variants.json"))
    ap.add_argument("--reps", type=int, default=40)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    import datetime as dt

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    fwd_ms = int(
        dt.datetime.fromisoformat(cfg["forward_start"]).replace(tzinfo=dt.UTC).timestamp() * 1000
    )
    end_ms = int(dt.datetime.now(dt.UTC).timestamp() * 1000) // f3.BIN_MS * f3.BIN_MS
    gmo = d3.load_gmo(args.db, end_ms)
    rec = {r: [] for r in d3.HOLD}
    for s in SYMBOLS:
        close, vol, n = gmo[s]
        feat = f3.symbol_features(close, vol)
        idx = np.arange(f3.STEP * 100, close.size - 100, f3.STEP)
        idx = idx[n[idx] > 0]
        ts = T0_MS + idx.astype(np.int64) * f3.BIN_MS + f3.BIN_MS
        sub = {k: v[idx] for k, v in feat.items() if k != "filled"}
        crowd = None
        if args.metrics is not None:
            hourly = d3.load_crowd(args.metrics, f"{s}USDT")
            crowd = f3.trailing_z(d3.crowd_at(hourly, ts)) if not hourly.empty else None
        pos = f3.positions(sub, crowd)
        hi = sub["std96"] > f3.trailing_threshold(sub["std96"], 2 / 3)
        for rule, p in pos.items():
            path = f3.forward_path(feat["filled"], idx, d3.HOLD[rule], 1)
            ok = (p != 0) & np.isfinite(path).all(axis=1)
            rec[rule].append(
                (path[ok] * p[ok][:, None], ts[ok], np.full(ok.sum(), s), sub["std96"][ok], hi[ok])
            )
    rng = np.random.default_rng(0)
    out = {}
    for rule, parts in rec.items():
        path = np.concatenate([a[0] for a in parts])
        ts = np.concatenate([a[1] for a in parts])
        sym = np.concatenate([a[2] for a in parts])
        sd = np.concatenate([a[3] for a in parts])
        hi = np.concatenate([a[4] for a in parts])
        past = ts < fwd_ms
        day = (ts + 2 * 3600 * 1000) // 86_400_000
        order = np.argsort(ts)
        half = np.zeros(len(ts), dtype=bool)
        half[order[len(order) // 2 :]] = True  # 後半
        invs = np.clip(np.nanmedian(sd) / np.where(sd > 0, sd, np.nan), 0.25, 2.0)
        rows = []
        for stop, tp, hf, size, reg in itertools.product(STOPS, TPS, HOLDS, SIZES, REGS):
            m = past & (hi if reg == "荒れだけ" else True)
            w = invs if size == "荒さの逆数" else np.ones(len(ts))
            gross = exit_values(path, stop, tp, hf)
            net = (gross - f3.COST_BP) * w
            # 帰無: 向きをランダムに反転(同じ出口規則)。平均の分布での位置
            null = []
            for _ in range(args.reps):
                flip = np.where(rng.random(len(ts)) < 0.5, -1.0, 1.0)
                g = exit_values(path * flip[:, None], stop, tp, hf)
                null.append(((g - f3.COST_BP) * w)[m].mean())
            null = np.asarray(null)
            sel = m & ~half
            tst = m & half
            rows.append(
                {
                    "損切り": stop, "利確": tp, "保有": hf, "大きさ": size, "局面": reg,
                    "n": int(m.sum()), "平均bp": float(net[m].mean()), "日t": day_t(net[m], day[m]),
                    "大失敗平均": float(np.sort(net[m])[: max(1, int(0.05 * m.sum()))].mean()),
                    "前半平均": float(net[sel].mean()), "後半平均": float(net[tst].mean()),
                    "帰無の中央": float(np.median(null)), "帰無上位の割合": float((null >= net[m].mean()).mean()),
                    "銘柄で正": int(sum(net[m & (sym == s)].mean() > 0 for s in set(sym[m]))),
                    "銘柄数": int(len(set(sym[m]))),
                }
            )  # fmt: skip
        df = pd.DataFrame(rows)
        base = df[
            (df["損切り"].isna())
            & (df["利確"].isna())
            & (df["保有"] == 1.0)
            & (df["大きさ"] == "一定")
            & (df["局面"] == "全")
        ].iloc[0]
        best_first = df.sort_values("前半平均", ascending=False).iloc[0]
        rank_corr = float(df["前半平均"].rank().corr(df["後半平均"].rank()))
        out[rule] = {
            "基準": base.to_dict(), "前半で最良の建て方": best_first.to_dict(),
            "前半と後半の順位相関": rank_corr, "後半で正の建て方の数": int((df["後半平均"] > 0).sum()),
            "建て方数": len(df), "上位5(日t)": df.sort_values("日t", ascending=False).head(5).to_dict("records"),
        }  # fmt: skip
        print(
            f"{rule} 基準 平均{base['平均bp']:+.1f} 大失敗{base['大失敗平均']:.0f} | 前半最良→後半 {best_first['前半平均']:+.1f}→{best_first['後半平均']:+.1f}"
            f" ({best_first['損切り']},{best_first['利確']},{best_first['保有']},{best_first['大きさ']},{best_first['局面']})"
            f" | 前後半の順位相関{rank_corr:.2f} 後半正{int((df['後半平均'] > 0).sum())}/{len(df)}"
        )
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
