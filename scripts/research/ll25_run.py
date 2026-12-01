# 通年の先行遅行(1秒集計): 1か月ぶんの総損益の取引を作り、作業フォルダに保存する(費用は後で掛ける)
# 使い方: python ll25_run.py 年月 作業フォルダ [data/ticks1s]   例: python ll25_run.py 2025-06 /tmp/ll25
# 流れ: 対象(fam 0=レバレッジ, 1=現物) × 銘柄(BTC/ETH/XRP/SOL/DOGE) × 型(jump/flow) × 遅れ(1/2/3秒) × 向き(both/up/dn)。窓10秒、閾値3倍、保有30秒
import sys
from pathlib import Path

import numpy as np

from fx_trader.strategies.leadlag_ticks1s import (
    leader_series,
    load_grid,
    month_range,
    simulate_grid,
    trading_day_of,
    window_signal,
)

SYMS = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "XRP": "XRPUSDT", "SOL": "SOLUSDT", "DOGE": "DOGEUSDT"}
KINDS = ("jump", "flow")
LAGS = (1, 2, 3)
SIDES = ("both", "up", "dn")
W, THR, HOLD = 10, 3.0, 30
PAD_BEFORE, PAD_AFTER = 4000, 200


# {
#   "責務": {"run_month": "1か月ぶんの全流れの総損益の取引と、日ごとの場面の特徴を作って保存する"},
#   "引数": {"month": "'2025-06'", "work": "保存先フォルダ", "root": "data/ticks1s"},
#   "副作用": {"work/{month}.npz": "取引の列(fam, sym, kind, lag, side, sig_t, exit_t, gross, z, sd_bp, liq60, dir)と日の特徴(f_*)"}
# }
def run_month(month: str, work: Path, root: Path) -> None:
    ms, me = month_range(month)
    t0, t1 = ms - PAD_BEFORE, me + PAD_AFTER
    i0, i1 = ms - t0, me - t0
    cols = {
        k: []
        for k in (
            "fam",
            "sym",
            "kind",
            "lag",
            "side",
            "sig_t",
            "exit_t",
            "gross",
            "z",
            "sd_bp",
            "liq60",
            "dir",
        )
    }
    feats = {k: [] for k in ("f_sym", "f_day", "f_sumsq", "f_cnt", "f_gmo_n", "f_bn_n")}
    for fam, si, sym, bsym in [
        (f, i, k, v) for f in (0, 1) for i, (k, v) in enumerate(SYMS.items())
    ]:
        # fam 0=レバレッジ(gmo_{銘柄}_JPY)、1=現物(gmo_{銘柄}。BTC/ETH/XRPのみ)
        tgt = f"gmo_{sym}_JPY" if fam == 0 else f"gmo_{sym}"
        lead = load_grid(root, f"bn_{bsym}", t0, t1, ("last", "buy_qty", "sell_qty", "n"))
        gmo = load_grid(root, tgt, t0, t1, ("buy_first", "buy_n", "sell_first", "sell_n"))
        if lead is None or gmo is None:
            print(month, tgt, "データなし", flush=True)
            continue
        cnt = (gmo["buy_n"] + gmo["sell_n"]).astype(np.float64)
        cs = np.r_[0.0, np.cumsum(cnt)]
        liq = np.zeros(len(cnt))
        liq[60:] = cs[60:-1] - cs[:-61] if len(cnt) > 61 else 0
        # 日の特徴: 10秒の対数変化の二乗和(分散の素)・件数
        lp = np.log(np.where(np.isfinite(lead["last"]), lead["last"], np.nan))
        r10 = np.full(len(lp), np.nan)
        r10[10:] = lp[10:] - lp[:-10]
        days = trading_day_of(np.arange(t0, t1))
        win = np.zeros(len(lp), bool)
        win[i0:i1] = True
        for d in np.unique(days[win]) if fam == 0 else []:
            m = win & (days == d)
            rr = r10[m]
            rr = rr[np.isfinite(rr)]
            feats["f_sym"].append(si)
            feats["f_day"].append(d)
            feats["f_sumsq"].append(float(np.sum((rr * 1e4) ** 2)))
            feats["f_cnt"].append(len(rr))
            feats["f_gmo_n"].append(float(cnt[m].sum()))
            feats["f_bn_n"].append(float(lead["n"][m].sum()))
        for kind in KINDS:
            x = leader_series(lead, kind)
            sig, z, sd = window_signal(x, W, THR)
            for side in SIDES:
                sg = sig.copy()
                if side == "up":
                    sg[sg < 0] = 0
                elif side == "dn":
                    sg[sg > 0] = 0
                for lag in LAGS:
                    tr = simulate_grid(sg, gmo, lag, HOLD, i0, i1)
                    n = len(tr["gross"])
                    if n == 0:
                        continue
                    s = tr["sig"]
                    cols["fam"].append(np.full(n, fam, np.int8))
                    cols["sym"].append(np.full(n, si, np.int8))
                    cols["kind"].append(np.full(n, KINDS.index(kind), np.int8))
                    cols["lag"].append(np.full(n, lag, np.int8))
                    cols["side"].append(np.full(n, SIDES.index(side), np.int8))
                    cols["sig_t"].append(t0 + s)
                    cols["exit_t"].append(t0 + tr["exit"])
                    cols["gross"].append(tr["gross"])
                    cols["z"].append(z[s])
                    # 窓の変化の標準偏差(jumpのみbp。flowは数量なので0)
                    cols["sd_bp"].append(sd[s] * 1e4 if kind == "jump" else np.zeros(n))
                    cols["liq60"].append(liq[s])
                    cols["dir"].append(tr["dir"].astype(np.int8))
        print(month, tgt, "完了", flush=True)
    out = {k: (np.concatenate(v) if v else np.array([])) for k, v in cols.items()}
    out.update({k: np.asarray(v) for k, v in feats.items()})
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / f"{month}.npz", **out)


if __name__ == "__main__":
    run_month(
        sys.argv[1],
        Path(sys.argv[2]),
        Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/ticks1s"),
    )
