# ruff: noqa: E501, B007
# (5)効いた手法を、日の損益の流れとして save_streams でCSVにし、integrate で日勝率の変化を測る
#   a) 先行遅行の仕様(窓10・3倍・保有30)の流れ(採取日のみ)  b) BTCのHMMで荒い日は暗号資産の流れを止める(逐次: 年ごとに学習し直し、前日までの情報)
#   c) HRP/リスクパリティ/等配分の重み(Ledoit-Wolf縮小共分散、直前180日で毎月更新)の日勝率の比較
# 使い方: python stat_apply_integrate.py 出力JSON 流れCSV
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.analysis import portfolio_stats as ps  # noqa: E402
from fx_trader.analysis import timeseries as ts  # noqa: E402
from fx_trader.integration.metrics import daily_metrics  # noqa: E402
from fx_trader.integration.streams import (  # noqa: E402
    Stream,
    build_book,
    load_streams,
    save_streams,
    streams_from_trades,
)

OUT, SRC = Path(sys.argv[1]), sys.argv[2]
D = ROOT / "data" / "stat_methods"


def integrate(path):
    r = subprocess.run(
        [sys.executable, "-m", "fx_trader", "integrate", "--streams", str(path), "--json"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    d = json.loads(r.stdout)
    pick = lambda m: {
        k: m[k]
        for k in ("days", "win_rate", "win_low", "win_high", "sharpe", "mean_bp", "worst_bp")
    }  # noqa: E731
    return {"equal_weight": pick(d["equal_weight"]), "integrated": pick(d["integrated"])}


def forward_filter(z, h):
    """HMMの前向きフィルタ。各日の『その日の状態の予測確率(前日までの情報)』と、フィルタ後の確率を返す"""
    k = len(h["vars"])
    logb = -0.5 * (
        np.log(2 * np.pi * np.array(h["vars"]))
        + (z[:, None] - np.array(h["means"])) ** 2 / np.array(h["vars"])
    )
    b = np.exp(logb - logb.max(1, keepdims=True))
    a = np.array(h["trans"])
    pred, filt = np.zeros((len(z), k)), np.zeros((len(z), k))
    p = np.array(h["start"])
    for t in range(len(z)):
        pred[t] = p if t == 0 else filt[t - 1] @ a
        f = pred[t] * b[t]
        filt[t] = f / f.sum()
        p = filt[t]
    return pred, filt


res = {}
streams = load_streams(SRC)
res["baseline"] = integrate(SRC)

# a) 先行遅行の仕様の流れ
df = pd.read_csv(D / "hy_trades.csv")
spec = df[(df.w == 10) & (df.thr == 3.0) & (df.hold == 30)]
ll = []
for (sym, lag), g in spec.groupby(["sym", "lag"]):
    ll.append(
        streams_from_trades(
            f"ll:{sym}:d{lag}", "ll", (g.ts_s * 1000).astype("int64").values, g.pnl_bp.values
        )
    )
save_streams(ll, D / "streams_leadlag_spec.csv")
res["leadlag_spec"] = integrate(D / "streams_leadlag_spec.csv")
ll2 = [s for s in ll if s.name.endswith("d1")]
save_streams(ll2, D / "streams_leadlag_spec_d1.csv")
res["leadlag_spec_d1"] = integrate(D / "streams_leadlag_spec_d1.csv")
# 先行遅行の3銘柄(遅れ1秒)を、日ごとの損益で足した日勝率(稼働日の中で)
book_ll = build_book(ll2)
act = book_ll.active.any(1)
tot = book_ll.pnl.sum(1)[act]
res["leadlag_spec_d1_sum"] = daily_metrics(tot, np.ones(len(tot), bool))
# 取引日が連続でなく、採取した20日だけなので、Wilsonの区間は『その20日』の分だけの不確かさです

# b) BTCのHMMで荒い日は暗号資産の流れを止める(逐次)
closes = np.load(D / "daily_closes.npz")
d_b, c_b = closes["BTC_d"], closes["BTC_c"]
ret = np.diff(np.log(c_b)) * 1e4
dd = d_b[1:]
turb = np.zeros(int(dd.max()) + 10)
turb_known = np.full(len(turb), np.nan)
years = sorted({int((d + 0) / 365.25 + 1970) for d in dd})
for y in range(2022, 2027):
    start = int((y - 1970) * 365.25)
    end = int((y + 1 - 1970) * 365.25)
    train = dd < start
    if train.sum() < 200:
        continue
    mu, sd = ret[train].mean(), ret[train].std()
    h = ts.gaussian_hmm((ret[train] - mu) / sd, 2, n_init=4)
    sel = (dd >= start - 30) & (dd < end)  # フィルタの慣らしに30日さかのぼる
    pred, _ = forward_filter((ret[sel] - mu) / sd, h)
    for d, p in zip(dd[sel], pred[:, 1], strict=True):
        if d >= start:
            turb_known[d] = p  # d日の荒さの予測(前日までの情報)
gated, n_gated = [], 0
for s in streams:
    if s.name.startswith("cr"):
        keep = np.array([not (np.isfinite(turb_known[d]) and turb_known[d] > 0.5) for d in s.days])
        n_gated += int((~keep).sum())
        gated.append(Stream(s.name, s.group, s.days[keep], s.pnl_bp[keep], s.trades[keep]))
    else:
        gated.append(s)
save_streams(gated, D / "streams_cr_fx_gated_hmm.csv")
res["gated_btc_hmm"] = {
    **integrate(D / "streams_cr_fx_gated_hmm.csv"),
    "removed_stream_days": n_gated,
}
# 2022-07以降だけで比べる(ゲートが効く期間)
sub = [
    Stream(
        s.name,
        s.group,
        s.days[s.days >= 19200],
        s.pnl_bp[s.days >= 19200],
        s.trades[s.days >= 19200],
    )
    for s in streams
]
sub = [s for s in sub if len(s.days)]
save_streams(sub, D / "streams_cr_fx_from2022.csv")
res["baseline_from2022"] = integrate(D / "streams_cr_fx_from2022.csv")
gsub = [
    Stream(
        s.name,
        s.group,
        s.days[s.days >= 19200],
        s.pnl_bp[s.days >= 19200],
        s.trades[s.days >= 19200],
    )
    for s in gated
]
gsub = [s for s in gsub if len(s.days)]
save_streams(gsub, D / "streams_cr_fx_gated_from2022.csv")
res["gated_btc_hmm_from2022"] = integrate(D / "streams_cr_fx_gated_from2022.csv")

# c) 重み: 等配分 / 1/σ / HRP / ERC (直前180日、毎月更新、Ledoit-Wolf共分散)
book = build_book(streams)
m = book.pnl
t = len(m)
w_eq, w_hrp, w_erc = np.zeros(m.shape), np.zeros(m.shape), np.zeros(m.shape)
for s in range(200, t, 30):
    past = m[s - 180 : s]
    ok = [j for j in range(m.shape[1]) if (past[:, j] != 0).sum() >= 20 and past[:, j].mean() > 0]
    if len(ok) < 2:
        continue
    cov = ps.ledoit_wolf_cov(past[:, ok])["cov"]
    e = slice(s, min(s + 30, t))
    w_eq[e][:, ok] = 1 / len(ok)
    w1, w2 = ps.hrp_weights(cov)["w"], ps.risk_parity_weights(cov)
    for arr, w in ((w_hrp, w1), (w_erc, w2)):
        blk = arr[e]
        blk[:, ok] = w
        arr[e] = blk
    blk = w_eq[e]
    blk[:, ok] = 1 / len(ok)
    w_eq[e] = blk
res["weights"] = {}
for name, w in (("equal_positive_mean", w_eq), ("hrp", w_hrp), ("erc", w_erc)):
    a = (book.active & (w > 0)).any(1)
    x = (m * w).sum(1)[a]
    mm = daily_metrics(x, np.ones(len(x), bool))
    res["weights"][name] = {
        k: mm[k]
        for k in ("days", "win_rate", "win_low", "win_high", "sharpe", "mean_bp", "worst_bp")
    }
# 有効な独立本数と必要本数
corr = np.corrcoef(m[:, [j for j in range(m.shape[1]) if (m[:, j] != 0).sum() > 300]], rowvar=False)
res["n_eff_streams"] = ps.effective_n_corr(corr)
res["n_for_80"] = {f"rho{r}": ps.streams_needed_for_win_rate(0.05, r, 0.8) for r in (0.0, 0.1, 0.3)}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
for k, v in res.items():
    print(k, json.dumps(v, ensure_ascii=False)[:600])
