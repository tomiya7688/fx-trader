# ruff: noqa: E501
# {
#   "責務": {"survey_run": "調査の上位10手法を実データで測るランナー。python -m fx_trader.strategies.survey_run --raw 取得先 --out 出力先 で、結果のJSONと、統合用の日の損益の流れのCSVを作る"},
#   "補足": [
#     "暗号資産の往復の費用は既定12bp(手数料5bp×2+価格差2bp)。0にした場合の費用前も併記する",
#     "試した数は、このランナーが評価した流れの数(手法×銘柄×変種)の全部。Bonferroniに使う",
#     "重い計算は1つずつ。--only で手法を絞る"
#   ]
# }
import argparse
import json
from pathlib import Path

import pandas as pd

from fx_trader.integration.streams import save_streams
from fx_trader.strategies import survey_fx as fx_mod
from fx_trader.strategies import survey_gbdt as gb
from fx_trader.strategies import survey_perp as sp
from fx_trader.strategies.survey_common import evaluate, fwd_gross_bp, make_trades, to_stream
from fx_trader.strategies.survey_data import load_events, load_fx, load_gmo_close, load_perp

PAIRS = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "XRPUSDT": "XRP", "SOLUSDT": "SOL"}
FX_PAIRS = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY"]
CRYPTO_COST_BP = 12.0


# {
#   "責務": {"_sig_trades": "合図から取引にする(遅れ1分、GMOの終値)"},
#   "引数": {"sig": "Signal", "gmo": "GMO終値", "cost": "往復費用"},
#   "戻り値": {"trades": "Trades"}
# }
def _sig_trades(sig: sp.Signal, gmo: pd.Series, cost: float):
    gross = fwd_gross_bp(gmo, sig.ts, 0, sig.hold)
    return make_trades(sig.ts, sig.score, gross, cost, sig.hold * 60_000)


# {
#   "責務": {"run_crypto": "暗号資産の手法を全部測り、取引の辞書を返す"},
#   "引数": {"raw": "Binanceのzipの場所", "only": "手法の接頭辞の集合(空なら全部)"},
#   "戻り値": {"trades": "{名前: Trades}"}
# }
def run_crypto(raw: Path, only: set[str], syms: set[str] | None = None):
    out = {}
    grids = {}
    gmo = {}
    for bs, gs in PAIRS.items():
        grids[bs] = sp.to_grid(load_perp(bs, raw))
        gmo[bs] = load_gmo_close(gs)

    def want(k):
        return not only or any(k.startswith(o) for o in only)

    for bs, gs in PAIRS.items():
        if syms and gs not in syms:
            continue
        g, c = grids[bs], gmo[bs]
        sigs = {}
        if want("S01"):
            sigs["S01_funding_contra"] = sp.funding_contrarian(g)
            sigs["S01r_funding_follow"] = sp.funding_contrarian(g, sign=-1)
        if want("S02"):
            sigs["S02_premium_lead"] = sp.premium_lead(g)
            sigs["S02r_premium_rev"] = sp.premium_lead(g, sign=-1)
        if want("S03") and "oi_value" in g and g["oi_value"].notna().sum() > 10_000:
            sigs["S03_oi_flush"] = sp.oi_flush(g)
        if want("S04"):
            sigs["S04_taker_follow"] = sp.taker_flow(g)
            sigs["S04r_taker_rev"] = sp.taker_flow(g, sign=-1)
        if want("S05") and "acc_ls" in g and g["acc_ls"].notna().sum() > 10_000:
            sigs["S05_ls_contra"] = sp.ls_contrarian(g)
        if want("S06") and bs != "BTCUSDT":
            sigs["S06_resid_rev"] = sp.residual_move(g, grids["BTCUSDT"])
            sigs["S06r_resid_follow"] = sp.residual_move(g, grids["BTCUSDT"], sign=-1)
        if want("S07"):
            sigs["S07_time_of_day"] = sp.time_of_day(c)
        for name, sig in sigs.items():
            if len(sig.ts) == 0:
                continue
            tr = _sig_trades(sig, c, CRYPTO_COST_BP)
            out[f"{name}_{gs}"] = tr
            print(name, gs, len(tr.ts), flush=True)
        if want("S08"):
            x, fwd = gb.build_features(g, c)
            sig, _tbl = gb.walk_forward(x, fwd)
            if len(sig.ts):
                out[f"S08_gbdt_{gs}"] = _sig_trades(sig, c, CRYPTO_COST_BP)
                print("S08", gs, len(out[f"S08_gbdt_{gs}"].ts), flush=True)
    return out


# {
#   "責務": {"run_fx": "為替の手法を測り、取引の辞書を返す"},
#   "戻り値": {"trades": "{名前: Trades}"}
# }
def run_fx():
    out = {}
    ev = {k: load_events([k]) for k in ("fomc", "nfp", "us_cpi", "boj")}
    for s in FX_PAIRS:
        fx = load_fx(s)
        # 仲値(00:55 UTC)の前にドル(円安)が上がり、後に戻る
        out[f"S09_prefix_long_{s}"] = fx_mod.fix_trades(
            fx, 23 * 60 + 30 - 1440 + 1440, 24 * 60 + 55, 1
        )  # 前日23:30UTC→当日00:55
        out[f"S09g_gotobi_long_{s}"] = fx_mod.fix_trades(fx, 1410, 1495, 1, gotobi=True, shift=1)
        out[f"S09n_nongotobi_long_{s}"] = fx_mod.fix_trades(
            fx, 1410, 1495, 1, gotobi=False, shift=1
        )
        out[f"S09_postfix_short_{s}"] = fx_mod.fix_trades(fx, 55 + 1, 55 + 60, -1)
        if s == "USD_JPY":
            for k, e in ev.items():
                for sign, nm in ((1, "cont"), (-1, "rev")):
                    out[f"S10_{k}_{nm}_{s}"] = fx_mod.event_trades(
                        fx, e, first=5, hold=30, sign=sign
                    )
    return out


# {
#   "責務": {"main": "引数を読み、測定して結果を出力する"},
#   "戻り値": {"code": "終了コード"}
# }
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="", help="例 S01,S02")
    ap.add_argument("--fx", action="store_true")
    ap.add_argument("--syms", default="", help="例 BTC,ETH")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    only = {x for x in a.only.split(",") if x}
    a.out.mkdir(parents=True, exist_ok=True)
    trades = {}
    if a.fx:
        trades.update(run_fx())
    else:
        trades.update(run_crypto(a.raw, only, {x for x in a.syms.split(",") if x}))
    n_trials = len(trades)
    rows = [evaluate(k, v, n_trials) for k, v in trades.items()]
    tag = a.tag or ("fx" if a.fx else (a.only.replace(",", "_") or "crypto"))
    (a.out / f"result_{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    streams = [to_stream(k, v, group=k.split("_")[0]) for k, v in trades.items() if len(v.ts) >= 30]
    if streams:
        save_streams(streams, a.out / f"streams_{tag}.csv")
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
