# ruff: noqa: E501
# {
#   "責務": {"commodity_gap_periods": "金の週末ギャップを、トークンの動きで予測する力を、年別・直近の窓で測る(PAXGは初期が薄くて弱いので、期間で見る)。日経ETFの異常なギャップの確認も出す"},
#   "補足": ["使い方: python3 -I commodity_gap_periods.py 出力JSON"]
# }
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import commodity_gap as G  # noqa: E402
import commodity_lib as L  # noqa: E402

if __name__ == "__main__":
    out = {}
    gold = L.gold_spot_1m()
    for nm, tok in (
        ("PAXGUSDT", L.binance_1m("spot", "PAXGUSDT")),
        ("XAUTUSDT", L.binance_1m("spot", "XAUTUSDT")),
    ):
        ev = G.events_minute(*gold, *tok, "weekend", 1, 60)
        yr = np.datetime64(0, "s").astype("datetime64[Y]") + (ev[:, 0] * 60 // 31556952).astype(int)
        years = (1970 + (ev[:, 0] * 60 // 31556952)).astype(int)
        for y in sorted(set(years)):
            e = ev[years == y]
            ok = np.isfinite(e[:, 2]) & np.isfinite(e[:, 1])
            if ok.sum() < 8:
                continue
            x, g = e[ok, 2], e[ok, 1]
            out[f"{nm}|{y}"] = {
                "n": int(ok.sum()),
                "corr": float(np.corrcoef(x, g)[0, 1]),
                "beta": float(np.sum(x * g) / np.sum(x * x)),
                "dir_acc": float(np.mean(np.sign(x) == np.sign(g))),
                "gap_abs_bp": float(np.abs(g).mean()),
                "resid_abs_bp": float(np.abs(g - np.sum(x * g) / np.sum(x * x) * x).mean()),
            }
        # 直近365日の予測(原点を通る傾きを過去だけで)
        t = ev[:, 0]
        last = t > t[-1] - 365 * 1440
        from fx_trader.analysis import token_basis as tb

        pred, beta = tb.expanding_forecast(ev[:, 2], ev[:, 1], 30)
        ok = last & np.isfinite(pred)
        if ok.sum() >= 8:
            out[f"{nm}|last365_walkforward"] = {
                "n": int(ok.sum()),
                "dir_acc": float(np.mean(np.sign(pred[ok]) == np.sign(ev[ok, 1]))),
                "corr": float(np.corrcoef(pred[ok], ev[ok, 1])[0, 1]),
            }
    # 1321.Tのギャップの分布(異常の確認)
    ev = G.events_daily("1321.T", *L.binance_1m("spot", "BTCUSDT"), True)
    gp = np.abs(ev[:, 1])
    out["1321.T_gap_bp_quantiles_abs"] = [float(x) for x in np.percentile(gp, [50, 90, 99, 100])]
    Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, indent=1))
