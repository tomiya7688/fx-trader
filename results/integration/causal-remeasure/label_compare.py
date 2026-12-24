# 旧版（全期間の中央値）と今の因果版の、日ごとの実現変動と局面の差を数える。
# 引数: db, 銘柄一覧(json: [[source,symbol,price_type],...]), 出力json
import importlib.util, json, sqlite3, sys
import numpy as np
from fx_trader.integration.regime import daily_features as new_df, causal_labels as new_cl

spec = importlib.util.spec_from_file_location("regime_old", sys.argv[4] if len(sys.argv) > 4 else "regime_old.py")
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)

CUT = 20693; DAY_MS = 86_400_000; BAR_MS = 300_000
db, syms_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
syms = json.load(open(syms_path, encoding="utf-8"))
con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

def closes(src, sym, pt):
    rows = con.execute(
        "select start_ms, cast(close as real) from bars where source=? and symbol=? and price_type=? "
        "and timeframe='1m' and start_ms<? order by start_ms", (src, sym, pt, (CUT + 1) * DAY_MS))
    a = np.fromiter(rows, dtype=np.dtype([("t", "i8"), ("c", "f8")]))
    if len(a) == 0:
        return None
    t0 = (a["t"][0] // BAR_MS) * BAR_MS
    slot = (a["t"] - t0) // BAR_MS
    close = np.full(int(slot[-1]) + 1, np.nan)
    close[slot] = a["c"]
    return t0, close

res = {}
for src, sym, pt in syms:
    c = closes(src, sym, pt)
    key = f"{src}/{sym}/{pt}"
    if c is None:
        res[key] = {"skip": "no 1m rows"}; continue
    t0, close = c
    od, orv, _, oeff = old.daily_features(t0, BAR_MS, close)
    nd, nrv, _, neff = new_df(t0, BAR_MS, close)
    assert np.array_equal(od, nd), "days differ"
    ol6, _ = old.causal_labels(orv, oeff)
    nl6, _ = new_cl(nrv, neff)
    same_rv = np.array_equal(orv, nrv, equal_nan=True)
    d_rv = int(np.sum(~((orv == nrv) | (np.isnan(orv) & np.isnan(nrv)))))
    d_l6 = int(np.sum(ol6 != nl6))
    d_lvl = int(np.sum(((ol6 - 1) // 2 + 1) * (ol6 > 0) != ((nl6 - 1) // 2 + 1) * (nl6 > 0)))
    res[key] = {"days": int(len(od)), "rv_diff_days": d_rv, "label6_diff_days": d_l6,
                "level_diff_days": d_lvl, "same_rv": bool(same_rv)}
    print(key, res[key], flush=True)
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("written", out)
