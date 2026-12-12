# {
#   "責務": {"regime_skip_discovery": "荒れた日の見送り(指標2つ)を発見の期間(2023-06-30まで)だけで比べ、候補があるかを表にする。保留の日は使わない"},
#   "補足": [
#     "使い方: python -I scripts/research/regime_skip_discovery.py",
#     "結果: results/discovery/regime_skip_discovery.json"
#   ]
# }
import json
from pathlib import Path

import pandas as pd

from importlib.util import module_from_spec, spec_from_file_location

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "regime_skip_discovery.json"
_s = spec_from_file_location(
    "regime_skip_judge", ROOT / "scripts" / "research" / "regime_skip_judge.py"
)
rs = module_from_spec(_s)
_s.loader.exec_module(rs)


# {
#   "責務": {"hac_t": "日の損益のHACのtを返す"},
#   "引数": {"x": "日の損益(bp)"},
#   "戻り値": {"t": "t値(ラグ5)"}
# }
def hac_t(x) -> float:
    from fx_trader.analysis.inference_overfit import hac_tstat

    return float(hac_tstat(pd.Series(x).to_numpy(float), lags=5)["t"])


# {
#   "責務": {"main": "発見の期間で指標ごとにC3・C4の基準と見送り版の勝率・年あたり円・tを出し、候補を選ぶ"},
#   "処理": ["発見期間の確定日だけを使う", "指標ごとに境目を発見期間で決める", "4つの改善が全部正の指標を候補にして最小の改善が最大のものを選ぶ"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    a_all, b_all, c, ok = rs.build_series()
    ok = ok & (ok.index >= rs.DISCOVERY_START) & (ok.index <= rs.DISCOVERY_END)
    days = ok.index[ok]
    # 発見期間より後ろの価格は指標・損益ともここで使わない
    assert days.max() <= rs.DISCOVERY_END
    table = {}
    for sym in rs.INDICATORS:
        ind = rs.vol_indicator(c[sym])
        cut = rs.discovery_cutoff(ind)
        rough = rs.rough_days(ind, cut)
        row = {
            "cutoff": cut,
            "rough_days": int(rough.reindex(days).fillna(False).sum()),
            "n_days": len(days),
        }
        gains = []
        for name, allnet in (("C3", a_all), ("C4", b_all)):
            n0, t0 = rs.skip_variant(allnet, days, None)
            n1, t1 = rs.skip_variant(allnet, days, rough)
            base, skip = rs.summarize(n0, t0), rs.summarize(n1, t1)
            row[name] = {
                "base": {**base, "t_hac5": hac_t(n0)},
                "skip": {**skip, "t_hac5": hac_t(n1)},
            }
            gains += [
                skip["win_rate"] - base["win_rate"],
                skip["yen_per_year"] - base["yen_per_year"],
            ]
        row["gains_C3win_C3yen_C4win_C4yen"] = gains
        row["all_positive"] = bool(all(g > 0 for g in gains))
        table[sym] = row
    cands = {s: r for s, r in table.items() if r["all_positive"]}

    # 勝率(比)と円(円)は単位が違うので、各指標の「悪い方の改善」を勝率は100倍(%pt)、円はそのまま比べる
    def score(r):
        g = r["gains_C3win_C3yen_C4win_C4yen"]
        return min(g[0] * 100, g[1], g[2] * 100, g[3])

    best = max(cands, key=lambda s: score(cands[s])) if cands else None
    res = {"table": table, "candidate": best}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
