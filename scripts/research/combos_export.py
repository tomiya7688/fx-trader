# 組み合わせの日損益の流れをCSVにする(integrateで日勝率の変化を測る)
# 使い方: python combos_export.py cr 出力フォルダ   → singles.csv(単独だけ)、combos.csv(単独+補正後に通った組み合わせ+ML合成)、wfsel.csv(歩進の選択ポートフォリオ1本+単独)
import pickle, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/user/fx-trader/src")
from fx_trader.integration.streams import Stream, save_streams

KIND, OUT = sys.argv[1], sys.argv[2].rstrip("/") + "/"
SD = "/tmp/claude-0/-home-user/542180d4-9a8c-552a-9dd0-a147fbbb56de/scratchpad/"
P = pickle.load(open(SD + f"combo/scan_{KIND}.pkl", "rb"))
R = pd.read_pickle(SD + f"combo/report_{KIND}.pkl")
DAILY, CNT, day0, nd = P["DAILY"].astype(float), P["CNT"], P["day0"], P["nd"]
days = np.arange(day0, day0 + nd)


def mk(i, prefix):
    c = CNT[i]
    m = c > 0
    return Stream(
        f"{prefix}:{R.label[i]}",
        "combo_" + str(R.grp[i]).split("_")[0],
        days[m],
        DAILY[i][m],
        c[m].astype(int),
    )


singles = [mk(i, "s") for i in R.index[(R.grp == "single") & R.ok]]
save_streams(singles, OUT + "singles.csv")
good = R[R["pass"]].sort_values("dt", ascending=False)
sel = list(good.index[:60]) + list(
    R.index[R.grp.str.startswith("c_stack") & R.ok & R.fam.str.contains("wf")]
)
combo = singles + [mk(i, "x") for i in sel]
save_streams(combo, OUT + "combos.csv")
try:
    S = pickle.load(open(SD + f"combo/select_{KIND}.pkl", "rb"))
    tm = S["testmask"]
    ws = []
    for nm in ("fwd", "bwd", "beam", "ga"):
        a = S["acts"][nm]
        m = (a > 0) & tm
        ws.append(Stream(f"wf:{nm}", "wfsel", days[m], S["out"][nm][m], a[m].astype(int)))
    save_streams(singles + ws, OUT + "wfsel.csv")
    save_streams(ws, OUT + "wfsel_only.csv")
except FileNotFoundError:
    pass
print(len(singles), len(sel), "本を保存")
