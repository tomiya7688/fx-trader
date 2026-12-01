# ruff: noqa: E501
# {
#   "責務": {"groups_geo_layers": "地理の木のどの層(大陸・小地域・国・都市圏・拠点)が値動きの似方を最もよく説明するかを、同じ資産の集合で層だけを変えて比べる"},
#   "補足": ["同じ指数・ETFの重複(^GSPCとSPYなど)は片方を除く。層の名前で比べるので、層が無い資産は集合から外す(全層をそろえる)"]
# }
# 使い方: PYTHONPATH=src nice -n 10 python scripts/research/groups_geo_layers.py [出力json]
import json
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import groups_similarity as GS  # noqa: E402

DUP = {"^GSPC", "^IXIC", "^N225"}
LAYERS = ["continent", "subregion", "country", "state", "metro", "hub"]


# {
#   "責務": {"layer_label": "資産の、地理の層の群の名前を返す(その層が無ければ、より浅い層の中で最も深い節点)"}
# }
def layer_label(sym, layer):
    """層 layer の群の名前。その層が経路に無い資産は、より浅い層の中で最も深い節点(それ以上は分けない)"""
    key = GS.TAX.normalize(sym)
    node = GS.TAX.places.get(key) if key else None
    if node is None:
        return None
    path = GS.TAX.path(node)[1:]
    order = {n: i for i, n in enumerate(LAYERS)}
    best = None
    for n in path:
        lv = GS.TAX.nodes[n]["level"]
        if lv in order and order[lv] <= order[layer]:
            best = n
    return best


# {
#   "責務": {"run": "パネルの資産を、層ごとに分け、群内−群間の相関・並べ替えz・前半後半・直近を返す"}
# }
def run(name, R, syms, cfg):
    keep = [
        i
        for i, s in enumerate(syms)
        if s not in DUP and GS.TAX.places.get(GS.TAX.normalize(s) or "") is not None
    ]
    syms2 = [syms[i] for i in keep]
    R2 = R[:, keep]
    rows = []
    half = len(R2) // 2
    cs = {
        "all": GS._corr(R2),
        "h1": GS._corr(R2[:half]),
        "h2": GS._corr(R2[half:]),
        "recent": GS._corr(R2[-cfg["recent"] :]),
    }
    for ax in LAYERS:
        names = [layer_label(s, ax) for s in syms2]
        uniq = sorted({x for x in names if x})
        lab = np.array([uniq.index(x) + 1 if x else 0 for x in names])
        ok = lab > 0
        s = (lab[:, None] == lab[None, :]) & ok[:, None] & ok[None, :]
        sizes = np.bincount(lab[ok])
        if (sizes >= 2).sum() < 1 or len(uniq) < 2:
            continue
        wb = GS.within_between(cs["all"], s, ok, lab)
        z, p = GS.perm_z(cs["all"], s, ok, 1000)
        row = {
            "panel": name,
            "layer": ax,
            "n": len(syms2),
            "groups": len(uniq),
            "groups_ge2": int((sizes >= 2).sum()),
            **wb,
            "z": z,
            "p": p,
        }
        for k in ("h1", "h2", "recent"):
            w2 = GS.within_between(cs[k], s, ok, lab)
            row[f"diff_{k}"] = None if w2 is None else w2["diff"]
        rows.append(row)
    return rows


if __name__ == "__main__":
    out = []
    for name, (R, syms, cfg) in GS.panels().items():
        if name.startswith("cross") or name in ("ccy_daily_ecb",):
            out += run(name, R, syms, cfg)
            eq = [i for i, x in enumerate(syms) if GS.TAX.primary(x, "asset_class") == "equity"]
            if len(eq) >= 6:
                out += run(name.replace("cross", "equity"), R[:, eq], [syms[i] for i in eq], cfg)
    json.dump(
        out,
        open(sys.argv[1] if len(sys.argv) > 1 else GS.G.CACHE + "geo_layers.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    print("done")
