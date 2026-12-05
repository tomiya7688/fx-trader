# {
#   "責務": {"regime_attrib": "配分の版と基準の円の差を、束と局面へ漏れなく分ける部品"},
#   "補足": ["日の損益は重み×損益÷分母なので、流れごとの寄与は足し合わせると全体に一致します"]
# }
import numpy as np


# {
#   "責務": {"bundle_pnl": "日ごとの損益を、束ごとの寄与に分ける"},
#   "引数": {"m": "日×流れの損益(欠けは非数)", "w": "重み", "denom": "日ごとの分母",
#            "bundles": "流れごとの束の名前"},
#   "戻り値": {"names": "束の名前(昇順)", "part": "日×束の寄与(建てない日は0)"}
# }
def bundle_pnl(m, w, denom, bundles):
    gross = w * np.nan_to_num(np.asarray(m, dtype=float))
    share = np.divide(
        gross,
        np.asarray(denom)[:, None],
        out=np.zeros(gross.shape),
        where=np.asarray(denom)[:, None] > 0,
    )
    names, index = np.unique(np.asarray(bundles), return_inverse=True)
    part = np.stack([share[:, index == j].sum(axis=1) for j in range(len(names))], axis=1)
    return names, part


# {
#   "責務": {"difference_table": "評価の期間の、束×局面ごとの基準と版の合計と差を返す"},
#   "処理": ["両方の寄与を束へ分ける", "start行以降を局面の値で分けて合計する"],
#   "引数": {"m": "日×流れの損益", "base": "基準の(重み, 分母)", "other": "版の(重み, 分母)",
#            "bundles": "流れごとの束", "label": "日ごとの局面", "start": "評価を始める行"},
#   "戻り値": {"rows": "束、局面、日数、基準の合計、版の合計、差の辞書の列(単位は入力と同じ)"}
# }
def difference_table(m, base, other, bundles, label, start: int = 0):
    names, a = bundle_pnl(m, *base, bundles)
    _, b = bundle_pnl(m, *other, bundles)
    label = np.asarray(label)[start:]
    a, b = a[start:], b[start:]
    rows = []
    for g in np.unique(label):
        at = label == g
        for j, name in enumerate(names):
            x, y = float(a[at, j].sum()), float(b[at, j].sum())
            rows.append(
                {
                    "bundle": str(name),
                    "regime": int(g),
                    "days": int(at.sum()),
                    "base": x,
                    "other": y,
                    "diff": y - x,
                }
            )
    return rows
