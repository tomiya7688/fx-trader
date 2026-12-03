# {
#   "責務": {
#     "limit_fill": "規則4の入りで指値を置いた時の約定(公開約定の通過で判定)と、約定した件・全件の円の効きを測る純粋関数"
#   },
#   "補足": [
#     "約定の判定は、窓の中で指値より有利な価格で通った反対側の約定の数量の累計が、建玉の数量に届いたか。板の順番と部分約定は模擬しない楽観側の上限",
#     "設計: docs/features/sizing-and-capacity.md、固定: config/limit_capacity.toml",
#     "値の単位はbp。向きは入りの約定の向き(買い主導なら買い)"
#   ]
# }
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from fx_trader.integration.sizing import walk_fill_bp


# {
#   "責務": {"forward_entries": "約定の向きに、move_s秒後までにmove_bp以上動いた約定を入りとして選ぶ(capacity_curve_runと同じ。先読みを含む定義)"},
#   "引数": {"t": "時刻", "p": "価格", "buy": "買い主導", "move_bp": "動き(bp)", "move_s": "秒"},
#   "戻り値": {"idx": "入りの番号(前の入りからmove_s秒あける)"}
# }
def forward_entries(t, p, buy, move_bp: float, move_s: float) -> np.ndarray:
    later = np.searchsorted(t, t + move_s, side="right") - 1
    sign = np.where(buy, 1.0, -1.0)
    moved = sign * (p[later] / p - 1.0) * 1e4 >= move_bp
    return _spaced(t, np.flatnonzero(moved), move_s)


# {
#   "責務": {"causal_entries": "過去move_s秒で、約定の向きにmove_bp以上動いた約定を入りとして選ぶ(先読みなしの補助)"},
#   "引数": {"t": "時刻", "p": "価格", "buy": "買い主導", "move_bp": "動き(bp)", "move_s": "秒"},
#   "戻り値": {"idx": "入りの番号(前の入りからmove_s秒あける)"}
# }
def causal_entries(t, p, buy, move_bp: float, move_s: float) -> np.ndarray:
    earlier = np.searchsorted(t, t - move_s, side="right") - 1
    ok = (earlier >= 0) & (t - t[np.maximum(earlier, 0)] <= 2 * move_s)
    sign = np.where(buy, 1.0, -1.0)
    moved = ok & (sign * (p / p[np.maximum(earlier, 0)] - 1.0) * 1e4 >= move_bp)
    return _spaced(t, np.flatnonzero(moved), move_s)


# {
#   "責務": {"_spaced": "候補の番号から、前の入りからgap秒以上あいたものだけを残す"},
#   "引数": {"t": "時刻", "cand": "候補の番号", "gap": "秒"},
#   "戻り値": {"idx": "残した番号"}
# }
def _spaced(t, cand, gap: float) -> np.ndarray:
    picked, last = [], -np.inf
    for k in cand:
        if t[k] - last >= gap:
            picked.append(int(k))
            last = t[k]
    return np.array(picked, dtype=int)


# {
#   "責務": {"exit_index": "入りのhold_s秒後以後の、最初の反対側の約定の番号を返す"},
#   "引数": {"t": "時刻", "buy": "買い主導", "k": "入りの番号", "hold_s": "秒"},
#   "戻り値": {"x": "出の番号。無ければ-1"}
# }
def exit_index(t, buy, k: int, hold_s: float) -> int:
    start = int(np.searchsorted(t, t[k] + hold_s, side="left"))
    opposite = np.flatnonzero(buy[start : start + 5000] != buy[k])
    return start + int(opposite[0]) if opposite.size else -1


# {
#   "責務": {"limit_filled": "入りkで置いた指値が、窓の中の公開約定の通過で約定したかを返す"},
#   "処理": [
#     "買い(買い主導の入り)は p[k]×(1−k_bp) に買い指値、売りは p[k]×(1+k_bp) に売り指値",
#     "入りより後、window_s秒以内の、反対側の約定のうち、買いは価格が指値以下、売りは指値以上のものの数量を累計",
#     "累計が 建玉÷指値 以上なら約定"
#   ],
#   "引数": {"t": "時刻", "p": "価格", "q": "数量", "buy": "買い主導", "k": "入り", "notional": "建玉(円)", "k_bp": "指値の離し幅", "window_s": "置く秒数"},
#   "戻り値": {"filled": "約定したか", "limit": "指値の価格"}
# }
def limit_filled(
    t, p, q, buy, k: int, notional: float, k_bp: float, window_s: float
) -> tuple[bool, float]:
    side = bool(buy[k])
    limit = p[k] * (1.0 - k_bp / 1e4) if side else p[k] * (1.0 + k_bp / 1e4)
    end = int(np.searchsorted(t, t[k] + window_s, side="right"))
    sl = slice(k + 1, end)
    hit = (buy[sl] != side) & ((p[sl] <= limit) if side else (p[sl] >= limit))
    got = float(q[sl][hit].sum())
    return got >= notional / limit and got > 0, float(limit)


# {
#   "責務": {"EntryTable": "1つの銘柄・1日(または全期間)の入りごとの測定値"},
#   "フィールド": {
#     "ret": "入りの価格から出の価格までの向き調整の値動き(bp、n)",
#     "roundtrip": "成行の往復の滑り(n×格子)", "exit_slip": "出だけの滑り(n×格子)",
#     "fill": "約定したか(n×k×格子)", "ret_limit": "約定した時の、指値の価格から出までの値動き(n×k、約定しない所はnan。建玉によらない)"
#   }
# }
@dataclass
class EntryTable:
    ret: np.ndarray
    roundtrip: np.ndarray
    exit_slip: np.ndarray
    fill: np.ndarray
    ret_limit: np.ndarray

    # {
    #   "責務": {"concat": "複数のテーブルをつなぐ"},
    #   "引数": {"tabs": "テーブルの列", "n_k": "kの数", "n_g": "格子の数"},
    #   "戻り値": {"table": "つないだテーブル"}
    # }
    @staticmethod
    def concat(tabs: Sequence[EntryTable], n_k: int, n_g: int) -> EntryTable:
        tabs = [x for x in tabs if len(x.ret)]
        if not tabs:
            return EntryTable(
                np.zeros(0),
                np.zeros((0, n_g)),
                np.zeros((0, n_g)),
                np.zeros((0, n_k, n_g), bool),
                np.zeros((0, n_k)),
            )
        return EntryTable(
            *[
                np.concatenate([getattr(x, f) for x in tabs])
                for f in ("ret", "roundtrip", "exit_slip", "fill", "ret_limit")
            ]
        )


# {
#   "責務": {"entry_table": "入りの番号ごとに、成行の滑り・出の滑り・指値の約定と値動きを測る"},
#   "処理": ["出は成行と同じ(hold_s後の最初の反対側の約定、1秒歩く)", "出が無い入りは除く"],
#   "引数": {"t,p,q,buy": "約定の列", "ks": "入りの番号", "grid": "建玉の格子", "k_bps": "指値の離し幅", "hold_s": "保有秒", "walk_s": "歩く秒", "window_s": "指値を置く秒"},
#   "戻り値": {"table": "EntryTable"}
# }
def entry_table(t, p, q, buy, ks, grid, k_bps, hold_s, walk_s, window_s) -> EntryTable:
    rows = []
    for k in ks:
        x = exit_index(t, buy, int(k), hold_s)
        if x < 0:
            continue
        sign = 1.0 if buy[k] else -1.0
        ret = sign * (p[x] / p[k] - 1.0) * 1e4
        entry_walk = [walk_fill_bp(t, p, q, buy, int(k), g, walk_s) for g in grid]
        exit_walk = [walk_fill_bp(t, p, q, buy, x, g, walk_s) for g in grid]
        fill = np.zeros((len(k_bps), len(grid)), bool)
        retl = np.full(len(k_bps), np.nan)
        for a, kb in enumerate(k_bps):
            for b, g in enumerate(grid):
                ok, limit = limit_filled(t, p, q, buy, int(k), g, kb, window_s)
                fill[a, b] = ok
                if ok:
                    retl[a] = sign * (p[x] / limit - 1.0) * 1e4
        rows.append((ret, np.add(entry_walk, exit_walk), np.array(exit_walk), fill, retl))
    n_g, n_k = len(grid), len(k_bps)
    if not rows:
        return EntryTable(
            np.zeros(0),
            np.zeros((0, n_g)),
            np.zeros((0, n_g)),
            np.zeros((0, n_k, n_g), bool),
            np.zeros((0, n_k)),
        )
    return EntryTable(*[np.array(c) for c in zip(*rows, strict=True)])


# {
#   "責務": {"effective_bp": "テーブルから、1入りあたりの費用後の効き(bp)を、成行と指値で出す"},
#   "処理": [
#     "成行: gross − 往復の滑り",
#     "指値(約定した件): gross + k + 逆選択 − 出の滑り。逆選択=約定した件の値動きの平均−全件の値動きの平均",
#     "指値(全体): 約定率×約定した件。未約定は0円"
#   ],
#   "引数": {"tab": "EntryTable", "k_bps": "離し幅", "gross": "成行の1件の値幅(bp)。Noneなら控えの全件の値動きの平均", "stat": "mean か median(滑りの集計)", "adv_tab": "逆選択を測るテーブル(既定はtab)"},
#   "戻り値": {"out": "market(格子)、fill_rate(k×格子)、adv(k×格子)、limit_filled(k×格子)、limit_all(k×格子)、n"}
# }
def effective_bp(
    tab: EntryTable, k_bps, gross, stat: str = "mean", adv_tab: EntryTable | None = None
) -> dict:
    agg = np.mean if stat == "mean" else np.median
    ref = adv_tab if adv_tab is not None else tab
    n_k, n_g = len(k_bps), tab.roundtrip.shape[1] if tab.roundtrip.ndim == 2 else 0
    g0 = (
        float(ref.ret.mean())
        if gross is None and len(ref.ret)
        else (0.0 if gross is None else float(gross))
    )
    out = {"n": int(len(tab.ret)), "gross": g0}
    out["market"] = g0 - agg(tab.roundtrip, axis=0) if len(tab.ret) else np.full(n_g, np.nan)
    fr, adv, lf, la = (np.full((n_k, n_g), np.nan) for _ in range(4))
    for a, kb in enumerate(k_bps):
        for b in range(n_g):
            m = tab.fill[:, a, b] if len(tab.ret) else np.zeros(0, bool)
            fr[a, b] = m.mean() if len(m) else np.nan
            rm = ref.fill[:, a, b] if len(ref.ret) else np.zeros(0, bool)
            adv[a, b] = (ref.ret[rm].mean() - ref.ret.mean()) if rm.any() else 0.0
            if m.any():
                lf[a, b] = g0 + kb + adv[a, b] - agg(tab.exit_slip[m, b])
                la[a, b] = fr[a, b] * lf[a, b]
            else:
                la[a, b] = 0.0
    out.update(fill_rate=fr, adv=adv, limit_filled=lf, limit_all=la)
    return out
