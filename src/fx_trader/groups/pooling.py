# ruff: noqa: E501
# {
#   "責務": {
#     "pooling": "統合器の方式 pool(信頼度の貸し借り)を、任意の群の軸と階層の順序で行えるようにした一般化と、日ごとに変わる群(動的な軸)を日の位置で切り出す部品"
#   },
#   "補足": [
#     "meta の形: meta['axes'] = {軸の名前: 流れごとの群(長さ流れ数の配列。または (日, 流れ) の配列=動的な軸)}、meta['pool_order'] = 階層の順序(上=広い層→下=狭い層)。各層は軸の名前、または同じ層の兄弟の軸の名前の一覧",
#     "meta['pool_nest'] が True(既定)なら、下の層は、上の層で自分と同じ群に属する流れの中だけで貸し借りする(従来の 全体←商品群←{手法,銘柄} と同じ)。False なら、層ごとに全流れから(重なる軸を独立に扱う)",
#     "群が未確定(None・''・0)の流れは、その軸では貸し借りしない",
#     "従来の方式(meta に method/symbol/asset)と同じ結果になる指定: pool_order = ['asset', ['method','symbol']](テストで確認)"
#   ]
# }
from __future__ import annotations

import numpy as np

from fx_trader.groups.taxonomy import Taxonomy, load_default

LEGACY_ORDER = ["asset", ["method", "symbol"]]


# {
#   "責務": {"meta_at": "meta の動的な軸((日, 流れ)の配列)を、日の位置tの行へ切り出す。静的な軸(1次元)はそのまま"},
#   "引数": {"meta": "StreamBook.meta(None可)", "t": "日の位置"},
#   "戻り値": {"meta": "t時点の meta。axes が無ければ元のまま"}
# }
def meta_at(meta, t: int):
    if not meta or "axes" not in meta:
        return meta
    axes = {k: (np.asarray(v)[t] if np.ndim(v) == 2 else v) for k, v in meta["axes"].items()}
    return {**meta, "axes": axes}


# {
#   "責務": {"_known": "群の値が確定しているか(None・空文字・整数の0は未確定)を返す"},
#   "引数": {"v": "群の値"}, "戻り値": {"known": "真偽"}
# }
def _known(v) -> bool:
    return v is not None and not (isinstance(v, (int, np.integer)) and v == 0) and v != ""


# {
#   "責務": {"pool_scores_axes": "任意の軸の階層で、流れの平均・分散を上の層へ縮めて推定し、ケリー型の素点にする(pool の一般化)"},
#   "処理": [
#     "各流れの、減衰つきの平均・分散・有効日数を求める",
#     "全体(自分を除く)を土台にし、層ごとに、同じ群の他の流れの有効日数で重みを付けた平均を、自分の群の有効日数と shrink_k で上の層へ縮める。兄弟の軸の推定は平均する",
#     "自分自身は、各層の平均から除く(leave-one-out)。最後に自分の推定を、有効日数と shrink_k で縮める"
#   ],
#   "引数": {"x": "履歴の損益(日, 流れ)", "act": "稼働", "policy": "方針", "meta": "axes と pool_order を持つ辞書"},
#   "戻り値": {"score": "素点(0以上)"}, "エラー": "axes が無ければ ValueError"
# }
def pool_scores_axes(x, act, policy, meta) -> np.ndarray:
    from fx_trader.integration.weighting import _wstats, decay_weights

    if not meta or "axes" not in meta:
        raise ValueError("pool_scores_axes には meta['axes'] が要ります")
    axes = {k: np.asarray(v) for k, v in meta["axes"].items()}
    order = meta.get("pool_order") or [[k] for k in axes]
    order = [[lv] if isinstance(lv, str) else list(lv) for lv in order]
    nest = bool(meta.get("pool_nest", True))
    n = x.shape[1]
    dw = decay_weights(len(x), policy.halflife_days)
    m = np.zeros(n)
    v = np.zeros(n)
    ne = np.zeros(n)
    for j in range(n):
        a = act[:, j]
        if a.sum() >= 3:
            mj, sj, nj = _wstats(x[a, j], dw[a])
            m[j], v[j], ne[j] = mj, sj**2, nj
    k = policy.shrink_k

    # {
    #   "責務": {"mean_of": "指定した流れの中の、自分を除く、有効日数で重みを付けた平均・分散・有効日数を返す"}
    # }
    def mean_of(idx, j):
        idx = [i for i in idx if i != j and ne[i] > 0]
        if not idx:
            return None
        w = ne[idx]
        return (
            float((w * m[idx]).sum() / w.sum()),
            float((w * v[idx]).sum() / w.sum()),
            float(w.sum()),
        )

    allidx = list(range(n))
    out = np.zeros(n)
    for j in range(n):
        if ne[j] < policy.min_active * 0.5:
            continue
        g = mean_of(allidx, j) or (m[j], v[j], 0.0)
        base = (g[0], g[1])
        restrict = allidx
        for level in order:
            parents = []
            for ax in level:
                lab = axes[ax]
                if not _known(lab[j]):
                    continue
                idx = [i for i in restrict if _known(lab[i]) and lab[i] == lab[j]]
                gm = mean_of(idx, j)
                if gm is not None:
                    parents.append(
                        (
                            (gm[2] * gm[0] + k * base[0]) / (gm[2] + k),
                            (gm[2] * gm[1] + k * base[1]) / (gm[2] + k),
                        )
                    )
            if parents:
                base = (
                    float(np.mean([p[0] for p in parents])),
                    float(np.mean([p[1] for p in parents])),
                )
            if nest:
                for ax in level:
                    lab = axes[ax]
                    if _known(lab[j]):
                        restrict = [i for i in restrict if _known(lab[i]) and lab[i] == lab[j]]
        mm = (ne[j] * m[j] + k * base[0]) / (ne[j] + k)
        vv = (ne[j] * v[j] + k * base[1]) / (ne[j] + k)
        if vv > 1e-12 and mm > 0 and mm / vv**0.5 >= policy.min_sharpe:
            out[j] = mm / vv
    return out


# {
#   "責務": {"symbol_of_stream": "流れの名前から、銘柄の部分(分類のキー)を取り出す。'cr60m:logit:BTC' → BTC、'fx240m:logit:AUD_JPY' → AUD_JPY、'll:BTC:1s' → BTC"},
#   "引数": {"name": "流れの名前", "tax": "Taxonomy"}, "戻り値": {"symbol": "銘柄名。見つからなければ None"}
# }
def symbol_of_stream(name: str, tax: Taxonomy) -> str | None:
    for p in name.replace("|", ":").split(":"):
        if tax.normalize(p) is not None:
            return p
    return None


# {
#   "責務": {"meta_from_taxonomy": "流れの名前の一覧から、静的な軸(分類)と動的な軸を持つ meta を作る(StreamBook.meta へ入れる)"},
#   "引数": {
#     "names": "流れの名前", "axes": "使う静的な軸の名前の一覧", "order": "階層の順序(pool_order)", "tax": "Taxonomy(省略は既定)",
#     "dynamic": "動的な軸 {名前: (日, 資産) のラベル}", "asset_index": "銘柄→dynamic の列の位置", "method_fn": "名前→手法の名前(軸 'method' を足す時)", "nest": "pool_nest"
#   },
#   "戻り値": {"meta": "axes と pool_order を持つ辞書。method/symbol/asset も入れる(従来の方式と互換)"}
# }
def meta_from_taxonomy(
    names, axes, order, tax=None, dynamic=None, asset_index=None, method_fn=None, nest=True
):
    tax = tax or load_default()
    syms = [symbol_of_stream(n, tax) for n in names]
    ax: dict = {}
    for a in axes:
        ax[a] = np.array([(tax.primary(s, a) or "") if s else "" for s in syms], dtype=object)
    if method_fn is not None:
        ax["method"] = np.array([method_fn(n) for n in names], dtype=object)
    ax["symbol"] = np.array([s or "" for s in syms], dtype=object)
    if dynamic:
        for name, lab in dynamic.items():
            cols = [asset_index.get(s, -1) if s else -1 for s in syms]
            arr = np.zeros((lab.shape[0], len(names)), dtype=np.int64)
            for j, c in enumerate(cols):
                if c >= 0:
                    arr[:, j] = lab[:, c]
            ax[name] = arr
    return {"axes": ax, "pool_order": order, "pool_nest": nest,
            "method": ax.get("method", ax["symbol"]), "symbol": ax["symbol"], "asset": ax.get(axes[0], ax["symbol"]) if axes else ax["symbol"]}  # fmt: skip
