# ruff: noqa: E501
# {
#   "責務": {"methods": "手法間の分析。日損益と誤りの相関行列、有効な独立本数、手法を足した時の上積み(限界貢献)、日勝率の下限を目的にした貪欲な組み合わせ探索"},
#   "補足": ["合算は、各手法を日損益の標準偏差で割って(リスクをそろえて)足し、稼働のある日だけ数えます", "貪欲探索は同じデータで選ぶので過大です。前半で選び後半で測る結果も併記します"]
# }
import numpy as np

from fx_trader.analysis.core import day_index, pearson, wilson


# {
#   "責務": {"daily_matrix": "手法×取引日の行列を作る。日損益(PnL)、稼働(A)、外れの率(E:その日の費用後<0の取引の割合)"},
#   "引数": {"tr": "Trades"},
#   "戻り値": {"result": "(names, days, P, A, E)。Pは稼働の無い日が0、Eは稼働の無い日がnan"}
# }
def daily_matrix(tr):
    names = np.array(sorted(set(tr.method)))
    days = day_index(tr.ts_ms)
    ud, di = np.unique(days, return_inverse=True)
    mi = np.searchsorted(names, tr.method)
    size = len(ud) * len(names)
    flat = di * len(names) + mi
    P = np.bincount(flat, weights=tr.net, minlength=size).reshape(len(ud), len(names))
    C = np.bincount(flat, minlength=size).reshape(len(ud), len(names))
    L = np.bincount(flat, weights=(tr.net < 0).astype(float), minlength=size).reshape(
        len(ud), len(names)
    )
    A = C > 0
    E = np.where(A, L / np.maximum(C, 1), np.nan)
    return list(names), ud, P, A, E


# {
#   "責務": {"pairwise_corr": "列どうしの相関行列を、両方とも稼働の日だけで求める"},
#   "引数": {"X": "日×手法の値", "A": "稼働", "min_common": "共通の日数の下限"},
#   "戻り値": {"corr": "相関行列(足りない組はnan)"}
# }
def pairwise_corr(X, A, min_common: int = 20) -> np.ndarray:
    m = X.shape[1]
    C = np.full((m, m), np.nan)
    for i in range(m):
        C[i, i] = 1.0
        for j in range(i + 1, m):
            ok = A[:, i] & A[:, j] & np.isfinite(X[:, i]) & np.isfinite(X[:, j])
            if ok.sum() >= min_common:
                C[i, j] = C[j, i] = pearson(X[ok, i], X[ok, j])
    return C


# {
#   "責務": {"effective_n": "有効な独立本数を、平均の相関から求める。n/(1+(n-1)ρ)と、本数を無限にした上限1/ρを返す"},
#   "引数": {"corr": "相関行列"},
#   "戻り値": {"result": "n, mean_corr, effective_n, limit_inf"}
# }
def effective_n(corr) -> dict:
    n = corr.shape[0]
    if n < 2:
        return {
            "n": n,
            "mean_corr": float("nan"),
            "effective_n": float(n),
            "limit_inf": float("nan"),
        }
    off = corr[~np.eye(n, dtype=bool)]
    off = off[np.isfinite(off)]
    rho = float(off.mean()) if len(off) else float("nan")
    if not np.isfinite(rho):
        return {"n": n, "mean_corr": rho, "effective_n": float("nan"), "limit_inf": float("nan")}
    eff = n / (1 + (n - 1) * max(rho, 0.0))
    return {
        "n": n,
        "mean_corr": rho,
        "effective_n": float(eff),
        "limit_inf": float(1 / rho) if rho > 0 else float("inf"),
    }


# {
#   "責務": {"_weights": "各手法の重み=1/日損益の標準偏差(稼働の日、rowsの範囲)。標準偏差0や稼働日3未満は0"},
#   "引数": {"P": "日損益", "A": "稼働", "rows": "使う日の真偽"},
#   "戻り値": {"w": "重みの配列"}
# }
def _weights(P, A, rows) -> np.ndarray:
    w = np.zeros(P.shape[1])
    for j in range(P.shape[1]):
        x = P[rows & A[:, j], j]
        if len(x) >= 3 and x.std() > 0:
            w[j] = 1.0 / x.std()
    return w


# {
#   "責務": {"_portfolio": "選んだ手法をリスクをそろえて合算し、稼働のある日の日勝率・Wilson下限・日シャープ・日数を返す"},
#   "引数": {"P": "日損益", "A": "稼働", "cols": "選んだ列", "w": "重み", "rows": "使う日の真偽"},
#   "戻り値": {"result": "n_days, win_rate, wilson_lo, sharpe, mean"}
# }
def _portfolio(P, A, cols, w, rows) -> dict:
    cols = [c for c in cols if w[c] > 0]
    if not cols:
        return {
            "n_days": 0,
            "win_rate": float("nan"),
            "wilson_lo": float("nan"),
            "sharpe": float("nan"),
            "mean": float("nan"),
        }
    act = A[:, cols].any(1) & rows
    x = (P[:, cols] * w[cols]).sum(1)[act]
    n = len(x)
    if n == 0:
        return {
            "n_days": 0,
            "win_rate": float("nan"),
            "wilson_lo": float("nan"),
            "sharpe": float("nan"),
            "mean": float("nan"),
        }
    wins = int((x > 0).sum())
    sd = x.std(ddof=1) if n > 1 else float("nan")
    return {"n_days": n, "win_rate": wins / n, "wilson_lo": wilson(wins, n)[0],
            "sharpe": float(x.mean() / sd) if sd and sd > 0 else float("nan"), "mean": float(x.mean())}  # fmt: skip


# {
#   "責務": {"marginal_contribution": "全手法の合算から1手法を除いた時との差(日勝率・Wilson下限・日シャープ)を、手法ごとに返す"},
#   "引数": {"P": "日損益", "A": "稼働", "names": "手法名"},
#   "戻り値": {"result": "all(全手法の合算)と rows(手法ごとの d_win_rate, d_wilson_lo, d_sharpe。正は足すと良い)"}
# }
def marginal_contribution(P, A, names) -> dict:
    rows = np.ones(P.shape[0], dtype=bool)
    w = _weights(P, A, rows)
    allc = list(range(len(names)))
    base = _portfolio(P, A, allc, w, rows)
    out = []
    for j, nm in enumerate(names):
        rest = _portfolio(P, A, [c for c in allc if c != j], w, rows)
        out.append({"method": nm, "d_win_rate": base["win_rate"] - rest["win_rate"], "d_wilson_lo": base["wilson_lo"] - rest["wilson_lo"],
                    "d_sharpe": base["sharpe"] - rest["sharpe"]})  # fmt: skip
    out.sort(key=lambda r: -(r["d_wilson_lo"] if np.isfinite(r["d_wilson_lo"]) else -9))
    return {"all": base, "rows": out}


# {
#   "責務": {"greedy_select": "日勝率のWilson下限が最大になるよう、手法を1本ずつ足す。改善が無くなれば止める"},
#   "引数": {"P": "日損益", "A": "稼働", "names": "手法名", "rows": "選ぶのに使う日", "max_k": "最大の本数"},
#   "戻り値": {"result": "(選んだ列の配列, 手順の配列)。手順は added, n_days, win_rate, wilson_lo, sharpe"}
# }
def greedy_select(P, A, names, rows=None, max_k: int = 10):
    rows = np.ones(P.shape[0], dtype=bool) if rows is None else rows
    w = _weights(P, A, rows)
    chosen, steps, best = [], [], -1.0
    for _ in range(max_k):
        cand = None
        for j in range(len(names)):
            if j in chosen or w[j] == 0:
                continue
            r = _portfolio(P, A, chosen + [j], w, rows)
            if (
                np.isfinite(r["wilson_lo"])
                and r["wilson_lo"] > best + 1e-12
                and (cand is None or r["wilson_lo"] > cand[1]["wilson_lo"])
            ):
                cand = (j, r)
        if cand is None:
            break
        chosen.append(cand[0])
        best = cand[1]["wilson_lo"]
        steps.append({"added": names[cand[0]], **cand[1]})
    return chosen, steps


# {
#   "責務": {"methods_report": "手法間の分析をまとめる。相関行列(損益と誤り)、有効本数、限界貢献、貪欲探索(全期間と前半選び後半測り)"},
#   "引数": {"tr": "Trades", "min_days": "手法として扱う最小の稼働日数", "max_k": "貪欲の最大本数"},
#   "戻り値": {"result": "手法が2本未満ならNone。他は names, corr_pnl, corr_error, eff_pnl, eff_error, marginal, greedy, greedy_oos"}
# }
def methods_report(tr, min_days: int = 60, max_k: int = 10):
    names, days, P, A, E = daily_matrix(tr)
    keep = [j for j in range(len(names)) if A[:, j].sum() >= min_days]
    if len(keep) < 2:
        return None
    names = [names[j] for j in keep]
    P, A, E = P[:, keep], A[:, keep], E[:, keep]
    cp, ce = pairwise_corr(P, A), pairwise_corr(E, A)
    chosen, steps = greedy_select(P, A, names, max_k=max_k)
    half = np.arange(len(days)) < len(days) // 2
    ch1, st1 = greedy_select(P, A, names, rows=half, max_k=max_k)
    w1 = _weights(P, A, half)
    oos = _portfolio(P, A, ch1, w1, ~half)
    return {
        "names": names, "corr_pnl": cp.tolist(), "corr_error": ce.tolist(),
        "eff_pnl": effective_n(cp), "eff_error": effective_n(ce),
        "marginal": marginal_contribution(P, A, names), "greedy": steps,
        "greedy_oos": {"selected_first_half": [names[j] for j in ch1], "first_half": st1[-1] if st1 else None, "second_half": oos},
    }  # fmt: skip
