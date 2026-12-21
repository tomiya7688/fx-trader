"""予想の精度の段階A: 値の持ち方と足ごとに、予想の当たり外れだけを測る道具。

設計(事前登録): docs/verification/20261215-prediction-accuracy-preregistration.md
取引の損益は測らない。既存の物差し(scoreboard.py、版4)は変更せず、参照もしない新しい部品。

流れ: 足の系列と特徴 → 歩進(年単位のテスト区間、直前までで学習) → 当たり・対数損失・誤差
→ 3つの基準との差を依存を考えた検定で見る → 族全体(3,720予想器)をBHで補正。
保留(2026-08-29以降)の行を読み込んだら HoldoutError を投げる。
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable

import numpy as np

from fx_trader.analysis.inference_overfit import (
    benjamini_hochberg,
    hac_tstat,
    stationary_bootstrap_indices,
)
from fx_trader.predict.features import FEATURE_GROUPS

# 保留の始め(これ以降の行は読まない)
HOLDOUT_MS = int(dt.datetime(2026, 8, 29, tzinfo=dt.UTC).timestamp() * 1000)
# 資産ごとの期間の始め(事前登録の期間)
PERIOD_START = {"fx": (2012, 1, 1), "crypto": (2021, 4, 15)}
# 値の持ち方。相対の変化は logret、値そのものは level
REPS = ("bin2", "bin3", "bin7", "logret", "level")
# 足の列挙(事前登録)
FRAMES = (
    "1m", "5m", "15m", "1h", "4h", "12h", "1d", "1w", "1M", "1Q", "6M", "1Y",
)  # fmt: skip
BAND = 0.5  # 3値・7値の「ほぼ変わらない」の帯(σの倍数。固定)
SIGMA_WINDOW = 50
SIGMA_MIN = 30
MA_WINDOW = 20  # 移動平均の基準の窓(本数)。段階Aで固定
MIN_BARS = 300  # 検定する最少の本数(登録で固定)
MIN_HALF = 30  # 発見・確認のそれぞれに最低限要る評価行の数
N_FAMILY = 3720  # 補正の分母(31 x 12 x 10)
Q_FDR = 0.05
ALPHA_ONE_SIDED = 0.05


class HoldoutError(ValueError):
    """保留の期間の行を読み込もうとした時のエラー"""


# {
#   "責務": {"period_start_ms": "資産ごとの期間の始め(UTCのms)を返す"},
#   "処理": ["資産名から登録の始めの日を引く"],
#   "引数": {"asset": "fx または crypto"},
#   "戻り値": {"ms": "始めの時刻(ms)"}
# }
def period_start_ms(asset: str) -> int:
    y, m, d = PERIOD_START[asset]
    return int(dt.datetime(y, m, d, tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"guard_period": "保留の期間(2026-08-29以降)の行があれば即座に例外を投げる"},
#   "処理": ["時刻の最大が保留の始め以上なら HoldoutError", "資産は名前だけ確かめる"],
#   "引数": {"t_ms": "足の終わりの時刻(ms)の配列", "asset": "fx または crypto"},
#   "戻り値": [],
#   "エラー": {"HoldoutError": "保留の行を含む", "KeyError": "知らない資産"}
# }
def guard_period(t_ms, asset: str) -> None:
    if asset not in PERIOD_START:
        raise KeyError(asset)
    t = np.asarray(t_ms)
    if t.size and int(t.max()) >= HOLDOUT_MS:
        raise HoldoutError("保留の期間(2026-08-29以降)の行を含みます。読み込みを止めました")


# {
#   "責務": {"trailing_sigma": "各足までに分かる変化の標準偏差(その足の変化を含む直近の窓)を返す"},
#   "処理": ["i番目は r[i-window+1..i] の有限値だけを使う(未来を見ない)", "有限値が min_n 未満ならNaN"],
#   "引数": {"r": "対数の変化", "window": "窓の長さ", "min_n": "最少の有限値の数"},
#   "戻り値": {"sigma": "同じ長さの配列"}
# }
def trailing_sigma(r, window: int = SIGMA_WINDOW, min_n: int = SIGMA_MIN) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    out = np.full(len(r), np.nan)
    for i in range(len(r)):
        w = r[max(0, i - window + 1) : i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= min_n:
            out[i] = float(w.std())
    return out


# {
#   "責務": {"fit_edges": "学習の行だけで、値の持ち方の区切りを決める(段階1の fit_edges と同じ定義)"},
#   "処理": ["logret: 変化の10分位(重複除去)", "bin7: 帯の外の|z|の3分位の2境界", "bin2・bin3: 区切りなし(固定)"],
#   "引数": {"rep": "持ち方", "r": "対数の変化", "z": "標準化した変化", "mask": "学習に使う行の真偽"},
#   "戻り値": {"edges": "境界の配列"}
# }
def fit_edges(rep: str, r, z, mask) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if rep == "logret":
        v = r[mask & np.isfinite(r)]
        if len(v) == 0:
            return np.empty(0)
        return np.unique(np.quantile(v, np.linspace(0.1, 0.9, 9)))
    if rep == "bin7":
        a = np.abs(z[mask & np.isfinite(z)])
        a = a[a > BAND]
        if len(a) == 0:
            return np.array([BAND, BAND])
        return np.quantile(a, [1 / 3, 2 / 3])
    return np.empty(0)


# {
#   "責務": {"n_states": "持ち方ごとの状態の数を返す"},
#   "引数": {"rep": "持ち方", "edges": "fit_edgesの結果"},
#   "戻り値": {"K": "状態の数"}
# }
def n_states(rep: str, edges) -> int:
    return {"bin2": 2, "bin3": 3, "bin7": 7}.get(rep) or (len(edges) + 1)


# {
#   "責務": {"class_direction": "区分の番号ごとに、値の動きの向き(+1上、-1下、0どちらでもない)を返す"},
#   "処理": ["bin2: 下・上", "bin3: 下・変わらない・上", "bin7: 下3・変わらない・上3", "logret: 区分の区間が0以上なら上、0以下なら下、0をまたぐなら0"],
#   "引数": {"rep": "bin2|bin3|bin7|logret", "edges": "fit_edgesの結果", "k": "区分の数"},
#   "戻り値": {"dirs": "長さkのint8配列"}
# }
def class_direction(rep: str, edges, k: int) -> np.ndarray:
    if rep == "bin2":
        return np.array([-1, 1], dtype=np.int8)
    if rep == "bin3":
        return np.array([-1, 0, 1], dtype=np.int8)
    if rep == "bin7":
        return np.array([-1, -1, -1, 0, 1, 1, 1], dtype=np.int8)
    out = np.zeros(k, dtype=np.int8)
    for j in range(k):
        if j >= 1 and edges[j - 1] >= 0:
            out[j] = 1
        elif j < len(edges) and edges[j] <= 0:
            out[j] = -1
    return out


# {
#   "責務": {"state_codes": "変化とzから状態の番号を作る(決めた区切りを当てるだけ)"},
#   "処理": ["その足の値だけで決める", "決められない足(NaN、2値の0)は-1"],
#   "引数": {"rep": "持ち方", "r": "対数の変化", "z": "標準化した変化", "edges": "区切り"},
#   "戻り値": {"code": "int8配列。0以上が状態、-1は無効"}
# }
def state_codes(rep: str, r, z, edges) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    z = np.asarray(z, dtype=float)
    code = np.full(len(r), -1, dtype=np.int8)
    if rep == "logret":
        ok = np.isfinite(r)
        code[ok] = np.digitize(r[ok], edges)
    elif rep == "bin2":
        code[r > 0] = 1
        code[r < 0] = 0
    else:
        ok = np.isfinite(z)
        zz = np.where(ok, z, 0.0)
        if rep == "bin3":
            c = np.where(zz < -BAND, 0, np.where(zz > BAND, 2, 1))
        else:
            level = np.minimum(np.digitize(np.abs(zz), edges), 2)  # 0=小,1=中,2=大
            c = np.where(zz > BAND, 4 + level, np.where(zz < -BAND, 2 - level, 3))
        code[ok] = c[ok]
    return code


# {
#   "責務": {"make_folds": "年単位の歩進の区切りを作る。学習は直前までのラベルだけ"},
#   "処理": [
#     "決める行は 0..n-2(行iは足iの終わりに判断し、足i+1の変化を当てる)",
#     "テストは判断の時刻のUTCの暦年ごと",
#     "学習は、ラベルの終わり(足i+1の終わり)がテスト区間の始め以前の行だけ(重なりを除く)",
#     "学習の行が min_train 未満の年は飛ばす"
#   ],
#   "引数": {"t": "足の終わりの時刻(ms)", "min_train": "学習の最少の行数"},
#   "戻り値": {"folds": "辞書の並び(train_rows,test_rows,test_start_ms,test_end_ms)"}
# }
def make_folds(t, min_train: int = 200) -> list[dict]:
    t = np.asarray(t, dtype=np.int64)
    n = len(t)
    rows = np.arange(n - 1)
    years = np.array([dt.datetime.fromtimestamp(x / 1000, dt.UTC).year for x in t[:-1]])
    out = []
    for year in sorted(set(years.tolist())):
        start = int(dt.datetime(year, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
        end = int(dt.datetime(year + 1, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
        test = rows[years == year]
        train = rows[t[rows + 1] <= start]
        if len(train) < min_train or len(test) == 0:
            continue
        out.append(
            {
                "year": year, "train_rows": train, "test_rows": test,
                "test_start_ms": start, "test_end_ms": end,
            }
        )  # fmt: skip
    return out


# {
#   "責務": {"logistic_fit_predict": "標準化した特徴の多項ロジスティック回帰で、各区分の確率を返す(既定の学習器)"},
#   "処理": ["学習の平均と標準偏差で標準化", "学習に出なかった区分の確率は0", "区分が1つだけなら、その区分を確率1とする"],
#   "引数": {"x_train": "学習の特徴", "y_train": "学習のラベル", "x_test": "テストの特徴", "k": "区分の数"},
#   "戻り値": {"proba": "(テストの行数,k)の確率"}
# }
def logistic_fit_predict(x_train, y_train, x_test, k: int) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    out = np.zeros((len(x_test), k))
    classes = np.unique(y_train)
    if len(classes) == 1:
        out[:, int(classes[0])] = 1.0
        return out
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0)
    sd[sd == 0] = 1.0
    model = LogisticRegression(C=1.0, max_iter=300)
    model.fit((x_train - mu) / sd, y_train)
    p = model.predict_proba((x_test - mu) / sd)
    for j, c in enumerate(model.classes_):
        out[:, int(c)] = p[:, j]
    return out


# {
#   "責務": {"_log_changes": "終値から対数の変化を作る(先頭はNaN)"},
#   "引数": {"close": "終値"},
#   "戻り値": {"r": "同じ長さの配列"}
# }
def _log_changes(close) -> np.ndarray:
    c = np.asarray(close, dtype=float)
    return np.r_[np.nan, np.diff(np.log(c))]


# {
#   "責務": {"_moving_mean": "直近w本(その足を含む)の平均。足りなければNaN"},
#   "引数": {"v": "系列", "w": "窓の長さ"},
#   "戻り値": {"ma": "同じ長さの配列"}
# }
def _moving_mean(v, w: int) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    out = np.full(len(v), np.nan)
    for i in range(w - 1, len(v)):
        seg = v[i - w + 1 : i + 1]
        if np.isfinite(seg).all():
            out[i] = seg.mean()
    return out


# {
#   "責務": {"evaluate_class": "区分の予想(2値・3値・7値・相対)を歩進で測る"},
#   "処理": [
#     "行iは足iの終わりの特徴X[i]で、足i+1の区分を当てる",
#     "各テスト年で、区切りを学習の行のラベルだけで決め直す",
#     "基準3つ(学習の最頻の区分、直前の区分、直近の平均の区分)を同じ行で出す",
#     "区分が決まらない行は、すべての方法から外す",
#     "時刻に保留の行があれば最初に例外"
#   ],
#   "引数": {
#     "rep": "bin2|bin3|bin7|logret", "close": "終値", "t": "足の終わりの時刻(ms)", "x": "特徴(足の終わりまでに分かる値)",
#     "fit_predict": "学習器", "min_train": "学習の最少の行数", "asset": "fx|crypto(保留の検査用)",
#     "ma_window": "移動平均の窓"
#   },
#   "戻り値": {"res": "rows,t,y,pred,p_true,hit,logloss,p_pred(予想した区分の確率),pred_dir(予想の向き),ret(次の足の対数の変化),base_hit,base_pred,base_logloss,folds"},
#   "エラー": {"HoldoutError": "保留の行を含む"}
# }
def evaluate_class(
    rep: str,
    close,
    t,
    x,
    fit_predict: Callable = logistic_fit_predict,
    min_train: int = 200,
    asset: str = "fx",
    ma_window: int = MA_WINDOW,
) -> dict:
    if rep not in ("bin2", "bin3", "bin7", "logret"):
        raise ValueError(f"区分の持ち方ではありません: {rep}")
    t = np.asarray(t, dtype=np.int64)
    guard_period(t, asset)
    x = np.asarray(x, dtype=float)
    r = _log_changes(close)
    sig = trailing_sigma(r)
    sig_prev = np.r_[np.nan, sig[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        z_full = np.where(sig_prev > 0, r / sig_prev, np.nan)
        ma_r = _moving_mean(r, ma_window)
        z_ma = np.where(sig > 0, ma_r / sig, np.nan)
    rt, zt = r[1:], z_full[1:]  # 行iの当てる対象(足i+1)
    r_cur, z_cur = r[:-1], z_full[:-1]  # 行iの現在の足(直前の区分を続ける基準)
    r_ma, z_ma = ma_r[:-1], z_ma[:-1]
    x = x[:-1]
    x_ok = np.isfinite(x).all(axis=1)
    keys = ("rows", "t", "y", "pred", "p_true", "hit", "logloss", "p_pred", "pred_dir", "ret")
    acc = {k: [] for k in keys}
    base = {b: {"pred": [], "hit": []} for b in ("majority", "persist", "ma")}
    maj_ll: list = []
    folds_out = []
    for f in make_folds(t, min_train):
        train, test = f["train_rows"], f["test_rows"]
        tr_mask = np.zeros(len(rt), bool)
        tr_mask[train] = True
        edges = fit_edges(rep, rt, zt, tr_mask)
        k = n_states(rep, edges)
        y = state_codes(rep, rt, zt, edges)
        cur = state_codes(rep, r_cur, z_cur, edges)
        ma = state_codes(rep, r_ma, z_ma, edges)
        tr = train[(y[train] >= 0) & x_ok[train]]
        te = test[(y[test] >= 0) & (cur[test] >= 0) & (ma[test] >= 0) & x_ok[test]]
        folds_out.append(
            {
                "year": f["year"], "edges": edges, "k": k, "train_rows": tr,
                "train_n": int(len(tr)), "test_n": int(len(te)),
                "test_start_ms": f["test_start_ms"], "test_end_ms": f["test_end_ms"],
            }
        )  # fmt: skip
        if len(tr) < min_train or len(te) == 0:
            continue
        proba = fit_predict(x[tr], y[tr], x[te], k)
        pred = proba.argmax(axis=1)
        p_true = np.clip(proba[np.arange(len(te)), y[te]], 1e-15, 1.0)
        freq = (np.bincount(y[tr], minlength=k) + 1.0) / (
            len(tr) + k
        )  # 多数の区分の確率(ラプラス平滑)
        maj = int(np.bincount(y[tr], minlength=k).argmax())
        for name, val in (
            ("rows", te), ("t", t[te + 1]), ("y", y[te]), ("pred", pred),
            ("p_true", p_true), ("hit", (pred == y[te]).astype(float)),
            ("logloss", -np.log(p_true)),
            # 取引器に渡す値。p_trueは答えの区分の確率なので渡さず、予想した区分の確率を使う
            ("p_pred", proba.max(axis=1)),
            ("pred_dir", class_direction(rep, edges, k)[pred]),
            ("ret", rt[te]),
        ):  # fmt: skip
            acc[name].append(val)
        for name, pr in (
            ("majority", np.full(len(te), maj)), ("persist", cur[te]), ("ma", ma[te]),
        ):  # fmt: skip
            base[name]["pred"].append(pr)
            base[name]["hit"].append((pr == y[te]).astype(float))
        maj_ll.append(-np.log(freq[y[te]]))
    cat = {k: (np.concatenate(v) if v else np.empty(0)) for k, v in acc.items()}
    # 判断の時刻は足iの終わり。t[te+1]ではなくt[te]を判断の時刻として持つ
    cat["t"] = t[cat["rows"].astype(np.int64)] if len(cat["rows"]) else np.empty(0, np.int64)
    cat["rows"] = cat["rows"].astype(np.int64)
    cat["base_pred"] = {
        b: (np.concatenate(v["pred"]) if v["pred"] else np.empty(0)) for b, v in base.items()
    }
    cat["base_hit"] = {
        b: (np.concatenate(v["hit"]) if v["hit"] else np.empty(0)) for b, v in base.items()
    }
    cat["base_logloss"] = {"majority": np.concatenate(maj_ll) if maj_ll else np.empty(0)}
    cat["folds"] = folds_out
    cat["rep"] = rep
    return cat


# {
#   "責務": {"evaluate_level": "値そのもの(次の足の価格)の予想を歩進で測る"},
#   "処理": [
#     "次の足の対数の変化をRidgeで予想し、価格は今の終値×exp(予想)",
#     "基準: 直前の価格を続ける、直近の移動平均。向きの基準は学習の多数の向きも",
#     "誤差は絶対誤差(値)と相対誤差(絶対誤差/次の価格)。向きの当たりは符号が一致"
#   ],
#   "引数": {"close": "終値", "t": "足の終わりの時刻(ms)", "x": "特徴", "min_train": "学習の最少の行数", "asset": "fx|crypto", "ma_window": "移動平均の窓"},
#   "戻り値": {"res": "rows,t,abs_err,rel_err,hit,pred_dir,ret,pred_ret,base_abs_err,base_rel_err,base_hit,folds"},
#   "エラー": {"HoldoutError": "保留の行を含む"}
# }
def evaluate_level(
    close, t, x, min_train: int = 200, asset: str = "fx", ma_window: int = MA_WINDOW
) -> dict:
    from sklearn.linear_model import Ridge

    t = np.asarray(t, dtype=np.int64)
    guard_period(t, asset)
    c = np.asarray(close, dtype=float)
    x = np.asarray(x, dtype=float)[:-1]
    r = _log_changes(c)
    rt = r[1:]
    nxt = c[1:]
    cur = c[:-1]
    ma = _moving_mean(c, ma_window)[:-1]
    r_cur = r[:-1]
    x_ok = np.isfinite(x).all(axis=1) & np.isfinite(rt)
    keys = ("rows", "abs_err", "rel_err", "hit", "pred_dir", "ret", "pred_ret")
    acc = {k: [] for k in keys}
    base_abs = {"persist": [], "ma": []}
    base_rel = {"persist": [], "ma": []}
    base_hit = {"majority": [], "persist": [], "ma": []}
    folds_out = []
    for f in make_folds(t, min_train):
        train, test = f["train_rows"], f["test_rows"]
        tr = train[x_ok[train]]
        te = test[x_ok[test] & np.isfinite(ma[test]) & np.isfinite(r_cur[test]) & (rt[test] != 0)]
        folds_out.append(
            {
                "year": f["year"], "train_rows": tr, "train_n": int(len(tr)),
                "test_n": int(len(te)), "test_start_ms": f["test_start_ms"],
            }
        )  # fmt: skip
        if len(tr) < min_train or len(te) == 0:
            continue
        mu = x[tr].mean(axis=0)
        sd = x[tr].std(axis=0)
        sd[sd == 0] = 1.0
        model = Ridge(alpha=1.0).fit((x[tr] - mu) / sd, rt[tr])
        p = model.predict((x[te] - mu) / sd)
        price = cur[te] * np.exp(p)
        err = np.abs(price - nxt[te])
        acc["rows"].append(te)
        acc["abs_err"].append(err)
        acc["rel_err"].append(err / nxt[te])
        sign = np.sign(rt[te])
        acc["hit"].append((np.sign(p) == sign).astype(float))
        acc["pred_dir"].append(np.sign(p).astype(np.int8))  # 取引器へ渡す向き
        acc["ret"].append(rt[te])
        acc["pred_ret"].append(p)  # 予想した対数の変化(確率は無い)
        for name, bp in (("persist", cur[te]), ("ma", ma[te])):
            e = np.abs(bp - nxt[te])
            base_abs[name].append(e)
            base_rel[name].append(e / nxt[te])
        # 横ばいを下降に数えない: 上昇と下降を別々に数え、同数は上昇
        maj_sign = 1.0 if (rt[tr] > 0).sum() >= (rt[tr] < 0).sum() else -1.0
        base_hit["majority"].append((sign == maj_sign).astype(float))
        base_hit["persist"].append((np.sign(r_cur[te]) == sign).astype(float))
        base_hit["ma"].append((np.sign(ma[te] - cur[te]) == sign).astype(float))

    def cat(v):
        return np.concatenate(v) if v else np.empty(0)

    out = {k: cat(v) for k, v in acc.items()}
    out["rows"] = out["rows"].astype(np.int64)
    out["t"] = t[out["rows"]] if len(out["rows"]) else np.empty(0, np.int64)
    out["base_abs_err"] = {k: cat(v) for k, v in base_abs.items()}
    out["base_rel_err"] = {k: cat(v) for k, v in base_rel.items()}
    out["base_hit"] = {k: cat(v) for k, v in base_hit.items()}
    out["folds"] = folds_out
    out["rep"] = "level"
    return out


# {
#   "責務": {"_one_sided_p": "差の平均が0より大きいかの片側p値(HACまたは定常ブートストラップ)"},
#   "処理": [
#     "hac: Newey-Westの片側p値(既存のhac_tstat)",
#     "bootstrap: 平均を引いた差の定常ブートストラップ平均が、観測平均以上になる割合(+1補正)"
#   ],
#   "引数": {"d": "差の系列", "method": "hac|bootstrap", "boot": "再抽出の回数", "seed": "乱数の種"},
#   "戻り値": {"p": "片側p値"}
# }
def _one_sided_p(d, method: str, boot: int, seed: int) -> float:
    d = np.asarray(d, dtype=float)
    if len(d) < 2:
        return 1.0
    if method == "hac":
        return float(hac_tstat(d)["p_one_sided"])
    if method != "bootstrap":
        raise ValueError(f"知らない検定です: {method}")
    block = max(2.0, len(d) ** (1.0 / 3.0))
    idx = stationary_bootstrap_indices(len(d), block, boot, np.random.default_rng(seed))
    centered = d - d.mean()
    means = centered[idx].mean(axis=1)
    return float((1 + np.sum(means >= d.mean())) / (boot + 1))


# {
#   "責務": {"midpoint_split_ms": "評価した時刻の最小と最大の中間を、発見と確認の境にする(既定)"},
#   "引数": {"t": "評価した行の時刻(ms)"},
#   "戻り値": {"ms": "境の時刻"}
# }
def midpoint_split_ms(t) -> int:
    t = np.asarray(t, dtype=np.int64)
    return int(t.min() + (t.max() - t.min()) // 2)


# {
#   "責務": {"judge_cell": "足×銘柄の1組を、各基準との差で検定する"},
#   "処理": [
#     "本数が300未満なら検定せず「本数不足」と記録",
#     "評価行を境の時刻で発見・確認に分ける(片方が min_half 未満でも本数不足)",
#     "基準ごとに差(予想-基準、大きいほど良い)を作り、発見のp値は基準のうち最大(最も強い基準で判定)",
#     "確認は、発見・確認の両方で、全基準に対して差の平均が正なら同じ向き"
#   ],
#   "引数": {
#     "t": "評価した行の時刻", "gain": "予想の点数(当たり=1、誤差は負にして大きいほど良い)", "base_gains": "基準名→点数",
#     "n_bars": "足の本数(本数規則用)", "split_ms": "発見と確認の境(Noneで中間)", "method": "hac|bootstrap",
#     "min_rows": "最少の本数", "min_half": "各期間の最少の行数", "boot": "再抽出の回数", "seed": "乱数の種"
#   },
#   "戻り値": {"out": "status,reason,p_discovery,mean_diff_discovery,mean_diff_confirmation,confirm_same_direction,n_disc,n_conf,split_ms"}
# }
def judge_cell(
    t,
    gain,
    base_gains: dict,
    n_bars: int,
    split_ms: int | None = None,
    method: str = "hac",
    min_rows: int = MIN_BARS,
    min_half: int = MIN_HALF,
    boot: int = 2000,
    seed: int = 0,
) -> dict:
    empty = {
        "p_discovery": None, "mean_diff_discovery": None,
        "mean_diff_confirmation": None, "confirm_same_direction": None,
    }  # fmt: skip
    if n_bars < min_rows:
        return {"status": "本数不足", "reason": f"足の本数{n_bars}が{min_rows}未満", **empty}
    t = np.asarray(t, dtype=np.int64)
    gain = np.asarray(gain, dtype=float)
    if len(t) == 0:
        return {"status": "本数不足", "reason": "評価行が0", **empty}
    split = midpoint_split_ms(t) if split_ms is None else int(split_ms)
    disc = t < split
    conf = ~disc
    if disc.sum() < min_half or conf.sum() < min_half:
        return {
            "status": "本数不足",
            "reason": f"発見{int(disc.sum())}行・確認{int(conf.sum())}行が{min_half}行未満",
            **empty,
        }
    ps, md, mc = [], [], []
    for name in sorted(base_gains):
        d = gain - np.asarray(base_gains[name], dtype=float)
        ps.append(_one_sided_p(d[disc], method, boot, seed))
        md.append(float(d[disc].mean()))
        mc.append(float(d[conf].mean()))
    return {
        "status": "検定",
        "reason": "",
        "p_discovery": float(max(ps)),
        "mean_diff_discovery": float(min(md)),
        "mean_diff_confirmation": float(min(mc)),
        "confirm_same_direction": bool(min(md) > 0 and min(mc) > 0),
        "n_disc": int(disc.sum()),
        "n_conf": int(conf.sum()),
        "split_ms": split,
    }


# {
#   "責務": {"family_decision": "族全体(既定3,720予想器)をBenjamini-Hochbergで補正して合否を決める"},
#   "処理": [
#     "検定した組のp値だけを集め、残りの分母(本数不足を含む)はp=1で埋めて長さ n_family にする",
#     "合格 = 補正後に有意 かつ 発見で基準より良い かつ 確認も同じ向き"
#   ],
#   "引数": {"cells": "judge_cellの結果の並び", "n_family": "補正の分母", "q": "FDR水準"},
#   "戻り値": {"out": "cells(passed,adj_p を足したもの),n_family,n_tested,n_insufficient,n_passed"},
#   "エラー": {"ValueError": "組の数が分母より多い"}
# }
def family_decision(cells: list[dict], n_family: int = N_FAMILY, q: float = Q_FDR) -> dict:
    if len(cells) > n_family:
        raise ValueError(f"組の数{len(cells)}が分母{n_family}より多いです")
    tested = [i for i, c in enumerate(cells) if c["status"] == "検定"]
    p = np.ones(n_family)
    for j, i in enumerate(tested):
        p[j] = cells[i]["p_discovery"]
    res = benjamini_hochberg(p, q)
    out_cells = [dict(c, passed=False, adj_p=None) for c in cells]
    for j, i in enumerate(tested):
        c = out_cells[i]
        c["adj_p"] = float(res["adj_p"][j])
        c["passed"] = bool(
            res["reject"][j] and c["mean_diff_discovery"] > 0 and c["confirm_same_direction"]
        )
    return {
        "cells": out_cells,
        "n_family": n_family,
        "n_tested": len(tested),
        "n_insufficient": sum(1 for c in cells if c["status"] == "本数不足"),
        "n_passed": sum(1 for c in out_cells if c["passed"]),
    }


# {
#   "責務": {"predictor_count": "補正の分母になる予想器の数を数える(持ち方の組み合わせ x 足 x 特徴の群)"},
#   "処理": ["(2^持ち方の数-1) x 足の数 x 特徴の群の数"],
#   "引数": [],
#   "戻り値": {"n": "3,720(登録の値)"}
# }
def predictor_count() -> int:
    return (2 ** len(REPS) - 1) * len(FRAMES) * len(FEATURE_GROUPS)


# {
#   "責務": {"mean_abs_error"  : "平均絶対誤差(値・相対)を返す"},
#   "引数": {"abs_err": "絶対誤差", "rel_err": "相対誤差"},
#   "戻り値": {"out": "mae_value, mae_relative"}
# }
def mean_abs_error(abs_err, rel_err) -> dict:
    return {
        "mae_value": float(np.mean(abs_err)) if len(abs_err) else math.nan,
        "mae_relative": float(np.mean(rel_err)) if len(rel_err) else math.nan,
    }
