"""段階Aの取引の集約(層2・層3): 予想器ごとの費用後の期待値を、1つの取引の判断にまとめる。

設計: docs/features/stage-a-trader.md (3層の構造)
重み・閾値・上位k・群分け・回帰係数は発見期間のデータだけで決める(fit_* は発見期間の終わりを超える行を拒む)。
判断の時刻より後に使える予想が混じったら LookAheadError で止める。
"""
# ruff: noqa: E501

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

# 候補の定義(事前登録。設計書の表と同じ。変えるときは新しい版として記録する)
# 名前 -> パラメータの候補(各辞書が1候補)
CANDIDATE_GRID: dict[str, list[dict]] = {
    "vote": [{}],
    "mean": [{}],
    "median": [{}],
    "trimmed": [{"frac": 0.1}, {"frac": 0.25}],
    "ivw": [{}],
    "agree_sum": [{}],
    "top_conf": [{}],
    "agreement": [{"thr": 0.6}, {"thr": 0.75}, {"thr": 0.9}, {"thr": 1.0}],
    "dedupe": [{"corr": 0.5}, {"corr": 0.8}],
    "ridge": [{"lam": 1.0}, {"lam": 10.0}],
    "logistic": [{"lam": 1.0}, {"lam": 10.0}],
    "topk": [{"k": 3}, {"k": 5}, {"k": 10}],
    "shrink": [{"k0": 1.0}, {"k0": 3.0}, {"k0": 10.0}],
}
_EPS = 1e-12
# ロジスティックの線形スコアの制限(fit_logistic と同じ)
_LOGIT_CLIP = 30.0


class LookAheadError(ValueError):
    """判断の時刻より後に使える予想が入力に混じった。"""


# {
#   "責務": {"Opinion": "1つの予想器(または層2の判断)の、判断時点での入力"},
#   "フィールド": {"pid": "予想器の名前", "x": "費用を引いた後の期待値(bp、向き付き。見送りは0)", "conf": "予想の確率(top_confの比較用)", "t_avail": "この値が使えるようになる時刻(ms)"}
# }
@dataclass(frozen=True)
class Opinion:
    pid: str
    x: float
    conf: float = 0.5
    t_avail: int = 0


# {
#   "責務": {"MethodSpec": "集約の方法1候補(名前・パラメータ・費用の関門の有無)"},
#   "フィールド": {"name": "CANDIDATE_GRIDのキー", "params": "候補のパラメータ", "gated": "Trueなら費用後の期待値が0を超えない限り見送る"}
# }
@dataclass(frozen=True)
class MethodSpec:
    name: str
    params: dict = field(default_factory=dict)
    gated: bool = True

    @property
    def key(self) -> str:
        p = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}({p})|{'gated' if self.gated else 'open'}"


# {
#   "責務": {"Decision": "集約の結果"},
#   "フィールド": {"side": "+1買い、-1売り、0なし", "ev": "向き方向の費用後の期待値(bp)", "enter": "建てるか"}
# }
@dataclass(frozen=True)
class Decision:
    side: int
    ev: float
    enter: bool


# {
#   "責務": {"candidate_specs": "事前登録した全候補(関門の有無を含む)を返す"},
#   "処理": ["CANDIDATE_GRIDを展開し、関門あり・なしの2版を作る"],
#   "引数": [],
#   "戻り値": {"specs": "MethodSpecのリスト(1層あたり48件)"}
# }
def candidate_specs() -> list[MethodSpec]:
    return [
        MethodSpec(n, dict(p), g)
        for n, ps in CANDIDATE_GRID.items()
        for p in ps
        for g in (True, False)
    ]


# {
#   "責務": {"LayeredSpec": "層2と層3で別々に選んだ集約方法の組(48×48=2304通りの1つ)"},
#   "フィールド": {"l2": "層2(同じ見方の予想をまとめる)の方法", "l3": "層3(時間の足ごとにまとめる)の方法"}
# }
@dataclass(frozen=True)
class LayeredSpec:
    l2: MethodSpec
    l3: MethodSpec

    @property
    def key(self) -> str:
        return f"L2:{self.l2.key}>>L3:{self.l3.key}"


# {
#   "責務": {"layered_candidate_specs": "層2と層3の候補の全組み合わせ(2304通り)を返す"},
#   "処理": ["candidate_specs の直積を、層2の方法の順→層3の方法の順に並べる"],
#   "引数": [],
#   "戻り値": {"specs": "LayeredSpecのリスト"}
# }
def layered_candidate_specs() -> list[LayeredSpec]:
    base = candidate_specs()
    return [LayeredSpec(a, b) for a in base for b in base]


# {
#   "責務": {"n_combinations": "層2と層3の候補の組み合わせ数(多重検定の補正に使う全数)"},
#   "処理": ["1層の候補数を層の数だけ掛ける"],
#   "引数": {"layers": "層の数。既定2"},
#   "戻り値": {"n": "候補数の累乗"}
# }
def n_combinations(layers: int = 2) -> int:
    return len(candidate_specs()) ** layers


# {
#   "責務": {"layer_methods": "方法の指定から、層2と層3に使う方法の組を取り出す"},
#   "処理": ["MethodSpecなら両層に同じ方法、LayeredSpecなら層ごとの方法"],
#   "引数": {"spec": "MethodSpecまたはLayeredSpec"},
#   "戻り値": {"pair": "(層2の方法, 層3の方法)"}
# }
def layer_methods(spec: MethodSpec | LayeredSpec) -> tuple[MethodSpec, MethodSpec]:
    if isinstance(spec, LayeredSpec):
        return spec.l2, spec.l3
    return spec, spec


def _sign(v: float) -> int:
    return 1 if v > _EPS else -1 if v < -_EPS else 0


# 値の符号で向きを決める方法の結果(ev は向き方向の大きさ)
def _by_value(v: float) -> tuple[int, float]:
    s = _sign(v)
    return s, abs(v) if s else 0.0


# 件数の多数で向きを決める。同数なら0
def _majority(xs: np.ndarray) -> int:
    return _sign(float((xs > 0).sum() - (xs < 0).sum()))


# {
#   "責務": {"aggregate": "判断の時刻までに使える予想だけを束ね、1つの判断にする"},
#   "処理": ["t_availが判断の時刻より後ならLookAheadError", "方法ごとに向きと費用後の期待値を計算", "関門ありは ev>0 の時だけ建てる"],
#   "引数": {"opinions": "Opinionの列", "spec": "MethodSpec", "t_decide": "判断の時刻(ms)", "fit": "発見期間で決めた値: weights(ivw)、topk(順位。候補のkだけ先頭から使う)、clusters(corr→pid→群。dedupe)、coef(lam→pid→係数。ridge/logistic)"},
#   "戻り値": {"decision": "Decision"},
#   "エラー": {"LookAheadError": "未来の予想が混じった", "KeyError": "必要なfitが無い"}
# }
def aggregate(opinions: Sequence[Opinion], spec: MethodSpec, t_decide: int, fit: dict) -> Decision:
    for o in opinions:
        if o.t_avail > t_decide:
            raise LookAheadError(
                f"{o.pid} は {o.t_avail} に使える予想で、判断の時刻 {t_decide} より後です"
            )
    if not opinions:
        return Decision(0, 0.0, False)
    x = np.array([o.x for o in opinions], dtype=float)
    n = len(x)
    name, p = spec.name, spec.params
    if name == "vote":
        side = _majority(x)
        ev = side * float(x.mean())
    elif name == "mean":
        side, ev = _by_value(float(x.mean()))
    elif name == "median":
        side, ev = _by_value(float(np.median(x)))
    elif name == "trimmed":
        k = int(p["frac"] * n)
        s = np.sort(x)
        side, ev = _by_value(float(s[k : n - k].mean()))
    elif name == "ivw":
        w = np.array([fit["weights"].get(o.pid, 0.0) for o in opinions])
        side, ev = _by_value(float((w * x).sum() / w.sum()) if w.sum() > 0 else 0.0)
    elif name == "agree_sum":
        side = _majority(x)
        ev = side * float(x[np.sign(x) == side].sum()) if side else 0.0
    elif name == "top_conf":
        top = max(opinions, key=lambda o: o.conf)
        side, ev = _by_value(top.x)
    elif name == "agreement":
        side = _majority(x)
        frac = float((np.sign(x) == side).sum()) / n if side else 0.0
        if side and frac + _EPS >= p["thr"]:
            ev = side * float(x.mean())
        else:
            side, ev = 0, 0.0
    elif name == "dedupe":
        groups: dict[int, list[float]] = {}
        for o in opinions:
            groups.setdefault(fit["clusters"][p["corr"]].get(o.pid, hash(o.pid)), []).append(o.x)
        side, ev = _by_value(float(np.mean([np.mean(v) for v in groups.values()])))
    elif name == "ridge":
        score = sum(fit["coef"][p["lam"]].get(o.pid, 0.0) * o.x for o in opinions)
        side, ev = _by_value(score)
    elif name == "logistic":
        score = sum(fit["coef"][p["lam"]].get(o.pid, 0.0) * o.x for o in opinions)
        # 学習時(fit_logistic)と同じ範囲に制限し、math.exp の桁あふれを防ぐ
        score = max(-_LOGIT_CLIP, min(_LOGIT_CLIP, score))
        nz = np.abs(x[x != 0])
        scale = float(nz.mean()) if len(nz) else 0.0
        q = 1.0 / (1.0 + math.exp(-score))
        side, ev = _by_value((2 * q - 1) * scale)
    elif name == "topk":
        # fit["topk"] は順位(良い順)。候補の k だけ先頭から使う
        chosen = set(fit["topk"][: p["k"]])
        sel = [o.x for o in opinions if o.pid in chosen]
        side, ev = _by_value(float(np.mean(sel)) if sel else 0.0)
    elif name == "shrink":
        side, ev = _by_value(float(x.mean()) * n / (n + p["k0"]))
    else:
        raise ValueError(f"未登録の方法: {name}")
    enter = side != 0 and (not spec.gated or ev > 0)
    return Decision(side, ev, enter)


# fit辞書で、候補のパラメータごとの値が要る方法 -> (fitのキー, 候補のパラメータ名または None)
FIT_NEEDS: dict[str, tuple[str, str | None]] = {
    "ivw": ("weights", None),
    "dedupe": ("clusters", "corr"),
    "ridge": ("coef", "lam"),
    "logistic": ("coef", "lam"),
    "topk": ("topk", None),
}


# {
#   "責務": {"fit_available": "候補が要る発見期間の学習結果が、その候補のパラメータ分そろっているか返す"},
#   "処理": ["FIT_NEEDSに無い方法は常にTrue", "キーが無い、またはパラメータ別の値が無ければFalse"],
#   "引数": {"spec": "MethodSpec", "fit": "fit辞書"},
#   "戻り値": {"ok": "候補を評価できるか"}
# }
def fit_available(spec: MethodSpec | LayeredSpec, fit: dict) -> bool:
    if isinstance(spec, LayeredSpec):
        # 層2は fit、層3は fit["layer3"](なければ fit)を使う
        return fit_available(spec.l2, fit) and fit_available(spec.l3, fit.get("layer3", fit))
    need = FIT_NEEDS.get(spec.name)
    if need is None:
        return True
    key, param = need
    if key not in fit:
        return False
    return param is None or spec.params[param] in fit[key]


# {
#   "責務": {"aggregate_layers": "持ち方(pidの / より前)ごとに層2で束ね、同じ足の層3で持ち方の判断を束ねる"},
#   "処理": ["全pidが rep/group 形式でなければ従来どおり1回だけ aggregate", "持ち方ごとに aggregate(層2)し decision_to_opinion で層3の入力にする", "層3は fit['layer3'] があればそれを、なければ fit を使う(層2は fit)"],
#   "引数": {"opinions": "Opinionの列(pid は rep/group)", "spec": "MethodSpec(両層に同じ方法)またはLayeredSpec(層ごとに別の方法)", "t_decide": "判断の時刻(ms)", "fit": "fit辞書"},
#   "戻り値": {"decision": "層3の Decision"},
#   "エラー": {"LookAheadError": "未来の予想が混じった"}
# }
def aggregate_layers(
    opinions: Sequence[Opinion], spec: MethodSpec | LayeredSpec, t_decide: int, fit: dict
) -> Decision:
    return aggregate_layers_cached(opinions, spec, t_decide, fit, {})


# {
#   "責務": {"aggregate_layers_cached": "aggregate_layers と同じ結果を、同じ層2の方法の結果を使い回して返す"},
#   "処理": ["全pidが rep/group 形式でなければ、層2の方法で1回だけ aggregate", "層2の方法のkeyごとに層3の入力(持ち方ごとの判断)を cache に保存して使い回す", "層3の方法で最終の判断を出す"],
#   "引数": {"opinions": "Opinionの列", "spec": "MethodSpec(両層に同じ方法)またはLayeredSpec", "t_decide": "判断の時刻(ms)", "fit": "fit辞書", "cache": "同じ opinions・t_decide の間だけ使う辞書(呼び出し側が行ごとに新しく作る)"},
#   "戻り値": {"decision": "層3の Decision"},
#   "エラー": {"LookAheadError": "未来の予想が混じった"}
# }
def aggregate_layers_cached(
    opinions: Sequence[Opinion],
    spec: MethodSpec | LayeredSpec,
    t_decide: int,
    fit: dict,
    cache: dict,
) -> Decision:
    s2, s3 = layer_methods(spec)
    if not opinions or any("/" not in o.pid for o in opinions):
        # 1層分だけの入力。層2の方法で束ねる
        return aggregate(opinions, s2, t_decide, fit)
    l3 = cache.get(s2.key)
    if l3 is None:
        by_rep: dict[str, list[Opinion]] = {}
        for o in opinions:
            by_rep.setdefault(o.pid.split("/", 1)[0], []).append(o)
        l3 = []
        for rep in sorted(by_rep):
            d2 = aggregate(by_rep[rep], s2, t_decide, fit)
            t_av = max(o.t_avail for o in by_rep[rep])
            l3.append(decision_to_opinion(rep, d2, t_av, max(o.conf for o in by_rep[rep])))
        cache[s2.key] = l3
    return aggregate(l3, s3, t_decide, fit.get("layer3", fit))


# {
#   "責務": {"decision_to_opinion": "層2の判断を、層3の入力(向き付きの費用後の期待値)に直す"},
#   "処理": ["建てない判断は0、建てる判断は 向き×期待値"],
#   "引数": {"pid": "種類の名前", "d": "Decision", "t_avail": "判断が使える時刻(ms)", "conf": "確率の代わりに使う値"},
#   "戻り値": {"o": "Opinion"}
# }
def decision_to_opinion(pid: str, d: Decision, t_avail: int, conf: float = 0.5) -> Opinion:
    return Opinion(pid, d.side * d.ev if d.enter else 0.0, conf, t_avail)


def _check_end(t_exit: Sequence[int], discovery_end: int) -> None:
    if any(t > discovery_end for t in t_exit):
        raise ValueError("発見期間の終わりを超える行を学習に使えません")


# {
#   "責務": {"fit_ivw_weights": "予想器ごとの誤差の2乗平均の逆数を重みにする(発見期間だけ)"},
#   "処理": ["行の決済時刻が発見期間の終わり以下か検査", "重み = 1 / 誤差の2乗平均(0なら大きな値)"],
#   "引数": {"errors": "pid -> (決済時刻の列, 誤差の列)", "discovery_end": "発見期間の終わり(ms)"},
#   "戻り値": {"weights": "pid -> 重み"},
#   "エラー": {"ValueError": "発見期間を超える行"}
# }
def fit_ivw_weights(errors: dict, discovery_end: int) -> dict[str, float]:
    out = {}
    for pid, (t, e) in errors.items():
        _check_end(t, discovery_end)
        m = float(np.mean(np.square(np.asarray(e, dtype=float))))
        out[pid] = 1.0 / m if m > _EPS else 1.0 / _EPS
    return out


# {
#   "責務": {"fit_clusters": "誤差の相関が閾値以上の予想器を同じ群にまとめる(発見期間だけ)"},
#   "処理": ["pidを名前順に見て、既存の群の代表との相関が閾値以上ならその群へ、無ければ新しい群"],
#   "引数": {"errors": "pid -> (決済時刻の列, 誤差の列。長さは揃える)", "thr": "相関の閾値", "discovery_end": "発見期間の終わり(ms)"},
#   "戻り値": {"clusters": "pid -> 群の番号"},
#   "エラー": {"ValueError": "発見期間を超える行"}
# }
def fit_clusters(errors: dict, thr: float, discovery_end: int) -> dict[str, int]:
    reps: list[tuple[int, np.ndarray]] = []
    out: dict[str, int] = {}
    for pid in sorted(errors):
        t, e = errors[pid]
        _check_end(t, discovery_end)
        v = np.asarray(e, dtype=float)
        for gid, rv in reps:
            c = np.corrcoef(v, rv)[0, 1] if v.std() > 0 and rv.std() > 0 else 0.0
            if c >= thr - _EPS:
                out[pid] = gid
                break
        else:
            gid = len(reps)
            reps.append((gid, v))
            out[pid] = gid
    return out


# {
#   "責務": {"select_topk": "発見期間の費用後の円の合計が大きい上位k個の予想器を選ぶ"},
#   "処理": ["発見期間の検査", "円の合計の大きい順(同じなら名前順)にk個"],
#   "引数": {"yen": "pid -> (決済時刻の列, 円の列)", "k": "個数", "discovery_end": "発見期間の終わり(ms)"},
#   "戻り値": {"pids": "選んだpidのリスト"},
#   "エラー": {"ValueError": "発見期間を超える行"}
# }
def select_topk(yen: dict, k: int, discovery_end: int) -> list[str]:
    tot = {}
    for pid, (t, v) in yen.items():
        _check_end(t, discovery_end)
        tot[pid] = float(np.sum(v))
    return sorted(tot, key=lambda p: (-tot[p], p))[:k]


# {
#   "責務": {"fit_ridge": "リッジ回帰の係数(切片なし)"},
#   "処理": ["w = (X'X + lam I)^-1 X'y"],
#   "引数": {"X": "行×予想器", "y": "実現した変化", "lam": "罰則"},
#   "戻り値": {"w": "係数のarray"}
# }
def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    m = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(m), X.T @ y)


# {
#   "責務": {"fit_logistic": "L2罰則つきロジスティック回帰の係数(切片なし)で、変化の符号を当てる"},
#   "処理": ["yを+1/-1とし、ニュートン法を固定回数(25)回す"],
#   "引数": {"X": "行×予想器", "y": "実現した変化(符号だけ使う)", "lam": "罰則"},
#   "戻り値": {"w": "係数のarray"}
# }
def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    t = (np.asarray(y) > 0).astype(float)
    w = np.zeros(X.shape[1])
    for _ in range(25):
        q = 1.0 / (1.0 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (q - t) + lam * w
        h = X.T @ (X * (q * (1 - q))[:, None]) + lam * np.eye(X.shape[1])
        w = w - np.linalg.solve(h, g)
    return w


# {
#   "責務": {"walk_forward_coefs": "時間順に、各行の判断の時刻までに決済が済んだ行だけで係数を学ぶ"},
#   "処理": ["行iについて t_exit<=t_decide[i] の行を集め、min_rows未満ならNone、あればfit_fnで学ぶ"],
#   "引数": {"t_decide": "判断の時刻の列", "t_exit": "決済の時刻の列", "X": "行×予想器", "y": "実現した変化", "fit_fn": "(X,y)->係数", "min_rows": "学ぶ最小の行数"},
#   "戻り値": {"coefs": "行ごとの係数(学べない行はNone)"}
# }
def walk_forward_coefs(
    t_decide: Sequence[int], t_exit: Sequence[int], X: np.ndarray, y: np.ndarray,
    fit_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], min_rows: int,
) -> list:  # fmt: skip
    te = np.asarray(t_exit)
    out = []
    for td in t_decide:
        m = te <= td
        out.append(fit_fn(X[m], y[m]) if int(m.sum()) >= min_rows else None)
    return out
