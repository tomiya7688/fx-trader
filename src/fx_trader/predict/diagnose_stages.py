# {
#   "責務": {"diagnose_stages": "診断の4段階と、年ごとの前向きの分け方を持つ"},
#   "補足": [
#     "学習の行は、結果が検証の年の始まり以前に確定した行だけです(結果の確定時刻 avail_ms)",
#     "閾値、十分位の境目、場面の中央値は、学習の行だけで決めます",
#     "適応の検定は、結果が確定した時刻以後にだけ、その行の成績を期待値の表に入れます",
#     "優位の判定は Judge が、試した数で補正した水準(guard.required_z)で行います",
#     "費用は frame.cost_bp(設定の手数料とすべりの式)。固定の値は使いません"
#   ]
# }
import heapq
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from fx_trader.external.evaluate import rank_ic
from fx_trader.predict import criteria
from fx_trader.predict.config import GuardConfig
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.diagnose_methods import Fit
from fx_trader.predict.guard import corrected_lower, required_z
from fx_trader.predict.timeweight import recency_report

_DAY_MS = 86_400_000
_NORMAL = NormalDist()
# 日本時間の帯の名前。7-15、15-21、21-3、3-7
BANDS = ("東京7-15", "欧州15-21", "米国21-3", "夜3-7")
SCENE_COUNT = 16


# {
#   "責務": {"DiagnoseOptions": "診断の設定値を保持する"},
#   "フィールド": {
#     "train_years": "学習に使う直前の年数", "min_train_rows": "学習の行数の下限",
#     "min_test_rows": "検証の年の行数の下限", "min_ic_rows": "年ごとのICに必要な行数",
#     "min_years": "年をまたぐ検定の年数", "min_hour_rows": "時間帯の年平均の行数",
#     "min_same_sign": "同じ符号の年の割合", "recent_years": "スプレッドを見る最近の年数",
#     "ic_top": "表の特徴の数", "shares": "両端の割合", "scene_top_share": "場面で建てる上位の割合",
#     "select_share": "選択期間にする年の割合", "min_trades": "組の検定に必要な取引数",
#     "min_months": "月ごとのt値に必要な月数", "t_select": "選択期間で選ぶt値の下限",
#     "min_year_trades": "年別の損益に必要な取引数", "hl_days": "適応の半減期(日)",
#     "n0": "適応の期待値を0に縮める件数", "adaptive_z": "適応の信頼下限の倍率",
#     "warmup_days": "適応で建て始めるまでの日数", "min_weight": "組を使う重みの下限",
#     "from_year": "行の開始の年(条件の記録用)", "max_rows": "行数の上限(条件の記録用)",
#     "delays": "約定の遅れ(分)。指定すると、両端の損益を、この分後に入った場合でも求める"
#   }
# }
@dataclass(frozen=True)
class DiagnoseOptions:
    train_years: int = 6
    min_train_rows: int = 5000
    min_test_rows: int = 500
    min_ic_rows: int = 500
    min_years: int = 5
    min_hour_rows: int = 50
    min_same_sign: float = 0.7
    recent_years: int = 3
    ic_top: int = 12
    shares: tuple[float, ...] = (0.1, 0.2, 0.5)
    scene_top_share: float = 0.3
    select_share: float = 0.6
    min_trades: int = 150
    min_months: int = 6
    t_select: float = 1.5
    min_year_trades: int = 50
    hl_days: float = 60.0
    n0: float = 100.0
    adaptive_z: tuple[float, ...] = (0.0, 1.0, 2.0)
    warmup_days: int = 180
    min_weight: float = 5.0
    from_year: int | None = None
    max_rows: int | None = None
    delays: tuple[int, ...] = ()

    # {
    #   "責務": {"condition": "検定の鍵に付ける、行と学習の条件の文字列を返す"},
    #   "引数": {},
    #   "戻り値": {"text": "同じ条件なら同じ文字列"}
    # }
    def condition(self) -> str:
        return (
            f"ty{self.train_years}|top{self.scene_top_share}|sel{self.select_share}"
            f"|n0{self.n0}|from{self.from_year}|max{self.max_rows}"
        )


# {
#   "責務": {"Judge": "試した数で補正した水準で、優位の有無を判定する"},
#   "フィールド": {"guard": "関門の設定(αと補正の方法)", "trials": "試した数N"}
# }
@dataclass(frozen=True)
class Judge:
    guard: GuardConfig
    trials: int

    # {
    #   "責務": {"z": "片側の下限に使う、標準偏差の倍数を返す"},
    #   "戻り値": {"z": "required_zの値"}
    # }
    @property
    def z(self) -> float:
        return required_z(self.trials, self.guard.alpha, self.guard.correction)

    # {
    #   "責務": {"t_critical": "年や月のt値が超えるべき値(両側)を、自由度に応じて返す"},
    #   "処理": ["両側のα/2の水準を試した数で補正し、同じ尾の確率になるt分布の点にする"],
    #   "引数": {"dof": "自由度(標本の数-1)"},
    #   "戻り値": {"value": "t値の絶対値の下限"}
    # }
    def t_critical(self, dof: int) -> float:
        z = required_z(self.trials, self.guard.alpha / 2, self.guard.correction)
        tail = 1.0 - _NORMAL.cdf(z)
        return float(student_t.ppf(1.0 - tail, max(1, dof)))

    # {
    #   "責務": {"lower": "月ごとの平均の、補正した片側の下限を返す"},
    #   "引数": {"values": "月ごとの平均"},
    #   "戻り値": {"lower": "下限。2か月未満か、ばらつきが0ならNone"}
    # }
    def lower(self, values: Sequence[float]) -> float | None:
        return corrected_lower(values, self.z)


# {
#   "責務": {"Fold": "検証の年1つ分の、学習の行と検証の行を保持する"},
#   "フィールド": {"year": "検証の年", "train": "学習の行の番号", "test": "検証の行の番号"}
# }
@dataclass(frozen=True, eq=False)
class Fold:
    year: int
    train: np.ndarray
    test: np.ndarray


# {
#   "責務": {"Scored": "手法1つの、前向きの予測と、学習の行の予測の分布を保持する"},
#   "フィールド": {
#     "score": "行ごとの予測。検証の年でない行はnan", "fold": "行の検証の年の番号。ない行は-1",
#     "q": "年ごとの、学習の行の予測の0から100%点(101点)",
#     "abs_q": "年ごとの、学習の行の予測の絶対値の0から100%点",
#     "abstain_zero": "Trueなら、予測0の行は建てられない行(対象外)として、分布と評価から除く"
#   }
# }
@dataclass(frozen=True, eq=False)
class Scored:
    score: np.ndarray
    fold: np.ndarray
    q: np.ndarray
    abs_q: np.ndarray
    abstain_zero: bool = False

    # {
    #   "責務": {"_row": "年ごとの表から、行ごとの値を引く"},
    #   "引数": {"table": "年×101の表", "p": "0から1の割合"},
    #   "戻り値": {"values": "行ごとの値。検証の年でない行はnan"}
    # }
    def _row(self, table: np.ndarray, p: float) -> np.ndarray:
        out = np.full(len(self.score), np.nan)
        inside = self.fold >= 0
        if inside.any():
            out[inside] = table[self.fold[inside], int(round(p * 100))]
        return out

    # {
    #   "責務": {"row_quantile": "学習の行の予測の分布の点を、行ごとに返す"},
    #   "引数": {"p": "0から1の割合(1%刻み)"},
    #   "戻り値": {"values": "行ごとの閾値"}
    # }
    def row_quantile(self, p: float) -> np.ndarray:
        return self._row(self.q, p)

    # {
    #   "責務": {"row_abs_quantile": "学習の行の予測の絶対値の分布の点を、行ごとに返す"},
    #   "引数": {"p": "0から1の割合(1%刻み)"},
    #   "戻り値": {"values": "行ごとの閾値"}
    # }
    def row_abs_quantile(self, p: float) -> np.ndarray:
        return self._row(self.abs_q, p)


# {
#   "責務": {"year_start_ms": "UTCの年の始まりのミリ秒を返す"},
#   "引数": {"year": "年"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def year_start_ms(year: int) -> int:
    return int(np.datetime64(f"{year:04d}-01-01", "ms").astype("int64"))


# {
#   "責務": {"make_folds": "検証の年ごとに、学習の行と検証の行を分ける"},
#   "処理": [
#     "検証の年より前の、直前train_years年の行から、結果が年の始まり以前に確定した行を選ぶ",
#     "学習か検証の行数が足りない年は作らない"
#   ],
#   "引数": {"frame": "行", "options": "設定"},
#   "戻り値": {"folds": "年の昇順の分け方"}
# }
def make_folds(frame: Frame, options: DiagnoseOptions) -> list[Fold]:
    folds: list[Fold] = []
    finite = np.isfinite(frame.ret_bp)
    for year in (int(y) for y in np.unique(frame.year)):
        start = year_start_ms(year)
        train = (
            (frame.year < year)
            & (frame.year >= year - options.train_years)
            & finite
            & (frame.avail_ms <= start)
        )
        test = frame.year == year
        if train.sum() < options.min_train_rows or test.sum() < options.min_test_rows:
            continue
        folds.append(Fold(year, np.flatnonzero(train), np.flatnonzero(test)))
    return folds


# {
#   "責務": {"score_method": "手法を年ごとに学習して、前向きの予測と学習の行の予測の分布を作る"},
#   "処理": [
#     "年ごとに、学習の行で手法を学習する",
#     "学習の行と検証の行を予測する。学習の行の予測の0から100%点を、閾値の元にする"
#   ],
#   "引数": {
#     "frame": "行", "folds": "年ごとの分け方", "fit": "手法の学習の関数",
#     "abstain_zero": "Trueなら、予測0の行(対象外の行)を分布から除く"
#   },
#   "戻り値": {"scored": "予測と分布"}
# }
def score_method(
    frame: Frame, folds: Sequence[Fold], fit: Fit, abstain_zero: bool = False
) -> Scored:
    size = len(frame.ts_ms)
    score = np.full(size, np.nan)
    fold_id = np.full(size, -1, dtype=int)
    levels = np.linspace(0, 100, 101)
    q = np.full((len(folds), 101), np.nan)
    abs_q = np.full((len(folds), 101), np.nan)
    for number, fold in enumerate(folds):
        predict = fit(frame, fold.train)
        trained = np.asarray(predict(fold.train), dtype=np.float64)
        trained = trained[np.isfinite(trained)]
        if abstain_zero:
            trained = trained[trained != 0]
        if not len(trained):
            continue
        q[number] = np.percentile(trained, levels)
        abs_q[number] = np.percentile(np.abs(trained), levels)
        score[fold.test] = np.asarray(predict(fold.test), dtype=np.float64)
        fold_id[fold.test] = number
    return Scored(score, fold_id, q, abs_q, abstain_zero)


# {
#   "責務": {"monthly_means": "値を月ごとに分けた平均を返す"},
#   "引数": {"month": "行ごとの年月", "values": "値"},
#   "戻り値": {"means": "月の昇順の平均"}
# }
def monthly_means(month: np.ndarray, values: np.ndarray) -> np.ndarray:
    if not len(values):
        return np.empty(0)
    _, inverse = np.unique(month, return_inverse=True)
    return np.bincount(inverse, weights=values) / np.bincount(inverse)


# {
#   "責務": {"t_value": "標本の平均を、標準誤差で割ったt値を返す"},
#   "引数": {"values": "標本"},
#   "戻り値": {"t": "t値。2件未満かばらつきが0ならNone"}
# }
def t_value(values: Sequence[float]) -> float | None:
    array = np.asarray(values, dtype=np.float64)
    if len(array) < 2:
        return None
    spread = float(array.std(ddof=1))
    if not spread > 0:
        return None
    return float(array.mean() / (spread / math.sqrt(len(array))))


# {
#   "責務": {"summarize": "取引の損益と費用から、件数、平均、月ごとのt値、補正した下限をまとめる"},
#   "引数": {
#     "gross": "費用前の損益(bp)", "cost": "費用(bp)", "month": "年月", "judge": "判定",
#     "min_months": "t値と下限に必要な月数"
#   },
#   "戻り値": {"summary": "n、gross_bp、cost_bp、net_bp、hit、t、lower_bp、months"}
# }
def summarize(
    gross: np.ndarray, cost: np.ndarray, month: np.ndarray, judge: Judge, min_months: int
) -> dict[str, Any]:
    net = gross - cost
    monthly = monthly_means(month, net)
    enough = len(monthly) >= min_months
    return {
        "n": int(len(gross)),
        "gross_bp": float(gross.mean()),
        "cost_bp": float(cost.mean()),
        "net_bp": float(net.mean()),
        "hit": float((gross > 0).mean()),
        "t": t_value(monthly) if enough else None,
        "lower_bp": judge.lower(monthly) if enough else None,
        "months": int(len(monthly)),
    }


# {
#   "責務": {"is_edge": "まとめが、費用後の平均がプラスで、補正した下限がプラスかを判定する"},
#   "引数": {"summary": "summarizeの結果かNone", "min_trades": "取引数の下限"},
#   "戻り値": {"edge": "優位ありならTrue"}
# }
def is_edge(summary: Mapping[str, Any] | None, min_trades: int) -> bool:
    if summary is None or summary["n"] < min_trades:
        return False
    lower = summary["lower_bp"]
    return bool(summary["net_bp"] > 0 and lower is not None and lower > 0)


# {
#   "責務": {"_by_year": "取引の費用後の損益を、年ごとの平均にする(取引が少ない年は除く)"},
#   "引数": {"year": "年", "net": "費用後の損益", "min_trades": "年の取引数の下限"},
#   "戻り値": {"table": "年から{n, net_bp}の表"}
# }
def _by_year(year: np.ndarray, net: np.ndarray, min_trades: int) -> dict[int, dict[str, Any]]:
    table: dict[int, dict[str, Any]] = {}
    for value in np.unique(year):
        inside = year == value
        if inside.sum() >= min_trades:
            table[int(value)] = {"n": int(inside.sum()), "net_bp": float(net[inside].mean())}
    return table


# {
#   "責務": {"ic_stage": "特徴ごとの年ごとのICと、時間帯別の先のリターンを求める"},
#   "処理": [
#     "特徴ごとに、年ごとの順位相関を求め、年をまたぐ平均、t値、同じ符号の年の割合を出す",
#     "時間帯(日本時間)ごとに、年ごとの先の平均リターンから、年をまたぐ平均とt値を出す",
#     "特徴は、年数、補正したt値、同じ符号の年の割合を満たせば優位あり。時間帯はさらに費用を超える"
#   ],
#   "引数": {"frame": "行", "options": "設定", "judge": "判定"},
#   "戻り値": {"result": "features、hours、spread_years、edge、note"},
#   "補足": ["先の結果が重なる行があるので、年ごとのICの平均を標本にしてt値を求めます"]
# }
def ic_stage(frame: Frame, options: DiagnoseOptions, judge: Judge) -> dict[str, Any]:
    years = [int(y) for y in np.unique(frame.year)]
    by_year = {year: np.flatnonzero(frame.year == year) for year in years}
    features = []
    for number, name in enumerate(frame.names):
        values = frame.matrix[:, number]
        ics = {}
        for year, rows in by_year.items():
            if len(rows) < options.min_ic_rows:
                continue
            ic = rank_ic(values[rows], frame.ret_bp[rows])
            if ic is not None:
                ics[year] = ic
        features.append({"name": name, **_year_test(ics.values(), options, judge), "by_year": ics})
    features.sort(key=lambda row: -abs(row["t"] or 0.0))
    hours = _hour_table(frame, by_year, options, judge)
    edge = any(row["edge"] for row in features) or any(row["edge"] for row in hours)
    note = None if features and hours else "データ不足: 年ごとの行がありません"
    return {"features": features, "hours": hours, "edge": bool(edge), "note": note}


# {
#   "責務": {"_year_test": "年ごとの値の平均、t値、同じ符号の年の割合と、優位の有無を返す"},
#   "引数": {"values": "年ごとの値", "options": "設定", "judge": "判定"},
#   "戻り値": {"row": "ic_mean、t、same_sign、years、edge"}
# }
def _year_test(values, options: DiagnoseOptions, judge: Judge) -> dict[str, Any]:
    array = np.asarray(list(values), dtype=np.float64)
    row: dict[str, Any] = {"ic_mean": None, "t": None, "same_sign": None, "years": len(array)}
    row["edge"] = False
    if not len(array):
        return row
    mean = float(array.mean())
    row["ic_mean"] = mean
    row["same_sign"] = float(np.mean(np.sign(array) == np.sign(mean))) if mean else 0.0
    row["t"] = t_value(array)
    row["edge"] = bool(
        len(array) >= options.min_years
        and row["t"] is not None
        and abs(row["t"]) >= judge.t_critical(len(array) - 1)
        and row["same_sign"] >= options.min_same_sign
    )
    return row


# {
#   "責務": {"_hour_table": "日本時間の時ごとの、先の平均リターン、費用、スプレッドの表を作る"},
#   "引数": {"frame": "行", "by_year": "年から行の番号", "options": "設定", "judge": "判定"},
#   "戻り値": {"rows": "時の昇順の行"}
# }
def _hour_table(frame, by_year, options: DiagnoseOptions, judge: Judge) -> list[dict[str, Any]]:
    recent = sorted(by_year)[-options.recent_years :]
    recent_rows = np.concatenate([by_year[y] for y in recent]) if recent else np.empty(0, int)
    rows = []
    for hour in range(24):
        inside = frame.hour == hour
        means = []
        for rows_of_year in by_year.values():
            chosen = rows_of_year[inside[rows_of_year] & np.isfinite(frame.ret_bp[rows_of_year])]
            if len(chosen) >= options.min_hour_rows:
                means.append(float(frame.ret_bp[chosen].mean()))
        if not means:
            continue
        test = _year_test(means, options, judge)
        cost = float(frame.cost_bp[inside].mean()) if inside.any() else 0.0
        recent_hour = recent_rows[inside[recent_rows] & np.isfinite(frame.ret_bp[recent_rows])]
        mean = test["ic_mean"]
        rows.append(
            {
                "hour": hour,
                "mean_bp": mean,
                "t": test["t"],
                "same_sign": test["same_sign"],
                "years": test["years"],
                "cost_bp": cost,
                "spread_bp": float(np.median(frame.spread_bp[recent_hour]))
                if len(recent_hour)
                else None,
                "abs_ret_bp": float(np.median(np.abs(frame.ret_bp[recent_hour])))
                if len(recent_hour)
                else None,
                # 偏りが費用を超える時だけ、優位あり
                "edge": bool(test["edge"] and abs(mean) > cost),
            }
        )
    return rows


# {
#   "責務": {"decile_stage": "手法ごとに、十分位別の先リターンと、両端だけ建てた損益を求める"},
#   "処理": [
#     "検証の年ごとの順位相関(年をまたぐ平均とt値)を求める",
#     "十分位の境目は、学習の行の予測の分布で決め、十分位ごとの先リターンの平均を出す",
#     "予測の絶対値の大きい両端(割合ごと)だけ、予測の符号の向きに建て、費用を引く"
#   ],
#   "引数": {
#     "frame": "行", "scored": "手法の予測", "folds": "分け方", "options": "設定",
#     "judge": "判定"
#   },
#   "戻り値": {"result": "methods、edge、note"}
# }
def decile_stage(frame, scored, folds, options: DiagnoseOptions, judge: Judge) -> dict[str, Any]:
    if not folds:
        return {"methods": {}, "edge": False, "note": _short(options)}
    methods = {}
    for name, item in scored.items():
        methods[name] = _decile_one(frame, item, folds, options, judge)
    return {"methods": methods, "edge": any(m["edge"] for m in methods.values()), "note": None}


# {
#   "責務": {"delayed_ret_bp": "delay分後に入り、同じ時間幅だけ持った時の結果(bp)を返す"},
#   "引数": {"frame": "足を持つ行", "delay": "遅れ(分)"},
#   "戻り値": {"values": "行ごとの結果。足が抜けた行、足がない行はnan"}
# }
def delayed_ret_bp(frame: Frame, delay: int) -> np.ndarray:
    series, pos = frame.series, frame.pos
    if series is None or pos is None:
        return np.full(len(frame.ts_ms), np.nan)
    last = len(series.ts_ms) - 1
    start, end = pos + delay, pos + delay + frame.horizon_min
    inside = end <= last
    start, end = np.where(inside, start, 0), np.where(inside, end, 0)
    aligned = inside & (
        series.ts_ms[end] - series.ts_ms[pos] == (delay + frame.horizon_min) * 60_000
    )
    ratio = series.close[end] / series.close[start]
    return np.where(aligned, np.log(ratio) * 1e4, np.nan)


# {
#   "責務": {"_decile_one": "手法1つの十分位の結果を作る"},
#   "引数": {"frame": "行", "item": "予測", "folds": "分け方", "options": "設定", "judge": "判定"},
#   "戻り値": {
#     "result": "accuracy、base_up_rate、ic_by_year、ic_mean、t、same_sign、deciles、edges、edge"
#   }
# }
def _decile_one(
    frame, item: Scored, folds, options: DiagnoseOptions, judge: Judge
) -> dict[str, Any]:
    score, ret = item.score, frame.ret_bp
    ok = np.isfinite(score) & np.isfinite(ret)
    if item.abstain_zero:
        ok &= score != 0
    ics = {}
    for fold in folds:
        rows = fold.test[ok[fold.test]]
        if len(rows) >= options.min_ic_rows:
            ic = rank_ic(score[rows], ret[rows])
            if ic is not None:
                ics[fold.year] = ic
    summary = _year_test(ics.values(), options, judge)
    bucket = np.zeros(len(score), dtype=int)
    for k in range(1, 10):
        bucket += score > item.row_quantile(k / 10)
    deciles = [
        {
            "decile": k + 1,
            "mean_bp": float(ret[ok & (bucket == k)].mean())
            if (ok & (bucket == k)).any()
            else None,
            "n": int((ok & (bucket == k)).sum()),
            "score_mean": float(score[ok & (bucket == k)].mean())
            if (ok & (bucket == k)).any()
            else None,
            "up_rate": float((ret[ok & (bucket == k)] > 0).mean())
            if (ok & (bucket == k)).any()
            else None,
        }
        for k in range(10)
    ]
    edges = {}
    ok_delay = {d: delayed_ret_bp(frame, d) for d in options.delays}
    for share in options.shares:
        low, high = item.row_quantile(share / 2), item.row_quantile(1 - share / 2)
        chosen = ok & (score != 0) & ((score <= low) | (score >= high))
        if not chosen.any():
            continue
        gross = np.sign(score[chosen]) * ret[chosen]
        cost = frame.cost_bp[chosen]
        row = summarize(gross, cost, frame.month[chosen], judge, options.min_months)
        row["by_year"] = _by_year(frame.year[chosen], gross - cost, options.min_year_trades)
        years = [v["net_bp"] > 0 for v in row["by_year"].values()]
        row["delayed"] = _delayed_rows(frame, chosen, score, ok_delay, options, judge)
        # 全期間だけでなく、直近90/180/365日の窓と減衰つきの日勝率・日平均、変化点(timeweight)
        row["recency"] = recency_report(frame.ts_ms[chosen], gross - cost)
        row["positive_year_share"] = float(np.mean(years)) if years else None
        row["edge"] = is_edge(row, options.min_trades) and bool(years) and np.mean(years) >= 0.5
        edges[f"{share:g}"] = row
    live = ok & (score != 0) & (ret != 0)
    return {
        "accuracy": float((np.sign(score[live]) == np.sign(ret[live])).mean())
        if live.any()
        else None,
        "base_up_rate": float((ret[ok] > 0).mean()) if ok.any() else None,
        "ic_by_year": ics, "ic_mean": summary["ic_mean"], "t": summary["t"],
        "same_sign": summary["same_sign"], "deciles": deciles, "edges": edges,
        "edge": any(row["edge"] for row in edges.values()),
    }  # fmt: skip


# {
#   "責務": {"_delayed_rows": "約定の遅れごとに、建てた行の費用後の損益をまとめる"},
#   "引数": {
#     "frame": "行", "chosen": "建てた行の印", "score": "予測", "returns": "遅れから結果の表",
#     "options": "設定", "judge": "判定"
#   },
#   "戻り値": {"rows": "遅れ(分)から、まとめ(n、gross_bp、net_bp、hit、lower_bp)。行がなければ空"}
# }
def _delayed_rows(frame, chosen, score, returns, options: DiagnoseOptions, judge: Judge):
    rows = {}
    for delay, ret in returns.items():
        usable = chosen & np.isfinite(ret)
        if usable.any():
            gross = np.sign(score[usable]) * ret[usable]
            rows[delay] = summarize(
                gross, frame.cost_bp[usable], frame.month[usable], judge, options.min_months
            )
    return rows


# {
#   "責務": {"scene_codes": "行ごとの場面の番号(時間帯の帯×値動き×流れの強さ)を作る"},
#   "処理": [
#     "帯は日本時間の時で、7-15が0、15-21が1、21-3が2、3-7が3",
#     "値動き(atr_rate)と流れの強さ(adx)が高いかは、検証の年の学習の行の中央値と比べる"
#   ],
#   "引数": {"frame": "行", "folds": "年ごとの分け方"},
#   "戻り値": {"codes": "行ごとの場面(0から15)。検証の年でない行は-1"},
#   "エラー": {"KeyError": "atr_rateかadxの列がない"}
# }
def scene_codes(frame: Frame, folds: Sequence[Fold]) -> np.ndarray:
    atr, adx = frame.column("atr_rate"), frame.column("adx")
    hour = frame.hour
    band = np.select(
        [(hour >= 7) & (hour < 15), (hour >= 15) & (hour < 21), (hour >= 21) | (hour < 3)],
        [0, 1, 2],
        3,
    )
    codes = np.full(len(hour), -1, dtype=int)
    for fold in folds:
        high_vol = atr[fold.test] > np.median(atr[fold.train])
        high_adx = adx[fold.test] > np.median(adx[fold.train])
        codes[fold.test] = band[fold.test] * 4 + high_vol * 2 + high_adx
    return codes


# {
#   "責務": {"scene_name": "場面の番号から、表示の名前を返す"},
#   "引数": {"code": "0から15"},
#   "戻り値": {"name": "帯/値動き/流れの強さ"}
# }
def scene_name(code: int) -> str:
    vol = "高vol" if (code % 4) // 2 else "低vol"
    trend = "強trend" if code % 2 else "弱trend"
    return f"{BANDS[code // 4]}/{vol}/{trend}"


# {
#   "責務": {"_short": "データ不足の理由の文を返す"},
#   "引数": {"options": "設定"},
#   "戻り値": {"note": "文"}
# }
def _short(options: DiagnoseOptions) -> str:
    return (
        f"データ不足: 学習{options.min_train_rows}行と"
        f"検証{options.min_test_rows}行がそろう年がありません"
    )


# {
#   "責務": {"_active": "予測の絶対値が閾値以上の行を返す。予測0(見送り)の行は除く"},
#   "引数": {"frame": "行", "item": "予測", "options": "設定"},
#   "戻り値": {"mask": "建てる行"}
# }
def _active(frame: Frame, item: Scored, options: DiagnoseOptions) -> np.ndarray:
    threshold = item.row_abs_quantile(1 - options.scene_top_share)
    return np.isfinite(item.score) & (item.score != 0) & (np.abs(item.score) >= threshold)


# {
#   "責務": {"scene_stage": "手法×場面の組を選択期間で選び、確認期間で前向きに検定する"},
#   "処理": [
#     "前向きの予測がある年を、前の部分(選択期間)と後ろの部分(確認期間)に分ける",
#     "予測の絶対値が学習の行の上位の点以上の行だけを、予測の向きに建てる",
#     "選択期間で、費用後の平均がプラスで月ごとのt値が基準を超えた組を選ぶ",
#     "選んだ組をまとめた確認期間の費用後の平均と補正した下限で、優位の有無を判定する"
#   ],
#   "引数": {
#     "frame": "行", "scored": "手法の予測", "folds": "分け方", "options": "設定",
#     "judge": "判定"
#   },
#   "戻り値": {"result": "tested、chosen、eval_total、overall、best_by_scene、edge、note"}
# }
def scene_stage(frame, scored, folds, options: DiagnoseOptions, judge: Judge) -> dict[str, Any]:
    empty = {"tested": 0, "chosen": [], "eval_total": None, "overall": {}, "edge": False}
    years = [fold.year for fold in folds]
    if len(years) < 2 or not scored:
        return empty | {"note": _short(options)}
    try:
        scene = scene_codes(frame, folds)
    except KeyError as error:
        return empty | {"note": f"場面の列がありません: {error}"}
    cut = min(max(1, round(options.select_share * len(years))), len(years) - 1)
    select_years, eval_years = years[:cut], years[cut:]
    in_select, in_eval = np.isin(frame.year, select_years), np.isin(frame.year, eval_years)
    tested, chosen, overall, evaluation = 0, [], {}, []
    for name, item in scored.items():
        trade = _active(frame, item, options) & np.isfinite(frame.ret_bp)
        gross_all = np.sign(item.score) * frame.ret_bp

        def stats(mask, trade=trade, gross_all=gross_all):
            rows = mask & trade
            if rows.sum() < options.min_trades:
                return None
            return summarize(
                gross_all[rows], frame.cost_bp[rows], frame.month[rows], judge, options.min_months
            )

        overall[name] = {"select": stats(in_select), "eval": stats(in_eval)}
        for code in range(SCENE_COUNT):
            chosen_select = stats(in_select & (scene == code))
            if chosen_select is None:
                continue
            tested += 1
            if chosen_select["net_bp"] > 0 and (chosen_select["t"] or 0.0) > options.t_select:
                rows = in_eval & (scene == code) & trade
                chosen.append(
                    {
                        "scene": code, "scene_name": scene_name(code), "method": name,
                        "select": chosen_select, "eval": stats(in_eval & (scene == code)),
                    }
                )  # fmt: skip
                evaluation.append((rows, gross_all))
    total = None
    if evaluation:
        rows = [np.flatnonzero(mask) for mask, _ in evaluation]
        gross = np.concatenate([g[r] for r, (_, g) in zip(rows, evaluation, strict=True)])
        index = np.concatenate(rows)
        if len(gross):
            total = summarize(
                gross, frame.cost_bp[index], frame.month[index], judge, options.min_months
            )
            total["pairs"] = len(chosen)
            total["pairs_positive"] = sum(
                1 for row in chosen if row["eval"] is not None and row["eval"]["net_bp"] > 0
            )
            total["net_mean"] = total["net_bp"]
            total["lower"] = total["lower_bp"]
    # 並びも、t値だけでなく、費用後の平均・正解率・補正した下限の順位の集約で決める
    order = criteria.select_multi(
        criteria.to_matrix(
            [
                {k: row["select"].get(k) for k in ("t", "net_bp", "hit", "lower_bp")}
                for row in chosen
            ],
            ("t", "net_bp", "hit", "lower_bp"),
        )
    )
    chosen[:] = [chosen[k] for k in order]
    return {
        "select_years": select_years, "eval_years": eval_years, "tested": tested,
        "chosen": chosen, "eval_total": total, "overall": overall,
        "edge": is_edge(total, options.min_trades), "note": None,
    }  # fmt: skip


# {
#   "責務": {"adaptive_run": "確定した成績だけで期待値を更新し、信頼下限が0を超える手法を選ぶ"},
#   "処理": [
#     "行を時刻の順に進め、結果が確定した行だけを期待値の表に入れる(半減期で薄める)",
#     "合図のある手法のうち、縮めた期待値から標準誤差×zを引いた下限が0を超え最大のものを選ぶ",
#     "どれも超えなければ建てない"
#   ],
#   "引数": {
#     "frame": "行", "scored": "手法の予測", "folds": "分け方", "options": "設定",
#     "z": "倍率"
#   },
#   "戻り値": {"choice": "選んだ手法の番号。建てない行は-1", "candidates": "合図のある行"},
#   "補足": ["閾値は学習の行の予測の分布で決めます。結果が確定する前の成績は、表に入れません"]
# }
def adaptive_run(
    frame: Frame,
    scored: Mapping[str, Scored],
    folds: Sequence[Fold],
    options: DiagnoseOptions,
    z: float,
) -> tuple[np.ndarray, np.ndarray]:
    size = len(frame.ts_ms)
    choice = np.full(size, -1, dtype=int)
    candidates = np.zeros(size, dtype=bool)
    items = list(scored.values())
    if not items or not folds:
        return choice, candidates
    scene = scene_codes(frame, folds)
    active = [_active(frame, item, options) for item in items]
    sign = [np.sign(item.score) for item in items]
    net = [sign[m] * frame.ret_bp - frame.cost_bp for m in range(len(items))]
    scored_rows = scene >= 0
    start = frame.ts_ms[scored_rows].min() + options.warmup_days * _DAY_MS
    decay = math.log(2) / (options.hl_days * _DAY_MS)
    state: dict[tuple[int, int], list[float]] = {}
    pending: list[tuple[int, int]] = []
    ts, avail = frame.ts_ms, frame.avail_ms
    finite = np.isfinite(frame.ret_bp)
    for i in range(size):
        now = int(ts[i])
        # 結果が確定した行の成績を、表に入れる
        while pending and pending[0][0] <= now:
            _, j = heapq.heappop(pending)
            if scene[j] < 0:
                continue
            for m in range(len(items)):
                if active[m][j] and np.isfinite(net[m][j]):
                    cell = state.setdefault((m, int(scene[j])), [0.0, 0.0, 0.0, float(ts[j])])
                    shrink = math.exp(-decay * max(float(ts[j]) - cell[3], 0.0))
                    cell[0] *= shrink
                    cell[1] *= shrink
                    cell[2] *= shrink
                    cell[3] = float(ts[j])
                    cell[0] += 1.0
                    cell[1] += net[m][j]
                    cell[2] += net[m][j] ** 2
        if finite[i]:
            heapq.heappush(pending, (int(avail[i]), i))
        if now < start or scene[i] < 0:
            continue
        signals = [m for m in range(len(items)) if active[m][i]]
        if not signals:
            continue
        candidates[i] = True
        best = None
        for m in signals:
            cell = state.get((m, int(scene[i])))
            if cell is None or cell[0] < options.min_weight:
                continue
            shrink = math.exp(-decay * max(now - cell[3], 0.0))
            weight, total, square = cell[0] * shrink, cell[1] * shrink, cell[2] * shrink
            mean = total / (weight + options.n0)
            variance = max(square / (weight + 1e-9) - (total / (weight + 1e-9)) ** 2, 1e-6)
            lower = mean - z * math.sqrt(variance / (weight + options.n0))
            if lower > 0 and (best is None or lower > best[0]):
                best = (lower, m)
        if best is not None:
            choice[i] = best[1]
    return choice, candidates


# {
#   "責務": {"adaptive_choices": "adaptive_runの、行ごとの選んだ手法の番号だけを返す"},
#   "引数": {
#     "frame": "行", "scored": "手法の予測", "folds": "分け方", "options": "設定",
#     "z": "倍率"
#   },
#   "戻り値": {"choice": "選んだ手法の番号。建てない行は-1"}
# }
def adaptive_choices(frame, scored, folds, options: DiagnoseOptions, z: float) -> np.ndarray:
    return adaptive_run(frame, scored, folds, options, z)[0]


# {
#   "責務": {"adaptive_stage": "適応の運用を、倍率ごとに前向きで回し、費用後の成績を判定する"},
#   "引数": {
#     "frame": "行", "scored": "手法の予測", "folds": "分け方", "options": "設定",
#     "judge": "判定"
#   },
#   "戻り値": {"result": "runs(倍率ごとの結果)、hl_days、n0、edge、note"}
# }
def adaptive_stage(frame, scored, folds, options: DiagnoseOptions, judge: Judge) -> dict[str, Any]:
    base = {"runs": [], "hl_days": options.hl_days, "n0": options.n0, "edge": False}
    if not folds or not scored:
        return base | {"note": _short(options)}
    try:
        scene_codes(frame, folds)
    except KeyError as error:
        return base | {"note": f"場面の列がありません: {error}"}
    items = list(scored.values())
    runs = []
    for z in options.adaptive_z:
        choice, candidates = adaptive_run(frame, scored, folds, options, z)
        rows = np.flatnonzero((choice >= 0) & np.isfinite(frame.ret_bp))
        row: dict[str, Any] = {
            "z": float(z), "candidates": int(candidates.sum()),
            "abstained": int(candidates.sum() - (choice >= 0).sum()), "trades": int(len(rows)),
            "edge": False, "summary": None, "by_year": {},
        }  # fmt: skip
        if len(rows):
            gross = np.array([np.sign(items[choice[i]].score[i]) * frame.ret_bp[i] for i in rows])
            cost = frame.cost_bp[rows]
            row["summary"] = summarize(gross, cost, frame.month[rows], judge, options.min_months)
            row["by_year"] = _by_year(frame.year[rows], gross - cost, options.min_year_trades)
            row["edge"] = is_edge(row["summary"], options.min_trades)
            row["share_by_method"] = {
                name: int((choice[rows] == m).sum()) for m, name in enumerate(scored)
            }
        runs.append(row)
    return base | {"runs": runs, "edge": any(row["edge"] for row in runs), "note": None}
