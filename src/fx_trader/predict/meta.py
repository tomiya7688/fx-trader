# {
#   "責務": {"meta": "合算した合図を採るかを、確定した合図の結果で学習した模型で判定する"},
#   "補足": [
#     "対象は、合算の向きが0でない行だけです。結果は、その合図の取引のRが正なら1です",
#     "模型は、UTCの1970年1月1日から数えたrefit_days日ごとの時刻に、",
#     "その時刻までに確定した結果だけで作り直します",
#     "合図を減らすだけで、向きを逆にせず、期待値は残します",
#     "暗号資産の現物の売りは建てず結果がないので、入力を値なしにして絞りません"
#   ]
# }
from collections.abc import Mapping

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fx_trader.predict import orchestrate
from fx_trader.predict.config import OrchestrationConfig, PredictConfig
from fx_trader.predict.features import Features
from fx_trader.predict.orchestrate import ExpertPanel
from fx_trader.predict.portfolio import Candidate
from fx_trader.predict.series import Series

# 二段目の模型の入力の列
META_COLUMNS = ("rank", "top_weight", "agreement", "atr_rate", "adx", "hour_sin", "hour_cos")
# 入力のうち、時刻の特徴から取る列
_FEATURE_COLUMNS = ("atr_rate", "adx")
_DAY_MS = 86_400_000


# {
#   "責務": {"meta_features": "合算の結果と予想役の表から、二段目の模型の入力を作る"},
#   "処理": [
#     "合算の結果と表の行が同じか調べる",
#     "rankは合算の期待値の大きさ÷費用、top_weightは最大の重みにする",
#     "agreementは、合算と同じ向きの予想役の重みの合計にする",
#     "行の時刻の特徴からatr_rateとadxを取る",
#     "日本時間の時を、1日で1周する正弦と余弦にする",
#     "合算の向きが0の行と、表の区分が現物の売りの行は、全部の列をnanにする"
#   ],
#   "引数": {
#     "combined": "combineの合算の結果", "panel": "合算に使った予想役の表",
#     "features": "同じ銘柄の特徴(atr_rateとadxの列を持つ)"
#   },
#   "戻り値": {"x": "行×META_COLUMNSの値。値がない所はnan"},
#   "エラー": {"ValueError": "合算の結果と表の行が違う"},
#   "補足": [
#     "予想役の向きは、表の取引と同じく、期待値の大きさが費用を超える場合の符号です",
#     "時刻の特徴の行がない場合は、atr_rateとadxをnanにします"
#   ]
# }
def meta_features(
    combined: Mapping[str, np.ndarray], panel: ExpertPanel, features: Features
) -> np.ndarray:
    ts_ms = np.asarray(combined["ts_ms"], dtype=np.int64)
    if not np.array_equal(ts_ms, panel.ts_ms):
        raise ValueError("合算の結果と予想役の表の行が違います")
    direction = np.asarray(combined["direction"])
    cost = np.asarray(combined["cost"], dtype=np.float64)
    weights = np.asarray(combined["weights"], dtype=np.float64)
    x = np.full((len(ts_ms), len(META_COLUMNS)), np.nan)
    size = np.abs(np.asarray(combined["ev"], dtype=np.float64))
    x[:, 0] = np.divide(size, cost, out=np.full(len(cost), np.nan), where=cost > 0)
    x[:, 1] = weights.max(axis=1, initial=0.0)
    # nanは比較がFalseになるので、値のない予想役は数えない
    with np.errstate(invalid="ignore"):
        agrees = (np.abs(panel.ev) > cost[:, None]) & (np.sign(panel.ev) == direction[:, None])
    x[:, 2] = (weights * agrees).sum(axis=1)
    row, found = orchestrate._exact_rows(features.ts_ms, ts_ms)
    for column, name in enumerate(_FEATURE_COLUMNS, start=3):
        x[found, column] = features.matrix[row[found], features.names.index(name)]
    angle = np.asarray(combined["hour"], dtype=np.float64) * (2 * np.pi / 24)
    x[:, 5], x[:, 6] = np.sin(angle), np.cos(angle)
    # 現物の売りは結果がなく、買いだけで学んだ模型の見込みは使えないので、判定の対象外にする
    unopened = (panel.market_class == "crypto_spot") & (direction < 0)
    x[(direction == 0) | unopened] = np.nan
    return x


# {
#   "責務": {"meta_outcomes": "合算の合図の取引から、行ごとの結果と確定の時刻を作る"},
#   "処理": [
#     "予想役の表と同じ数え方で、合図の取引のRと確定の時刻を求める",
#     "Rが正なら1、他は0にする"
#   ],
#   "引数": {
#     "candidate": "as_candidateの合算の候補(二段目で絞る前)", "series": "入力の1分足",
#     "config": "予測の設定", "cache": "取引の結果の使い回しの表。Noneは使わない"
#   },
#   "戻り値": [
#     "行ごとの結果。勝ちは1、負けは0、取引の結果がない行はnan",
#     "行ごとの確定の時刻。取引の結果がない行はint64の最大値"
#   ],
#   "エラー": {"ValueError": "取引先の手数料か、持ち越しの費用の設定がない"},
#   "補足": ["候補の最終確認の境目より後に終わる足は使いません"]
# }
def meta_outcomes(
    candidate: Candidate, series: Series, config: PredictConfig, *, cache: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    r, settle_ms = orchestrate.trade_results(candidate, series, config, cache)
    return np.where(np.isfinite(r), r > 0, np.nan), settle_ms


# {
#   "責務": {"meta_probability": "確定した結果で学習し直しながら、合図が勝つ見込みを求める"},
#   "処理": [
#     "入力と結果がある行を、確定の順に並べる",
#     "行の時刻ごとの作り直しの時刻を求め、その時刻までに結果が確定した行を選ぶ",
#     "確定した行がmeta_min_rows未満か、結果が1種類だけなら値なしにする",
#     "標準化とロジスティック回帰を学習して、期間の行の勝つ見込みを求める"
#   ],
#   "引数": {
#     "x": "meta_featuresの入力", "outcome": "行ごとの結果(正なら勝ち、結果がない行はnan)",
#     "settle_ms": "行ごとの結果の確定の時刻", "ts_ms": "予測の時刻", "config": "合算の設定"
#   },
#   "戻り値": {"probability": "ts_msと同じ順の勝つ見込み。模型か入力がない行はnan"},
#   "エラー": {"ValueError": "引数の行の数が違う"},
#   "補足": [
#     "時刻tの行の値は、t以前の作り直しの時刻より後に確定する結果を使いません",
#     "入力に値なしがある行は、学習にも使いません"
#   ]
# }
def meta_probability(
    x: np.ndarray,
    outcome: np.ndarray,
    settle_ms: np.ndarray,
    ts_ms: np.ndarray,
    config: OrchestrationConfig,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    settle_ms = np.asarray(settle_ms, dtype=np.int64)
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    if not len(x) == len(outcome) == len(settle_ms) == len(ts_ms):
        raise ValueError("入力、結果、確定の時刻、予測の時刻は同じ長さにします")
    complete = np.isfinite(x).all(axis=1)
    # 結果がある行を確定の順に並べると、確定した行は先頭からの区間になる
    usable = np.flatnonzero(complete & np.isfinite(outcome))
    order = usable[np.argsort(settle_ms[usable], kind="stable")]
    ready = settle_ms[order]
    period = config.refit_days * _DAY_MS
    refits, group = np.unique(ts_ms // period * period, return_inverse=True)
    probability = np.full(len(ts_ms), np.nan)
    for number, refit_ms in enumerate(refits.tolist()):
        count = int(np.searchsorted(ready, refit_ms, side="right"))
        if count < config.meta_min_rows:
            continue
        # 学習の行は表の順にして、確定の順の並びに結果が左右されないようにする
        known = np.sort(order[:count])
        won = outcome[known] > 0
        rows = np.flatnonzero((group == number) & complete)
        if won.all() or not won.any() or not len(rows):
            continue
        scaler = StandardScaler()
        linear = LogisticRegression(max_iter=1000, random_state=0)
        make_pipeline(scaler, linear).fit(x[known], won)
        # 行ごとの和にすると、まとめて予測する行の数で値の端数が変わらない
        score = (scaler.transform(x[rows]) * linear.coef_[0]).sum(axis=1) + linear.intercept_[0]
        probability[rows] = expit(score)
    return probability


# {
#   "責務": {"gate": "勝つ見込みが閾値未満の合図を、建てない行にする"},
#   "処理": [
#     "見込みがないか閾値以上の行を残す",
#     "他の行の向きとvoteを0にする。期待値は変えない"
#   ],
#   "引数": {
#     "combined": "combineの合算の結果", "probability": "meta_probabilityの勝つ見込み",
#     "threshold": "残す見込みの下限"
#   },
#   "戻り値": {"gated": "向きとvoteを置き換えた合算の結果。他の項目は同じ値"},
#   "エラー": {"ValueError": "見込みと合算の結果の行の数が違う"},
#   "補足": [
#     "見込みがない行は、二段目がない場合と同じく残します",
#     "予想し直す決済は期待値を使うので、期待値を0にすると含み益の建玉を早く閉じます"
#   ]
# }
def gate(
    combined: Mapping[str, np.ndarray], probability: np.ndarray, threshold: float
) -> dict[str, np.ndarray]:
    probability = np.asarray(probability, dtype=np.float64)
    if len(probability) != len(combined["ts_ms"]):
        raise ValueError("勝つ見込みと合算の結果は同じ長さにします")
    keep = np.isnan(probability) | (probability >= threshold)
    direction = np.where(keep, combined["direction"], 0).astype(np.int8)
    return dict(combined) | {"direction": direction, "vote": direction.copy()}
