# {
#   "責務": {"orchestrate": "予想役の行ごとの値と確定した結果の表を作り、予想役を合算する"},
#   "補足": [
#     "予想役は、同じ取引先、銘柄、時間幅の学習の版と、指標の規則です",
#     "時刻tの行の期待値と場面は、tまでに終わった足だけから作ります",
#     "取引の結果は決済の足が終わった時刻、正解の変化は正解の終わりの時刻に確定します。",
#     "時刻tの判断では、settledで確定した結果だけを使います",
#     "指標の対応は、作り直しの時刻までに確定した行だけで作ります。作り直しの時刻は、",
#     "UTCの1970年1月1日から数えたrefit_days日ごとです",
#     "最終確認の期間の合図と価格は、版の境目の最小値で切って使いません",
#     "成績による重みは行ごとに、学習で重み付けする模型はrefit_days日ごとに、",
#     "その時刻までに確定した結果だけで作ります",
#     "追加の予想役(類似チャート、テクニカル総合、建玉の偏り)は、指標の後に設定の順で足します。",
#     "値が作れない追加の予想役は、列にせず理由を残します"
#   ]
# }
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.linear_model import Ridge

from fx_trader.models import MINUTE_MS
from fx_trader.predict import analog, cot, portfolio, rating
from fx_trader.predict.config import OrchestrationConfig, PredictConfig
from fx_trader.predict.features import Features, build_features, subset
from fx_trader.predict.labels import make_labels
from fx_trader.predict.portfolio import Candidate, Options
from fx_trader.predict.series import Series
from fx_trader.predict.sessions import label_end_ms, prediction_window, weekday

# 指標の予想役の名前。この順に表の列にする。hour以外は特徴の列の名前と同じ
INDICATOR_EXPERTS = ("ma_cross", "macd_hist", "rsi", "stoch", "bollinger", "donchian", "hour")
# 場面の時間帯。日本時間の3-9時、9-16時、16-22時、22-3時
SESSIONS = ("early", "tokyo", "europe", "us")
# 時間帯の始まりの時(日本時間)。最初の時間帯の前の0時から3時は、最後の時間帯
_SESSION_FROM_HOURS = (3, 9, 16, 22)
# 指標の対応を作るのに必要な、確定した行の数
_MIN_INDICATOR_ROWS = 200
# 予想役の取引の結果がない所の、確定の時刻。どの判断の時刻でも確定しない
_NEVER_MS = np.iinfo(np.int64).max
_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_JST_HOURS = 9
# 曜日の組の数(月から木、金、土日)と、組の分け目の曜日の番号(月曜が0)
_DAY_GROUPS = 3
_FRIDAY = 4
# 版の合図と同じ値を、表の基本の値にする項目と型
_BASE_TYPES = {"cost": np.float64, "stop_width": np.float64, "atr": np.float64, "hour": np.int8}
# 合算の方式
METHODS = ("equal", "performance", "learned")
# 場面の数。時間帯4つ×値動き2つ×流れの強さ2つ
_CONTEXTS = len(SESSIONS) * 4
# 成績の集計の、全場面の列の番号
_ALL_CONTEXTS = _CONTEXTS
# Rの分散がこの値以下なら、ばらつきがないので成績を作らない
_MIN_VARIANCE = 1e-12
# 合算の合図のうち、版の合図と同じ項目
_SIGNAL_NAMES = ("ts_ms", "direction", "ev", "cost", "stop_width", "atr", "hour", "vote")
# 長い価格がない場合の、類似チャートと建玉の偏りの値なしの理由
_NO_LONG_PRICES = "長い価格がありません"
# 建玉の行がない場合の値なしの理由
_NO_COT_ROWS = "建玉の行がありません"


# {
#   "責務": {"ExtraData": "追加の予想役に使う、長い価格と建玉の行と、値なしの理由を保持する"},
#   "フィールド": {
#     "long_series": "analog_sourceの同じ銘柄の1分足。ない場合はNone",
#     "cot_rows": "建玉の行。ファイルがないか読めない場合はNone",
#     "reasons": "予想役の名前と、読み込みで分かった値なしの理由の対応"
#   },
#   "補足": ["長い価格は、最終確認の境目までに終わる足だけを使います。build_panelでも切ります"]
# }
@dataclass(frozen=True, eq=False)
class ExtraData:
    long_series: Series | None
    cot_rows: list[cot.CotRow] | None
    reasons: dict[str, str]


# {
#   "責務": {"ExpertPanel": "1つの取引先、銘柄、時間幅の、行ごとの予想役の値を保持する"},
#   "フィールド": {
#     "ts_ms": "予測の時刻(int64、昇順、重複なし)。版の合図の時刻の和集合",
#     "names": "予想役の名前。版の名前の後に、INDICATOR_EXPERTSの順の指標",
#     "ev": "行×予想役の、符号付きの価格差の期待値。値がない所はnan",
#     "pnl": "行×予想役の取引のR(費用を引いた損益÷(損切りの幅+費用))。取引がない所はnan",
#     "settle_ms": "行×予想役の取引の確定の時刻。取引がない所はint64の最大値",
#     "change": "行ごとの正解の中値の変化。正解が作れない行はnan",
#     "label_ms": "行ごとの正解の終わりの時刻。正解の変化はこの時刻に確定する",
#     "context": "行ごとの場面の番号0から15(int8)",
#     "base": "行ごとのcost、stop_width、atr、hour。行を持つ最初の版の合図の値",
#     "holdout_ms": "表の版の最終確認の境目の最小値。行と価格はこの時刻より前",
#     "market_class": "表の版の区分(fx、crypto_margin、crypto_spot)。現物の売りの判定に使う",
#     "extra": "表の列にある追加の予想役の名前。設定の順",
#     "unavailable": "値が作れず列にしなかった追加の予想役の名前と理由",
#     "extra_rows": "追加の予想役ごとの、元の行の数。analogは過去の形の行、他は対応の行",
#     "value_share": "追加の予想役ごとの、表の行のうち予想役の値がある割合"
#   },
#   "補足": [
#     "pnlとchangeは未来の結果を含みます。時刻tの判断では、",
#     "settled(settle_ms, t)かsettled(label_ms, t)がTrueの所だけを使います"
#   ]
# }
@dataclass(frozen=True, eq=False)
class ExpertPanel:
    ts_ms: np.ndarray
    names: tuple[str, ...]
    ev: np.ndarray
    pnl: np.ndarray
    settle_ms: np.ndarray
    change: np.ndarray
    label_ms: np.ndarray
    context: np.ndarray
    base: dict[str, np.ndarray]
    holdout_ms: int
    market_class: str
    extra: tuple[str, ...] = ()
    unavailable: dict[str, str] = field(default_factory=dict)
    extra_rows: dict[str, int] = field(default_factory=dict)
    value_share: dict[str, float] = field(default_factory=dict)


# {
#   "責務": {"settled": "判断の時刻までに確定した結果を選ぶ"},
#   "処理": ["確定の時刻が判断の時刻以前かを調べる"],
#   "引数": {"settle_ms": "確定の時刻の配列", "now_ms": "判断の時刻"},
#   "戻り値": {"done": "確定していればTrue。settle_msと同じ形"}
# }
def settled(settle_ms: np.ndarray, now_ms: int) -> np.ndarray:
    return np.asarray(settle_ms) <= now_ms


# {
#   "責務": {"context_of": "時刻ごとの場面の番号を、時間帯、値動き、流れの強さから作る"},
#   "処理": [
#     "日本時間の時から時間帯を決める",
#     "時刻の特徴のatr_rateが、直前のvol_days日の行の平均を超えるかを調べる",
#     "時刻の特徴のADXがadx_trend以上かを調べる",
#     "時間帯×4+値動き×2+流れの強さの番号にする"
#   ],
#   "引数": {
#     "features": "同じ銘柄の特徴(adxとatr_rateの列を持つ)",
#     "ts_ms": "場面を求める予測の時刻", "config": "合算の設定"
#   },
#   "戻り値": {"context": "0から15の番号(int8)。ts_msと同じ順"},
#   "補足": [
#     "直前の行は、開始がvol_days日前以後で、時刻より前の行です。時刻の行は含みません",
#     "時刻の特徴の行がないか、直前の行がない場合は、値動きと流れの印を0にします"
#   ]
# }
def context_of(features: Features, ts_ms: np.ndarray, config: OrchestrationConfig) -> np.ndarray:
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    hour = (ts_ms // _HOUR_MS + _JST_HOURS) % 24
    session = np.searchsorted(_SESSION_FROM_HOURS, hour, side="right") - 1
    session[session < 0] = len(SESSIONS) - 1
    row, found = _exact_rows(features.ts_ms, ts_ms)
    rate = features.matrix[:, features.names.index("atr_rate")].astype(np.float64)
    # 先頭からの和の差で、直前の期間の平均を求める。後の行は前の値に影響しない
    total = np.concatenate(([0.0], np.cumsum(rate)))
    low = np.searchsorted(features.ts_ms, ts_ms - config.vol_days * _DAY_MS)
    high = np.searchsorted(features.ts_ms, ts_ms)
    compared = found & (high > low)
    volatile = np.zeros(len(ts_ms), dtype=bool)
    mean = (total[high[compared]] - total[low[compared]]) / (high - low)[compared]
    volatile[compared] = rate[row[compared]] > mean
    trending = np.zeros(len(ts_ms), dtype=bool)
    strength = features.matrix[row[found], features.names.index("adx")].astype(np.float64)
    trending[found] = strength * 100 >= config.adx_trend
    return (session * 4 + volatile * 2 + trending).astype(np.int8)


# {
#   "責務": {"indicator_ev": "指標の値から、正解の変化の期待値を作る"},
#   "処理": [
#     "hourは日本時間の時と曜日の組、他は特徴の列の値を、行の区分の元にする",
#     "時刻ごとの作り直しの時刻を求め、その時刻までに正解が確定した行を選ぶ",
#     "確定した行が200未満なら値なしにする",
#     "値の指標は確定した行の分位でindicator_bins個の区分にし、hourは組を区分にする",
#     "区分ごとの正解の変化の平均を、同じ区分の時刻の期待値にする"
#   ],
#   "引数": {
#     "name": "INDICATOR_EXPERTSの名前", "features": "対応を作る元の行の特徴",
#     "change": "特徴の行ごとの正解の変化。正解がない行はnan",
#     "label_ms": "特徴の行ごとの正解の終わりの時刻",
#     "ts_ms": "期待値を求める予測の時刻", "config": "合算の設定"
#   },
#   "戻り値": {"ev": "ts_msと同じ順の期待値(価格差)。値がない時刻はnan"},
#   "エラー": {"ValueError": "知らない名前か、changeかlabel_msの長さが特徴と違う"},
#   "補足": [
#     "曜日の組は、月から木、金、土日です(暗号資産は土日も予想します)",
#     "hour以外は、特徴の行がない時刻は値なしです",
#     "確定した行がない区分の時刻は値なしです"
#   ]
# }
def indicator_ev(
    name: str,
    features: Features,
    change: np.ndarray,
    label_ms: np.ndarray,
    ts_ms: np.ndarray,
    config: OrchestrationConfig,
) -> np.ndarray:
    if name not in INDICATOR_EXPERTS:
        raise ValueError(f"指標の予想役の名前が不明です: {name}")
    change = np.asarray(change, dtype=np.float64)
    label_ms = np.asarray(label_ms, dtype=np.int64)
    if not len(features.ts_ms) == len(change) == len(label_ms):
        raise ValueError("正解の変化と終わりの時刻は、特徴の行と同じ長さにします")
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    if name == "hour":
        values = _hour_groups(features.ts_ms)
        targets = _hour_groups(ts_ms)
    else:
        values = features.matrix[:, features.names.index(name)].astype(np.float64)
        row, found = _exact_rows(features.ts_ms, ts_ms)
        targets = np.full(len(ts_ms), np.nan)
        targets[found] = values[row[found]]
    groups = 24 * _DAY_GROUPS if name == "hour" else None
    return binned_ev(values, change, label_ms, targets, ts_ms, config, groups=groups)


# {
#   "責務": {"binned_ev": "予想役の値から、区分ごとの正解の変化の平均で期待値を作る"},
#   "処理": [
#     "時刻ごとの作り直しの時刻を求め、その時刻までに正解が確定した行を選ぶ",
#     "確定した行が200未満なら値なしにする",
#     "groupsがなければ確定した行の値の分位でindicator_bins個の区分にし、",
#     "groupsがあれば値を区分の番号として使う",
#     "区分ごとの正解の変化の平均を、同じ区分の時刻の期待値にする"
#   ],
#   "引数": {
#     "values": "対応を作る元の行の値。値がない行はnan",
#     "change": "元の行の正解の変化。正解がない行はnan",
#     "label_ms": "元の行の正解の終わりの時刻", "targets": "期待値を求める時刻の値",
#     "ts_ms": "期待値を求める予測の時刻", "config": "合算の設定",
#     "groups": "値が区分の番号(0からgroups-1)の場合の区分の数。Noneは分位で分ける"
#   },
#   "戻り値": {"ev": "ts_msと同じ順の期待値(価格差)。値がない時刻はnan"},
#   "エラー": {"ValueError": "values、change、label_msの長さが違う"},
#   "補足": [
#     "indicator_evの区分の平均の部分です。指標と追加の予想役で同じ作り方にします",
#     "確定した行がない区分の時刻は値なしです"
#   ]
# }
def binned_ev(
    values: np.ndarray,
    change: np.ndarray,
    label_ms: np.ndarray,
    targets: np.ndarray,
    ts_ms: np.ndarray,
    config: OrchestrationConfig,
    *,
    groups: int | None = None,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    change = np.asarray(change, dtype=np.float64)
    label_ms = np.asarray(label_ms, dtype=np.int64)
    if not len(values) == len(change) == len(label_ms):
        raise ValueError("値、正解の変化、終わりの時刻は同じ長さにします")
    targets = np.asarray(targets, dtype=np.float64)
    ts_ms = np.asarray(ts_ms, dtype=np.int64)
    # 正解がある行を確定の順に並べると、確定した行は先頭からの区間になる
    usable = np.flatnonzero(np.isfinite(change) & np.isfinite(values))
    order = usable[np.argsort(label_ms[usable], kind="stable")]
    ready = label_ms[order]
    period = config.refit_days * _DAY_MS
    refits, group = np.unique(ts_ms // period * period, return_inverse=True)
    ev = np.full(len(ts_ms), np.nan)
    for number, refit_ms in enumerate(refits.tolist()):
        count = int(np.searchsorted(ready, refit_ms, side="right"))
        if count < _MIN_INDICATOR_ROWS:
            continue
        known = order[:count]
        rows = np.flatnonzero((group == number) & np.isfinite(targets))
        if groups is not None:
            seen, wanted = values[known], targets[rows]
            size = groups
        else:
            shares = np.arange(1, config.indicator_bins) / config.indicator_bins
            edges = np.quantile(values[known], shares)
            seen = np.searchsorted(edges, values[known], side="right")
            wanted = np.searchsorted(edges, targets[rows], side="right")
            size = config.indicator_bins
        seen, wanted = seen.astype(np.int64), wanted.astype(np.int64)
        total = np.bincount(seen, weights=change[known], minlength=size)
        counts = np.bincount(seen, minlength=size)
        mean = np.divide(total, counts, out=np.full(size, np.nan), where=counts > 0)
        ev[rows] = mean[wanted]
    return ev


# {
#   "責務": {"build_panel": "版と指標の予想役の、行ごとの値と確定する結果の表を作る"},
#   "処理": [
#     "版の取引先、銘柄、時間幅、予測の間隔が同じか調べる",
#     "版の最終確認の境目の最小値より前の合図の時刻の和集合を行にする",
#     "行の数×予想役の数が上限を超えれば、特徴を作る前に失敗にする",
#     "価格を同じ境目までに終わる足にする",
#     "版の期待値と、行を持つ最初の版の基本の値を入れる",
#     "価格から特徴を作り、予想する時刻の行の正解で、指標の期待値を作る",
#     "追加の予想役の入力があれば、設定の順に追加の予想役の期待値を作る。",
#     "値が作れない予想役は列にせず、理由を残す",
#     "行の正解の変化と、その確定の時刻を作る",
#     "場面の番号を作る",
#     "予想役ごとに、trade_resultsで取引のRと確定の時刻を作る"
#   ],
#   "引数": {
#     "versions": "同じ取引先、銘柄、時間幅の版",
#     "series": "版の入力の銘柄の1分足。最初の合図より前の足も含める", "config": "予測の設定",
#     "extra": "追加の予想役の入力。Noneは追加の予想役を足さない",
#     "check": "時間の上限を調べる関数。Noneは調べない",
#     "decide_before_ms": "追加の予想役の列の有無を、この時刻より前の行だけで決める。Noneは全部の行"
#   },
#   "戻り値": {"panel": "予想役の表"},
#   "エラー": {
#     "ValueError": "版の指定の不備、合図か価格がない、表が上限超え、手数料の設定がない",
#     "TimeoutError": "checkが時間の上限を超えたと判定した"
#   },
#   "補足": [
#     "表の上限は、設定の追加の予想役を全部足した列の数で調べます",
#     "取引の費用、損切りの幅、ATRは、どの予想役にも行の基本の値を使います",
#     "1日後の版の取引の結果は、日の初めに限らず、建てられる時刻の全部の行で作ります",
#     "暗号資産の現物の売りは建てないので、結果がありません"
#   ]
# }
def build_panel(
    versions: Sequence[Candidate],
    series: Series,
    config: PredictConfig,
    extra: ExtraData | None = None,
    *,
    check: Callable[[str], None] | None = None,
    decide_before_ms: int | None = None,
) -> ExpertPanel:
    settings = config.orchestration
    requested = settings.extra_experts if extra is not None else ()
    anchor = _checked_anchor(versions)
    horizon_min = anchor.horizon_min
    holdout_ms = min(version.holdout_ms for version in versions)
    times = []
    for version in versions:
        stamps = np.asarray(version.signals["ts_ms"], dtype=np.int64)
        times.append(stamps[stamps < holdout_ms])
    ts_ms = np.unique(np.concatenate(times))
    if not len(ts_ms):
        raise ValueError(f"最終確認の境目より前の合図がありません: {anchor.version}")
    names = (*(version.version for version in versions), *INDICATOR_EXPERTS)
    # 値が作れない追加の予想役は列にしないが、上限は全部を足した数で調べる
    columns = len(names) + len(requested)
    cells = len(ts_ms) * columns
    if cells > settings.max_cells:
        raise ValueError(
            f"予想役の表が上限を超えます: {len(ts_ms)}行×{columns}役={cells} > "
            f"max_cells={settings.max_cells}"
        )
    series = portfolio._cut(series, holdout_ms)
    if not len(series.ts_ms):
        raise ValueError(f"最終確認の境目より前の価格がありません: {anchor.version}")

    ev = np.full((len(ts_ms), len(names)), np.nan)
    base = {key: np.zeros(len(ts_ms), dtype=kind) for key, kind in _BASE_TYPES.items()}
    # 後の版から順に入れて、行を持つ最初の版の値を残す
    for column in reversed(range(len(versions))):
        signals = versions[column].signals
        before = np.asarray(signals["ts_ms"]) < holdout_ms
        rows = np.searchsorted(ts_ms, times[column])
        ev[rows, column] = np.asarray(signals["ev"], dtype=np.float64)[before]
        for key, values in base.items():
            values[rows] = np.asarray(signals[key])[before]

    market = portfolio._market(anchor)
    features = build_features(series, step_min=anchor.step_min, others={})
    # 指標の対応は、版の学習と同じく予想する時刻の行で作る
    window = prediction_window(features.ts_ms, horizon_min, market=market)
    train = subset(features, window)
    answers = make_labels(series, train.index, horizon_min, market=market).change
    ends = label_end_ms(train.ts_ms, horizon_min, market=market)
    for column, name in enumerate(INDICATOR_EXPERTS, start=len(versions)):
        ev[:, column] = indicator_ev(name, train, answers, ends, ts_ms, settings)
    found = _ExtraColumns()
    if requested:
        found = _extra_columns(
            requested,
            _MappingRows(train.ts_ms, answers, ends),
            ts_ms,
            series,
            anchor,
            settings,
            extra,
            holdout_ms,
            check or (lambda step: None),
            decide_before_ms,
        )
        names = (*names, *found.ev)
        ev = np.column_stack([ev, *found.ev.values()]) if found.ev else ev

    change = np.full(len(ts_ms), np.nan)
    position, inside = portfolio._find_bars(series, ts_ms - MINUTE_MS)
    change[inside] = make_labels(series, position[inside], horizon_min, market=market).change
    label_ms = np.asarray(label_end_ms(ts_ms, horizon_min, market=market), dtype=np.int64)
    context = context_of(features, ts_ms, settings)
    del features, train, answers, ends

    pnl = np.empty(ev.shape)
    settle_ms = np.empty(ev.shape, dtype=np.int64)
    # 基本の値が同じなので、同じ行と向きの取引は予想役の間で1回だけ計算する
    cache: dict = {}
    for column in range(len(names)):
        expert = replace(
            anchor,
            signals=_expert_signals(ts_ms, ev[:, column], base),
            holdout_ms=holdout_ms,
        )
        pnl[:, column], settle_ms[:, column] = trade_results(expert, series, config, cache)
    market_class = portfolio._market_class(anchor.venue, anchor.venue_symbol)
    return ExpertPanel(
        ts_ms,
        names,
        ev,
        pnl,
        settle_ms,
        change,
        label_ms,
        context,
        base,
        holdout_ms,
        market_class,
        tuple(found.ev),
        found.unavailable,
        found.rows,
        found.share,
    )


# {
#   "責務": {"_MappingRows": "値と結果の対応を作る、版の入力の予想する時刻の行を保持する"},
#   "フィールド": {
#     "ts_ms": "予想する時刻", "change": "行の正解の変化。ない行はnan",
#     "label_ms": "行の正解の終わりの時刻"
#   }
# }
@dataclass(frozen=True, eq=False)
class _MappingRows:
    ts_ms: np.ndarray
    change: np.ndarray
    label_ms: np.ndarray


# {
#   "責務": {"_ExtraColumns": "追加の予想役の列と、値なしの理由と、記録の値を保持する"},
#   "フィールド": {
#     "ev": "列にする予想役の名前と、表の行の期待値。設定の順",
#     "unavailable": "列にしない予想役の名前と理由",
#     "rows": "予想役ごとの元の行の数", "share": "予想役ごとの、表の行のうち値がある割合"
#   }
# }
@dataclass(eq=False)
class _ExtraColumns:
    ev: dict[str, np.ndarray] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    rows: dict[str, int] = field(default_factory=dict)
    share: dict[str, float] = field(default_factory=dict)


# {
#   "責務": {"_extra_columns": "設定の順に、追加の予想役の期待値の列を作る"},
#   "処理": [
#     "長い価格を表の最終確認の境目までに終わる足にする",
#     "予想役ごとに時間の上限を調べ、値と対応の元の行を作る",
#     "値が作れない予想役は、理由を残して列にしない",
#     "区分の平均で期待値にし、期待値のある行がなければ列にしない"
#   ],
#   "引数": {
#     "names": "設定の追加の予想役", "mapping": "版の入力の予想する時刻の行",
#     "ts_ms": "表の行の時刻", "series": "版の入力の1分足(境目で切ったもの)",
#     "anchor": "表の最初の版", "settings": "合算の設定", "extra": "追加の予想役の入力",
#     "holdout_ms": "表の最終確認の境目", "check": "時間の上限を調べる関数",
#     "decide_before_ms": "列の有無を決める行の時刻の上限(含まない)。Noneは全部の行"
#   },
#   "戻り値": {"found": "列と理由と記録の値"},
#   "エラー": {"TimeoutError": "時間の上限を超えた"},
#   "補足": [
#     "期待値のある行がない列は、合算の結果を変えないので列にしません",
#     "列の有無は、確かめる期間の値で予想役の組が変わらないよう、選ぶ期間の行だけで決めます",
#     "類似チャートとテクニカル総合の対応は版の入力の行、建玉の偏りは長い価格の行で作ります"
#   ]
# }
def _extra_columns(
    names: Sequence[str],
    mapping: _MappingRows,
    ts_ms: np.ndarray,
    series: Series,
    anchor: Candidate,
    settings: OrchestrationConfig,
    extra: ExtraData,
    holdout_ms: int,
    check: Callable[[str], None],
    decide_before_ms: int | None = None,
) -> _ExtraColumns:
    found = _ExtraColumns()
    # 列の有無を決める行。選ぶ期間の境目があれば、その前の行だけ
    deciding = np.ones(len(ts_ms), dtype=bool)
    if decide_before_ms is not None:
        deciding = ts_ms < decide_before_ms
    long = extra.long_series
    if long is not None:
        # 渡した長い価格が境目より後を含んでも、最終確認の期間は使わない
        long = portfolio._cut(long, holdout_ms)
    for name in names:
        check(f"追加の予想役 {name}")
        if name == "cot":
            made = _cot_values(long, extra, ts_ms, anchor, settings)
        else:
            made = _price_values(name, long, extra, mapping, ts_ms, series, anchor, settings, check)
        if isinstance(made, str):
            found.unavailable[name] = made
            continue
        values, change, label_ms, targets, rows = made
        ev = binned_ev(values, change, label_ms, targets, ts_ms, settings)
        if decide_before_ms is not None and not np.isfinite(ev[deciding]).any():
            found.unavailable[name] = (
                f"選ぶ期間の行に期待値がありません(値のある行{int(np.isfinite(targets).sum())}、"
                f"対応の行{rows})"
            )
            continue
        if not np.isfinite(ev).any():
            found.unavailable[name] = (
                f"期待値のある行がありません(値のある行{int(np.isfinite(targets).sum())}、"
                f"対応の行{rows})"
            )
            continue
        found.ev[name] = ev
        found.rows[name] = rows
        found.share[name] = float(np.isfinite(targets).mean())
    return found


# {
#   "責務": {"_price_values": "類似チャートかテクニカル総合の、対応の行と表の行の値を作る"},
#   "処理": [
#     "対応の行と表の行の時刻の和で、1回だけ値を求める",
#     "テクニカル総合は、時間幅の足の長さがなければ値なしにする",
#     "類似チャートは長い価格から過去の形を作る。長い価格がないか、",
#     "形が近い形の数に足りないか、PyTorchがなければ値なしにする",
#     "メモリ不足以外の装置の誤り(RuntimeError)は、CPUで1回だけやり直し、",
#     "それも失敗すれば誤りの文を理由に値なしにする"
#   ],
#   "引数": {
#     "name": "analogかrating", "long": "境目で切った長い価格かNone",
#     "extra": "追加の予想役の入力", "mapping": "版の入力の予想する時刻の行",
#     "ts_ms": "表の行の時刻", "series": "版の入力の1分足", "anchor": "表の最初の版",
#     "settings": "合算の設定", "check": "時間の上限を調べる関数"
#   },
#   "戻り値": {
#     "made": "(対応の行の値、正解の変化、終わりの時刻、表の行の値、元の行の数)か、値なしの理由"
#   },
#   "エラー": {"TimeoutError": "時間の上限を超えた。値なしにせず伝える"},
#   "補足": ["過去の形は値を求めた後に捨てます"]
# }
def _price_values(
    name: str,
    long: Series | None,
    extra: ExtraData,
    mapping: _MappingRows,
    ts_ms: np.ndarray,
    series: Series,
    anchor: Candidate,
    settings: OrchestrationConfig,
    check: Callable[[str], None],
) -> tuple | str:
    points = np.union1d(mapping.ts_ms, ts_ms)
    if name == "rating":
        minutes = settings.rating_timeframe_min.get(anchor.horizon_min)
        if minutes is None:
            return f"rating_timeframe_minに時間幅{anchor.horizon_min}分の足の長さがありません"
        values = rating.rating_values(series, points, minutes)
    else:
        if long is None or not len(long.ts_ms):
            return extra.reasons.get(name) or _NO_LONG_PRICES
        library = analog.build_library(
            long,
            anchor.horizon_min,
            anchor.step_min,
            market=portfolio._market(anchor),
            window=settings.analog_window,
            library_step_min=settings.analog_library_step_min,
        )
        if len(library.label_ms) < settings.analog_neighbors:
            return (
                f"過去の形が{len(library.label_ms)}行で、"
                f"近い形の数analog_neighbors={settings.analog_neighbors}に足りません"
            )
        options = {
            "window": settings.analog_window,
            "neighbors": settings.analog_neighbors,
            "refit_days": settings.refit_days,
            "check": check,
        }
        try:
            try:
                values = analog.analog_values(
                    library, series, points, anchor.step_min, device=None, **options
                )
            except RuntimeError:
                # ドライバなどの装置の誤りは、CPUで1回だけやり直す
                values = analog.analog_values(
                    library, series, points, anchor.step_min, device="cpu", **options
                )
        except analog.TorchMissing as error:
            return str(error)
        except RuntimeError as error:
            return f"類似チャートの計算に失敗しました(CPUでも失敗): {error}"
        rows = len(library.label_ms)
        del library
    mapped = values[np.searchsorted(points, mapping.ts_ms)]
    targets = values[np.searchsorted(points, ts_ms)]
    if name == "rating":
        rows = int(np.isfinite(mapped).sum())
    return mapped, mapping.change, mapping.label_ms, targets, rows


# {
#   "責務": {"_cot_values": "建玉の偏りの、長い価格の対応の行と表の行の値を作る"},
#   "処理": [
#     "長い価格か建玉の行がなければ、値なしにする",
#     "長い価格の予測の間隔の時刻に終わる足のうち、予想する時刻の行を選ぶ",
#     "長い価格で正解の変化と終わりの時刻を作る",
#     "対応の行と表の行の、建玉の偏りの値を作る"
#   ],
#   "引数": {
#     "long": "境目で切った長い価格かNone", "extra": "追加の予想役の入力",
#     "ts_ms": "表の行の時刻",
#     "anchor": "表の最初の版", "settings": "合算の設定"
#   },
#   "戻り値": {
#     "made": "(対応の行の値、正解の変化、終わりの時刻、表の行の値、元の行の数)か、値なしの理由"
#   },
#   "補足": [
#     "週ごとの値は1年でも週の数が少ないので、対応は長い価格で作ります",
#     "値は、建玉の行を利用できる時刻より前には使いません(cot.pair_values)"
#   ]
# }
def _cot_values(
    long: Series | None,
    extra: ExtraData,
    ts_ms: np.ndarray,
    anchor: Candidate,
    settings: OrchestrationConfig,
) -> tuple | str:
    if long is None or not len(long.ts_ms):
        return extra.reasons.get("cot") or _NO_LONG_PRICES
    if extra.cot_rows is None:
        return extra.reasons.get("cot") or _NO_COT_ROWS
    market = portfolio._market(anchor)
    horizon = anchor.horizon_min
    index = np.flatnonzero((long.ts_ms + MINUTE_MS) % (anchor.step_min * MINUTE_MS) == 0)
    stamps = long.ts_ms[index] + MINUTE_MS
    keep = prediction_window(stamps, horizon, market=market)
    index, stamps = index[keep], stamps[keep]
    labels = make_labels(long, index, horizon, market=market)
    change = np.where(labels.valid, labels.change, np.nan)
    ends = np.asarray(label_end_ms(stamps, horizon, market=market), dtype=np.int64)

    # {
    #   "責務": {"values_at": "指定の時刻の建玉の偏りを返す"},
    #   "処理": ["設定の遅れと期限でpair_valuesを呼ぶ"],
    #   "引数": {"times": "予測の時刻"},
    #   "戻り値": {"values": "偏差。値がない時刻はnan"}
    # }
    def values_at(times: np.ndarray) -> np.ndarray:
        return cot.pair_values(
            extra.cot_rows,
            anchor.symbol,
            times,
            settings.cot_delays,
            max_age_days=settings.cot_max_age_days,
        )

    values = values_at(stamps)
    targets = values_at(ts_ms)
    if not np.isfinite(targets).any():
        return f"建玉の値のある行がありません: {anchor.symbol}"
    return values, change, ends, targets, int(np.isfinite(values).sum())


# {
#   "責務": {"select_experts": "指定の予想役の列だけの表を作る"},
#   "処理": ["名前の列を指定の順に選び、期待値、取引の結果、確定の時刻を同じ列にする"],
#   "引数": {"panel": "予想役の表", "names": "残す予想役の名前"},
#   "戻り値": {"panel": "列を選んだ表。追加の予想役の名前も選んだものにする"},
#   "エラー": {"ValueError": "表にない名前か、重複"},
#   "補足": ["値なしの理由と記録の値は、元の表のままにします"]
# }
def select_experts(panel: ExpertPanel, names: Sequence[str]) -> ExpertPanel:
    names = tuple(names)
    if len(set(names)) != len(names) or not set(names) <= set(panel.names):
        raise ValueError(f"表にない予想役か、重複があります: {names}")
    columns = [panel.names.index(name) for name in names]
    return replace(
        panel,
        names=names,
        ev=panel.ev[:, columns],
        pnl=panel.pnl[:, columns],
        settle_ms=panel.settle_ms[:, columns],
        extra=tuple(name for name in names if name in panel.extra),
    )


# {
#   "責務": {"trade_results": "候補の合図の取引ごとの、Rと確定の時刻を求める"},
#   "処理": [
#     "価格を、候補の最終確認の境目までに終わる足にする",
#     "全部の行を、成行、利益確定なしで模擬する",
#     "価格が途切れて決済していない取引は、結果にしない",
#     "Rは1単位の損益÷(損切りの幅+費用)、確定の時刻は決済の足の終わりにする"
#   ],
#   "引数": {
#     "candidate": "予想役か合算の候補。合図の時刻は昇順で重複なし", "series": "入力の1分足",
#     "config": "予測の設定", "cache": "取引の結果の使い回しの表。Noneは使わない"
#   },
#   "戻り値": [
#     "合図の行ごとのR。取引の結果がない行はnan",
#     "合図の行ごとの確定の時刻。取引の結果がない行はint64の最大値"
#   ],
#   "エラー": {"ValueError": "取引先の手数料か、持ち越しの費用の設定がない"},
#   "補足": ["1日後の版も、日の初めに限らず、建てられる時刻の全部の行で建てます"]
# }
def trade_results(
    candidate: Candidate, series: Series, config: PredictConfig, cache: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    # 重みと二段目に使う件数を集めるため、1日後の版も日の初めに限らない
    options = Options("market", 0.0, day_entry="any")
    every = np.ones(len(ts_ms), dtype=bool)
    series = portfolio._cut(series, candidate.holdout_ms)
    table = portfolio._table_for(candidate, options, series, every, config, cache)
    # 価格が途切れて終わった取引は、決済していないので結果にしない
    filled = table.filled & (table.reason != "end")
    rows = np.searchsorted(ts_ms, table.pred_ms[filled])
    r = np.full(len(ts_ms), np.nan)
    r[rows] = table.pnl_unit[filled] / table.risk_unit[filled]
    # 決済の足が終わるまで、結果は分からない
    settle_ms = np.full(len(ts_ms), _NEVER_MS, dtype=np.int64)
    settle_ms[rows] = table.exit_ms[filled] + MINUTE_MS
    return r, settle_ms


# {
#   "責務": {"_checked_anchor": "表にまとめられる版かを調べて、最初の版を返す"},
#   "処理": [
#     "版があり、名前が重複せず、指標の名前と重ならないか調べる",
#     "取引先、取引先の銘柄、時間幅、予測の間隔が同じか調べる"
#   ],
#   "引数": {"versions": "版の並び"},
#   "戻り値": {"anchor": "最初の版"},
#   "エラー": {"ValueError": "版が空か名前が重複、条件の違う版"}
# }
def _checked_anchor(versions: Sequence[Candidate]) -> Candidate:
    names = [version.version for version in versions]
    if not names or len(set(names) | set(INDICATOR_EXPERTS)) != len(names) + len(INDICATOR_EXPERTS):
        raise ValueError("版は、重複なしで1つ以上指定します")
    keys = ("venue", "venue_symbol", "horizon_min", "step_min")
    anchor = versions[0]
    for version in versions[1:]:
        if any(getattr(version, key) != getattr(anchor, key) for key in keys):
            raise ValueError(
                f"表の版は、取引先、銘柄、時間幅、予測の間隔を同じにします: "
                f"{anchor.version}, {version.version}"
            )
    return anchor


# {
#   "責務": {"_expert_signals": "予想役か合算の期待値から、模擬の取引に使う合図を作る"},
#   "処理": ["期待値の大きさが費用を超える行を、期待値の符号の向きにする"],
#   "引数": {"ts_ms": "予測の時刻", "ev": "予想役か合算の期待値", "base": "行の基本の値"},
#   "戻り値": {"signals": "load_signalsと同じ項目の合図"}
# }
def _expert_signals(
    ts_ms: np.ndarray, ev: np.ndarray, base: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    # nanは比較がFalseになるので、向き0になる
    with np.errstate(invalid="ignore"):
        traded = np.abs(ev) > base["cost"]
    direction = np.where(traded, np.sign(ev), 0).astype(np.int8)
    return {"ts_ms": ts_ms, "direction": direction, "ev": ev, "vote": direction} | base


# {
#   "責務": {"_exact_rows": "指定の時刻と同じ時刻の行の位置を探す"},
#   "処理": ["時刻の順の位置を探し、同じ時刻の行があるか調べる"],
#   "引数": {"stamps": "行の時刻(昇順)", "ts_ms": "探す時刻"},
#   "戻り値": ["行の位置", "同じ時刻の行があればTrue"]
# }
def _exact_rows(stamps: np.ndarray, ts_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row = np.searchsorted(stamps, ts_ms)
    found = row < len(stamps)
    found[found] = stamps[row[found]] == ts_ms[found]
    return row, found


# {
#   "責務": {"_hour_groups": "時刻を、日本時間の時と曜日の組の番号にする"},
#   "処理": ["曜日を月から木、金、土日の組にして、時と組み合わせる"],
#   "引数": {"ts_ms": "予測の時刻"},
#   "戻り値": {"group": "組の番号。時×3+曜日の組"}
# }
def _hour_groups(ts_ms: np.ndarray) -> np.ndarray:
    hour = (ts_ms // _HOUR_MS + _JST_HOURS) % 24
    day = weekday(ts_ms)
    kind = (day >= _FRIDAY).astype(np.int64) + (day > _FRIDAY)
    return hour * _DAY_GROUPS + kind


# {
#   "責務": {"_Ledger": "予想役ごと、場面ごとの確定したRの成績を、1件ずつ足して保持する"},
#   "フィールド": {
#     "config": "合算の設定", "last_ms": "最後に足した結果の確定の時刻",
#     "total": "結果の重みの合計", "mean": "重み付きの平均",
#     "spread": "重み付きの、平均との差の2乗の合計",
#     "square": "結果の重みの2乗の合計",
#     "count": "予想役×(場面と全場面)の確定した件数",
#     "score": "予想役×(場面と全場面)の平均÷標準偏差(下限あり)。作れない所はnan"
#   },
#   "補足": [
#     "結果は確定の時刻の順に足します",
#     "重みは、最後に足した結果を1とし、half_life_daysだけ古いと半分にします。",
#     "判断の時刻までの経過は全部の結果に同じ倍率なので、成績は変わりません",
#     "平均と分散は足すたびに更新するので、過去の結果を読み直しません",
#     "有効な件数は、重みの和の2乗÷重みの2乗の和です。重みが偏るほど小さくなります"
#   ]
# }
class _Ledger:
    # {
    #   "責務": {"__init__": "結果のない状態を作る"},
    #   "処理": ["予想役×(場面と全場面)の集計を0にする"],
    #   "引数": {"experts": "予想役の数", "config": "合算の設定"},
    #   "戻り値": []
    # }
    def __init__(self, experts: int, config: OrchestrationConfig) -> None:
        columns = _CONTEXTS + 1
        size = experts * columns
        self.config = config
        self.last_ms = [0] * size
        self.total = [0.0] * size
        self.mean = [0.0] * size
        self.spread = [0.0] * size
        self.square = [0.0] * size
        self.count = np.zeros((experts, columns), dtype=np.int64)
        self.score = np.full((experts, columns), np.nan)

    # {
    #   "責務": {"add": "確定した結果1件を、その場面と全場面の成績に足す"},
    #   "処理": [
    #     "前の結果の重みを、確定の時刻の差の分だけ小さくする。重みの2乗の合計は倍率の2乗",
    #     "重み1で足して、平均、差の2乗の合計、重みの2乗の合計を更新する",
    #     "分散がほぼ0か、有効な件数がmin_effective_rows未満なら成績なしにする",
    #     "成績は、平均÷std_floor_r以上にした標準偏差にする"
    #   ],
    #   "引数": {
    #     "expert": "予想役の番号", "context": "結果の行の場面の番号",
    #     "settle_ms": "確定の時刻。前に足した結果以後", "r": "取引のR"
    #   },
    #   "戻り値": [],
    #   "副作用": {"集計": "件数、平均、分散、成績を置き換える"}
    # }
    def add(self, expert: int, context: int, settle_ms: int, r: float) -> None:
        half_ms = self.config.half_life_days * _DAY_MS
        for column in (context, _ALL_CONTEXTS):
            slot = expert * (_CONTEXTS + 1) + column
            # 結果がない間は、小さくする重みもない
            kept = 0.0
            if self.total[slot]:
                kept = 0.5 ** ((settle_ms - self.last_ms[slot]) / half_ms)
            total = self.total[slot] * kept + 1.0
            delta = r - self.mean[slot]
            mean = self.mean[slot] + delta / total
            spread = self.spread[slot] * kept + delta * (r - mean)
            square = self.square[slot] * kept * kept + 1.0
            self.last_ms[slot] = settle_ms
            self.total[slot], self.mean[slot], self.spread[slot] = total, mean, spread
            self.square[slot] = square
            variance = spread / total
            self.count[expert, column] += 1
            # 少ない結果や、1件に偏った重みの小さい分散は、大きすぎる成績になる
            scored = (
                variance > _MIN_VARIANCE
                and total * total / square >= self.config.min_effective_rows
            )
            self.score[expert, column] = (
                mean / max(math.sqrt(variance), self.config.std_floor_r) if scored else math.nan
            )

    # {
    #   "責務": {"weights": "今の成績から、指定の場面の予想役の重みを作る"},
    #   "処理": [
    #     "場面の成績を、件数÷(件数+shrink_rows)の割合で全場面の成績に混ぜる",
    #     "場面の成績がない予想役は、全場面の成績だけにする",
    #     "値がない、全場面の件数がmin_expert_rows未満、成績がないか0以下の予想役は0にする",
    #     "残りを成績に比例させて、合計を1にする"
    #   ],
    #   "引数": {"context": "場面の番号", "present": "判断の行に値がある予想役はTrue"},
    #   "戻り値": {"weights": "予想役ごとの重み。使える予想役がなければ全部0"}
    # }
    def weights(self, context: int, present: np.ndarray) -> np.ndarray:
        overall = self.score[:, _ALL_CONTEXTS]
        scene = self.score[:, context]
        count = self.count[:, context]
        known = np.isfinite(scene)
        share = np.divide(
            count, count + self.config.shrink_rows, out=np.zeros(len(count)), where=known
        )
        mixed = share * np.where(known, scene, 0.0) + (1.0 - share) * overall
        enough = self.count[:, _ALL_CONTEXTS] >= self.config.min_expert_rows
        # nanは比較がFalseになるので、全場面の成績がない予想役は除かれる
        with np.errstate(invalid="ignore"):
            used = present & enough & (mixed > 0)
        weights = np.where(used, mixed, 0.0)
        total = weights.sum()
        return weights / total if total > 0 else weights


# {
#   "責務": {"_results_in_order": "表の取引の結果を、確定の時刻の順に並べる"},
#   "処理": ["結果がある所を行と予想役の順に集め、確定の時刻の順に安定に並べ替える"],
#   "引数": {"panel": "予想役の表"},
#   "戻り値": ["確定の時刻", "行の番号", "予想役の番号"]
# }
def _results_in_order(panel: ExpertPanel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row, expert = np.nonzero(np.isfinite(panel.pnl))
    settle_ms = panel.settle_ms[row, expert]
    order = np.argsort(settle_ms, kind="stable")
    return settle_ms[order], row[order], expert[order]


# {
#   "責務": {"_add_results": "並べた結果の指定の区間を、成績に足す"},
#   "処理": ["区間の結果を順に、結果の行の場面で足す"],
#   "引数": {
#     "ledger": "成績", "panel": "予想役の表", "results": "確定の順の結果",
#     "start": "区間の最初の位置", "stop": "区間の次の位置"
#   },
#   "戻り値": [],
#   "副作用": {"ledger": "結果を足す"}
# }
def _add_results(
    ledger: _Ledger,
    panel: ExpertPanel,
    results: tuple[np.ndarray, np.ndarray, np.ndarray],
    start: int,
    stop: int,
) -> None:
    settle_ms, row, expert = (values[start:stop] for values in results)
    for item in zip(
        expert.tolist(),
        panel.context[row].tolist(),
        settle_ms.tolist(),
        panel.pnl[row, expert].tolist(),
        strict=True,
    ):
        ledger.add(*item)


# {
#   "責務": {"performance_weights": "1つの行の判断の時刻に確定した結果で、予想役の重みを作る"},
#   "処理": [
#     "行の時刻までに確定した全部の結果を、確定の順に成績へ足す",
#     "行の場面と、行に値がある予想役で重みを作る"
#   ],
#   "引数": {"panel": "予想役の表", "row": "判断する行の番号", "config": "合算の設定"},
#   "戻り値": {"weights": "予想役ごとの重み。合計は1か0"},
#   "補足": [
#     "成績は、確定した結果のRの、経過で重みを付けた平均÷標準偏差です。",
#     "標準偏差はstd_floor_r以上にし、有効な件数がmin_effective_rows未満なら成績なしです",
#     "全部の行の重みは、結果を1回ずつ足すcombineで求めます"
#   ]
# }
def performance_weights(panel: ExpertPanel, row: int, config: OrchestrationConfig) -> np.ndarray:
    results = _results_in_order(panel)
    stop = int(np.searchsorted(results[0], panel.ts_ms[row], side="right"))
    ledger = _Ledger(len(panel.names), config)
    _add_results(ledger, panel, results, 0, stop)
    return ledger.weights(int(panel.context[row]), np.isfinite(panel.ev[row]))


# {
#   "責務": {"_performance_table": "全部の行の、成績による重みを作る"},
#   "処理": [
#     "行の順に、前の行の後から行の時刻までに確定した結果を成績に足す",
#     "行ごとに重みを作る"
#   ],
#   "引数": {"panel": "予想役の表", "config": "合算の設定"},
#   "戻り値": {"weights": "行×予想役の重み"}
# }
def _performance_table(panel: ExpertPanel, config: OrchestrationConfig) -> np.ndarray:
    results = _results_in_order(panel)
    # 行の時刻は昇順なので、確定した結果は先頭から増えるだけ
    stops = np.searchsorted(results[0], panel.ts_ms, side="right").tolist()
    present = np.isfinite(panel.ev)
    ledger = _Ledger(len(panel.names), config)
    weights = np.zeros(panel.ev.shape)
    done = 0
    for row, (stop, context) in enumerate(zip(stops, panel.context.tolist(), strict=True)):
        _add_results(ledger, panel, results, done, stop)
        done = stop
        weights[row] = ledger.weights(context, present[row])
    return weights


# {
#   "責務": {"_learned_table": "学習で重み付けする模型の期待値と、係数による重みを作る"},
#   "処理": [
#     "行の入力を、予想役の期待値÷費用(値がない所は0)と、場面の8つの印にする",
#     "目的を、正解の変化÷費用にする",
#     "行の時刻ごとの作り直しの時刻を求め、その時刻までに正解が確定した行を選ぶ",
#     "確定した行がlearned_min_rows以上なら、Ridgeを学習して、予測×費用を期待値にする",
#     "値がある予想役の正の係数を、合計1の重みにする",
#     "値がある予想役に正の係数がない行は、期待値を0にする"
#   ],
#   "引数": {"panel": "予想役の表", "config": "合算の設定"},
#   "戻り値": [
#     "行ごとの期待値。模型がない行、予想役の値か費用がない行、重みのない行は0",
#     "行×予想役の重み。期待値の計算には使わない、説明用の値"
#   ],
#   "補足": [
#     "作り直しの時刻は、UTCの1970年1月1日から数えたrefit_days日ごとです",
#     "場面の印は、時間帯の4つ、値動きが超えないと超える、流れが弱いと強いです"
#   ]
# }
def _learned_table(
    panel: ExpertPanel, config: OrchestrationConfig
) -> tuple[np.ndarray, np.ndarray]:
    experts = len(panel.names)
    present = np.isfinite(panel.ev)
    cost = panel.base["cost"]
    priced = np.isfinite(cost) & (cost > 0)
    scaled = np.divide(
        np.where(present, panel.ev, 0.0),
        cost[:, None],
        out=np.zeros(panel.ev.shape),
        where=priced[:, None],
    )
    context = panel.context.astype(np.int64)
    session, volatile, trending = context // 4, context // 2 % 2, context % 2
    marks = [session == number for number in range(len(SESSIONS))]
    marks += [volatile == 0, volatile == 1, trending == 0, trending == 1]
    x = np.column_stack([scaled, *marks]).astype(np.float64)
    target = np.divide(panel.change, cost, out=np.full(len(cost), np.nan), where=priced)

    # 正解がある行を確定の順に並べると、確定した行は先頭からの区間になる
    usable = np.flatnonzero(np.isfinite(target))
    order = usable[np.argsort(panel.label_ms[usable], kind="stable")]
    ready = panel.label_ms[order]
    period = config.refit_days * _DAY_MS
    refits, group = np.unique(panel.ts_ms // period * period, return_inverse=True)
    tradable = priced & present.any(axis=1)

    ev = np.zeros(len(panel.ts_ms))
    weights = np.zeros(panel.ev.shape)
    for number, refit_ms in enumerate(refits.tolist()):
        count = int(np.searchsorted(ready, refit_ms, side="right"))
        if count < config.learned_min_rows:
            continue
        rows = np.flatnonzero((group == number) & tradable)
        # 学習の行は表の順にして、確定の順の並びに結果が左右されないようにする
        known = np.sort(order[:count])
        model = Ridge(alpha=config.ridge_alpha).fit(x[known], target[known])
        # 行ごとの和にすると、まとめて予測する行の数で値の端数が変わらない
        predicted = (x[rows] * model.coef_).sum(axis=1) + model.intercept_
        positive = np.clip(model.coef_[:experts], 0.0, None) * present[rows]
        total = positive.sum(axis=1, keepdims=True)
        # 成績による方式と同じく、よりどころの予想役がない行は建てない
        ev[rows] = np.where(total[:, 0] > 0, predicted * cost[rows], 0.0)
        weights[rows] = np.divide(positive, total, out=np.zeros_like(positive), where=total > 0)
    return ev, weights


# {
#   "責務": {"combine": "指定の方式で予想役を合算して、行ごとの合図にする"},
#   "処理": [
#     "equalは、値がある予想役を同じ重みにする",
#     "performanceは、行の時刻までに確定した結果の成績で重みを作る",
#     "equalとperformanceは、重みを掛けた期待値の和にする",
#     "learnedは、確定した行で作り直した模型の期待値にする",
#     "期待値の大きさが費用を超える行を、期待値の符号の向きにする"
#   ],
#   "引数": {"panel": "予想役の表", "method": "METHODSの名前", "config": "合算の設定"},
#   "戻り値": {
#     "signals": "load_signalsの項目、weights(行×予想役)、holdout_ms(整数)。voteは向き"
#   },
#   "エラー": {"ValueError": "知らない方式"},
#   "補足": [
#     "建てられる予想役か模型がない行は、期待値0、向き0です",
#     "時刻tの行の値は、tより後に確定する結果と、後の行を使いません"
#   ]
# }
def combine(panel: ExpertPanel, method: str, config: OrchestrationConfig) -> dict[str, np.ndarray]:
    if method not in METHODS:
        raise ValueError(f"合算の方式が不明です: {method}")
    if method == "learned":
        ev, weights = _learned_table(panel, config)
    else:
        present = np.isfinite(panel.ev)
        if method == "equal":
            count = present.sum(axis=1, keepdims=True)
            weights = np.divide(present, count, out=np.zeros(panel.ev.shape), where=count > 0)
        else:
            weights = _performance_table(panel, config)
        ev = (weights * np.where(present, panel.ev, 0.0)).sum(axis=1)
    base = {key: values.copy() for key, values in panel.base.items()}
    signals = _expert_signals(panel.ts_ms.copy(), ev, base)
    extra = {"vote": signals["direction"].copy(), "weights": weights}
    return signals | extra | {"holdout_ms": panel.holdout_ms}


# {
#   "責務": {"as_candidate": "合算の合図を、版と同じ形の候補にする"},
#   "処理": [
#     "版の境目と合算の結果の境目の、早い方を境目にする",
#     "版の合図と同じ項目だけを取り出す",
#     "合図が境目より前か調べる",
#     "版の名前、手法、合図、境目を置き換える"
#   ],
#   "引数": {
#     "anchor": "取引先、銘柄、時間幅を写す版",
#     "signals": "combineかmeta.gateの合図(holdout_msを持つ)", "name": "方式の名前"
#   },
#   "戻り値": {"candidate": "版の名前がorch:方式:取引先:銘柄_時間幅m_step間隔mの候補"},
#   "エラー": {"ValueError": "境目以後の合図がある", "KeyError": "合図の項目がない"}
# }
def as_candidate(anchor: Candidate, signals: Mapping[str, np.ndarray], name: str) -> Candidate:
    # 渡した版の境目が後でも、表の他の版の最終確認の期間は読まない
    holdout_ms = min(anchor.holdout_ms, int(signals["holdout_ms"]))
    arrays = {key: np.asarray(signals[key]) for key in _SIGNAL_NAMES}
    # 同じ銘柄と時間幅は複数の取引先にあるので、取引先と予測の間隔も名前に入れる
    version = (
        f"orch:{name}:{anchor.venue}:{anchor.venue_symbol}_"
        f"{anchor.horizon_min}m_step{anchor.step_min}m"
    )
    if len(arrays["ts_ms"]) and int(arrays["ts_ms"].max()) >= holdout_ms:
        raise ValueError(f"最終確認の境目以後の合図があります: {version}")
    return replace(anchor, version=version, method=name, signals=arrays, holdout_ms=holdout_ms)
