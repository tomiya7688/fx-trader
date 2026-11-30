# {
#   "責務": {"predict.config": "予測の設定ファイル(TOML)を読み込み、値を検査する"}
# }
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from statistics import NormalDist

from fx_trader.config import ConfigError
from fx_trader.equities import VENUE_EXCHANGE
from fx_trader.predict.backtest import EdgeWeight
from fx_trader.predict.features import FEATURE_GROUPS
from fx_trader.predict.sessions import EOD_HORIZON

# 分の数で指定する時間幅の上限
_MAX_FIXED_HORIZON_MIN = 1200
# 研究の口座のレバレッジの区分
RESEARCH_CLASSES = ("fx", "crypto_margin", "crypto_spot")
# 株式の市場の取引日と全決済の設定の項目
SESSION_KEYS = ("no_entry_open_min", "close_all_before_close_min", "eod_min_remaining_min")
# 組み合わせの試行の候補の行で、版の数の上限を超えて外した版の理由
OVER_MAX_CANDIDATES = "over_max_candidates"


# {
#   "責務": {"PortfolioConfig": "組み合わせの選択と口座の模擬の設定値を保持する"},
#   "フィールド": {
#     "budget_yen": "基準予算(円)",
#     "trade_risk_share": "1回の損失の見込みの、基準予算に対する上限",
#     "open_risk_share": "同時の損失の見込みの合計の、基準予算に対する上限",
#     "symbol_share": "1銘柄の証拠金の、基準予算に対する上限",
#     "group_share": "1グループの証拠金の、基準予算に対する上限",
#     "daily_loss_share": "その日に新しく建てなくなる、日の確定損失の基準予算に対する割合",
#     "limit_minutes": "建ての指値の有効な分",
#     "take_profit_atr": "利益確定の幅の候補(ATRの倍率)。0は利益確定なし",
#     "hour_min_trades": "時間帯を除くのに必要な取引の数",
#     "select_share": "検証の期間のうち、前から選ぶ期間にする割合",
#     "max_candidates": "組み合わせに足す候補の版の数の上限",
#     "max_selected": "組み合わせに選ぶ版の数の上限",
#     "confirm_min_days": "全体の基準を判定するのに必要な、確かめる期間の市場が開いた日の数",
#     "money_groups": "証拠金の上限をまとめて数えるFXの銘柄のグループ。暗号資産は取引先で決める",
#     "kelly_fraction": "賭ける割合の、ケリー基準に対する倍率",
#     "kelly_shrink_trades": "平均を0に近づける件数",
#     "lot_sizes": "取得元ごとの、銘柄の最小数量。キー*はその取得元の全部の銘柄",
#     "research_budget_yen": "研究の口座の予算(円)",
#     "research_leverage": "研究の口座の区分(fx、crypto_margin、crypto_spot)ごとのレバレッジ"
#   }
# }
@dataclass(frozen=True)
class PortfolioConfig:
    budget_yen: float
    trade_risk_share: float
    open_risk_share: float
    symbol_share: float
    group_share: float
    daily_loss_share: float
    limit_minutes: int
    take_profit_atr: tuple[float, ...]
    hour_min_trades: int
    select_share: float
    max_candidates: int
    max_selected: int
    confirm_min_days: int
    money_groups: tuple[tuple[str, ...], ...]
    kelly_fraction: float
    kelly_shrink_trades: int
    lot_sizes: dict[str, dict[str, float]]
    research_budget_yen: float
    research_leverage: dict[str, float]


# {
#   "責務": {"GuardConfig": "過学習の関門の設定値を保持する。厳しくする向きにだけ動かせる"},
#   "フィールド": {
#     "alpha": "偶然に採用してよい確率(0.05以下)",
#     "correction": "試行数の補正の方法。bonferroniかdeflated",
#     "random_runs": "乱数売買の回数の下限", "random_runs_max": "試行数に合わせて増やす回数の上限",
#     "random_seed": "乱数の種",
#     "segments": "検証の日を等分する区間の数",
#     "min_positive_segment_share": "プラスの区間の割合の下限(これより大きい)",
#     "max_top_day_share": "上位の日の合計が損益の合計に占める割合の上限",
#     "top_day_fraction": "上位とみなす日の割合",
#     "max_segment_loss_ratio": "最悪の区間の損失の、合計の利益に対する倍率の上限",
#     "shuffle_runs": "ラベルのシャッフル検定の回数。0は無効",
#     "shuffle_block_min": "並べ替えるブロックの長さ(分)の下限。時間幅より短い時は時間幅",
#     "shuffle_level": "本物の成績が超える、シャッフルの分布の割合", "shuffle_seed": "乱数の種"
#   }
# }
@dataclass(frozen=True)
class GuardConfig:
    alpha: float = 0.05
    correction: str = "bonferroni"
    random_runs: int = 300
    random_runs_max: int = 2000
    random_seed: int = 0
    segments: int = 6
    min_positive_segment_share: float = 0.5
    max_top_day_share: float = 0.6
    top_day_fraction: float = 0.1
    max_segment_loss_ratio: float = 1.0
    shuffle_runs: int = 0
    shuffle_block_min: int = 1440
    shuffle_level: float = 1.0
    shuffle_seed: int = 0


# {
#   "責務": {"PredictConfig": "予測と過去データでの検証の設定値を保持する"},
#   "フィールド": {
#     "horizons": "予想の時間幅(分)。1から1200と、当日の終わりまでを表す1440",
#     "step_minutes": "時間幅(分)ごとの、予測の時刻の間隔(分)",
#     "threshold": "方向を出すのに必要な見込みの下限",
#     "delay_min": "予測の時刻から約定の足の開始までの分",
#     "atr_multiple": "損切りの幅のATRに対する倍率",
#     "slippage_spreads": "片道のすべりのスプレッドに対する倍率",
#     "edge_margin": "建てる判定の余裕。期待値が費用のこの倍率を超える時だけ建てる(省略は1)",
#     "edge_weight": "建玉の重み付けの条件。省略すると使わない",
#     "fee_rates": "取得元ごとの、1回の約定の手数料の割合",
#     "train_days": "学習の日数",
#     "calibrate_days": "自信の補正の日数",
#     "test_days": "検証の日数",
#     "holdout_days": "最終確認用に残す日数",
#     "adopt_win_day_ratio": "版の採用に必要な、市場が開いた日のうち勝ちの日の割合の下限",
#     "groups": "特徴に一緒に使う銘柄の組。1つの銘柄は1つの組だけに入る",
#     "portfolio": "組み合わせの選択と口座の模擬の設定",
#     "feature_groups": "特徴に足す群の名前。空なら基本の列だけ。省略すると空",
#     "fx_conversion_rates": "取引先ごとの、片道の為替費用の割合。手数料に足す。省略すると空",
#     "sessions": "株式の取引先ごとの、建てない時間帯と全決済の設定。省略すると空",
#     "guard": "過学習の関門の設定。省略すると既定"
#   }
# }
@dataclass(frozen=True)
class PredictConfig:
    horizons: tuple[int, ...]
    step_minutes: dict[int, int]
    threshold: float
    delay_min: int
    atr_multiple: float
    slippage_spreads: float
    fee_rates: dict[str, float]
    train_days: int
    calibrate_days: int
    test_days: int
    holdout_days: int
    adopt_win_day_ratio: float
    groups: tuple[tuple[str, ...], ...]
    portfolio: PortfolioConfig
    feature_groups: tuple[str, ...] = ()
    edge_margin: float = 1.0
    edge_weight: EdgeWeight = EdgeWeight()
    fx_conversion_rates: dict[str, float] = field(default_factory=dict)
    sessions: dict[str, dict[str, int]] = field(default_factory=dict)
    periods: dict[str, dict[str, int]] = field(default_factory=dict)
    source_step_minutes: dict[str, dict[int, int]] = field(default_factory=dict)
    assumed_spread_rates: dict[str, float] = field(default_factory=dict)
    min_units: int = 3
    guard: GuardConfig = field(default_factory=GuardConfig)


# {
#   "責務": {"win_day_z": "勝ちの日の割合の下限に必要な、平均÷ぶれ×√Nの値を返す"},
#   "処理": ["正規分布で、下限の割合になる位置を小数2桁にする。80%は0.84"],
#   "引数": {"ratio": "勝ちの日の割合の下限"},
#   "戻り値": {"z": "必要な値。下限が50%以下か100%以上で目安にできない場合はNone"}
# }
def win_day_z(ratio: float) -> float | None:
    if not 0.5 < ratio < 1:
        return None
    return round(NormalDist().inv_cdf(ratio), 2)


# {
#   "責務": {"load_predict_config": "予測の設定を読み込み、検査済みのPredictConfigを返す"},
#   "処理": ["TOMLを読む", "項目の過不足を調べる", "型と範囲を検査する", "PredictConfigを作る"],
#   "引数": {"path": "設定ファイルの場所"},
#   "戻り値": {"config": "検査済みの設定"},
#   "エラー": {"ConfigError": "読めない、項目の過不足、型や範囲の違反"}
# }
def load_predict_config(path: Path) -> PredictConfig:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"設定を読めません: {path}: {error}") from error
    names = {field.name for field in fields(PredictConfig)}
    # 省略した場合は、群を足さない
    raw.setdefault("feature_groups", [])
    raw.setdefault("edge_margin", 1.0)
    raw.setdefault("edge_weight", {})
    raw.setdefault("fx_conversion_rates", {})
    raw.setdefault("sessions", {})
    raw.setdefault("periods", {})
    raw.setdefault("source_step_minutes", {})
    raw.setdefault("assumed_spread_rates", {})
    raw.setdefault("min_units", 3)
    raw.setdefault("guard", {})
    if set(raw) != names:
        raise ConfigError(f"項目の過不足があります: {sorted(set(raw) ^ names)}")

    horizons = raw["horizons"]
    if not isinstance(horizons, list) or not horizons:
        raise ConfigError("horizons は空でない一覧にします")
    for value in horizons:
        _positive_int("horizons", value)
        # 長すぎる固定の時間幅は、当日のうちに決済できる時刻がほとんどない
        if value > _MAX_FIXED_HORIZON_MIN and value != EOD_HORIZON:
            allowed = f"{_MAX_FIXED_HORIZON_MIN}以下か、当日の終わりまでの{EOD_HORIZON}"
            raise ConfigError(f"horizons は{allowed}にします: {value}")
    if len(set(horizons)) != len(horizons):
        raise ConfigError("horizons に重複があります")
    raw["horizons"] = tuple(horizons)

    # TOMLの表のキーは文字列なので、時間幅の整数に直す
    steps = raw["step_minutes"]
    if not isinstance(steps, dict) or set(steps) != {str(value) for value in horizons}:
        raise ConfigError("step_minutes は horizons と同じ時間幅の表にします")
    for value in steps.values():
        _positive_int("step_minutes", value)
    raw["step_minutes"] = {int(key): value for key, value in steps.items()}

    for name in ("train_days", "calibrate_days", "test_days", "holdout_days"):
        _positive_int(name, raw[name])
    if type(raw["delay_min"]) is not int or raw["delay_min"] < 0:
        raise ConfigError("delay_min は0以上の整数にします")

    raw["threshold"] = _finite("threshold", raw["threshold"])
    if not 0.5 <= raw["threshold"] < 1:
        raise ConfigError("threshold は0.5以上1未満にします")
    ratio = _finite("adopt_win_day_ratio", raw["adopt_win_day_ratio"])
    if not 0 < ratio <= 1:
        raise ConfigError("adopt_win_day_ratio は0より大きく1以下にします")
    raw["adopt_win_day_ratio"] = ratio
    raw["atr_multiple"] = _finite("atr_multiple", raw["atr_multiple"])
    if raw["atr_multiple"] <= 0:
        raise ConfigError("atr_multiple は正の数にします")
    raw["edge_margin"] = _finite("edge_margin", raw["edge_margin"])
    if raw["edge_margin"] < 1:
        raise ConfigError("edge_margin は1以上にします")
    raw["edge_weight"] = _edge_weight(raw["edge_weight"])
    raw["slippage_spreads"] = _finite("slippage_spreads", raw["slippage_spreads"])
    if raw["slippage_spreads"] < 0:
        raise ConfigError("slippage_spreads は0以上にします")

    rates = raw["fee_rates"]
    if not isinstance(rates, dict) or not rates:
        raise ConfigError("fee_rates は空でない表にします")
    raw["fee_rates"] = {source: _finite("fee_rates", value) for source, value in rates.items()}
    if not all(0 <= value < 1 for value in raw["fee_rates"].values()):
        raise ConfigError("fee_rates は0以上1未満にします")
    raw["fx_conversion_rates"] = _conversion_rates(raw["fx_conversion_rates"], raw["fee_rates"])
    raw["sessions"] = _sessions(raw["sessions"])
    raw["periods"] = _periods(raw["periods"])
    raw["source_step_minutes"] = _source_steps(raw["source_step_minutes"])
    raw["assumed_spread_rates"] = _spread_rates(raw["assumed_spread_rates"])
    _positive_int("min_units", raw["min_units"])
    raw["groups"] = _groups(raw["groups"])
    raw["portfolio"] = _portfolio(raw["portfolio"])
    raw["guard"] = guard_config(raw["guard"])
    raw["feature_groups"] = _feature_groups(raw["feature_groups"])
    return PredictConfig(**raw)


# {
#   "責務": {"guard_config": "[guard]の表を検査して、GuardConfigにする"},
#   "処理": ["知らない項目を断る", "型と範囲を検査する。緩める向きの値は断る"],
#   "引数": {"value": "TOMLの表。保存した試行の設定の表でもよい"},
#   "戻り値": {"guard": "検査済みの設定"},
#   "エラー": {"ConfigError": "表でない、知らない項目、型や範囲の違反"}
# }
def guard_config(value: object) -> GuardConfig:
    if not isinstance(value, Mapping):
        raise ConfigError("guard は表にします")
    names = {item.name for item in fields(GuardConfig)}
    if set(value) - names:
        raise ConfigError(f"guard に知らない項目があります: {sorted(set(value) - names)}")
    defaults = GuardConfig()
    raw = {name: value.get(name, getattr(defaults, name)) for name in names}
    for name in ("alpha", "min_positive_segment_share", "max_top_day_share"):
        raw[name] = _finite(f"guard.{name}", raw[name])
    for name in ("top_day_fraction", "max_segment_loss_ratio", "shuffle_level"):
        raw[name] = _finite(f"guard.{name}", raw[name])
    if not 0 < raw["alpha"] <= 0.05:
        raise ConfigError("guard.alpha は0より大きく0.05以下にします")
    if raw["correction"] not in ("bonferroni", "deflated"):
        raise ConfigError("guard.correction は bonferroni か deflated にします")
    for name in ("random_runs", "random_runs_max", "segments", "shuffle_block_min"):
        _positive_int(f"guard.{name}", raw[name])
    for name in ("random_seed", "shuffle_seed", "shuffle_runs"):
        if type(raw[name]) is not int or raw[name] < 0:
            raise ConfigError(f"guard.{name} は0以上の整数にします")
    if raw["random_runs"] < 100 or raw["random_runs_max"] < raw["random_runs"]:
        raise ConfigError("guard.random_runs は100以上で、random_runs_max以下にします")
    if raw["segments"] < 2:
        raise ConfigError("guard.segments は2以上にします")
    if not 0.5 <= raw["min_positive_segment_share"] < 1:
        raise ConfigError("guard.min_positive_segment_share は0.5以上1未満にします")
    if not 0 < raw["max_top_day_share"] <= 1:
        raise ConfigError("guard.max_top_day_share は0より大きく1以下にします")
    if not 0 < raw["top_day_fraction"] <= 0.5:
        raise ConfigError("guard.top_day_fraction は0より大きく0.5以下にします")
    if raw["max_segment_loss_ratio"] < 0:
        raise ConfigError("guard.max_segment_loss_ratio は0以上にします")
    if not 0.5 <= raw["shuffle_level"] <= 1:
        raise ConfigError("guard.shuffle_level は0.5以上1以下にします")
    return GuardConfig(**raw)


# {
#   "責務": {"_edge_weight": "建玉の重み付けの設定の表を検査して、EdgeWeightにする"},
#   "処理": ["項目の過不足と型を調べる", "倍率、上限、下限の範囲を調べる"],
#   "引数": {"table": "edge_weightの表。空の表は既定(使わない)"},
#   "戻り値": {"weighting": "検査済みの条件"},
#   "エラー": {"ConfigError": "表でない、項目の過不足、型や範囲の違反"}
# }
def _edge_weight(table: object) -> EdgeWeight:
    if not isinstance(table, dict):
        raise ConfigError("edge_weight は表にします")
    names = {field.name for field in fields(EdgeWeight)}
    if set(table) - names:
        raise ConfigError(f"edge_weight の項目が不明です: {sorted(set(table) - names)}")
    values = dict(table)
    if "enabled" in values and not isinstance(values["enabled"], bool):
        raise ConfigError("edge_weight.enabled は真偽にします")
    for name in names - {"enabled"}:
        if name in values:
            values[name] = _finite(f"edge_weight.{name}", values[name])
    weighting = EdgeWeight(**values)
    if weighting.scale_costs <= 0:
        raise ConfigError("edge_weight.scale_costs は正の数にします")
    if weighting.w_max <= 0:
        raise ConfigError("edge_weight.w_max は正の数にします")
    if not 0 <= weighting.w_min <= weighting.w_max:
        raise ConfigError("edge_weight.w_min は0以上、w_max以下にします")
    return weighting


# {
#   "責務": {"one_way_cost_rate": "取引先の片道の費用の割合(手数料と為替費用の和)を返す"},
#   "処理": ["手数料に、為替費用(なければ0)を足す"],
#   "引数": {"config": "設定", "venue": "取引先"},
#   "戻り値": {"rate": "片道の費用の割合"},
#   "エラー": {"KeyError": "取引先の手数料の設定がない"}
# }
def one_way_cost_rate(config: PredictConfig, venue: str) -> float:
    return rate_of(config.fee_rates, config.fx_conversion_rates, venue)


# {
#   "責務": {"rate_of": "取引先の片道の費用の割合を、手数料の表と為替費用の表から返す"},
#   "処理": ["手数料に、為替費用(なければ0)を足す"],
#   "引数": {"fee_rates": "手数料の表", "conversion_rates": "為替費用の表", "venue": "取引先"},
#   "戻り値": {"rate": "片道の費用の割合"},
#   "エラー": {"KeyError": "手数料の設定がない取引先"},
#   "補足": ["保存した版の設定(辞書)にも使えます"]
# }
def rate_of(
    fee_rates: Mapping[str, float], conversion_rates: Mapping[str, float] | None, venue: str
) -> float:
    return fee_rates[venue] + (conversion_rates or {}).get(venue, 0.0)


# {
#   "責務": {"periods_for": "取得元ごとの学習の日数を、設定の日数に重ねる"},
#   "処理": [
#     "取得元の表があれば、学習、補正、検証、最終確認の日数を置き換える",
#     "取得元ごとの予測の間隔の表があれば、その時間幅の間隔を置き換える"
#   ],
#   "引数": {"config": "予測の設定", "source": "学習の取得元"},
#   "戻り値": {"config": "日数を置き換えた設定。表がなければそのまま"}
# }
def periods_for(config: PredictConfig, source: str) -> PredictConfig:
    table = config.periods.get(source)
    steps = config.source_step_minutes.get(source)
    changes = dict(table or {})
    if steps:
        # 設定にない時間幅の間隔は、使わない
        known = {horizon: step for horizon, step in steps.items() if horizon in config.step_minutes}
        changes["step_minutes"] = {**config.step_minutes, **known}
    return replace(config, **changes) if changes else config


# {
#   "責務": {"_conversion_rates": "為替費用の表を検査する"},
#   "処理": ["取引先の手数料がある名前か調べる", "0以上1未満か調べる"],
#   "引数": {"value": "設定の値", "fee_rates": "検査済みの手数料の表"},
#   "戻り値": {"rates": "検査済みの表"},
#   "エラー": {"ConfigError": "表でない、知らない取引先、範囲の違反"}
# }
def _conversion_rates(value: object, fee_rates: dict[str, float]) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ConfigError("fx_conversion_rates は表にします")
    rates = {venue: _finite("fx_conversion_rates", rate) for venue, rate in value.items()}
    unknown = sorted(set(rates) - set(fee_rates))
    if unknown:
        raise ConfigError(f"fx_conversion_rates に手数料のない取引先があります: {unknown}")
    if not all(0 <= rate < 1 for rate in rates.values()):
        raise ConfigError("fx_conversion_rates は0以上1未満にします")
    return rates


# {
#   "責務": {"_sessions": "株式の取引先ごとの取引日の設定を検査する"},
#   "処理": ["取引先の名前が株式の市場か調べる", "項目の過不足と整数の範囲を調べる"],
#   "引数": {"value": "設定の値"},
#   "戻り値": {"sessions": "検査済みの表"},
#   "エラー": {"ConfigError": "表でない、知らない取引先、項目の過不足、範囲の違反"}
# }
def _sessions(value: object) -> dict[str, dict[str, int]]:
    if not isinstance(value, dict):
        raise ConfigError("sessions は表にします")
    result = {}
    for venue, table in value.items():
        if venue not in VENUE_EXCHANGE:
            raise ConfigError(f"sessions の取引先を知りません: {venue}")
        if not isinstance(table, dict) or set(table) != set(SESSION_KEYS):
            raise ConfigError(f"sessions.{venue} は {', '.join(SESSION_KEYS)} の表にします")
        for name, minutes in table.items():
            floor = 0 if name == "no_entry_open_min" else 1
            if type(minutes) is not int or minutes < floor:
                raise ConfigError(f"sessions.{venue}.{name} は{floor}以上の整数にします")
        result[venue] = dict(table)
    return result


# {
#   "責務": {"_feature_groups": "特徴の群の一覧を検査して、タプルにする"},
#   "処理": ["文字列の一覧か調べる", "知らない名前と重複を断る"],
#   "引数": {"value": "設定の値"},
#   "戻り値": {"groups": "検査済みの群の名前。空も受け付ける"},
#   "エラー": {"ConfigError": "一覧でない、知らない名前、重複"}
# }
def _periods(value: object) -> dict[str, dict[str, int]]:
    names = ("train_days", "calibrate_days", "test_days", "holdout_days")
    if not isinstance(value, dict):
        raise ConfigError("periods は表にします")
    for source, table in value.items():
        if not isinstance(table, dict) or set(table) != set(names):
            raise ConfigError(f"periods.{source} は {', '.join(names)} の表にします")
        for name in names:
            _positive_int(f"periods.{source}.{name}", table[name])
    return {source: dict(table) for source, table in value.items()}


def _source_steps(value: object) -> dict[str, dict[int, int]]:
    if not isinstance(value, dict):
        raise ConfigError("source_step_minutes は表にします")
    result = {}
    for source, table in value.items():
        if not isinstance(table, dict):
            raise ConfigError(f"source_step_minutes.{source} は表にします")
        for number in table.values():
            _positive_int(f"source_step_minutes.{source}", number)
        if not all(key.isdigit() for key in table):
            raise ConfigError(f"source_step_minutes.{source} の時間幅は整数の文字にします")
        result[source] = {int(key): number for key, number in table.items()}
    return result


def _spread_rates(value: object) -> dict[str, float]:
    if not isinstance(value, dict):
        raise ConfigError("assumed_spread_rates は表にします")
    rates = {venue: _finite("assumed_spread_rates", rate) for venue, rate in value.items()}
    if not all(0 <= rate < 1 for rate in rates.values()):
        raise ConfigError("assumed_spread_rates は0以上1未満にします")
    return rates


def _feature_groups(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ConfigError("feature_groups は文字列の一覧にします")
    unknown = sorted(set(value) - FEATURE_GROUPS.keys())
    if unknown:
        raise ConfigError(f"feature_groups に知らない群があります: {', '.join(unknown)}")
    if len(set(value)) != len(value):
        raise ConfigError("feature_groups に重複があります")
    return tuple(value)


# {
#   "責務": {"_portfolio": "組み合わせの設定の表を検査して、PortfolioConfigにする"},
#   "処理": [
#     "項目の過不足を調べる",
#     "予算と割合の範囲、整数の項目、利益確定の幅の一覧を調べる",
#     "グループを銘柄の組と同じ決まりで調べる",
#     "賭ける割合の倍率、縮める件数、最小数量の表、研究の口座の値を調べる"
#   ],
#   "引数": {"value": "設定の表"},
#   "戻り値": {"config": "検査済みの設定"},
#   "エラー": {"ConfigError": "形、過不足、範囲の違反"}
# }
def _portfolio(value: object) -> PortfolioConfig:
    if not isinstance(value, dict):
        raise ConfigError("portfolio は表にします")
    names = {field.name for field in fields(PortfolioConfig)}
    if set(value) != names:
        raise ConfigError(f"portfolio の項目の過不足があります: {sorted(set(value) ^ names)}")
    raw = dict(value)
    raw["budget_yen"] = _finite("budget_yen", raw["budget_yen"])
    if raw["budget_yen"] <= 0:
        raise ConfigError("budget_yen は正の数にします")
    for name in (
        "trade_risk_share",
        "open_risk_share",
        "symbol_share",
        "group_share",
        "daily_loss_share",
    ):
        raw[name] = _finite(name, raw[name])
        if not 0 < raw[name] <= 1:
            raise ConfigError(f"{name} は0より大きく1以下にします")
    raw["select_share"] = _finite("select_share", raw["select_share"])
    # 両方の期間が必要なので、0と1は除く
    if not 0 < raw["select_share"] < 1:
        raise ConfigError("select_share は0より大きく1未満にします")
    _positive_int("limit_minutes", raw["limit_minutes"])
    for name in ("hour_min_trades", "max_candidates", "max_selected", "confirm_min_days"):
        _positive_int(name, raw[name])
    widths = raw["take_profit_atr"]
    if not isinstance(widths, list) or not widths:
        raise ConfigError("take_profit_atr は空でない一覧にします")
    widths = tuple(_finite("take_profit_atr", width) for width in widths)
    if any(width < 0 for width in widths) or len(set(widths)) != len(widths):
        raise ConfigError("take_profit_atr は重複のない0以上の数にします")
    raw["take_profit_atr"] = widths
    raw["money_groups"] = _groups(raw["money_groups"])
    raw["kelly_fraction"] = _finite("kelly_fraction", raw["kelly_fraction"])
    if not 0 < raw["kelly_fraction"] <= 1:
        raise ConfigError("kelly_fraction は0より大きく1以下にします")
    # 0件の縮めなしも許す
    if type(raw["kelly_shrink_trades"]) is not int or raw["kelly_shrink_trades"] < 0:
        raise ConfigError("kelly_shrink_trades は0以上の整数にします")
    lots = raw["lot_sizes"]
    if not isinstance(lots, dict) or not all(isinstance(table, dict) for table in lots.values()):
        raise ConfigError("lot_sizes は取得元ごとの表にします")
    raw["lot_sizes"] = {
        source: {name: _finite("lot_sizes", size) for name, size in table.items()}
        for source, table in lots.items()
    }
    if any(size <= 0 for table in raw["lot_sizes"].values() for size in table.values()):
        raise ConfigError("lot_sizes は正の数にします")
    raw["research_budget_yen"] = _finite("research_budget_yen", raw["research_budget_yen"])
    if raw["research_budget_yen"] <= 0:
        raise ConfigError("research_budget_yen は正の数にします")
    leverage = raw["research_leverage"]
    if not isinstance(leverage, dict) or set(leverage) != set(RESEARCH_CLASSES):
        raise ConfigError(f"research_leverage は {', '.join(RESEARCH_CLASSES)} の表にします")
    raw["research_leverage"] = {
        name: _finite("research_leverage", leverage[name]) for name in RESEARCH_CLASSES
    }
    if any(value < 1 for value in raw["research_leverage"].values()):
        raise ConfigError("research_leverage は1以上にします")
    return PortfolioConfig(**raw)


# {
#   "責務": {"_groups": "銘柄の組の設定を検査して、変えられない一覧にする"},
#   "処理": [
#     "組の一覧と、各組が空でない文字列の一覧か調べる",
#     "同じ銘柄が2回出ないか調べる"
#   ],
#   "引数": {"value": "設定値"},
#   "戻り値": {"groups": "銘柄の組"},
#   "エラー": {"ConfigError": "形の違反か、銘柄の重複"}
# }
def _groups(value: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(value, list) or not all(isinstance(group, list) and group for group in value):
        raise ConfigError("groups は空でない一覧の一覧にします")
    names = [name for group in value for name in group]
    if not value or not all(isinstance(name, str) and name for name in names):
        raise ConfigError("groups は銘柄の組の一覧にします")
    # 2つの組に入る銘柄があると、一緒に使う銘柄が決まらない
    if len(set(names)) != len(names):
        raise ConfigError("groups に同じ銘柄が2回あります")
    return tuple(tuple(group) for group in value)


# {
#   "責務": {"_positive_int": "設定値が正の整数か調べる"},
#   "処理": ["型と符号を検査する"],
#   "引数": {"name": "項目名", "value": "設定値"},
#   "戻り値": [],
#   "エラー": {"ConfigError": "正の整数でない"}
# }
def _positive_int(name: str, value: object) -> None:
    # boolはintの派生型なので、型の一致で調べる
    if type(value) is not int or value <= 0:
        raise ConfigError(f"{name} は正の整数にします")


# {
#   "責務": {"_finite": "整数か小数の設定値を有限の小数にする"},
#   "処理": ["型と有限性を検査する", "小数にする"],
#   "引数": {"name": "項目名", "value": "設定値"},
#   "戻り値": {"number": "小数の値"},
#   "エラー": {"ConfigError": "数値でない、有限でない"}
# }
def _finite(name: str, value: object) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ConfigError(f"{name} は有限の数値にします")
    return float(value)
