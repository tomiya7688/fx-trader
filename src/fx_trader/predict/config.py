# {
#   "責務": {"predict.config": "予測の設定ファイル(TOML)を読み込み、値を検査する"}
# }
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from datetime import date
from pathlib import Path
from statistics import NormalDist

from fx_trader.config import ConfigError
from fx_trader.equities import VENUE_EXCHANGE
from fx_trader.predict.backtest import Carry, EdgeWeight
from fx_trader.predict.calibration import DEFAULT_KIND
from fx_trader.predict.features import ordered_groups
from fx_trader.predict.models import CALIBRATIONS, MODEL_PROFILES
from fx_trader.predict.sessions import DAY_HORIZON, EOD_HORIZON

# 分の数で指定する時間幅の上限
_MAX_FIXED_HORIZON_MIN = 1200
# 研究の口座のレバレッジの区分
RESEARCH_CLASSES = ("fx", "crypto_margin", "crypto_spot")
# 株式の市場の取引日と全決済の設定の項目
SESSION_KEYS = ("no_entry_open_min", "close_all_before_close_min", "eod_min_remaining_min")
# 研究の口座で使える倍率の段階。FXの8倍は仮想の口座の確認が必要で、確認の仕組みがない
_RESEARCH_STEPS = {"fx": (1, 2, 4), "crypto_margin": (1, 2), "crypto_spot": (1,)}
# 前と後の比較で、群の採用を判定する銘柄と時間幅の組の数
ADOPT_UNITS = 10
# 組み合わせの試行の候補の行で、版の数の上限を超えて外した版の理由
OVER_MAX_CANDIDATES = "over_max_candidates"
# 合算に足せる追加の予想役の名前(類似チャート、テクニカル総合、建玉の偏り)
EXTRA_EXPERTS = ("analog", "rating", "cot")
# 合算の設定のうち、正の整数にする項目
_ORCHESTRATION_POSITIVE_INTS = (
    "min_expert_rows",
    "min_effective_rows",
    "vol_days",
    "refit_days",
    "learned_min_rows",
    "meta_min_rows",
    "pbo_min_days",
    "max_cells",
    "time_limit_minutes",
    "cot_max_age_days",
    "analog_neighbors",
    "analog_library_step_min",
)
# 倍率の段階。過去データの模擬の上限は、この中の値にする
_LEVERAGE_STEPS = (1, 2, 4, 8)
# 持ち越しの費用の表に必ず置くキー。*は表にないFXの銘柄
_CARRY_REQUIRED = ("*", "crypto_margin", "crypto_spot")
# 建玉の数え方。symbolは1銘柄に1つ、horizonは銘柄と時間幅の組ごとに1つ
POSITION_MODES = ("symbol", "horizon")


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
#     "research_leverage": "研究の口座の区分(fx、crypto_margin、crypto_spot)ごとの倍率の段階",
#     "trail_start_atr": "追いかけ始める利益の幅の候補(ATRの倍率)",
#     "trail_gap_atr": "追いかける水準までの幅の候補(ATRの倍率)",
#     "carry": "日をまたぐ建玉の、持ち越しの費用の設定",
#     "position_mode": "建玉の数え方。symbolは1銘柄に1つ、horizonは時間幅ごとに1つ",
#     "promotion_min_days": "候補の組み合わせを判定する、判定と候補の口座の両方がokの取引日の数",
#     "promotion_max_days": "候補を比べる、記録のある取引日の上限。超えたら候補を落とす"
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
    trail_start_atr: tuple[float, ...]
    trail_gap_atr: tuple[float, ...]
    carry: Carry
    position_mode: str
    promotion_min_days: int
    promotion_max_days: int


# {
#   "責務": {"OrchestrationConfig": "予想役の合算、二段目の判定、倍率の段階の設定値を保持する"},
#   "フィールド": {
#     "half_life_days": "予想役の成績の重みが半分になる、確定の時刻からの日数",
#     "shrink_rows": "場面の成績を全場面の成績に近づける件数。件数÷(件数+この値)が場面の重み",
#     "min_expert_rows": "重みを付けるのに必要な、全場面の確定した件数",
#     "min_effective_rows": "成績を作るのに必要な、有効な件数(重みの和の2乗÷2乗の和)",
#     "std_floor_r": "成績の分母にする、Rの標準偏差の下限",
#     "adx_trend": "流れが強いとするADXの下限",
#     "vol_days": "値動きの大きさを比べる、直前の日数",
#     "refit_days": "指標の対応と模型を作り直す間隔(日)",
#     "indicator_bins": "指標の値を分ける区分の数",
#     "history_days": "最初の合図より前に読み込む価格の日数",
#     "pbo_max": "採用を認める偶然の確率の上限。この値以上は採用しない",
#     "learned_min_rows": "学習で重み付けする模型に必要な、確定した行の数",
#     "ridge_alpha": "学習で重み付けする模型の正則化の強さ",
#     "meta_min_rows": "二段目の模型に必要な、確定した行の数",
#     "meta_thresholds": "二段目の判定の閾値の候補",
#     "tier_edges": "期待値÷費用を倍率の区分に分ける境目",
#     "tier_z": "区分の平均の下限を求める係数",
#     "max_tier_backtest": "過去データの模擬で使う倍率の上限",
#     "pbo_blocks": "偶然の確率を求める時に、日を分ける数",
#     "pbo_min_days": "偶然の確率を求めるのに必要な日の数",
#     "max_cells": "予想役の表の、行の数×予想役の数の上限",
#     "time_limit_minutes": "合算の比較の時間の上限(分)",
#     "cot_path": "CFTCの建玉を保存するCSVの場所",
#     "cot_delays": "公表が遅れた報告日の始め、終わり(含む)、利用できる日の組",
#     "cot_max_age_days": "建玉の一番新しい報告日から、値を使える日数",
#     "analog_source": "類似チャートの過去の形の元にする、長い価格の取得元",
#     "analog_window": "類似チャートの形の本数",
#     "analog_neighbors": "類似チャートで平均する、近い過去の形の数",
#     "analog_library_step_min": "類似チャートの過去の形の間隔(分)",
#     "rating_timeframe_min": "時間幅(分)ごとの、テクニカル総合の指標を計算する足の長さ(分)",
#     "extra_experts": "合算に足す追加の予想役の名前(EXTRA_EXPERTS)。空なら足さない"
#   }
# }
@dataclass(frozen=True)
class OrchestrationConfig:
    half_life_days: float = 20.0
    shrink_rows: int = 100
    min_expert_rows: int = 30
    min_effective_rows: int = 10
    std_floor_r: float = 0.25
    adx_trend: float = 25.0
    vol_days: int = 20
    refit_days: int = 7
    indicator_bins: int = 5
    history_days: int = 100
    pbo_max: float = 0.5
    learned_min_rows: int = 500
    ridge_alpha: float = 10.0
    meta_min_rows: int = 300
    meta_thresholds: tuple[float, ...] = (0.5, 0.55, 0.6)
    tier_edges: tuple[float, ...] = (1.0, 1.5, 2.0, 3.0)
    tier_z: float = 1.645
    max_tier_backtest: int = 4
    pbo_blocks: int = 16
    pbo_min_days: int = 64
    max_cells: int = 20_000_000
    time_limit_minutes: int = 240
    cot_path: str = "data/external/cot.csv"
    # 版の情報と試行はJSONにするので、日付はISO形式の文字列で持つ
    cot_delays: tuple[tuple[str, str, str], ...] = (
        ("2013-10-01", "2013-11-05", "2013-11-12"),
        ("2018-12-18", "2019-03-05", "2019-03-12"),
        ("2023-01-31", "2023-03-14", "2023-03-28"),
        ("2025-09-30", "2025-12-16", "2025-12-30"),
    )
    cot_max_age_days: int = 21
    analog_source: str = "fxcm"
    analog_window: int = 40
    analog_neighbors: int = 100
    analog_library_step_min: int = 30
    rating_timeframe_min: dict[int, int] = field(
        default_factory=lambda: {15: 5, 60: 15, 240: 60, 1440: 60, 11440: 60}
    )
    # 既定は無効。追加の予想役(analog・rating・cot)は、測っていない手法なので、設定で明示して有効にする
    extra_experts: tuple[str, ...] = ()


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
#   "責務": {"AdaptiveConfig": "適応的な重み付けの設定値を保持する。根拠は adaptive-weighting.md"},
#   "フィールド": {
#     "hl_days": "半減期の候補(日)", "z": "信頼下限の倍率の候補", "n0": "0へ縮める件数の候補",
#     "select_half_life_days": "候補の成績を薄める半減期(日)",
#     "select_z": "候補の成績の下限に使う倍率の下限。実行時は試した数で補正した値と大きい方を使う",
#     "select_min_rows": "候補を比べるのに必要な確定した行の重み",
#     "min_weight": "手法を使うのに必要な確定した重み", "warmup_days": "建て始めるまでの日数",
#     "margin_carry_rate": "証拠金取引の持ち越し費用の、1日あたりの割合(未確認の仮置き)",
#     "margin_carry_hour_jst": "持ち越し費用の区切りの日本時間の時",
#     "margin_carry_venues": "持ち越し費用を引く取引先。FXと株式は入れない"
#   }
# }
@dataclass(frozen=True)
class AdaptiveConfig:
    hl_days: tuple[float, ...] = (20.0, 60.0, 180.0)
    z: tuple[float, ...] = (0.0, 1.0, 2.0)
    n0: tuple[float, ...] = (30.0, 100.0, 300.0)
    select_half_life_days: float = 120.0
    select_z: float = 2.0
    select_min_rows: float = 30.0
    min_weight: float = 5.0
    warmup_days: int = 180
    margin_carry_rate: float = 0.0004
    margin_carry_hour_jst: int = 6
    margin_carry_venues: tuple[str, ...] = ("gmo_crypto", "bitflyer")


# {
#   "責務": {"CarryConfig": "キャリー(スワップ狙い)の研究の設定値を保持する"},
#   "フィールド": {
#     "verified": "スワップの値を業者の公式の資料で確かめたか。確かめるまでfalse",
#     "leverage": "証拠金に対する建玉の倍率(担保10万円・建玉20万円なら2)",
#     "margin_yen": "担保の額(円)。円での損益の換算に使う",
#     "assumed_spread_rate": "記録したスプレッドがない時に使う、価格に対するスプレッドの割合",
#     "vol_window": "実現ボラの日数",
#     "vol_lookback": "ボラの上位の水準を作る、過去の日数",
#     "vol_min_history": "水準を作るのに必要な、過去のボラの数。足りない間は建てない",
#     "vol_quantile": "ボラの水準の分位(0.8なら上位2割で見送る)",
#     "trend_window": "トレンドの見張りの移動平均の日数",
#     "first_half_end": "取得元ごとの、前半の最後の日(YYYY-MM-DD)",
#     "swap_annual": "銘柄ごとの、買いと売りのスワップの年率(受け取りが正)。未確認"
#   }
# }
@dataclass(frozen=True)
class CarryConfig:
    verified: bool = False
    leverage: float = 2.0
    margin_yen: float = 100000.0
    assumed_spread_rate: float = 0.0002
    vol_window: int = 20
    vol_lookback: int = 252
    vol_min_history: int = 60
    vol_quantile: float = 0.8
    trend_window: int = 50
    first_half_end: dict[str, str] = field(
        default_factory=lambda: {"fxcm": "2018-12-31", "gmo_fx": "2024-09-30"}
    )
    swap_annual: dict[str, dict[str, float]] = field(default_factory=dict)


# {
#   "責務": {"PredictConfig": "予測と過去データでの検証の設定値を保持する"},
#   "フィールド": {
#     "horizons": "予想の時間幅(分)。1から1200、当日の終わりまでを表す1440、1日後の11440",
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
#     "feature_groups": "追加の特徴の群の名前。列を作る順。空なら追加しない",
#     "portfolio": "組み合わせの選択と口座の模擬の設定",
#     "orchestration": "予想役の合算の設定",
#     "fx_conversion_rates": "取引先ごとの、片道の為替費用の割合。手数料に足す。省略すると空",
#     "sessions": "株式の取引先ごとの、建てない時間帯と全決済の設定。省略すると空",
#     "guard": "過学習の関門の設定。省略すると既定",
#     "adaptive": "適応的な重み付けの設定。省略すると既定",
#     "carry": "キャリー(スワップ狙い)の研究の設定。省略すると既定",
#     "spread_percentile": "仮定と取引先のスプレッドの表で、時ごとに取る百分位。既定50(中央値。下限に使うため)",
#     "adopt_min_traded_day_ratio": "勝ちの日を取引した日で数える時の、取引した日の割合の下限",
#     "model_profile": "模型の設定の組。defaultかregularized(強い正則化)",
#     "calibration": "確率の補正。platt(既定)、isotonic、sigmoid(素のPlatt)",
#     "direction_floor_spreads": "向きの学習から除く小さな動きの、スプレッドの倍数。0は従来",
#     "event_blackout_min": "重要な指標の発表の前後で建てない分。0は使わない(既定)",
#     "event_calendar": "指標の発表の暦のCSV(fetch-eventsで作る)",
#     "event_kinds": "建てない対象の発表の種類",
#     "label_barrier": "正解を損切りの幅のこの倍の上下の壁で作る(三つの壁)。0は従来の終値どうしの差",
#     "pool_symbols": "同じ組の銘柄の行をまとめて学ぶ(予想の物差しのv3_pooled)。他の銘柄の特徴の列は使わない"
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
    feature_groups: tuple[str, ...]
    portfolio: PortfolioConfig
    orchestration: OrchestrationConfig
    edge_margin: float = 1.0
    edge_weight: EdgeWeight = EdgeWeight()
    fx_conversion_rates: dict[str, float] = field(default_factory=dict)
    sessions: dict[str, dict[str, int]] = field(default_factory=dict)
    periods: dict[str, dict[str, int]] = field(default_factory=dict)
    source_step_minutes: dict[str, dict[int, int]] = field(default_factory=dict)
    assumed_spread_rates: dict[str, float] = field(default_factory=dict)
    min_units: int = 3
    guard: GuardConfig = field(default_factory=GuardConfig)
    adaptive: AdaptiveConfig = field(default_factory=AdaptiveConfig)
    carry: CarryConfig = field(default_factory=CarryConfig)
    spread_percentile: int = 50
    adopt_min_traded_day_ratio: float = 0.3
    model_profile: str = "default"
    calibration: str = DEFAULT_KIND
    direction_floor_spreads: float = 0.0
    event_blackout_min: int = 0
    event_calendar: str = "config/events/calendar.csv"
    event_kinds: tuple[str, ...] = ("fomc", "boj", "ecb", "nfp")
    label_barrier: float = 0.0
    pool_symbols: bool = False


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
#   "責務": {"predict_config_defaults": "予測の設定で、後から足した項目の既定値を返す。古い版の保存にも同じ既定値を当てるため、読込と版の列の作成で共有する"},
#   "処理": ["項目名と既定値の組を作る（既定値は呼ぶたびに新しく作る）"],
#   "引数": {},
#   "戻り値": {"defaults": "項目名から既定値への辞書"}
# }
def predict_config_defaults() -> dict[str, object]:
    return {
        "edge_margin": 1.0,
        "edge_weight": {},
        "fx_conversion_rates": {},
        "sessions": {},
        "periods": {},
        "source_step_minutes": {},
        "assumed_spread_rates": {},
        "min_units": 3,
        "guard": {},
        "adaptive": {},
        "carry": {},
        "spread_percentile": 50,
        "adopt_min_traded_day_ratio": 0.3,
        "model_profile": "default",
        "calibration": DEFAULT_KIND,
        "direction_floor_spreads": 0.0,
        "event_blackout_min": 0,
        "event_calendar": "config/events/calendar.csv",
        "event_kinds": ["fomc", "boj", "ecb", "nfp"],
        "label_barrier": 0.0,
        "pool_symbols": False,
    }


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
    for key, value in predict_config_defaults().items():
        raw.setdefault(key, value)
    if set(raw) != names:
        raise ConfigError(f"項目の過不足があります: {sorted(set(raw) ^ names)}")

    horizons = raw["horizons"]
    if not isinstance(horizons, list) or not horizons:
        raise ConfigError("horizons は空でない一覧にします")
    for value in horizons:
        _positive_int("horizons", value)
        # 長すぎる固定の時間幅は、当日のうちに決済できる時刻がほとんどない
        if value > _MAX_FIXED_HORIZON_MIN and value not in (EOD_HORIZON, DAY_HORIZON):
            allowed = (
                f"{_MAX_FIXED_HORIZON_MIN}以下、当日の終わりまでの{EOD_HORIZON}、"
                f"1日後の{DAY_HORIZON}のどれか"
            )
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
    raw["feature_groups"] = _feature_groups(raw["feature_groups"])
    _positive_int("spread_percentile", raw["spread_percentile"])
    traded = _finite("adopt_min_traded_day_ratio", raw["adopt_min_traded_day_ratio"])
    if not 0 <= traded <= 1:
        raise ConfigError("adopt_min_traded_day_ratio は0から1にします")
    raw["adopt_min_traded_day_ratio"] = traded
    if raw["spread_percentile"] > 100:
        raise ConfigError("spread_percentile は1から100にします")
    if raw["model_profile"] not in MODEL_PROFILES:
        raise ConfigError(f"model_profile は {', '.join(MODEL_PROFILES)} のどれかにします")
    floor = _finite("direction_floor_spreads", raw["direction_floor_spreads"])
    if floor < 0:
        raise ConfigError("direction_floor_spreads は0以上にします")
    raw["direction_floor_spreads"] = floor
    blackout = raw["event_blackout_min"]
    if type(blackout) is not int or blackout < 0:
        raise ConfigError("event_blackout_min は0以上の整数にします")
    if not isinstance(raw["event_calendar"], str) or not raw["event_calendar"]:
        raise ConfigError("event_calendar は空でない文字列にします")
    kinds = raw["event_kinds"]
    if not isinstance(kinds, (list, tuple)) or not all(isinstance(k, str) for k in kinds):
        raise ConfigError("event_kinds は文字列の一覧にします")
    raw["event_kinds"] = tuple(kinds)
    barrier = _finite("label_barrier", raw["label_barrier"])
    if barrier < 0:
        raise ConfigError("label_barrier は0以上にします")
    raw["label_barrier"] = barrier
    if type(raw["pool_symbols"]) is not bool:
        raise ConfigError("pool_symbols は true か false にします")
    if raw["calibration"] not in CALIBRATIONS:
        raise ConfigError(f"calibration は {', '.join(CALIBRATIONS)} のどれかにします")
    raw["portfolio"] = _portfolio(raw["portfolio"])
    raw["guard"] = guard_config(raw["guard"])
    raw["adaptive"] = adaptive_config(raw["adaptive"])
    raw["carry"] = carry_config(raw["carry"])
    raw["orchestration"] = _orchestration(raw["orchestration"])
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
#   "責務": {"adaptive_config": "[adaptive]の表を検査して、AdaptiveConfigにする"},
#   "処理": ["知らない項目を断る", "候補の一覧、倍率、日数、割合の範囲を検査する"],
#   "引数": {"value": "TOMLの表"},
#   "戻り値": {"adaptive": "検査済みの設定"},
#   "エラー": {"ConfigError": "表でない、知らない項目、型や範囲の違反"}
# }
def adaptive_config(value: object) -> AdaptiveConfig:
    if not isinstance(value, Mapping):
        raise ConfigError("adaptive は表にします")
    names = {item.name for item in fields(AdaptiveConfig)}
    if set(value) - names:
        raise ConfigError(f"adaptive に知らない項目があります: {sorted(set(value) - names)}")
    defaults = AdaptiveConfig()
    raw = {name: value.get(name, getattr(defaults, name)) for name in names}
    for name in ("hl_days", "z", "n0"):
        items = raw[name]
        if not isinstance(items, list | tuple) or not items:
            raise ConfigError(f"adaptive.{name} は空でない一覧にします")
        raw[name] = tuple(_finite(f"adaptive.{name}", item) for item in items)
    if min(raw["hl_days"]) < 1 or min(raw["n0"]) <= 0 or min(raw["z"]) < 0:
        raise ConfigError("adaptive の半減期は1以上、n0は正、zは0以上にします")
    for name in ("select_half_life_days", "select_z", "select_min_rows", "min_weight"):
        raw[name] = _finite(f"adaptive.{name}", raw[name])
    if raw["select_half_life_days"] < 1 or raw["select_z"] < 0 or raw["min_weight"] <= 0:
        raise ConfigError("adaptive.select_half_life_days は1以上、select_z は0以上にします")
    raw["margin_carry_rate"] = _finite("adaptive.margin_carry_rate", raw["margin_carry_rate"])
    if not 0 <= raw["margin_carry_rate"] <= 0.01:
        raise ConfigError("adaptive.margin_carry_rate は0以上0.01以下にします")
    hour = raw["margin_carry_hour_jst"]
    if type(hour) is not int or not 0 <= hour <= 23:
        raise ConfigError("adaptive.margin_carry_hour_jst は0から23の整数にします")
    if type(raw["warmup_days"]) is not int or raw["warmup_days"] < 0:
        raise ConfigError("adaptive.warmup_days は0以上の整数にします")
    venues = raw["margin_carry_venues"]
    if not isinstance(venues, list | tuple) or not all(isinstance(v, str) for v in venues):
        raise ConfigError("adaptive.margin_carry_venues は文字の一覧にします")
    raw["margin_carry_venues"] = tuple(venues)
    return AdaptiveConfig(**raw)


# {
#   "責務": {"carry_config": "[carry]の表を検査して、CarryConfigにする"},
#   "処理": [
#     "知らない項目を断る",
#     "倍率、日数、分位、日付、スワップの年率の型と範囲を検査する"
#   ],
#   "引数": {"value": "TOMLの表"},
#   "戻り値": {"carry": "検査済みの設定"},
#   "エラー": {"ConfigError": "表でない、知らない項目、型や範囲の違反"}
# }
def carry_config(value: object) -> CarryConfig:
    if not isinstance(value, Mapping):
        raise ConfigError("carry は表にします")
    names = {item.name for item in fields(CarryConfig)}
    if set(value) - names:
        raise ConfigError(f"carry に知らない項目があります: {sorted(set(value) - names)}")
    defaults = CarryConfig()
    raw = {name: value.get(name, getattr(defaults, name)) for name in names}
    if type(raw["verified"]) is not bool:
        raise ConfigError("carry.verified は true か false にします")
    for name in ("leverage", "margin_yen", "assumed_spread_rate", "vol_quantile"):
        raw[name] = _finite(f"carry.{name}", raw[name])
    if not 0 < raw["leverage"] <= 10:
        raise ConfigError("carry.leverage は0より大きく10以下にします")
    if raw["margin_yen"] <= 0:
        raise ConfigError("carry.margin_yen は正にします")
    if not 0 <= raw["assumed_spread_rate"] < 0.01:
        raise ConfigError("carry.assumed_spread_rate は0以上0.01未満にします")
    if not 0.5 <= raw["vol_quantile"] < 1:
        raise ConfigError("carry.vol_quantile は0.5以上1未満にします")
    for name in ("vol_window", "vol_lookback", "vol_min_history", "trend_window"):
        _positive_int(f"carry.{name}", raw[name])
    if raw["vol_window"] < 2 or raw["vol_min_history"] > raw["vol_lookback"]:
        raise ConfigError("carry.vol_window は2以上、vol_min_history は vol_lookback 以下にします")
    ends = raw["first_half_end"]
    if not isinstance(ends, Mapping):
        raise ConfigError("carry.first_half_end は表にします")
    for source, text in ends.items():
        try:
            date.fromisoformat(text)
        except (TypeError, ValueError) as error:
            raise ConfigError(f"carry.first_half_end.{source} は YYYY-MM-DD にします") from error
    raw["first_half_end"] = dict(ends)
    table = raw["swap_annual"]
    if not isinstance(table, Mapping):
        raise ConfigError("carry.swap_annual は表にします")
    swaps: dict[str, dict[str, float]] = {}
    for pair, row in table.items():
        if not isinstance(row, Mapping) or set(row) != {"long", "short"}:
            raise ConfigError(f"carry.swap_annual.{pair} は long と short の表にします")
        swaps[pair] = {side: _finite("carry.swap_annual", rate) for side, rate in row.items()}
        if not all(-1 < rate < 1 for rate in swaps[pair].values()):
            raise ConfigError(f"carry.swap_annual.{pair} は-1より大きく1未満にします")
    raw["swap_annual"] = swaps
    return CarryConfig(**raw)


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
#   "責務": {"_periods": "取得元ごとの学習の日数の表を検査する"},
#   "処理": ["取得元ごとに、4つの日数が正の整数か調べる"],
#   "引数": {"value": "設定の値"},
#   "戻り値": {"periods": "検査済みの表"},
#   "エラー": {"ConfigError": "表でない、項目の過不足、正の整数でない"}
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


# {
#   "責務": {"_portfolio": "組み合わせの設定の表を検査して、PortfolioConfigにする"},
#   "処理": [
#     "項目の過不足を調べる",
#     "予算と割合の範囲、整数の項目、利益確定の幅の一覧を調べる",
#     "グループを銘柄の組と同じ決まりで調べる",
#     "賭ける割合の倍率、縮める件数、最小数量の表、研究の口座の予算を調べる",
#     "研究の口座の倍率が、区分で使える段階の値か調べる",
#     "追いかける決済の幅の候補、持ち越しの費用、建玉の数え方を調べる",
#     "候補を比べる日数が正の整数で、下限が上限以下か調べる"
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
    for name in (
        "hour_min_trades",
        "max_candidates",
        "max_selected",
        "confirm_min_days",
        "promotion_min_days",
        "promotion_max_days",
    ):
        _positive_int(name, raw[name])
    if raw["promotion_min_days"] > raw["promotion_max_days"]:
        raise ConfigError("promotion_min_days は promotion_max_days 以下にします")
    for name in ("take_profit_atr", "trail_start_atr", "trail_gap_atr"):
        raw[name] = _widths(name, raw[name])
    # 幅が0の組は、追いかけない方式になる
    if 0 in raw["trail_gap_atr"]:
        raise ConfigError("trail_gap_atr は0より大きい数にします")
    raw["carry"] = _carry(raw["carry"])
    if raw["position_mode"] not in POSITION_MODES:
        raise ConfigError(f"position_mode は {', '.join(POSITION_MODES)} のどれかにします")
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
    for name, value in raw["research_leverage"].items():
        if value not in _RESEARCH_STEPS[name]:
            raise ConfigError(
                f"research_leverage.{name} は {_RESEARCH_STEPS[name]} のどれかにします"
            )
    return PortfolioConfig(**raw)


# {
#   "責務": {"_orchestration": "合算の設定の表を検査して、OrchestrationConfigにする"},
#   "処理": [
#     "項目の過不足を調べる",
#     "件数、日数、上限の整数を調べる",
#     "割合と係数の数の範囲を調べる",
#     "閾値の候補と倍率の区分の境目が、空でない小さい順の一覧か調べる",
#     "倍率の上限と、偶然の確率を求める分け方と日の数を調べる",
#     "建玉の保存先と、公表が遅れた範囲を調べる",
#     "類似チャートの価格の取得元と形の本数、テクニカル総合の足の長さの表を調べる",
#     "追加の予想役の名前を調べる"
#   ],
#   "引数": {"value": "設定の表"},
#   "戻り値": {"config": "検査済みの設定"},
#   "エラー": {"ConfigError": "形、過不足、型や範囲の違反"}
# }
def _orchestration(value: object) -> OrchestrationConfig:
    if not isinstance(value, dict):
        raise ConfigError("orchestration は表にします")
    names = {field.name for field in fields(OrchestrationConfig)}
    if set(value) != names:
        raise ConfigError(f"orchestration の項目の過不足があります: {sorted(set(value) ^ names)}")
    raw = dict(value)
    for name in _ORCHESTRATION_POSITIVE_INTS:
        _positive_int(name, raw[name])
    for name in ("shrink_rows", "history_days"):
        if type(raw[name]) is not int or raw[name] < 0:
            raise ConfigError(f"{name} は0以上の整数にします")
    # 区分が1つでは、指標の値の違いを使わない
    if type(raw["indicator_bins"]) is not int or raw["indicator_bins"] < 2:
        raise ConfigError("indicator_bins は2以上の整数にします")
    for name in ("half_life_days", "std_floor_r", "ridge_alpha", "tier_z"):
        raw[name] = _finite(name, raw[name])
        if raw[name] <= 0:
            raise ConfigError(f"{name} は正の数にします")
    raw["adx_trend"] = _finite("adx_trend", raw["adx_trend"])
    if not 0 <= raw["adx_trend"] <= 100:
        raise ConfigError("adx_trend は0以上100以下にします")
    raw["pbo_max"] = _finite("pbo_max", raw["pbo_max"])
    if not 0 < raw["pbo_max"] <= 1:
        raise ConfigError("pbo_max は0より大きく1以下にします")
    raw["meta_thresholds"] = _ascending("meta_thresholds", raw["meta_thresholds"])
    if raw["meta_thresholds"][-1] >= 1:
        raise ConfigError("meta_thresholds は1未満にします")
    raw["tier_edges"] = _ascending("tier_edges", raw["tier_edges"])
    limit = raw["max_tier_backtest"]
    if type(limit) is not int or limit not in _LEVERAGE_STEPS:
        raise ConfigError(f"max_tier_backtest は {_LEVERAGE_STEPS} のどれかにします")
    # 前半と後半を同じ数にするので偶数。1つの区切りには1日以上が必要
    blocks = raw["pbo_blocks"]
    if type(blocks) is not int or blocks < 2 or blocks % 2:
        raise ConfigError("pbo_blocks は2以上の偶数にします")
    if raw["pbo_min_days"] < blocks:
        raise ConfigError("pbo_min_days は pbo_blocks 以上にします")
    if not isinstance(raw["cot_path"], str) or not raw["cot_path"]:
        raise ConfigError("cot_path は空でない文字列にします")
    raw["cot_delays"] = _delays(raw["cot_delays"])
    if not isinstance(raw["analog_source"], str) or not raw["analog_source"]:
        raise ConfigError("analog_source は空でない文字列にします")
    # 変化が1本では、平均を引くと0になり、形が作れない
    if type(raw["analog_window"]) is not int or raw["analog_window"] < 2:
        raise ConfigError("analog_window は2以上の整数にします")
    raw["rating_timeframe_min"] = _timeframes(raw["rating_timeframe_min"])
    raw["extra_experts"] = _extra_experts(raw["extra_experts"])
    return OrchestrationConfig(**raw)


# {
#   "責務": {"_extra_experts": "追加の予想役の名前の一覧を調べる"},
#   "処理": ["一覧で、名前がEXTRA_EXPERTSにあり、重複しないか調べる"],
#   "引数": {"value": "設定の値"},
#   "戻り値": {"names": "設定の順の名前。空なら追加しない"},
#   "エラー": {"ConfigError": "一覧でない、知らない名前、重複"}
# }
def _extra_experts(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError("extra_experts は名前の一覧にします")
    for name in value:
        if name not in EXTRA_EXPERTS:
            raise ConfigError(f"extra_experts の名前は {EXTRA_EXPERTS} のどれかにします: {name}")
    if len(set(value)) != len(value):
        raise ConfigError("extra_experts の名前は重複させません")
    return tuple(value)


# {
#   "責務": {"_timeframes": "時間幅ごとの足の長さの表を検査して、キーを整数にする"},
#   "処理": [
#     "空でない表で、キーが正の整数の文字列か調べる",
#     "値が正の整数か調べる"
#   ],
#   "引数": {"value": "設定の表"},
#   "戻り値": {"timeframes": "時間幅(分)と足の長さ(分)の対応"},
#   "エラー": {"ConfigError": "形か値の違反"},
#   "補足": [
#     "予想の時間幅の一覧との一致は調べません。表にない時間幅は、使う側で値なしにします"
#   ]
# }
def _timeframes(value: object) -> dict[int, int]:
    if not isinstance(value, dict) or not value:
        raise ConfigError("rating_timeframe_min は時間幅ごとの分の表にします")
    for key, minutes in value.items():
        # 先頭の0を許すと、同じ時間幅が2つの行になる
        if not (key.isascii() and key.isdecimal() and not key.startswith("0")):
            raise ConfigError(f"rating_timeframe_min のキーは時間幅の分にします: {key}")
        _positive_int("rating_timeframe_min", minutes)
    return {int(key): minutes for key, minutes in value.items()}


# {
#   "責務": {"_delays": "公表が遅れた範囲の一覧を検査して、変えられない一覧にする"},
#   "処理": [
#     "行ごとに、YYYY-MM-DDの文字列が3つあるか調べる",
#     "始めが終わり以前か調べる"
#   ],
#   "引数": {"value": "設定値"},
#   "戻り値": {"delays": "始め、終わり、利用できる日の組の一覧"},
#   "エラー": {"ConfigError": "形、日付、順の違反"}
# }
def _delays(value: object) -> tuple[tuple[str, str, str], ...]:
    message = "cot_delays は、始め、終わり、利用できる日のYYYY-MM-DDの組の一覧にします"
    if not isinstance(value, list):
        raise ConfigError(message)
    rows = []
    for row in value:
        if not isinstance(row, list) or len(row) != 3:
            raise ConfigError(message)
        try:
            days = [date.fromisoformat(text) for text in row]
        except (TypeError, ValueError) as error:
            raise ConfigError(f"{message}: {row}") from error
        if [day.isoformat() for day in days] != row or days[0] > days[1]:
            raise ConfigError(f"{message}: {row}")
        rows.append(tuple(row))
    return tuple(rows)


# {
#   "責務": {"_ascending": "正の数の小さい順の一覧を検査して、変えられない一覧にする"},
#   "処理": ["空でない一覧で、正の有限の数が重複なく小さい順に並ぶか調べる"],
#   "引数": {"name": "項目名", "value": "設定値"},
#   "戻り値": {"numbers": "数の一覧"},
#   "エラー": {"ConfigError": "形、範囲、順の違反"}
# }
def _ascending(name: str, value: object) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{name} は空でない一覧にします")
    numbers = tuple(_finite(name, number) for number in value)
    rising = all(low < high for low, high in zip(numbers, numbers[1:], strict=False))
    if numbers[0] <= 0 or not rising:
        raise ConfigError(f"{name} は正の数を小さい順に並べます")
    return numbers


# {
#   "責務": {"_widths": "幅の候補の設定を検査して、変えられない一覧にする"},
#   "処理": ["空でない一覧で、重複のない0以上の有限の数か調べる"],
#   "引数": {"name": "項目名", "value": "設定値"},
#   "戻り値": {"widths": "幅の一覧"},
#   "エラー": {"ConfigError": "形、範囲の違反、重複"}
# }
def _widths(name: str, value: object) -> tuple[float, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{name} は空でない一覧にします")
    widths = tuple(_finite(name, width) for width in value)
    if any(width < 0 for width in widths) or len(set(widths)) != len(widths):
        raise ConfigError(f"{name} は重複のない0以上の数にします")
    return widths


# {
#   "責務": {"_carry": "持ち越しの費用の表を検査して、Carryにする"},
#   "処理": [
#     "項目の過不足、確認の印の型、3日分の曜日の範囲を調べる",
#     "費用の表に、表にない銘柄と暗号資産の区分の行があるか調べる",
#     "行ごとに、買いと売りの割合が0以上1未満か調べる",
#     "任意の金利の保存先(rates_path)と取り分(markup)を調べる"
#   ],
#   "引数": {"value": "設定の表"},
#   "戻り値": {"carry": "検査済みの設定"},
#   "エラー": {"ConfigError": "形、過不足、範囲の違反"}
# }
def _carry(value: object) -> Carry:
    names = {field.name for field in fields(Carry)}
    # 金利差から求める項目(2026-12-02に追加)は省略できる
    optional = {"rates_path", "markup"}
    if not isinstance(value, dict) or not (names - optional <= set(value) <= names):
        raise ConfigError(f"carry は {', '.join(sorted(names))} の表にします")
    rates_path = value.get("rates_path")
    if rates_path is not None and (not isinstance(rates_path, str) or not rates_path):
        raise ConfigError("carry.rates_path は空でない文字列にします")
    markup = _finite("carry.markup", value.get("markup", 0.005))
    if not 0 <= markup < 0.1:
        raise ConfigError("carry.markup は0以上0.1未満にします")
    if type(value["verified"]) is not bool:
        raise ConfigError("carry.verified は true か false にします")
    triple = value["triple_weekday"]
    if type(triple) is not int or not 0 <= triple <= 6:
        raise ConfigError("carry.triple_weekday は0(月曜)から6(日曜)の整数にします")
    table = value["pay_rate"]
    if not isinstance(table, dict) or not set(_CARRY_REQUIRED) <= set(table):
        raise ConfigError(f"carry.pay_rate には {', '.join(_CARRY_REQUIRED)} の行が必要です")
    pay_rate = {}
    for key, row in table.items():
        if not isinstance(row, dict) or set(row) != {"buy", "sell"}:
            raise ConfigError(f"carry.pay_rate.{key} は buy と sell の表にします")
        pay_rate[key] = {side: _finite("carry.pay_rate", rate) for side, rate in row.items()}
        if not all(0 <= rate < 1 for rate in pay_rate[key].values()):
            raise ConfigError(f"carry.pay_rate.{key} は0以上1未満にします")
    return Carry(pay_rate, triple, value["verified"], rates_path, markup)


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
#   "責務": {"_feature_groups": "追加の特徴の群の設定を検査して、列を作る順にする"},
#   "処理": [
#     "文字列の一覧で、重複がないか調べる。空の一覧も受け付ける",
#     "知らない名前がないか調べて、列を作る順に並べる"
#   ],
#   "引数": {"value": "設定値"},
#   "戻り値": {"groups": "群の名前"},
#   "エラー": {"ConfigError": "形の違反、重複、知らない名前"}
# }
def _feature_groups(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise ConfigError("feature_groups は群の名前の一覧にします")
    if len(set(value)) != len(value):
        raise ConfigError("feature_groups に重複があります")
    try:
        return ordered_groups(value)
    except ValueError as error:
        raise ConfigError(f"feature_groups: {error}") from error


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
