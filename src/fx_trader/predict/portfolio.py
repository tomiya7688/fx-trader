# {
#   "責務": {"portfolio": "版の合図を1つの口座で模擬し、選ぶ期間だけで組み合わせを選ぶ"},
#   "補足": [
#     "注文は送りません",
#     "選ぶ期間の模擬は、価格を選ぶ期間の終わりまでに終わる足だけにしてから行います",
#     "1件の取引の結果は、価格、時間幅、条件、合図の値が同じなら版をまたいで1回だけ計算します",
#     "口座は、予測の時刻から約定か指値の期限まで、建玉の枠、証拠金、損失の見込みを確保します",
#     "暗号資産の現物の売りの合図は建てません",
#     "同じ通貨の合図が同じ時刻に複数の取引先にある場合は、費用の小さい取引先を先にします",
#     "品質の判定を通らない銘柄の版は、理由を記録して候補にしません",
#     "選ぶ期間までの版や銘柄の失敗は、理由を記録してその版を外し、残りで続けます",
#     "確かめる期間の模擬の失敗は、選び直さずに失敗の試行にします",
#     "損益は円にし、確定した損益は決済の時刻に反映します",
#     "1日後の取引は、持ち越しの費用を引き、損益を取引日ごとに分けて反映します",
#     "建玉の数え方はsymbol(1銘柄に1つ)かhorizon(銘柄と時間幅の組ごとに1つ)です",
#     "段階の口座は、判定の口座の予算に、選ぶ期間の確定した取引から作った段階の倍率を使います。",
#     "損失の上限は倍率を掛けても変えません"
#   ]
# }
import hashlib
import heapq
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.config import Config
from fx_trader.equities import VENUE_EXCHANGE, YAHOO_SOURCE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict import criteria, evaluate
from fx_trader.predict.backtest import Costs, InstrumentCarry, Trade
from fx_trader.predict.config import (
    OVER_MAX_CANDIDATES,
    POSITION_MODES,
    OrchestrationConfig,
    PredictConfig,
    rate_of,
    win_day_z,
)
from fx_trader.predict.eligibility import Eligibility, exclusion_text, judge
from fx_trader.predict.execution import Plan, Reprediction, execute
from fx_trader.predict.metrics import daily_performance
from fx_trader.predict.registry import load_meta, load_signals
from fx_trader.predict.series import (
    Series,
    _quote_table,
    load_equity_series,
    load_series,
    spread_from_table,
)
from fx_trader.predict.sessions import (
    CRYPTO_VENUES,
    FX_CRYPTO_RULE,
    TRADING_DAY_SHIFT_MS,
    SessionRule,
    day_start,
    is_day_horizon,
    market_kind,
    rule_of,
    venue_class,
)
from fx_trader.reports import symbol_quality
from fx_trader.storage import Store

_ENTRIES = ("market", "limit")
# 決済の方式。持ち切り、利益確定の指値、利益を追いかける決済、予想し直して決済
EXIT_RULES = ("hold", "take_profit", "trail", "repredict")
# 1日後の版を建てる時刻。startは日の初めだけ、anyは予想する時刻の全部
DAY_ENTRIES = ("start", "any")
_DAY_MS = 86_400_000
# 暗号資産の取引先の銘柄が全部入るグループ
_CRYPTO_GROUP = "crypto"
# FXの円以外の損益を円に直す値の取得元。暗号資産の取引先は、同じ取引先の値を使う
_RATE_SOURCE = "gmo_fx"
# 費用が同じ場合に先に使う取引先の名前の始まり(GMOコイン)
_PREFERRED_VENUE = "gmo_"
# 取引先の費用を比べる有効な桁。これより小さい差は同じ費用にする
_COST_DIGITS = 9
_HOME = "JPY"
# 上限の比較の計算の誤差の許し
_TOLERANCE = 1e-9
# これ以下の取引額は建てない(上限の残りが計算の誤差だけの場合)
_MIN_AMOUNT_SHARE = 1e-9
# 区分ごとに使える倍率の段階
TIERS = {"fx": (1, 2, 4, 8), "crypto_margin": (1, 2), "crypto_spot": (1,)}
# 仮想の口座の確認がない口座で使える、段階の倍率の上限
_UNCONFIRMED_TIER = 4
# 段階ごとに必要な、期待値÷費用の区分の確定した取引の件数
TIER_MIN_ROWS = {1: 50, 2: 100, 4: 200, 8: 300}
# 価格を読む期間の前の余り(合図の足)
_LEAD_MS = 2 * MINUTE_MS
# 円に直す値の足を、版の価格より前から読む長さ
_RATE_LEAD_MS = 60 * MINUTE_MS


# {
#   "責務": {"Candidate": "組み合わせの候補にする版の、合図と条件を保持する"},
#   "フィールド": {
#     "version": "版の名前", "trial_id": "版を作った学習の試行の番号",
#     "source": "学習の取得元", "symbol": "学習の銘柄", "horizon_min": "予想の時間幅(分)",
#     "step_min": "予測の間隔(分)", "method": "手法", "decision": "建てる判定の方式",
#     "venue": "入力の取得元(取引先)", "venue_symbol": "入力の銘柄",
#     "signals": "load_signalsの配列",
#     "holdout_ms": "最終確認の期間の境目。これ以後の価格は使わない",
#     "spread_table": "入力の銘柄の時間帯別のスプレッドの表。ない場合はNone",
#     "rule": "取引日と全決済の規則。株式は市場の規則。既定はFXと暗号資産",
#     "reference": "学習の品質が基準未満で、参考として学習した版か。記録がなければNone"
#   },
#   "補足": ["費用と最小数量と規則を決める取引先は、yahooなら市場の取引先名(trade_venue)です"]
# }
@dataclass(frozen=True, eq=False)
class Candidate:
    version: str
    trial_id: int
    source: str
    symbol: str
    horizon_min: int
    step_min: int
    method: str
    decision: str
    venue: str
    venue_symbol: str
    signals: dict[str, np.ndarray]
    holdout_ms: int
    spread_table: dict | None = None
    rule: SessionRule = FX_CRYPTO_RULE
    reference: bool | None = None

    # {
    #   "責務": {"trade_venue": "費用と最小数量を決める取引先の名前を返す"},
    #   "処理": ["取得元がyahooなら銘柄の市場の取引先名、他は入力の取引先"],
    #   "引数": {},
    #   "戻り値": {"venue": "取引先の名前"}
    # }
    @property
    def trade_venue(self) -> str:
        return trading_venue(self.venue, self.venue_symbol)


# {
#   "責務": {"Options": "版ごとに選ぶ期間で決めた、約定、決済、時間帯、取引額の条件を保持する"},
#   "フィールド": {
#     "entry": "marketかlimit", "take_profit_atr": "利益確定の幅のATRの倍率。0はなし",
#     "excluded_hours": "建てない日本時間の時",
#     "risk_share": "1回の損失の見込みの基準予算に対する割合",
#     "r_count": "取引額を決めた取引の数", "r_mean": "R(1単位の損益÷(損切りの幅+費用))の平均",
#     "r_var": "Rの母分散",
#     "exit_rule": "決済の方式の名前。予想し直して決済するかは、この値で決める",
#     "trail_start_atr": "追いかけ始める利益の幅のATRの倍率",
#     "trail_gap_atr": "追いかける水準までの幅のATRの倍率。0は追いかけない",
#     "day_entry": "1日後の版を建てる時刻。他の時間幅では使わない"
#   },
#   "エラー": {"ValueError": "決済の方式か、建てる時刻の指定が不明"},
#   "補足": [
#     "利益確定と追いかける決済は、幅の値で決まります。",
#     "以前の記録は決済の方式を持たず、幅の値だけで同じ結果になります"
#   ]
# }
@dataclass(frozen=True)
class Options:
    entry: str
    take_profit_atr: float
    excluded_hours: tuple[int, ...] = ()
    risk_share: float = 0.0
    r_count: int = 0
    r_mean: float | None = None
    r_var: float | None = None
    exit_rule: str = "hold"
    trail_start_atr: float = 0.0
    trail_gap_atr: float = 0.0
    day_entry: str = "start"

    # {
    #   "責務": {"__post_init__": "知らない方式の名前を、作る時に除く"},
    #   "処理": ["決済の方式と、建てる時刻の指定を確かめる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "指定が不明"}
    # }
    def __post_init__(self) -> None:
        if self.exit_rule not in EXIT_RULES:
            raise ValueError(f"決済の方式が不明です: {self.exit_rule}")
        if self.day_entry not in DAY_ENTRIES:
            raise ValueError(f"建てる時刻の指定が不明です: {self.day_entry}")


# {
#   "責務": {"Chosen": "口座で模擬する版と、その条件を保持する"},
#   "フィールド": {
#     "candidate": "版", "options": "条件",
#     "tiers": "select_tiersの段階の表。段階の口座だけが使う。Noneは表なし"
#   }
# }
@dataclass(frozen=True, eq=False)
class Chosen:
    candidate: Candidate
    options: Options
    tiers: dict | None = None


# {
#   "責務": {"AccountResult": "口座の模擬の結果を保持する"},
#   "フィールド": {
#     "trades": "決済した取引。pnl_rateは円の損益", "versions": "取引ごとの版",
#     "positions": "建てた(指値を置いた)全部の記録。約定しない指値を含む",
#     "daily": "daily_performanceの結果", "placed_limits": "置いた指値の数",
#     "filled_limits": "約定した指値の数", "skipped": "建てなかった理由ごとの数",
#     "unlotted": "最小数量の設定がなく、切り下げなかった数",
#     "opposite": "約定した建玉のうち、建てる判定の時に同じ銘柄の反対の向きの建玉があった数"
#   }
# }
@dataclass(eq=False)
class AccountResult:
    trades: list[Trade]
    versions: list[str]
    positions: list[dict[str, Any]]
    daily: dict[str, Any]
    placed_limits: int
    filled_limits: int
    skipped: Counter
    unlotted: int
    opposite: int = 0


# {
#   "責務": {"_Table": "1つの版と条件の、合図ごとの取引の結果を同じ長さの配列で保持する"},
#   "フィールド": {
#     "pred_ms": "予測の時刻", "direction": "向き", "rank": "期待値の大きさ÷費用",
#     "risk_unit": "1単位の損切りの幅と費用の合計", "price": "合図の足の終値",
#     "cost_ratio": "合図の往復の費用÷合図の足の終値。取引先の費用の比較に使う",
#     "hour": "予測の時刻の日本時間の時", "filled": "建てたか", "entry_ms": "約定の足の開始",
#     "exit_ms": "決済の時刻", "entry_price": "建値", "exit_price": "決済の価格",
#     "pnl_unit": "手数料と持ち越しの費用を引いた1単位の損益(価格の単位)",
#     "release_ms": "枠を返す時刻", "reason": "決済の理由",
#     "weight": "建玉の重み(0以上)。重み付けを使わない合図は1",
#     "parts_unit": "取引日ごとの(日の番号, 1単位の損益)。日に分けない取引は空",
#     "series": "取引を追った1分足。持っている建玉の評価に使う",
#     "fee_rate": "1回の約定の手数料の割合",
#     "tier": "段階の口座で使う、合図ごとの倍率。0は建てない。指定がなければ全部1"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Table:
    pred_ms: np.ndarray
    direction: np.ndarray
    rank: np.ndarray
    risk_unit: np.ndarray
    price: np.ndarray
    cost_ratio: np.ndarray
    hour: np.ndarray
    filled: np.ndarray
    entry_ms: np.ndarray
    exit_ms: np.ndarray
    entry_price: np.ndarray
    exit_price: np.ndarray
    pnl_unit: np.ndarray
    release_ms: np.ndarray
    reason: np.ndarray
    weight: np.ndarray
    parts_unit: list[tuple[tuple[int, float], ...]]
    series: Series
    fee_rate: float
    tier: np.ndarray | None = None

    # {
    #   "責務": {"__post_init__": "倍率の指定がない結果を、全部1倍にする"},
    #   "処理": ["tierがなければ、合図の数の1を入れる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def __post_init__(self) -> None:
        if self.tier is None:
            # 変更できないdataclassなので、objectの方法で入れる
            object.__setattr__(self, "tier", np.ones(len(self.pred_ms), dtype=np.int8))


# {
#   "責務": {"_Holding": "持ち越し得る1日後の建玉の、評価損益に使う値を保持する"},
#   "フィールド": {
#     "entry_ms": "約定した足の開始", "direction": "向き", "entry_price": "建値",
#     "units": "数量", "venue": "取引先", "currency": "価格の通貨",
#     "rate": "建てる判定の時の円の値", "fee_rate": "手数料の割合", "series": "入力の1分足"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Holding:
    entry_ms: int
    direction: int
    entry_price: float
    units: float
    venue: str
    currency: str
    rate: float
    fee_rate: float
    series: Series


# {
#   "責務": {"_Account": "口座の予算と、レバレッジの決め方を保持する"},
#   "フィールド": {
#     "budget": "予算(円)", "leverage": "区分とレバレッジの対応",
#     "tiered": "Trueなら、区分の対応の代わりに合図ごとの段階の倍率を使う",
#     "paper_confirmed": "仮想の口座の確認を通った場合はTrue。Falseの段階の口座は4倍まで"
#   }
# }
@dataclass(frozen=True)
class _Account:
    budget: float
    leverage: dict[str, float] = field(default_factory=dict)
    tiered: bool = False
    paper_confirmed: bool = False


# {
#   "責務": {"price_key": "価格の対応表のキーを作る"},
#   "処理": ["取得元と銘柄をつなぐ"],
#   "引数": {"source": "取得元", "symbol": "銘柄"},
#   "戻り値": {"key": "キー"}
# }
def price_key(source: str, symbol: str) -> str:
    return f"{source}:{symbol}"


# {
#   "責務": {"trading_day": "時刻を、日本時間7時で区切る取引日の番号にする"},
#   "処理": ["学習と同じ関数を使う"],
#   "引数": {"ts_ms": "UTCのミリ秒"},
#   "戻り値": {"day": "取引日の番号"}
# }
def trading_day(ts_ms: int) -> int:
    return evaluate._trading_day(int(ts_ms))


# {
#   "責務": {"asset_of": "取引先によらない、同じ通貨の名前を返す"},
#   "処理": [
#     "暗号資産の取引先の銘柄は、FX_の接頭と_JPYの接尾を除く",
#     "それ以外の取引先は銘柄のまま"
#   ],
#   "引数": {"venue": "取引先", "symbol": "取引先の銘柄"},
#   "戻り値": {"asset": "通貨の名前"}
# }
def asset_of(venue: str, symbol: str) -> str:
    if venue not in CRYPTO_VENUES:
        return symbol
    return symbol.removeprefix("FX_").removesuffix("_JPY")


# {
#   "責務": {"_quote_currency": "銘柄の価格の通貨を返す"},
#   "処理": ["_で2つに分かれて後ろが3文字の銘柄は後ろの通貨、それ以外は円にする"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"currency": "通貨の名前"}
# }
def _quote_currency(symbol: str) -> str:
    parts = symbol.split("_")
    if len(parts) != 2 or len(parts[1]) != 3:
        return _HOME
    return parts[1]


# {
#   "責務": {"_currency_of": "版の価格の通貨を返す"},
#   "処理": ["米国株(yahoo_us)は米ドル、他は銘柄の名前から決める"],
#   "引数": {"candidate": "版"},
#   "戻り値": {"currency": "通貨の名前"},
#   "補足": ["米ドルは、既存のFXの取得元(gmo_fx)のUSD_JPYの中値で円に直します"]
# }
def _currency_of(candidate: Candidate) -> str:
    if candidate.trade_venue == "yahoo_us":
        return "USD"
    return _quote_currency(candidate.venue_symbol)


# {
#   "責務": {"_rate_pair": "価格の通貨を円に直す値の、取得元と銘柄を返す"},
#   "処理": [
#     "暗号資産の取引先は同じ取引先、他はgmo_fxを取得元にする",
#     "銘柄は、通貨と円の組にする"
#   ],
#   "引数": {"venue": "取引先", "currency": "価格の通貨(円以外)"},
#   "戻り値": ["取得元", "銘柄"],
#   "補足": ["BTC建ての銘柄は、同じ取引先のBTC_JPYの足で円に直します"]
# }
def _rate_pair(venue: str, currency: str) -> tuple[str, str]:
    source = venue if venue in CRYPTO_VENUES else _RATE_SOURCE
    return source, f"{currency}_{_HOME}"


# {
#   "責務": {"_market_class": "取引先と銘柄の区分(fx、crypto_margin、crypto_spot)を決める"},
#   "処理": ["sessionsの区分を返す"],
#   "引数": {"venue": "取引先", "symbol": "取引先の銘柄"},
#   "戻り値": {"name": "区分。研究の口座のレバレッジと、現物の売りの判定に使う"}
# }
def _market_class(venue: str, symbol: str) -> str:
    if venue in VENUE_EXCHANGE:
        return "equity"
    return venue_class(venue, symbol)


# {
#   "責務": {"_spot_sell": "現物の売りで、建てられない合図か調べる"},
#   "処理": ["版の取引先の銘柄が現物で、向きが売りならTrue"],
#   "引数": {"candidate": "版", "direction": "合図の向き"},
#   "戻り値": {"blocked": "建てない場合はTrue"}
# }
def _spot_sell(candidate: Candidate, direction: int) -> bool:
    market = _market_class(candidate.trade_venue, candidate.venue_symbol)
    return market in ("crypto_spot", "equity") and direction < 0


# {
#   "責務": {"_group_of": "証拠金の上限をまとめる、銘柄のグループを決める"},
#   "処理": [
#     "暗号資産の取引先の銘柄は、全部同じグループにする",
#     "それ以外は、入力の銘柄、学習の銘柄の順に設定のグループを探す"
#   ],
#   "引数": {"candidate": "版", "groups": "設定のFXのグループ"},
#   "戻り値": {"group": "グループの名前。設定にない銘柄は銘柄の名前で単独"}
# }
def _group_of(candidate: Candidate, groups: Sequence[Sequence[str]]) -> str:
    return group_name(candidate.venue, (candidate.venue_symbol, candidate.symbol), groups)


# {
#   "責務": {"group_name": "取引先と銘柄の名前から、証拠金の上限をまとめるグループを決める"},
#   "処理": [
#     "暗号資産の取引先の銘柄は、全部同じグループにする",
#     "それ以外は、名前の順に設定のグループを探す"
#   ],
#   "引数": {
#     "venue": "取引先", "names": "銘柄の名前の候補(入力の銘柄、学習の銘柄の順)",
#     "groups": "設定のFXのグループ"
#   },
#   "戻り値": {"group": "グループの名前。設定にない銘柄は最初の名前で単独"}
# }
def group_name(venue: str, names: Sequence[str], groups: Sequence[Sequence[str]]) -> str:
    if venue in CRYPTO_VENUES:
        return _CRYPTO_GROUP
    for number, group in enumerate(groups):
        if any(name in group for name in names):
            return f"group{number}"
    return names[0]


# {
#   "責務": {"_lot_size": "取引先と銘柄の最小数量を返す"},
#   "処理": ["銘柄の値、なければ取引先の*の値を返す"],
#   "引数": {"candidate": "版", "config": "設定"},
#   "戻り値": {"lot": "最小数量。設定がなければNone"}
# }
def _lot_size(candidate: Candidate, config: PredictConfig) -> float | None:
    return lot_for(config, candidate.trade_venue, candidate.venue_symbol)


# {
#   "責務": {"lot_for": "取引先と銘柄の最小数量を返す"},
#   "処理": ["銘柄の値、なければ取引先の*の値を返す"],
#   "引数": {"config": "設定", "venue": "取引先", "symbol": "取引先の銘柄"},
#   "戻り値": {"lot": "最小数量。設定がなければNone"}
# }
def lot_for(config: PredictConfig, venue: str, symbol: str) -> float | None:
    table = config.portfolio.lot_sizes.get(venue, {})
    return table.get(symbol, table.get("*"))


# {
#   "責務": {"_costs": "版の取引先の費用の条件を作る"},
#   "処理": ["取引先の手数料と、設定のすべりを使う"],
#   "引数": {"candidate": "版", "config": "設定"},
#   "戻り値": {"costs": "費用の条件"},
#   "エラー": {"ValueError": "取引先の手数料の設定がない"}
# }
def _costs(candidate: Candidate, config: PredictConfig) -> Costs:
    venue = candidate.trade_venue
    if venue not in config.fee_rates:
        raise ValueError(f"手数料の設定がありません: {venue}")
    # 米国株は、為替費用を手数料に足す
    return Costs(
        rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
    )


# {
#   "責務": {"_plan": "条件から、1件の取引の模擬の条件を作る"},
#   "処理": ["建て方、利益確定の幅、指値の有効な分、追いかける幅、予想し直しをPlanにする"],
#   "引数": {"options": "条件", "config": "設定"},
#   "戻り値": {"plan": "Plan"}
# }
def _plan(options: Options, config: PredictConfig) -> Plan:
    return Plan(
        options.entry,
        options.take_profit_atr,
        config.portfolio.limit_minutes,
        options.trail_start_atr,
        options.trail_gap_atr,
        options.exit_rule == "repredict",
    )


# {
#   "責務": {"_market": "版の取引先の、1日後の時刻の決まりに使う市場の種類を返す"},
#   "処理": ["取引先と銘柄の区分から決める。株式は1日後を持たないのでNone"],
#   "引数": {"candidate": "版"},
#   "戻り値": {"market": "fxかcrypto。株式はNone"}
# }
def _market(candidate: Candidate) -> str | None:
    market_class = _market_class(candidate.venue, candidate.venue_symbol)
    return None if market_class == "equity" else market_kind(market_class)


# {
#   "責務": {"_carry": "版の取引に引く、持ち越しの費用の条件を返す"},
#   "処理": ["1日後の版だけ、取引先と銘柄の条件にする"],
#   "引数": {"candidate": "版", "config": "設定"},
#   "戻り値": {"carry": "条件。1日後でなければNone"},
#   "エラー": {"ValueError": "1日後で、使う費用の設定がない"}
# }
def _carry(candidate: Candidate, config: PredictConfig) -> InstrumentCarry | None:
    if not is_day_horizon(candidate.horizon_min):
        return None
    return config.portfolio.carry.instrument(candidate.venue, candidate.venue_symbol)


# {
#   "責務": {"_entry_rows": "指定の行のうち、条件の建てる時刻の行を選ぶ"},
#   "処理": ["1日後の版で日の初めだけの指定なら、予測の時刻が日の初めの行にする"],
#   "引数": {"candidate": "版", "rows": "使う行はTrue", "day_entry": "startかany"},
#   "戻り値": {"rows": "建てる対象の行はTrue"}
# }
def _entry_rows(candidate: Candidate, rows: np.ndarray, day_entry: str) -> np.ndarray:
    if not is_day_horizon(candidate.horizon_min) or day_entry == "any":
        return rows
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    return rows & day_start(ts_ms, _market(candidate))


# {
#   "責務": {"exit_variants": "比べる決済の方式と幅の組を、条件の一覧にする"},
#   "処理": [
#     "持ち切り、利益確定の幅の順にする",
#     "続けて、追いかける決済の幅の組の全部、予想し直して決済の順にする",
#     "取引額の割合は、比べる間は1回の上限にする"
#   ],
#   "引数": {"config": "設定", "entry": "建て方", "day_entry": "1日後の版を建てる時刻"},
#   "戻り値": {"variants": "条件の一覧。成績が同じ場合に先の条件を使う順"}
# }
def exit_variants(
    config: PredictConfig, entry: str = "market", day_entry: str = "start"
) -> list[Options]:
    settings = config.portfolio
    base = Options(entry, 0.0, (), settings.trade_risk_share, day_entry=day_entry)
    variants = [base]
    variants += [
        replace(base, exit_rule="take_profit", take_profit_atr=width)
        for width in settings.take_profit_atr
        if width > 0
    ]
    variants += [
        replace(base, exit_rule="trail", trail_start_atr=start, trail_gap_atr=gap)
        for start in settings.trail_start_atr
        for gap in settings.trail_gap_atr
    ]
    return [*variants, replace(base, exit_rule="repredict")]


# {
#   "責務": {"_variants": "版の条件を選ぶ時に試す、条件の全部を返す"},
#   "処理": [
#     "建て方ごとに、決済の方式と幅の組を並べる",
#     "1日後の版は、日の初めだけと全部の時刻の両方を、日の初めを先にして並べる"
#   ],
#   "引数": {"candidate": "版", "config": "設定"},
#   "戻り値": {"variants": "条件の一覧"}
# }
def _variants(candidate: Candidate, config: PredictConfig) -> list[Options]:
    day_entries = DAY_ENTRIES if is_day_horizon(candidate.horizon_min) else DAY_ENTRIES[:1]
    return [
        variant
        for day_entry in day_entries
        for entry in _ENTRIES
        for variant in exit_variants(config, entry, day_entry)
    ]


# {
#   "責務": {"_cut": "価格を、指定の時刻までに終わる足だけにする"},
#   "処理": ["足の終わりが指定の時刻以前の足を探して、配列の前の部分を返す"],
#   "引数": {"series": "1分足", "end_ms": "この時刻より後に終わる足を除く"},
#   "戻り値": {"series": "切った1分足(元の配列の一部)"}
# }
def _cut(series: Series, end_ms: int) -> Series:
    # 指定の時刻をまたぐ足の終値は後の値なので、開始ではなく終わりで切る
    stop = int(np.searchsorted(series.ts_ms, end_ms - MINUTE_MS, side="right"))
    return Series(*(getattr(series, name)[:stop] for name in Series.__dataclass_fields__))


# {
#   "責務": {"candidates": "銘柄、時間幅、手法、方式ごとに、最新の学習の合図を持つ版を集める"},
#   "処理": [
#     "状態がokの学習の試行で、学習か入力の取得元が指定の取得元にあるものを選ぶ",
#     "学習の取得元、銘柄、時間幅、手法、方式の組ごとに、新しい試行から順に版を調べる",
#     "版を読むたびに進み具合を知らせる",
#     "読めない版、合図がない版、境目以後の合図を持つ版は除き、理由を残して古い版へ進む",
#     "最初に読めた版を候補にする"
#   ],
#   "引数": {
#     "store": "試行の保存先", "root": "模型の保存先",
#     "source": "取得元。カンマ区切りの文字か一覧", "rejected": "除いた版と理由を足す一覧",
#     "progress": "進み具合の文を受け取る関数。Noneは知らせない",
#     "exchanges": "取引所の表。株式の版の規則を作るのに必要。ない場合、株式の版は理由を残して除く"
#   },
#   "戻り値": {"candidates": "版の名前の順の候補"},
#   "副作用": {"rejected": "除いた版を書き足す"}
# }
def candidates(
    store: Store,
    root: Path,
    source: str | Iterable[str],
    *,
    rejected: list[dict[str, Any]] | None = None,
    progress: Callable[[str], None] | None = None,
    exchanges: Mapping[str, Exchange] | None = None,
) -> list[Candidate]:
    sources = _sources(source)
    rejected = [] if rejected is None else rejected
    groups: dict[tuple, list[dict]] = {}
    for trial in store.trials():
        if trial.get("kind") != "train" or trial.get("status") != "ok" or "version" not in trial:
            continue
        inputs = trial.get("input") or {}
        if trial.get("source") not in sources and inputs.get("source") not in sources:
            continue
        key = tuple(trial.get(name) for name in ("source", "symbol", "horizon_min", "method"))
        groups.setdefault((*key, trial.get("decision")), []).append(trial)
    found = []
    for trials in groups.values():
        # 新しい試行から順に調べる
        for trial in sorted(trials, key=lambda item: item["id"], reverse=True):
            if progress is not None:
                progress(f"版の読み込み: {trial['version']}")
            try:
                found.append(_candidate(root, trial, exchanges))
                break
            except Exception as error:
                rejected.append(_row(trial) | {"status": "rejected", "reason": _reason(error)})
    return sorted(found, key=lambda item: item.version)


# {
#   "責務": {"_candidate": "学習の試行が指す版を読み、候補にする"},
#   "処理": [
#     "情報を読み、合図があるとされているか調べる",
#     "合図を読み、最終確認の境目より前か調べる",
#     "入力の取引先と、その銘柄のスプレッドの表を取り出す"
#   ],
#   "引数": {"root": "模型の保存先", "trial": "学習の試行"},
#   "戻り値": {"candidate": "候補"},
#   "エラー": {"FileNotFoundError": "合図がない", "ValueError": "情報が不正、境目以後の合図"}
# }
def _candidate(
    root: Path, trial: dict, exchanges: Mapping[str, Exchange] | None = None
) -> Candidate:
    version = trial["version"]
    meta = load_meta(root, version)
    if meta.get("signals") is not True:
        raise FileNotFoundError(f"合図を保存していない版です: {version}")
    arrays = load_signals(root, version)
    holdout_ms = int(meta["holdout_start"])
    if len(arrays["ts_ms"]) and int(arrays["ts_ms"].max()) >= holdout_ms:
        raise ValueError(f"最終確認の境目以後の合図があります: {version}")
    inputs = meta["input"]
    tables = inputs.get("spread_tables") or {}
    sessions = (meta.get("config") or {}).get("sessions")
    rule = rule_of(inputs["source"], inputs["symbol"], exchanges, sessions)
    return Candidate(
        version=version,
        trial_id=int(trial["id"]),
        source=str(meta["source"]),
        symbol=str(meta["symbol"]),
        horizon_min=int(meta["horizon_min"]),
        step_min=int(meta["step_min"]),
        method=str(trial.get("method")),
        decision=str(trial.get("decision")),
        venue=str(inputs["source"]),
        venue_symbol=str(inputs["symbol"]),
        signals=arrays,
        holdout_ms=holdout_ms,
        spread_table=tables.get(inputs["symbol"]),
        rule=rule,
        reference=meta.get("reference"),
    )


# {
#   "責務": {"_sources": "取得元の指定を一覧にする"},
#   "処理": ["文字はカンマで分け、空白と空の名前を除く"],
#   "引数": {"source": "カンマ区切りの文字か一覧"},
#   "戻り値": {"sources": "指定の順の取得元"}
# }
def _sources(source: str | Iterable[str]) -> list[str]:
    names = source.split(",") if isinstance(source, str) else list(source)
    return list(dict.fromkeys(name.strip() for name in names if name.strip()))


# {
#   "責務": {"kelly_share": "取引のRから、1回の損失の見込みの割合を決める"},
#   "処理": [
#     "件数、平均、母分散を求める",
#     "平均を件数で0に近づけ、ケリー基準の倍率を掛けて分散で割る",
#     "1回の上限で抑える。分散か縮めた平均が0以下なら0"
#   ],
#   "引数": {"r": "取引ごとの1単位の損益÷(損切りの幅+費用)", "config": "設定"},
#   "戻り値": {"stats": "n、mean、var、risk_share"}
# }
def kelly_share(r: np.ndarray, config: PredictConfig) -> dict[str, Any]:
    settings = config.portfolio
    values = np.asarray(r, dtype=np.float64)
    count = len(values)
    if not count:
        return {"n": 0, "mean": None, "var": None, "risk_share": 0.0}
    mean, var = float(values.mean()), float(values.var())
    shrunk = mean * count / (count + settings.kelly_shrink_trades)
    share = 0.0
    if var > 0 and shrunk > 0:
        share = min(settings.kelly_fraction * shrunk / var, settings.trade_risk_share)
    return {"n": count, "mean": mean, "var": var, "risk_share": float(share)}


# {
#   "責務": {"_signal_weight": "合図の建玉の重みを、行ごとに返す"},
#   "処理": ["weightがない合図は、全部1にする"],
#   "引数": {"signals": "合図"},
#   "戻り値": {"weight": "行ごとの重み(float64)"}
# }
def _signal_weight(signals: Mapping[str, np.ndarray]) -> np.ndarray:
    if "weight" not in signals:
        return np.ones(len(signals["ts_ms"]), dtype=np.float64)
    return np.asarray(signals["weight"], dtype=np.float64)


# {
#   "責務": {"leverage_tiers": "期待値÷費用の区分ごとの過去の成績から、倍率の段階を決める"},
#   "処理": [
#     "値がない取引を除き、期待値÷費用をtier_edgesの区分に分ける",
#     "区分ごとに、件数、平均、件数で0に近づけた平均、平均の90%の区間の下限を求める",
#     "件数が50以上で縮めた平均がプラスなら1倍、さらに100以上で下限がプラスなら2倍",
#     "2倍の条件を満たし、200以上で、下の区分より平均が悪くなければ4倍",
#     "4倍の条件を満たし300以上の区分は、仮想の口座の確認がある時だけ8倍にする",
#     "銘柄の区分で使える段階の最大までにする"
#   ],
#   "引数": {
#     "rank": "取引ごとの期待値の大きさ÷費用", "r": "取引ごとのR。確定した取引だけにする",
#     "market_class": "銘柄の区分。fx、crypto_margin、crypto_spot", "config": "合算の設定",
#     "shrink_trades": "平均を0に近づける件数(kelly_shrink_trades)",
#     "paper_confirmed": "仮想の口座で市場が開いた60日の確認を通った場合はTrue"
#   },
#   "戻り値": {
#     "table": "market_class、paper_confirmed、edges、区分ごとのbins(件数、成績、tier)"
#   },
#   "エラー": {"ValueError": "知らない区分か、期待値÷費用とRの長さが違う"},
#   "補足": [
#     "標準偏差は件数-1で割る値です。下限が小さくなる側にします",
#     "下の区分と比べられるのは、すぐ下の区分の件数が50以上の場合だけです。",
#     "比べる場合は、件数が50以上の下の区分の全部より、平均が小さくないことを求めます",
#     "paper_pendingは、仮想の口座の確認だけが足りない8倍の候補の区分で、表示に使います",
#     "呼び出す側は選ぶ期間の取引だけを渡します。版から作る場合はselect_tiersを使います"
#   ]
# }
def leverage_tiers(
    rank: np.ndarray,
    r: np.ndarray,
    market_class: str,
    config: OrchestrationConfig,
    *,
    shrink_trades: int,
    paper_confirmed: bool = False,
) -> dict[str, Any]:
    if market_class not in TIERS:
        raise ValueError(f"銘柄の区分が不明です: {market_class}")
    rank = np.asarray(rank, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    if len(rank) != len(r):
        raise ValueError("期待値÷費用とRは同じ長さにします")
    known = np.isfinite(rank) & np.isfinite(r)
    rank, r = rank[known], r[known]
    edges = [float(edge) for edge in config.tier_edges]
    number = np.searchsorted(edges, rank, side="right")
    steps = TIERS[market_class]
    bins: list[dict[str, Any]] = []
    for index in range(len(edges) + 1):
        values = r[number == index]
        count = len(values)
        mean = shrunk = lower = None
        if count:
            mean = float(values.mean())
            shrunk = mean * count / (count + shrink_trades)
        if count > 1:
            lower = mean - config.tier_z * float(values.std(ddof=1)) / math.sqrt(count)
        reached = 0
        if count >= TIER_MIN_ROWS[1] and shrunk > 0:
            reached = 1
        if reached == 1 and count >= TIER_MIN_ROWS[2] and lower > 0:
            reached = 2
        # 件数の少ない区分の平均は偶然が大きいので、比べる材料にしない
        compared = [row["mean"] for row in bins if row["n"] >= TIER_MIN_ROWS[1]]
        comparable = bool(bins) and bins[-1]["n"] >= TIER_MIN_ROWS[1]
        if reached == 2 and count >= TIER_MIN_ROWS[4] and comparable and mean >= max(compared):
            reached = 4
        eight = reached == 4 and count >= TIER_MIN_ROWS[8] and 8 in steps
        if eight and paper_confirmed:
            reached = 8
        bins.append(
            {
                "n": count,
                "mean": mean,
                "shrunk_mean": shrunk,
                "lower": lower,
                "tier": max((step for step in steps if step <= reached), default=0),
                "paper_pending": eight and not paper_confirmed,
            }
        )
    return {
        "market_class": market_class,
        "paper_confirmed": paper_confirmed,
        "edges": edges,
        "bins": bins,
    }


# {
#   "責務": {"tier_of": "合図ごとの倍率を、段階の表から求める"},
#   "処理": ["期待値÷費用の区分の段階にする。値がない行は0にする"],
#   "引数": {"rank": "合図ごとの期待値の大きさ÷費用", "table": "leverage_tiersの段階の表"},
#   "戻り値": {"tier": "合図ごとの倍率(int8)。0は建てない"}
# }
def tier_of(rank: np.ndarray, table: Mapping[str, Any]) -> np.ndarray:
    rank = np.asarray(rank, dtype=np.float64)
    steps = np.array([row["tier"] for row in table["bins"]], dtype=np.int8)
    found = steps[np.searchsorted(table["edges"], rank, side="right")]
    return np.where(np.isfinite(rank), found, 0).astype(np.int8)


# {
#   "責務": {"select_tiers": "版の選ぶ期間の確定した取引だけから、段階の表を作る"},
#   "処理": [
#     "価格を、境目と版の最終確認の境目の早い方までに終わる足にする",
#     "期間内の合図の取引の結果を、版の条件で求める",
#     "版が建玉を1つずつ持つ場合に建てる取引を選ぶ",
#     "境目までに決済の足が終わった取引の、期待値÷費用とRで段階を決める"
#   ],
#   "引数": {
#     "item": "版と条件", "series": "版の入力の1分足",
#     "start_ms": "選ぶ期間の開始(含む)", "split_ms": "選ぶ期間の終わり(含まない)",
#     "config": "予測の設定", "cache": "取引の結果の使い回しの表。Noneは使わない"
#   },
#   "戻り値": {"table": "leverage_tiersの段階の表。仮想の口座の確認はなしにする"},
#   "エラー": {"ValueError": "取引先の手数料か、持ち越しの費用の設定がない"},
#   "補足": [
#     "条件の除く時間帯は除きません。選ぶ期間で成績の悪い時間を除くと、段階が高く出るためです",
#     "版ごとの成績なので、口座の金額の上限と日の損失の停止は掛けません"
#   ]
# }
def select_tiers(
    item: Chosen,
    series: Series,
    start_ms: int,
    split_ms: int,
    config: PredictConfig,
    *,
    cache: dict | None = None,
) -> dict[str, Any]:
    candidate = item.candidate
    end_ms = min(split_ms, candidate.holdout_ms)
    rows = _window(candidate, start_ms, end_ms)
    table = _table_for(candidate, item.options, _cut(series, end_ms), rows, config, cache)
    # 価格が途切れて終わった取引と、決済の足が境目より後に終わる取引は、確定していない
    settled = _one_at_a_time(candidate, table) & table.filled & (table.reason != "end")
    settled &= table.exit_ms + MINUTE_MS <= end_ms
    return leverage_tiers(
        table.rank[settled],
        table.pnl_unit[settled] / table.risk_unit[settled],
        _market_class(candidate.venue, candidate.venue_symbol),
        config.orchestration,
        shrink_trades=config.portfolio.kelly_shrink_trades,
    )


# {
#   "責務": {"_one_at_a_time": "版が建玉を1つずつ持つ場合に、建てる合図を選ぶ"},
#   "処理": [
#     "予測の時刻の順に、前に建てた合図の枠が返った後の合図を選ぶ",
#     "現物の売りは建てないので、選ばず枠も使わない"
#   ],
#   "引数": {"candidate": "版", "table": "予測の時刻の順の、合図ごとの結果"},
#   "戻り値": {"taken": "建てる合図はTrue"},
#   "補足": ["時間の重なる取引は独立でないので、全部を数えると段階が高く出ます"]
# }
def _one_at_a_time(candidate: Candidate, table: _Table) -> np.ndarray:
    taken = np.zeros(len(table.pred_ms), dtype=bool)
    free_ms = 0
    signals = zip(
        table.pred_ms.tolist(),
        table.release_ms.tolist(),
        table.direction.tolist(),
        strict=True,
    )
    for number, (pred_ms, release_ms, direction) in enumerate(signals):
        if pred_ms >= free_ms and not _spot_sell(candidate, direction):
            taken[number] = True
            free_ms = release_ms
    return taken


# {
#   "責務": {"_usable": "予測の時刻に分かる値で、建てる対象になる合図の行を選ぶ"},
#   "処理": [
#     "行の指定と向きがあり、損切りの幅と費用が正で、期待値があり、重みが正の行を選ぶ",
#     "利益確定を置くか利益を追いかける場合は、幅が正の行だけにする",
#     "建てない時間帯に約定の足が始まる行を除く"
#   ],
#   "引数": {
#     "signals": "合図", "plan": "1件の取引の条件", "rows": "使う行はTrue",
#     "rule": "版の取引日と全決済の規則"
#   },
#   "戻り値": {"usable": "行ごとの真偽"}
# }
def _usable(
    signals: Mapping[str, np.ndarray],
    plan: Plan,
    rows: np.ndarray,
    rule: SessionRule = FX_CRYPTO_RULE,
) -> np.ndarray:
    ts_ms = np.asarray(signals["ts_ms"], dtype=np.int64)
    direction = np.asarray(signals["direction"])
    stop = np.asarray(signals["stop_width"], dtype=np.float64)
    atr = np.asarray(signals["atr"], dtype=np.float64)
    cost = np.asarray(signals["cost"], dtype=np.float64)
    ev = np.asarray(signals["ev"], dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        usable = rows & (direction != 0) & (stop > 0) & (cost > 0) & np.isfinite(ev)
        usable &= _signal_weight(signals) > 0
        if plan.take_profit_atr > 0:
            usable &= plan.take_profit_atr * atr > 0
        if plan.trail_gap_atr > 0:
            usable &= atr > 0
    # 建てない時間帯は予測の時刻に分かる。約定の足の開始は予測の時刻の1分後
    return usable & ~np.asarray(rule.no_entry(ts_ms + MINUTE_MS))


# {
#   "責務": {"_find_bars": "指定の時刻に始まる足の位置を探す"},
#   "処理": ["時刻の順の位置を探し、同じ時刻の足があるか調べる"],
#   "引数": {"series": "1分足", "bar_ts": "足の開始の時刻"},
#   "戻り値": ["足の位置", "足があればTrue"]
# }
def _find_bars(series: Series, bar_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    position = np.searchsorted(series.ts_ms, bar_ts)
    inside = position < len(series.ts_ms)
    inside[inside] = series.ts_ms[position[inside]] == bar_ts[inside]
    return position, inside


# {
#   "責務": {"_trade_table": "版の合図を、指定の条件で1件ずつ建てて決済まで追う"},
#   "処理": [
#     "行の指定と向きがある合図のうち、予測の時刻に分かる値で建てられない合図を除く",
#     "合図の足が価格にない合図を除く",
#     "現物の売りの合図は、向きの対立の判定に使うために残し、約定させない",
#     "同じ価格、時間幅、条件、持ち越しの費用、合図の値の結果は、使い回しの表から使う",
#     "予想し直す決済は、同じ版の合図を使い、結果を版ごとに分けて残す",
#     "約定しない合図の枠を返す時刻は、予測の時刻+1分(指値は+有効な分)にする"
#   ],
#   "引数": {
#     "candidate": "版", "plan": "1件の取引の条件", "series": "入力の1分足(切った後)",
#     "rows": "使う行はTrue", "costs": "費用の条件", "cache": "使い回しの表。Noneは使わない",
#     "carry": "銘柄の持ち越しの費用の条件。1日後でなければNone"
#   },
#   "戻り値": {"table": "合図ごとの結果"}
# }
def _trade_table(
    candidate: Candidate,
    plan: Plan,
    series: Series,
    rows: np.ndarray,
    costs: Costs,
    cache: dict | None,
    *,
    carry: InstrumentCarry | None = None,
) -> _Table:
    signals = candidate.signals
    ts_ms = np.asarray(signals["ts_ms"], dtype=np.int64)
    direction = np.asarray(signals["direction"])
    stop = np.asarray(signals["stop_width"], dtype=np.float64)
    atr = np.asarray(signals["atr"], dtype=np.float64)
    cost = np.asarray(signals["cost"], dtype=np.float64)
    ev = np.asarray(signals["ev"], dtype=np.float64)
    index = np.flatnonzero(_usable(signals, plan, rows, candidate.rule))
    position, inside = _find_bars(series, ts_ms[index] - MINUTE_MS)
    index, position = index[inside], position[inside]

    scope = (
        candidate.venue,
        candidate.venue_symbol,
        len(series.ts_ms),
        int(series.ts_ms[-1]) if len(series.ts_ms) else None,
        candidate.horizon_min,
        plan,
        costs,
        carry,
        # 予想し直す決済は版の合図の全部で結果が変わるので、版をまたいで使い回さない
        candidate.version if plan.repredict else None,
    )
    memo = cache.setdefault(scope, {}) if cache is not None else {}
    # 1日後の版の決済の時刻は、取引先の市場の種類で変わる
    market = _market(candidate)
    reprediction = Reprediction(ts_ms, direction, ev) if plan.repredict else None
    count = len(index)
    parts_unit: list[tuple[tuple[int, float], ...]] = [()] * count
    filled = np.zeros(count, dtype=bool)
    entry_ms = np.zeros(count, dtype=np.int64)
    exit_ms = np.zeros(count, dtype=np.int64)
    values = np.full((count, 3), np.nan)
    reason = np.full(count, "", dtype="<U11")
    # 約定しない合図の枠を返すまでの時間
    wait_ms = MINUTE_MS + (plan.limit_minutes * MINUTE_MS if plan.entry == "limit" else 0)
    release = ts_ms[index] + wait_ms
    for number, (row, bar) in enumerate(zip(index.tolist(), position.tolist(), strict=True)):
        key = (int(ts_ms[row]), int(direction[row]), float(stop[row]), float(atr[row]))
        if _spot_sell(candidate, key[1]):
            continue
        if key not in memo:
            memo[key] = execute(
                series,
                bar,
                key[1],
                key[2],
                key[3],
                candidate.horizon_min,
                plan,
                costs,
                candidate.rule,
                market=market,
                carry=carry,
                reprediction=reprediction,
            )
        trade = memo[key]
        if trade is None:
            continue
        filled[number] = True
        entry_ms[number], exit_ms[number] = trade.entry_ms, trade.exit_ms
        values[number] = (trade.entry_price, trade.exit_price, trade.pnl_rate * trade.entry_price)
        reason[number] = trade.reason
        parts_unit[number] = tuple(
            (day, value * trade.entry_price) for day, value in trade.day_parts
        )
        release[number] = trade.exit_ms
    return _Table(
        pred_ms=ts_ms[index],
        direction=direction[index].astype(np.int8),
        rank=np.abs(ev[index]) / cost[index],
        risk_unit=stop[index] + cost[index],
        price=series.close[position].astype(np.float64),
        cost_ratio=cost[index] / series.close[position].astype(np.float64),
        hour=((ts_ms[index] // 3_600_000 + 9) % 24).astype(np.int8),
        filled=filled,
        entry_ms=entry_ms,
        exit_ms=exit_ms,
        entry_price=values[:, 0],
        exit_price=values[:, 1],
        pnl_unit=values[:, 2],
        release_ms=release,
        reason=reason,
        weight=_signal_weight(signals)[index],
        parts_unit=parts_unit,
        series=series,
        fee_rate=costs.fee_rate,
    )


# {
#   "責務": {"_table_for": "版の合図の取引の結果を、条件に従って求める"},
#   "処理": [
#     "条件の建てる時刻の行にする",
#     "条件の模擬の方式、版の費用、持ち越しの費用で、取引の結果を求める"
#   ],
#   "引数": {
#     "candidate": "版", "options": "条件", "series": "入力の1分足(切った後)",
#     "rows": "期間の行はTrue", "config": "設定", "cache": "使い回しの表。Noneは使わない"
#   },
#   "戻り値": {"table": "合図ごとの結果"},
#   "エラー": {"ValueError": "取引先の手数料か、持ち越しの費用の設定がない"}
# }
def _table_for(
    candidate: Candidate,
    options: Options,
    series: Series,
    rows: np.ndarray,
    config: PredictConfig,
    cache: dict | None,
) -> _Table:
    return _trade_table(
        candidate,
        _plan(options, config),
        series,
        _entry_rows(candidate, rows, options.day_entry),
        _costs(candidate, config),
        cache,
        carry=_carry(candidate, config),
    )


# {
#   "責務": {"_Rates": "円に直す値を、ある時刻に終わった足の終値で返す"},
#   "フィールド": {"prices": "価格の対応表", "ends": "値のキーごとの足の終わりの時刻と終値"}
# }
class _Rates:
    # {
    #   "責務": {"__init__": "価格の対応表を持つ"},
    #   "処理": ["表を残す"],
    #   "引数": {"prices": "価格の対応表"},
    #   "戻り値": []
    # }
    def __init__(self, prices: Mapping[str, Series]) -> None:
        self.prices = prices
        self.ends: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    # {
    #   "責務": {"at": "指定の時刻以前に終わった最新の足の、円の値を返す"},
    #   "処理": ["円は1", "他の通貨は、取引先で決まる通貨と円の組の足の終わりで探す"],
    #   "引数": {"currency": "通貨", "ts_ms": "時刻", "venue": "取引先"},
    #   "戻り値": {"rate": "円の値。足がなければNone"}
    # }
    def at(self, currency: str, ts_ms: int, venue: str) -> float | None:
        if currency == _HOME:
            return 1.0
        key = price_key(*_rate_pair(venue, currency))
        if key not in self.ends:
            series = self.prices.get(key)
            self.ends[key] = None if series is None else (series.ts_ms + MINUTE_MS, series.close)
        ends = self.ends[key]
        if ends is None:
            return None
        last = int(np.searchsorted(ends[0], ts_ms, side="right")) - 1
        return None if last < 0 else float(ends[1][last])


# {
#   "責務": {"_venue_order": "同じ時刻の合図を、同じ通貨は費用の小さい取引先が先になる順にする"},
#   "処理": [
#     "合図が1件以下なら、並べ替えずにそのまま返す",
#     "通貨と取引先ごとに、建てられる合図の費用の割合の最小を求める",
#     "同じ通貨の合図を、費用の割合、GMOコインを先、取引先の名前の順にする。同じ取引先は順位のまま",
#     "通貨どうしは、通貨の合図の一番高い順位(期待値÷費用)の順にする"
#   ],
#   "引数": {
#     "batch": "順位の順の(時刻, -順位, 版の番号, 行)", "items": "(版, 条件, 結果の表)の一覧",
#     "assets": "版の番号ごとの通貨の名前"
#   },
#   "戻り値": {"rows": "建てる順の合図"},
#   "補足": ["先の取引先で建てられない場合は、同じ通貨の次の取引先の合図を調べます"]
# }
def _venue_order(
    batch: Sequence[tuple[int, float, int, int]],
    items: Sequence[tuple[Candidate, Options, _Table]],
    assets: Sequence[str],
) -> list[tuple[int, float, int, int]]:
    # 版が1つの口座ではほとんどの時刻が1件で、順は変わらない
    if len(batch) < 2:
        return list(batch)
    costs: dict[tuple[str, str], float] = {}
    for _, _, number, i in batch:
        candidate, _, table = items[number]
        if _spot_sell(candidate, int(table.direction[i])):
            continue
        key = (assets[number], candidate.venue)
        # 計算の誤差の差で、取引先の順が変わらないように丸める
        ratio = float(f"{table.cost_ratio[i]:.{_COST_DIGITS}g}")
        costs[key] = min(costs.get(key, math.inf), ratio)

    # {
    #   "責務": {"venue_key": "合図の取引先の優先の順の値を返す"},
    #   "処理": ["費用の割合、GMOコインでないか、取引先の名前の組にする"],
    #   "引数": {"row": "合図"},
    #   "戻り値": {"key": "小さいほど先の値の組"}
    # }
    def venue_key(row: tuple[int, float, int, int]) -> tuple[float, bool, str]:
        venue = items[row[2]][0].venue
        cost = costs.get((assets[row[2]], venue), math.inf)
        return cost, not venue.startswith(_PREFERRED_VENUE), venue

    grouped: dict[str, list[tuple[int, float, int, int]]] = {}
    for row in batch:
        grouped.setdefault(assets[row[2]], []).append(row)
    ordered = [sorted(group, key=venue_key) for group in grouped.values()]
    # 取引先の順で並べ替えた後の先頭ではなく、通貨の一番順位の高い合図で、通貨の順を決める
    ordered.sort(key=lambda group: min(row[1:] for row in group))
    return [row for group in ordered for row in group]


# {
#   "責務": {"_unrealized": "持っている建玉の、今の取引日の評価損益を円で求める"},
#   "処理": [
#     "判定の時刻までに終わった最後の足の終値(中値)で評価する",
#     "取引日の区切りより前に建てた建玉は、区切りの値との差にする",
#     "区切りの値は、区切り以前に始まり、判定の時刻までに終わった最後の足の終値にする",
#     "この取引日に建てた建玉は、建値との差から建てた手数料を引く"
#   ],
#   "引数": {"holding": "建玉", "now_ms": "判定の時刻", "rates": "円に直す値"},
#   "戻り値": {"value": "円の損益。建てた後に終わった足がなければ0"}
# }
def _unrealized(holding: _Holding, now_ms: int, rates: _Rates) -> float:
    ts, close = holding.series.ts_ms, holding.series.close
    # 判定の時刻に始まる足の終値は後の値なので、1分前までに始まる足にする
    known_ms = now_ms - MINUTE_MS
    last = int(np.searchsorted(ts, known_ms, side="right")) - 1
    if last < 0 or ts[last] < holding.entry_ms:
        return 0.0
    start_ms = trading_day(now_ms) * _DAY_MS - TRADING_DAY_SHIFT_MS
    reference, fee = holding.entry_price, holding.fee_rate * holding.entry_price
    if holding.entry_ms < start_ms:
        # 建てた手数料は、建てた日の損益に入っている
        fee = 0.0
        mark = int(np.searchsorted(ts, min(start_ms, known_ms), side="right")) - 1
        if mark >= 0 and ts[mark] >= holding.entry_ms:
            reference = float(close[mark])
    rate = rates.at(holding.currency, now_ms, holding.venue)
    value = holding.direction * (float(close[last]) - reference) - fee
    return holding.units * value * (holding.rate if rate is None else rate)


# {
#   "責務": {"_run_account": "版ごとの合図の結果を、時刻の順に1つの口座で模擬する"},
#   "処理": [
#     "除く時間帯の合図を除き、全部の版の合図を時刻と期待値÷費用の順に並べる",
#     "時刻ごとに、その時刻までの枠の返却と、確定した損益の反映を先に行う",
#     "建玉の枠は、数え方がsymbolなら通貨ごと、horizonなら通貨と時間幅の組ごとに1つにする",
#     "同じ時刻に同じ枠で向きが反対の合図は、両方建てない",
#     "同じ時刻の同じ通貨は、費用の小さい取引先(同じならGMOコイン)の合図を先に調べる",
#     "現物の売りの合図は建てない",
#     "段階の口座は、合図の段階と過去データの模擬の上限(max_tier_backtest)の小さい方以下で、",
#     "区分で使える最大の段階を倍率にする。段階がない合図は建てず、理由tierを数える",
#     "日の損失は、その取引日の確定した損益と、持っている1日後の建玉の評価損益の合計にする",
#     "horizonでは、1回の損失の見込みは版の割合と、1回の上限から同じ通貨の建玉の分を",
#     "引いた残りの、小さい方にする。1銘柄の証拠金の上限からも同じ通貨の建玉の分を引く",
#     "使える予算から引くのは、確定した損と使用中の証拠金だけにする",
#     "建玉の枠、日の損失、取引額の上限を調べ、上限で決めた取引額に重み(1を超える分は使わない)",
#     "を掛けて、最小数量に切り下げて建てる"
#   ],
#   "引数": {
#     "items": "(版, 条件, 結果の表)の一覧", "rates": "円に直す値", "config": "設定",
#     "account": "口座の予算とレバレッジの決め方", "open_days": "市場が開いた取引日",
#     "position_mode": "建玉の数え方。symbolかhorizon"
#   },
#   "戻り値": {"result": "口座の模擬の結果"},
#   "補足": [
#     "短い時間幅の建玉の評価損益は、日の損失に数えません",
#     "1日後の取引の損益は、分けた取引日に反映します"
#   ]
# }
def _run_account(
    items: Sequence[tuple[Candidate, Options, _Table]],
    rates: _Rates,
    config: PredictConfig,
    account: _Account,
    open_days: Iterable[int],
    *,
    position_mode: str = "symbol",
    interval: bool = True,
) -> AccountResult:
    settings = config.portfolio
    budget = account.budget
    rows = []
    for number, (_, chosen, table) in enumerate(items):
        keep = ~np.isin(table.hour, chosen.excluded_hours) if chosen.excluded_hours else None
        index = np.flatnonzero(keep) if keep is not None else np.arange(len(table.pred_ms))
        rows.extend((int(table.pred_ms[i]), -float(table.rank[i]), number, i) for i in index)
    rows.sort()

    skipped: Counter = Counter()
    positions: list[dict[str, Any]] = []
    trades: list[Trade] = []
    versions: list[str] = []
    busy: set[tuple[str, int]] = set()
    group_margin: Counter = Counter()
    asset_margin: Counter = Counter()
    asset_risk: Counter = Counter()
    # 約定した建玉の(通貨, 向き)ごとの数
    sides_held: Counter = Counter()
    # 評価損益を数える建玉。キーは建てた順の番号
    holdings: dict[int, _Holding] = {}
    margin_used = risk_used = 0.0
    realized: Counter = Counter()
    releases: list[tuple[int, int, dict, float | None, int, tuple, int, tuple]] = []
    placed = filled_limits = unlotted = opposite = 0
    by_horizon = position_mode == "horizon"
    assets = [asset_of(candidate.venue, candidate.venue_symbol) for candidate, _, _ in items]
    # 建玉の枠。symbolは通貨ごと、horizonは通貨と時間幅の組ごと
    slots = [
        (asset, candidate.horizon_min if by_horizon else 0)
        for asset, (candidate, _, _) in zip(assets, items, strict=True)
    ]
    groups = [_group_of(candidate, settings.money_groups) for candidate, _, _ in items]
    lots = [_lot_size(candidate, config) for candidate, _, _ in items]
    markets = [
        _market_class(candidate.trade_venue, candidate.venue_symbol) for candidate, _, _ in items
    ]
    leverage = [account.leverage.get(market, 1.0) for market in markets]
    tier_limit = config.orchestration.max_tier_backtest
    if not account.paper_confirmed:
        # 設定の上限が8でも、確認のない口座は8倍を使わない
        tier_limit = min(tier_limit, _UNCONFIRMED_TIER)

    start = 0
    while start < len(rows):
        now = rows[start][0]
        stop = start
        while stop < len(rows) and rows[stop][0] == now:
            stop += 1
        # この時刻までに返す枠と、確定した損益を先に反映する
        while releases and releases[0][0] <= now:
            _, order, record, pnl, exit_ms, slot, direction, parts = heapq.heappop(releases)
            busy.discard(slot)
            holdings.pop(order, None)
            group_margin[record["group"]] -= record["margin"]
            asset_margin[record["asset"]] -= record["margin"]
            asset_risk[record["asset"]] -= record["risk"]
            margin_used -= record["margin"]
            risk_used -= record["risk"]
            if pnl is not None:
                sides_held[record["asset"], direction] -= 1
                for day, value in parts or ((trading_day(exit_ms), pnl),):
                    realized[day] += value
        batch = rows[start:stop]
        start = stop
        sides: dict[tuple[str, int], set[int]] = {}
        for _, _, number, i in batch:
            sides.setdefault(slots[number], set()).add(int(items[number][2].direction[i]))
        today = realized[trading_day(now)]
        # 使える予算は確定した損だけを引く。含み益で確定した損を打ち消して大きくしない
        realized_loss = max(0.0, -today)
        today += sum(_unrealized(holding, now, rates) for holding in holdings.values())
        day_loss = max(0.0, -today)
        for _, _, number, i in _venue_order(batch, items, assets):
            candidate, chosen, table = items[number]
            asset, slot = assets[number], slots[number]
            direction = int(table.direction[i])
            if len(sides[slot]) > 1:
                skipped["opposite"] += 1
                continue
            if _spot_sell(candidate, direction):
                skipped["spot_sell"] += 1
                continue
            lever = leverage[number]
            if account.tiered:
                # 表の値に関係なく、模擬の上限と、区分で使える段階を超えない
                top = min(int(table.tier[i]), tier_limit)
                lever = max((step for step in TIERS[markets[number]] if step <= top), default=0)
                if not lever:
                    skipped["tier"] += 1
                    continue
            if slot in busy:
                skipped["symbol_busy"] += 1
                continue
            if day_loss >= budget * settings.daily_loss_share * (1 - _TOLERANCE):
                skipped["daily_loss"] += 1
                continue
            currency = _currency_of(candidate)
            rate = rates.at(currency, now, candidate.venue)
            if rate is None or not rate > 0:
                skipped["no_rate"] += 1
                continue
            price, risk_unit = float(table.price[i]), float(table.risk_unit[i])
            # 1銘柄に複数の建玉を持つ数え方は、上限を同じ通貨の建玉の合計に掛ける
            held_margin = asset_margin[asset] if by_horizon else 0.0
            risk_cap = budget * chosen.risk_share
            if by_horizon:
                # 版の割合のままで、同じ通貨の合計は1回の上限までにする
                risk_cap = min(risk_cap, budget * settings.trade_risk_share - asset_risk[asset])
            # 取引額と証拠金は円。証拠金は取引額÷レバレッジ
            limits = {
                "risk": risk_cap * price / risk_unit,
                "symbol": (budget * settings.symbol_share - held_margin) * lever,
                "open_risk": (budget * settings.open_risk_share - risk_used) * price / risk_unit,
                "group": (budget * settings.group_share - group_margin[groups[number]]) * lever,
                "budget": (budget - realized_loss - margin_used) * lever,
            }
            sized_by = min(limits, key=lambda name: limits[name])
            amount = limits[sized_by]
            if amount <= budget * _MIN_AMOUNT_SHARE:
                skipped[sized_by] += 1
                continue
            # 重みは上限で決めた取引額に掛ける。上限を超えないよう、1を超える分は使わない
            size = min(float(table.weight[i]), 1.0)
            amount *= size
            if amount <= budget * _MIN_AMOUNT_SHARE:
                skipped["weight"] += 1
                continue
            units = amount / (price * rate)
            lot = lots[number]
            if lot is None:
                unlotted += 1
            else:
                units = math.floor(units / lot + _TOLERANCE) * lot
                if units < lot * (1 - _TOLERANCE):
                    skipped["lot"] += 1
                    continue
            amount = units * price * rate
            record = {
                "version": candidate.version,
                "symbol": candidate.venue_symbol,
                "asset": asset,
                "group": groups[number],
                "open_ms": now,
                "release_ms": int(table.release_ms[i]),
                "units": units,
                "amount": amount,
                "margin": amount / lever,
                "risk": units * risk_unit * rate,
                "sized_by": sized_by,
                "weight": size,
                "lot": lot,
                "filled": bool(table.filled[i]),
            }
            positions.append(record)
            busy.add(slot)
            group_margin[record["group"]] += record["margin"]
            asset_margin[asset] += record["margin"]
            asset_risk[asset] += record["risk"]
            margin_used += record["margin"]
            risk_used += record["risk"]
            if chosen.entry == "limit":
                placed += 1
                filled_limits += int(record["filled"])
            pnl = None
            parts: tuple = ()
            exit_ms = int(table.exit_ms[i])
            if record["filled"]:
                opposite += int(sides_held[asset, -direction] > 0)
                sides_held[asset, direction] += 1
                # 決済の時刻以前に終わった足の値で円に直す
                exit_rate = rates.at(currency, exit_ms, candidate.venue)
                yen = units * (rate if exit_rate is None else exit_rate)
                pnl = yen * float(table.pnl_unit[i])
                # 日に分けた損益も同じ円の値にして、合計を取引の損益と同じにする
                parts = tuple((day, yen * value) for day, value in table.parts_unit[i])
                record["pnl"] = pnl
                trades.append(
                    Trade(
                        int(table.entry_ms[i]),
                        exit_ms,
                        direction,
                        float(table.entry_price[i]),
                        float(table.exit_price[i]),
                        pnl,
                        str(table.reason[i]),
                        parts,
                        size,
                    )
                )
                versions.append(candidate.version)
                if is_day_horizon(candidate.horizon_min):
                    holdings[len(positions)] = _Holding(
                        int(table.entry_ms[i]),
                        direction,
                        float(table.entry_price[i]),
                        units,
                        candidate.venue,
                        currency,
                        rate,
                        table.fee_rate,
                        table.series,
                    )
            release = (record["release_ms"], len(positions), record, pnl, exit_ms)
            heapq.heappush(releases, (*release, slot, direction, parts))
    # 時刻の順に並べ直す(決済の順は建てた順と違う)
    order = sorted(range(len(trades)), key=lambda k: (trades[k].exit_ms, k))
    trades = [trades[k] for k in order]
    versions = [versions[k] for k in order]
    daily = daily_performance(trades, trading_day, open_days, interval=interval)
    return AccountResult(
        trades, versions, positions, daily, placed, filled_limits, skipped, unlotted, opposite
    )


# {
#   "責務": {"_open_days": "版の行の数から、市場が開いた取引日を求める"},
#   "処理": ["指定の行を取引日ごとに数え、学習と同じ長さ以上の日を選ぶ"],
#   "引数": {"candidate": "版", "rows": "数える行はTrue"},
#   "戻り値": {"days": "取引日の番号の集合"}
# }
def _open_days(candidate: Candidate, rows: np.ndarray) -> set[int]:
    times = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)[rows]
    counts = Counter(trading_day(value) for value in times.tolist())
    rule = candidate.rule
    minimum = evaluate._OPEN_DAY_MIN if rule.exchange is None else rule.open_day_min
    return {day for day, count in counts.items() if count * candidate.step_min >= minimum}


# {
#   "責務": {"_window": "版の合図のうち、期間内の行を選ぶ"},
#   "処理": ["予測の時刻が開始以後、終了より前の行をTrueにする"],
#   "引数": {"candidate": "版", "start_ms": "開始(含む)", "end_ms": "終了(含まない)"},
#   "戻り値": {"rows": "行ごとの真偽"}
# }
def _window(candidate: Candidate, start_ms: int, end_ms: int) -> np.ndarray:
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    return (ts_ms >= start_ms) & (ts_ms < end_ms)


# {
#   "責務": {"_account": "判定か研究の口座の予算とレバレッジを作る"},
#   "処理": ["研究なら研究の予算と区分ごとのレバレッジ、判定なら基準予算と1倍"],
#   "引数": {"config": "設定", "research": "研究の口座ならTrue"},
#   "戻り値": {"account": "口座"}
# }
def _account(config: PredictConfig, research: bool) -> _Account:
    settings = config.portfolio
    if research:
        return _Account(settings.research_budget_yen, dict(settings.research_leverage))
    return _Account(settings.budget_yen)


# {
#   "責務": {"simulate_account": "選んだ版の合図を、期間内で1つの口座で模擬する"},
#   "処理": [
#     "版ごとに、入力の価格を期間の終わりと最終確認の境目で切る",
#     "期間内の合図の取引の結果を求める。1日後の版は条件の建てる時刻の合図だけにする",
#     "開いた日が指定されなければ、選んだ版の行から求める",
#     "指定があれば、取引の結果を作れない版は理由を残して外す",
#     "段階の口座は、版の段階の表で合図ごとの倍率を決める",
#     "1つの口座で模擬する"
#   ],
#   "引数": {
#     "chosen": "版と条件の一覧",
#     "prices": "price_keyと1分足の対応。円以外の通貨は_rate_pairの対円の足",
#     "start_ms": "合図の予測の時刻の開始(含む)",
#     "end_ms": "終了(含まない)。これ以後の価格は使わない",
#     "config": "設定", "open_days": "市場が開いた取引日", "cache": "取引の結果の使い回しの表",
#     "research": "研究の口座ならTrue",
#     "failed": "失敗した版と理由を足す一覧。Noneは例外をそのまま起こす",
#     "position_mode": "建玉の数え方。symbolかhorizon",
#     "tiered": "Trueなら段階の口座。判定の口座の予算で、版の段階の表の倍率を使う"
#   },
#   "戻り値": {"result": "口座の模擬の結果"},
#   "副作用": {"failed": "失敗した版を書き足す"},
#   "エラー": {
#     "KeyError": "版の入力の価格がない",
#     "ValueError": "手数料の設定がない、数え方が不明、段階の口座で表がないか研究の指定がある"
#   }
# }
def simulate_account(
    chosen: Sequence[Chosen],
    prices: Mapping[str, Series],
    start_ms: int,
    end_ms: int,
    config: PredictConfig,
    *,
    open_days: Iterable[int] | None = None,
    cache: dict | None = None,
    research: bool = False,
    failed: list[tuple[Candidate, str]] | None = None,
    position_mode: str = "symbol",
    tiered: bool = False,
) -> AccountResult:
    if position_mode not in POSITION_MODES:
        raise ValueError(f"建玉の数え方が不明です: {position_mode}")
    if tiered and research:
        raise ValueError("段階の口座は判定の口座の予算を使うので、研究の指定はできません")
    if tiered and any(item.tiers is None for item in chosen):
        raise ValueError("段階の口座には、全部の版の段階の表が必要です")
    items = []
    days: set[int] = set()
    for item in chosen:
        candidate = item.candidate
        try:
            series = _cut(
                prices[price_key(candidate.venue, candidate.venue_symbol)],
                min(end_ms, candidate.holdout_ms),
            )
            rows = _window(candidate, start_ms, end_ms)
            table = _table_for(candidate, item.options, series, rows, config, cache)
            if tiered:
                table = replace(table, tier=tier_of(table.rank, item.tiers))
        except Exception as error:
            if failed is None:
                raise
            failed.append((candidate, _reason(error)))
            continue
        items.append((candidate, item.options, table))
        days |= _open_days(candidate, rows)
    rates = _Rates({key: _cut(series, end_ms) for key, series in prices.items()})
    days = days if open_days is None else set(open_days)
    account = replace(_account(config, research), tiered=tiered)
    return _run_account(items, rates, config, account, days, position_mode=position_mode)


# 条件(約定・決済・取引額)の選択に使う指標の列。全て大きいほど良い向き
_VARIANT_COLUMNS = ("mean_bp", "win_low", "sharpe", "sortino", "neg_cvar_bp", "neg_dd_bp")


# {
#   "責務": {"_variant_metrics": "1つの条件の模擬の日ごとの損益から、選択用の複数指標を求める"},
#   "処理": ["日ごとの損益(円)を criteria.pnl_metrics に渡す。単位は円だが、列の名前はmean_bp等のまま比べるだけに使う"],
#   "引数": {"daily": "daily_performanceの結果"},
#   "戻り値": {"metrics": "指標の辞書。日がなければ空の指標"}
# }
def _variant_metrics(daily: Mapping[str, Any]) -> dict[str, Any]:
    return criteria.pnl_metrics([value for _, value in daily["daily"]])


# {
#   "責務": {"choose_options": "版の約定、決済、除く時間帯、取引額を選ぶ期間だけで決める"},
#   "処理": [
#     "約定2通り、決済の方式と幅の全部を、1つの版だけの口座で模擬する",
#     "日ごとの損益から、平均・日勝率の下限・日シャープ・ソルティノ・CVaR・最大DDを求める(平均の区間は求めない)",
#     "1日後の版は、日の初めだけに建てる指定と、全部の時刻に建てる指定の両方を試す",
#     "比べる時の取引額は、1回の上限の割合で求める",
#     "平均が正の条件の中から、パレート前線とBorda順位の集約(criteria.select_multi)で選ぶ。同じなら先の条件(日の初め、成行、持ち切り)",
#     "その条件の取引を時ごとに集め、件数が下限以上で平均がマイナスの時を除く",
#     "残った取引のRから、ケリー基準で1回の損失の見込みの割合を決める"
#   ],
#   "引数": {
#     "candidate": "版", "series": "入力の1分足。選ぶ期間の終わりで切ったもの",
#     "select_mask": "選ぶ期間の行はTrue", "config": "設定",
#     "prices": "円に直す値の価格の対応表", "cache": "取引の結果の使い回しの表"
#   },
#   "戻り値": {"options": "決めた条件"}
# }
def choose_options(
    candidate: Candidate,
    series: Series,
    select_mask: np.ndarray,
    config: PredictConfig,
    *,
    prices: Mapping[str, Series] | None = None,
    cache: dict | None = None,
) -> Options:
    settings = config.portfolio
    rates = _Rates(prices or {})
    days = _open_days(candidate, select_mask)
    variants: list[tuple[Options, _Table]] = []
    rows: list[dict[str, Any]] = []
    for trial in _variants(candidate, config):
        table = _table_for(candidate, trial, series, select_mask, config, cache)
        result = _run_account(
            [(candidate, trial, table)],
            rates,
            config,
            _account(config, False),
            days,
            interval=False,
        )
        variants.append((trial, table))
        rows.append(_variant_metrics(result.daily))
    # 1日の平均だけでなく、複数の指標(パレート前線→順位の集約)で条件を選ぶ。平均が正の条件を優先する
    matrix = criteria.to_matrix(rows, _VARIANT_COLUMNS)
    keep = [row.get("mean_bp") is not None and row["mean_bp"] > 0 for row in rows]
    trial, table = variants[criteria.select_multi(matrix, keep if any(keep) else None)[0]]
    filled = table.filled
    rate = table.pnl_unit[filled] / table.entry_price[filled]
    hours = table.hour[filled]
    excluded = tuple(
        int(hour)
        for hour in np.unique(hours)
        if (hours == hour).sum() >= settings.hour_min_trades and rate[hours == hour].mean() < 0
    )
    kept = filled & ~np.isin(table.hour, excluded)
    stats = kelly_share(table.pnl_unit[kept] / table.risk_unit[kept], config)
    return replace(
        trial,
        excluded_hours=excluded,
        risk_share=stats["risk_share"],
        r_count=stats["n"],
        r_mean=stats["mean"],
        r_var=stats["var"],
    )


# {
#   "責務": {"periods": "全候補の検証の期間の和から、選ぶ期間と確かめる期間の境目を決める"},
#   "処理": [
#     "版ごとの最初と最後の合図の時刻の区間を重ねてまとめる",
#     "まとめた区間の長さの、前から割合の時刻を境目にする"
#   ],
#   "引数": {"found": "候補", "share": "選ぶ期間の割合"},
#   "戻り値": ["開始(含む)", "境目", "終了(含まない)"],
#   "エラー": {"ValueError": "合図がない"}
# }
def periods(found: Sequence[Candidate], share: float) -> tuple[int, int, int]:
    spans = sorted(
        (int(item.signals["ts_ms"].min()), int(item.signals["ts_ms"].max()) + 1)
        for item in found
        if len(item.signals["ts_ms"])
    )
    if not spans:
        raise ValueError("合図がありません")
    merged: list[list[int]] = []
    for low, high in spans:
        if merged and low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    total = sum(high - low for low, high in merged)
    left = share * total
    split = merged[-1][1]
    for low, high in merged:
        if left <= high - low:
            split = low + math.ceil(left)
            break
        left -= high - low
    return merged[0][0], int(split), merged[-1][1]


# {
#   "責務": {"objective": "組み合わせの日ごとの成績を、比べられる値の組にする"},
#   "処理": [
#     "勝ちの日の割合(基準で頭打ち)、最悪の日が上限以内か、1日の平均、負けた日の平均の順にする"
#   ],
#   "引数": {"daily": "daily_performanceの結果", "config": "設定"},
#   "戻り値": {"key": "大きいほど良い値の組"}
# }
def objective(daily: Mapping[str, Any], config: PredictConfig) -> tuple:
    ratio = daily["win_day_ratio"]
    if ratio is None:
        return (-math.inf,)
    settings = config.portfolio
    worst = daily["worst"]
    losses = [value for _, value in daily["daily"] if value < 0]
    return (
        min(ratio, config.adopt_win_day_ratio),
        worst is None or worst >= -settings.budget_yen * settings.daily_loss_share,
        daily["mean"],
        float(np.mean(losses)) if losses else 0.0,
    )


# {
#   "責務": {"_voter": "版の合図の向きを多数決の向きにした、比較の基準の版を作る"},
#   "処理": [
#     "向きをvoteに置き換え、重みは全部1にする",
#     "期待値は0にして、模型の期待値で多数決の合図が除かれないようにする"
#   ],
#   "引数": {"candidate": "版"},
#   "戻り値": {"voter": "多数決の版。時刻、費用、損切りの幅、ATRは元の版と同じ"}
# }
def _voter(candidate: Candidate) -> Candidate:
    vote = candidate.signals["vote"]
    # 比較の基準は、重み付けを使わない(重み1)
    changes = {"direction": vote, "ev": np.zeros(len(vote)), "weight": np.ones(len(vote))}
    return replace(candidate, signals=candidate.signals | changes)


# {
#   "責務": {"_assess": "1つの版を、選ぶ期間だけで判定し、候補なら条件を決める"},
#   "処理": [
#     "価格を境目と最終確認の境目で切る",
#     "成行の決まった方式で、版の向きと多数決の向きを模擬する",
#     "平均損益がプラスで、損益の合計が多数決より大きければ、条件を決める",
#     "取引額が0でなければ、候補にする"
#   ],
#   "引数": {
#     "candidate": "版", "prices": "価格の対応表", "cut_prices": "境目で切った価格の対応表",
#     "start_ms": "選ぶ期間の開始", "split_ms": "境目", "config": "設定",
#     "cache": "取引の結果の使い回しの表"
#   },
#   "戻り値": [
#     "候補の行",
#     "候補の場合は(版, 条件, 結果の表, 開いた日, 行)。候補でなければNone",
#     "試した条件の数"
#   ]
# }
def _assess(
    candidate: Candidate,
    prices: Mapping[str, Series],
    cut_prices: Mapping[str, Series],
    start_ms: int,
    split_ms: int,
    config: PredictConfig,
    cache: dict,
) -> tuple[dict[str, Any], tuple | None, int]:
    settings = config.portfolio
    rates = _Rates(cut_prices)
    judge = _account(config, False)
    fixed = Options("market", 0.0, (), settings.trade_risk_share)
    series = _cut(
        prices[price_key(candidate.venue, candidate.venue_symbol)],
        min(split_ms, candidate.holdout_ms),
    )
    mask = _window(candidate, start_ms, split_ms)
    days = _open_days(candidate, mask)
    table = _table_for(candidate, fixed, series, mask, config, cache)
    base = _run_account([(candidate, fixed, table)], rates, config, judge, days)
    tried = 1
    # 多数決も、同じ価格、費用、取引額の割合で、選ぶ期間の合図だけを模擬する
    voter = _voter(candidate)
    table = _table_for(voter, fixed, series, mask, config, cache)
    vote = _run_account([(voter, fixed, table)], rates, config, judge, days)
    pnl = [trade.pnl_rate for trade in base.trades]
    total = float(sum(pnl))
    vote_total = float(sum(trade.pnl_rate for trade in vote.trades))
    mean = base.daily["mean"]
    spread = _variant_metrics(base.daily)
    row = _venue_row(candidate) | {
        "status": "ok",
        "select_trades": len(pnl),
        "mean_trade_yen": float(np.mean(pnl)) if pnl else None,
        "std_trade_yen": float(np.std(pnl, ddof=1)) if len(pnl) > 1 else None,
        "daily_mean": mean,
        "win_low": spread.get("win_low"),
        "daily_sharpe": spread.get("sharpe"),
        "daily_sortino": spread.get("sortino"),
        "neg_cvar": spread.get("neg_cvar_bp"),
        "neg_dd": spread.get("neg_dd_bp"),
        "positive": mean is not None and mean > 0,
        "total_yen": total,
        "vote_trades": len(vote.trades),
        "vote_total_yen": vote_total,
        "beats_baseline": total > vote_total,
        "eligible": False,
        "chosen": False,
    }
    if not (row["positive"] and row["beats_baseline"]):
        return row, None, tried
    chosen = choose_options(candidate, series, mask, config, prices=cut_prices, cache=cache)
    tried += len(_variants(candidate, config))
    row |= {"risk_share": chosen.risk_share, "r_count": chosen.r_count}
    row |= {"r_mean": chosen.r_mean, "r_var": chosen.r_var}
    if not chosen.risk_share > 0:
        return row, None, tried
    row["eligible"] = True
    kept = _table_for(candidate, chosen, series, mask, config, cache)
    return row, (candidate, chosen, kept, days, row), tried


# {
#   "責務": {"_drop_version_memos": "使い回しの表から、版ごとの結果を捨てる"},
#   "処理": ["キーの最後に版の名前がある(予想し直して決済する)結果を消す"],
#   "引数": {"cache": "取引の結果の使い回しの表"},
#   "戻り値": [],
#   "副作用": {"cache": "版ごとの結果を消す"},
#   "補足": ["他の版は使えない結果なので、版の数だけメモリが増えないようにします"]
# }
def _drop_version_memos(cache: dict) -> None:
    for scope in [key for key in cache if key[-1] is not None]:
        del cache[scope]


# {
#   "責務": {"_chosen_memos": "使い回しの表から、決めた条件の取引の結果だけを取り出す"},
#   "処理": [
#     "条件の模擬の方式と、予想し直して決済する場合の版の名前を集める",
#     "キーの模擬の方式と版の名前が合う結果を残す"
#   ],
#   "引数": {"cache": "取引の結果の使い回しの表", "chosen": "版と条件", "config": "設定"},
#   "戻り値": {"kept": "残した結果の使い回しの表。中の表は元と同じもの"},
#   "補足": ["試しただけの条件の結果を持ち続けず、メモリを抑えます"]
# }
def _chosen_memos(cache: Mapping, chosen: Sequence[Chosen], config: PredictConfig) -> dict:
    wanted = set()
    for item in chosen:
        plan = _plan(item.options, config)
        wanted.add((plan, item.candidate.version if plan.repredict else None))
    # キーの6番目は模擬の方式、最後は予想し直して決済する版の名前
    return {scope: memo for scope, memo in cache.items() if (scope[5], scope[-1]) in wanted}


# {
#   "責務": {"_rank_eligible": "条件を満たした版を、複数の指標で良い順に並べる"},
#   "処理": [
#     "版ごとに選ぶ期間の1版だけの日ごとの損益を表から求め、criteria.pnl_metrics の指標を作る",
#     "criteria.select_multi(パレート前線→Borda順位)で並べる。同点は版の名前の順"
#   ],
#   "引数": {"eligible": "(版, 条件, 表, 開いた日, 行)の並び", "config": "設定"},
#   "戻り値": {"ranked": "良い順の並び"}
# }
def _rank_eligible(eligible: list[tuple], config: PredictConfig) -> list[tuple]:
    items = sorted(eligible, key=lambda item: item[0].version)
    rows = [
        {
            "mean_bp": item[4]["daily_mean"],
            "win_low": item[4].get("win_low"),
            "sharpe": item[4].get("daily_sharpe"),
            "sortino": item[4].get("daily_sortino"),
            "neg_cvar_bp": item[4].get("neg_cvar"),
            "neg_dd_bp": item[4].get("neg_dd"),
        }
        for item in items
    ]
    matrix = criteria.to_matrix(rows, _VARIANT_COLUMNS)
    return [items[k] for k in criteria.select_multi(matrix)]


# {
#   "責務": {"select": "選ぶ期間だけで、版の条件を決め、組み合わせを1つずつ足して選ぶ"},
#   "処理": [
#     "全候補の検証の期間の和を、選ぶ期間と確かめる期間に分ける",
#     "版ごとに価格を境目で切り、版の向きと多数決の向きを模擬して、候補の条件を調べる",
#     "条件を満たす版の、約定、決済、時間帯、取引額を決める。取引額が0の版は除く",
#     "版の判定で失敗した版は、理由を残して外す",
#     "版ごとにしか使えない使い回しの結果は、版の判定の後に捨てる",
#     "候補が上限より多ければ、複数指標の集約(_rank_eligible)の良い順に、上限の数にする",
#     "候補から、目的(objective)が今より良くなる版のうち、複数指標(日勝率・最悪の日・平均・シャープ・ソルティノ・CVaR・最大DD)の集約で最も良い版を1つずつ足し、良くなる版がないか上限の数になれば止める",
#     "組み合わせの模擬は、設定の建玉の数え方にする"
#   ],
#   "引数": {
#     "found": "候補", "prices": "価格の対応表", "config": "設定",
#     "progress": "進み具合の文を受け取る関数。Noneは知らせない"
#   },
#   "戻り値": {
#     "result": "chosen、candidates、各期間の時刻、select、select_result、tried、open_days"
#   },
#   "補足": ["市場が開いた日は、上限で外した版も含む、条件を満たした全部の版の行から求めます"]
# }
def select(
    found: Sequence[Candidate],
    prices: Mapping[str, Series],
    config: PredictConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    settings = config.portfolio
    report = progress or (lambda _: None)
    start_ms, split_ms, end_ms = periods(found, settings.select_share)
    # 円に直す値も、境目より前に始まる足だけにする
    cut_prices = {key: _cut(series, split_ms) for key, series in prices.items()}
    rates = _Rates(cut_prices)
    judge = _account(config, False)
    rows, eligible = [], []
    tried = 0
    cache: dict = {}
    scope = None
    # 同じ価格と時間幅の版を続けて調べ、使い回しの表は組が変わったら空ける
    ordered = sorted(
        found, key=lambda item: (item.venue, item.venue_symbol, item.horizon_min, item.version)
    )
    for number, candidate in enumerate(ordered, 1):
        report(f"候補の判定: {number}/{len(ordered)} {candidate.version}")
        if (candidate.venue, candidate.venue_symbol, candidate.horizon_min) != scope:
            scope = (candidate.venue, candidate.venue_symbol, candidate.horizon_min)
            cache = {}
        try:
            row, item, count = _assess(
                candidate, prices, cut_prices, start_ms, split_ms, config, cache
            )
        except Exception as error:
            reason = {"status": "rejected", "reason": _reason(error)}
            rows.append(_venue_row(candidate) | reason)
            continue
        finally:
            _drop_version_memos(cache)
        tried += count
        rows.append(row)
        if item is not None:
            eligible.append(item)
    cache.clear()

    open_days = set().union(*(item[3] for item in eligible)) if eligible else set()
    # 順位は選ぶ期間の値だけで決める。同じ値は版の名前の順
    # 上限で切る順位も、平均だけでなく複数の指標(日勝率の下限・シャープ・ソルティノ・CVaR・最大DD)の集約で決める
    ranked = _rank_eligible(eligible, config)
    for item in ranked[settings.max_candidates :]:
        item[4]["reason"] = OVER_MAX_CANDIDATES
    current: list[tuple[Candidate, Options, _Table]] = []
    mode = settings.position_mode
    result = _run_account(current, rates, config, judge, open_days, position_mode=mode)
    best_key = objective(result.daily, config)
    remaining = [item[:3] for item in eligible if "reason" not in item[4]]
    while remaining and len(current) < settings.max_selected:
        report(f"組み合わせの追加: {len(current) + 1}版目を候補{len(remaining)}版から選択")
        trials = []
        for item in remaining:
            trial = _run_account(
                [*current, item], rates, config, judge, open_days, position_mode=mode
            )
            tried += 1
            trials.append((objective(trial.daily, config), trial))
        # 今の組み合わせより目的が良くなる追加だけを残し、複数の指標の集約で1つを選ぶ
        better = [number for number, (key, _) in enumerate(trials) if key > best_key]
        if not better:
            break
        scored = [
            {"win_capped": trials[n][0][0], "worst_ok": float(trials[n][0][1])}
            | _variant_metrics(trials[n][1].daily)
            for n in better
        ]
        matrix = criteria.to_matrix(scored, ("win_capped", "worst_ok", *_VARIANT_COLUMNS))
        number = better[criteria.select_multi(matrix)[0]]
        key, trial = trials[number]
        best_key, result = key, trial
        current.append(remaining.pop(number))
    names = {candidate.version for candidate, _, _ in current}
    for row in rows:
        row["chosen"] = row["version"] in names
    return {
        "chosen": [Chosen(candidate, chosen) for candidate, chosen, _ in current],
        "candidates": rows,
        "start_ms": start_ms,
        "split_ms": split_ms,
        "end_ms": end_ms,
        "select": summary(result, config),
        "select_result": result,
        "tried": tried,
        "open_days": open_days,
    }


# {
#   "責務": {"confirm_criteria": "確かめる期間の成績が、全体の基準を満たすか調べる"},
#   "処理": [
#     "勝ちの日の割合が基準以上か調べる",
#     "1日の平均損益の90%の区間の下限が0より大きいか調べる",
#     "最悪の日の損失が日の損失の上限以内か調べる"
#   ],
#   "引数": {"daily": "daily_performanceの結果", "config": "設定"},
#   "戻り値": {"criteria": "win_days、interval_low_positive、worst_within_limit、adopted"},
#   "補足": ["値がNoneの条件は満たさないとみなします"]
# }
def confirm_criteria(daily: Mapping[str, Any], config: PredictConfig) -> dict[str, bool]:
    settings = config.portfolio
    ratio, interval, worst = daily["win_day_ratio"], daily["interval"], daily["worst"]
    limit = -settings.budget_yen * settings.daily_loss_share
    criteria = {
        "win_days": ratio is not None and bool(ratio >= config.adopt_win_day_ratio),
        "interval_low_positive": interval is not None and bool(interval[0] > 0),
        "worst_within_limit": worst is not None and bool(worst >= limit),
    }
    return criteria | {"adopted": all(criteria.values())}


# {
#   "責務": {"summary": "口座の結果を、記録する成績にまとめる"},
#   "処理": [
#     "日ごとの成績に、負けた日と勝った日の平均、取引数を加える",
#     "取引ごとの平均e、ぶれs、1日の取引数N、勝ちの日の割合の下限に必要なNの目安を求める",
#     "指値の約定の割合、取引額を決めた上限の件数、建てなかった理由、版ごとの寄与を加える"
#   ],
#   "引数": {"result": "口座の結果", "config": "設定"},
#   "戻り値": {"summary": "記録する成績"}
# }
def summary(result: AccountResult, config: PredictConfig) -> dict[str, Any]:
    daily = result.daily
    values = [value for _, value in daily["daily"]]
    losses = [value for value in values if value < 0]
    wins = [value for value in values if value > 0]
    pnl = np.array([trade.pnl_rate for trade in result.trades], dtype=np.float64)
    e = float(pnl.mean()) if len(pnl) else None
    s = float(pnl.std(ddof=1)) if len(pnl) > 1 else None
    per_day = len(pnl) / daily["days"] if daily["days"] else None
    z = win_day_z(config.adopt_win_day_ratio)
    needed = None
    if z is not None and e is not None and e > 0 and s is not None:
        needed = (z * s / e) ** 2
    sized = Counter(position["sized_by"] for position in result.positions)
    contribution: dict[str, dict[str, float]] = {}
    for trade, version in zip(result.trades, result.versions, strict=True):
        entry = contribution.setdefault(version, {"trades": 0, "pnl_yen": 0.0})
        entry["trades"] += 1
        entry["pnl_yen"] += trade.pnl_rate
    return daily | {
        "mean_loss_day": float(np.mean(losses)) if losses else None,
        "mean_win_day": float(np.mean(wins)) if wins else None,
        "trades": len(pnl),
        "e": e,
        "s": s,
        "trades_per_day": per_day,
        "needed_trades_per_day": needed,
        "placed_limits": result.placed_limits,
        "filled_limits": result.filled_limits,
        "limit_fill_ratio": (
            result.filled_limits / result.placed_limits if result.placed_limits else None
        ),
        "sized_by": {
            "risk": sized.get("risk", 0),
            "limits": sum(count for name, count in sized.items() if name != "risk"),
            "detail": dict(sized),
        },
        "skipped": dict(result.skipped),
        "unlotted": result.unlotted,
        "contribution": contribution,
    }


# {
#   "責務": {"_no_spread": "円に直すだけの足の、仮定のスプレッドを返す"},
#   "処理": ["終値だけを使うので0を返す"],
#   "引数": {"ts_ms": "UTCのミリ秒"},
#   "戻り値": {"spread": "0"}
# }
def _no_spread(ts_ms: int) -> float:
    return 0.0


# {
#   "責務": {"_split_spread": "選ぶ期間の終わりより前の気配で、仮定のスプレッドの関数を作る"},
#   "処理": [
#     "仮定の値が初めて必要になった時に、境目より前の気配から時ごとの表を作る",
#     "24時間分がそろわなければ版の表を使い、キーを記録する"
#   ],
#   "引数": {
#     "store": "気配の保存先", "venue": "取引先", "symbol": "取引先の銘柄",
#     "split_ms": "選ぶ期間の終わり", "version_table": "版に保存した表。ない場合はNone",
#     "fallbacks": "版の表を使ったキーを足す集合。Noneは記録しない"
#   },
#   "戻り値": {"spread_at": "UTCのミリ秒から仮定のスプレッドを返す関数"},
#   "副作用": {"fallbacks": "版の表を使う場合にキーを足す"},
#   "エラー": {"ValueError": "返す関数は、使う表にない時を指定すると失敗する"}
# }
def _split_spread(
    store: Store,
    venue: str,
    symbol: str,
    split_ms: int,
    version_table: Mapping | None,
    fallbacks: set[str] | None,
) -> Callable[[int], float]:
    key = price_key(venue, symbol)
    made: list[Callable[[int], float]] = []

    # {
    #   "責務": {"spread_at": "指定の時刻の仮定のスプレッドを返す"},
    #   "処理": ["初回に表を選び、以後は同じ表を使う"],
    #   "引数": {"ts_ms": "UTCのミリ秒"},
    #   "戻り値": {"spread": "仮定のスプレッド"},
    #   "エラー": {"ValueError": "表にない時"}
    # }
    def spread_at(ts_ms: int) -> float:
        if not made:
            table = _quote_table(store, venue, symbol, split_ms)
            if len(table) < 24:
                # 気配の記録を始めたばかりの場合。版の表は確かめる期間の気配を含み得る
                table = version_table or {}
                if fallbacks is not None:
                    fallbacks.add(key)
            made.append(spread_from_table(table, key))
        return made[0](ts_ms)

    return spread_at


# {
#   "責務": {"load_prices": "候補の入力の取得元と銘柄の1分足と、円に直す値の足を読み込む"},
#   "処理": [
#     "入力の取得元と銘柄ごとに、合図の最初から、その銘柄を使う版の最終確認の境目の最大まで読む",
#     "入力の足の読み始めは、指定の日数だけ最初の合図より前へずらす。円に直す値の足は変えない",
#     "円以外の通貨の価格の銘柄は、対円の足を読む(FXはgmo_fx、暗号資産は同じ取引先)",
#     "版の入力にも使う対円の足は、両方の期間を合わせて1回だけ読む",
#     "買値と売値の足を優先し、約定の足だけの取得元は境目より前の気配の表で気配を作る",
#     "足の種類の選び方は、前へ延ばした期間を除く、合図の期間の足の有無で決める",
#     "読み込みに失敗した銘柄は、理由を残して続ける"
#   ],
#   "引数": {
#     "store": "価格の保存先", "found": "候補", "config": "設定",
#     "split_ms": "選ぶ期間の終わり。Noneは候補から求める",
#     "failures": "キーと失敗の理由を足す対応。Noneは例外をそのまま起こす",
#     "fallbacks": "仮定のスプレッドに版の表を使ったキーを足す集合",
#     "progress": "進み具合の文を受け取る関数。Noneは知らせない",
#     "history_days": "最初の合図より前に読み込む入力の足の日数。0は合図の足から"
#   },
#   "戻り値": {"prices": "price_keyと1分足の対応"},
#   "副作用": {"failures": "失敗を書き足す", "fallbacks": "版の表を使ったキーを書き足す"},
#   "エラー": {"ValueError": "failuresがNoneで、仮定のスプレッドの表がない"},
#   "補足": ["版ごとの最終確認の境目より後の価格は、使う側で切ります"]
# }
def load_prices(
    store: Store,
    found: Sequence[Candidate],
    config: PredictConfig,
    split_ms: int | None = None,
    *,
    failures: dict[str, str] | None = None,
    fallbacks: set[str] | None = None,
    progress: Callable[[str], None] | None = None,
    history_days: int = 0,
) -> dict[str, Series]:
    used = [item for item in found if len(item.signals["ts_ms"])]
    if not used:
        return {}
    if split_ms is None:
        split_ms = periods(used, config.portfolio.select_share)[1]
    # キーごとの(取得元, 銘柄)と、読む期間
    names: dict[str, tuple[str, str]] = {}
    spans: dict[str, tuple[int, int]] = {}
    # 中値の作り方を選ぶ期間の開始。前へ延ばした分は含めない
    chosen: dict[str, int] = {}
    tables: dict[str, Mapping] = {}
    assumed: set[str] = set()
    for item in used:
        key = price_key(item.venue, item.venue_symbol)
        first = int(item.signals["ts_ms"].min())
        # 指標と場面の計算は、最初の合図より前の足も使う
        earliest = first - _LEAD_MS - history_days * _DAY_MS
        wanted = [(key, (item.venue, item.venue_symbol), earliest, first - _LEAD_MS)]
        assumed.add(key)
        if item.spread_table:
            tables.setdefault(key, item.spread_table)
        currency = _currency_of(item)
        if currency != _HOME:
            pair = _rate_pair(item.venue, currency)
            rate = (price_key(*pair), pair)
            start = first - _LEAD_MS - _RATE_LEAD_MS
            wanted.append((*rate, start, start))
        for name, pair, start, signal_start in wanted:
            names[name] = pair
            chosen[name] = min(chosen.get(name, signal_start), signal_start)
            low, high = spans.get(name, (start, item.holdout_ms))
            spans[name] = (min(low, start), max(high, item.holdout_ms))
    prices = {}
    for key, (venue, symbol) in names.items():
        if progress is not None:
            progress(f"価格の読み込み: {key}")
        if key in assumed:
            spread = _split_spread(store, venue, symbol, split_ms, tables.get(key), fallbacks)
        else:
            spread = _no_spread
        try:
            if venue == YAHOO_SOURCE:
                # 買値と売値の記録がないので、取引先の仮定のスプレッドの割合を使う
                rate = config.assumed_spread_rates[trading_venue(venue, symbol)]
                prices[key] = load_equity_series(store, venue, symbol, *spans[key], rate)
            else:
                prices[key] = load_series(
                    store,
                    venue,
                    symbol,
                    *spans[key],
                    spread,
                    prefer_quotes=True,
                    choose_from_ms=chosen[key],
                )
        except Exception as error:
            if failures is None:
                raise
            failures[key] = _reason(error)
    return prices


# {
#   "責務": {"equity_eligibility": "株の版が、基準予算と最新の価格で取引できるかを判定する"},
#   "処理": [
#     "株(取引所のある版)だけを判定する。FXと暗号資産はNone",
#     "読み込んだ価格の最後の終値と、その時刻までの最後の損切りの幅と費用を、円にする",
#     "1単位の必要証拠金、1単位の損失、建てられる単位数をjudgeで判定する"
#   ],
#   "引数": {
#     "candidate": "版", "prices": "価格の対応表(円に直す値の価格を含む)", "config": "設定",
#     "end_ms": "この時刻より後の価格を使わない。省略すると最終確認の境目"
#   },
#   "戻り値": {"result": "判定結果。株でない、最小数量か価格か円に直す値がない場合はNone"},
#   "補足": ["予算や価格が変われば結果も変わるので、見直しの周期ごとに呼び直します"]
# }
def equity_eligibility(
    candidate: Candidate,
    prices: Mapping[str, Series],
    config: PredictConfig,
    end_ms: int | None = None,
) -> Eligibility | None:
    if candidate.rule.exchange is None:
        return None
    lot = _lot_size(candidate, config)
    series = prices.get(price_key(candidate.venue, candidate.venue_symbol))
    if lot is None or series is None:
        return None
    series = _cut(series, min(end_ms or candidate.holdout_ms, candidate.holdout_ms))
    if not len(series.ts_ms):
        return None
    now = int(series.ts_ms[-1]) + MINUTE_MS
    rate = _Rates(prices).at(_currency_of(candidate), now, candidate.venue)
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    known = np.flatnonzero(ts_ms <= now)
    if rate is None or not rate > 0 or not len(known):
        return None
    last = int(known[-1])
    stop = float(candidate.signals["stop_width"][last])
    cost = float(candidate.signals["cost"][last])
    if not (np.isfinite(stop) and stop > 0 and np.isfinite(cost) and cost >= 0):
        return None
    settings = config.portfolio
    return judge(
        price_yen=float(series.close[-1]) * rate,
        stop_width_yen=stop * rate,
        cost_yen=cost * rate,
        lot=lot,
        budget_yen=settings.budget_yen,
        symbol_share=settings.symbol_share,
        trade_risk_share=settings.trade_risk_share,
        leverage=1.0,
        min_units=config.min_units,
    )


# {
#   "責務": {"_price_problem": "版が使う価格がそろわない理由を返す"},
#   "処理": ["入力の価格の失敗、円に直す値の価格の失敗、入力の価格がないことの順に調べる"],
#   "引数": {"candidate": "版", "prices": "価格の対応表", "failures": "キーと失敗の理由"},
#   "戻り値": {"reason": "理由。そろう場合はNone"}
# }
def _price_problem(
    candidate: Candidate, prices: Mapping[str, Series], failures: Mapping[str, str]
) -> str | None:
    key = price_key(candidate.venue, candidate.venue_symbol)
    if key in failures:
        return f"価格を読めません: {key}: {failures[key]}"
    currency = _currency_of(candidate)
    rate = price_key(*_rate_pair(candidate.venue, currency))
    if currency != _HOME and rate in failures:
        return f"円に直す値の価格を読めません: {rate}: {failures[rate]}"
    return None if key in prices else "入力の価格がありません"


# {
#   "責務": {"_missing_price_signals": "合図の足が価格にないために、模擬から除く合図を数える"},
#   "処理": [
#     "版の価格を、期間の終わりと最終確認の境目で切る",
#     "成行、利益確定なしで建てる対象の合図のうち、合図の足がない数を数える"
#   ],
#   "引数": {
#     "candidate": "版", "prices": "価格の対応表", "start_ms": "開始(含む)",
#     "end_ms": "終了(含まない)"
#   },
#   "戻り値": {"count": "件数"}
# }
def _missing_price_signals(
    candidate: Candidate, prices: Mapping[str, Series], start_ms: int, end_ms: int
) -> int:
    series = _cut(
        prices[price_key(candidate.venue, candidate.venue_symbol)],
        min(end_ms, candidate.holdout_ms),
    )
    rows = _window(candidate, start_ms, end_ms)
    index = np.flatnonzero(_usable(candidate.signals, Plan("market", 0.0, 1), rows, candidate.rule))
    ts_ms = np.asarray(candidate.signals["ts_ms"], dtype=np.int64)
    _, inside = _find_bars(series, ts_ms[index] - MINUTE_MS)
    return int(np.count_nonzero(~inside))


# {
#   "責務": {"run_portfolio": "組み合わせを選び、確かめる期間で判定して試行を1件記録する"},
#   "処理": [
#     "取得元の版の候補を集め、手数料の設定がない取引先の版を除く",
#     "品質の設定があれば、入力の銘柄の品質を調べ、通らない銘柄の版を理由を残して除く",
#     "価格を読み、読めない版を除く。除いて境目が変われば読み直す",
#     "選ぶ期間で組み合わせを選び、版ごとの価格がない合図の数を記録する",
#     "選んだ結果を記録に入れてから、確かめる期間を1回模擬し、全体の基準を判定する",
#     "1日後の版を選んだ場合は、持ち越しの費用の確認の印を記録する",
#     "確かめる期間で取引を作れない版があれば、選び直さず、版と理由を残して失敗にする",
#     "確かめる期間の市場が開いた日が下限より少なければ、不採用にして理由と日数を残す",
#     "同じ組み合わせとrisk_shareで、研究の口座を両方の期間で模擬する(判定には使わない)",
#     "候補がなくなるか、他の失敗の場合も、理由を付けて記録する"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "設定",
#     "source": "取得元。カンマ区切りの文字か一覧", "now_ms": "現在のUTCミリ秒",
#     "progress": "進み具合の文を受け取る関数。Noneはすぐに表示する",
#     "data_config": "品質の基準を持つ設定。Noneは品質を調べず、記録に残す",
#     "exchanges": "取引所の表。株式の版に必要"
#   },
#   "戻り値": {"record": "記録した試行"},
#   "副作用": {"データベース": "kind=portfolioの試行を1件保存する"}
# }
def run_portfolio(
    store: Store,
    root: Path,
    config: PredictConfig,
    source: str | Iterable[str],
    now_ms: int,
    *,
    progress: Callable[[str], None] | None = None,
    data_config: Config | None = None,
    exchanges: Mapping[str, Exchange] | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    show = progress or partial(print, flush=True)

    # {
    #   "責務": {"report": "進み具合に経過時間を付けて知らせる"},
    #   "処理": ["開始からの秒数を足して渡す"],
    #   "引数": {"text": "進み具合の文"},
    #   "戻り値": []
    # }
    def report(text: str) -> None:
        show(f"{text}(経過 {time.monotonic() - started:.1f}秒)")

    sources = _sources(source)
    rejected: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []

    # {
    #   "責務": {"reject": "版を除いて、理由を残す"},
    #   "処理": ["版の項目に状態と理由を足して一覧に加える"],
    #   "引数": {"candidate": "版", "reason": "理由"},
    #   "戻り値": []
    # }
    def reject(candidate: Candidate, reason: str) -> None:
        rejected.append(_row(candidate) | {"status": "rejected", "reason": reason})

    # {
    #   "責務": {"exclude": "取引の対象にできない株を除いて、理由を残す"},
    #   "処理": ["版の項目に、除外の状態と理由、1単位の必要額を足して一覧に加える"],
    #   "引数": {"candidate": "版", "result": "適格性の判定結果"},
    #   "戻り値": []
    # }
    def exclude(candidate: Candidate, result: Eligibility) -> None:
        rejected.append(
            _row(candidate)
            | {
                "status": "excluded",
                "reason": exclusion_text(result.reason or ""),
                "exclusion": result.reason,
                "eligibility": {
                    "units": result.units,
                    "unit_margin_yen": result.unit_margin_yen,
                    "unit_loss_yen": result.unit_loss_yen,
                },
            }
        )

    record: dict[str, Any] = {
        "kind": "portfolio",
        "status": "ok",
        "reason": None,
        "adopted": False,
        "sources": sources,
        "quality_checked": data_config is not None,
        "now_ms": now_ms,
        "config": asdict(config.portfolio),
        "criteria_values": {
            "adopt_win_day_ratio": config.adopt_win_day_ratio,
            "daily_loss_limit_yen": config.portfolio.budget_yen * config.portfolio.daily_loss_share,
        },
    }
    try:
        found = []
        for candidate in candidates(
            store, root, sources, rejected=rejected, progress=report, exchanges=exchanges
        ):
            if candidate.trade_venue in config.fee_rates:
                found.append(candidate)
            else:
                reject(candidate, f"手数料の設定がありません: {candidate.trade_venue}")
        if not found:
            raise ValueError("候補の版がありません")
        if data_config is not None:
            found, record["quality"] = _quality_filter(
                store, found, data_config, now_ms, reject, report
            )
            if not found:
                raise ValueError("品質の判定を通る候補の版がありません")
        loaded_split = None
        while True:
            split_ms = periods(found, config.portfolio.select_share)[1]
            # 仮定のスプレッドの表は境目で決まるので、境目が変われば読み直す
            if split_ms == loaded_split:
                break
            failures: dict[str, str] = {}
            fallbacks: set[str] = set()
            prices = load_prices(
                store,
                found,
                config,
                split_ms,
                failures=failures,
                fallbacks=fallbacks,
                progress=report,
            )
            loaded_split = split_ms
            usable = []
            for item in found:
                reason = _price_problem(item, prices, failures)
                if reason is not None:
                    reject(item, reason)
                    continue
                # 費用が高すぎる株は、統計と記録は取るが、組み合わせの候補にしない
                result = equity_eligibility(item, prices, config)
                if result is not None and not result.eligible:
                    exclude(item, result)
                else:
                    usable.append(item)
            found = usable
            if not found:
                raise ValueError("価格のある候補の版がありません")
        record["spread_table_includes_confirm"] = bool(fallbacks & set(prices))
        result = select(found, prices, config, progress=report)
        rows = result["candidates"]
        judged = {row["version"]: row for row in rows if row["status"] == "ok"}
        if not judged:
            raise ValueError("模擬できる候補の版がありません")
        start_ms, end_ms = result["start_ms"], result["end_ms"]
        for item in found:
            if item.version in judged:
                count = _missing_price_signals(item, prices, start_ms, end_ms)
                judged[item.version]["missing_price_signals"] = count
        # 確かめる期間が失敗しても、選んだ結果は診断のために残す
        record |= {
            "periods": {"start_ms": start_ms, "split_ms": split_ms, "end_ms": end_ms},
            "chosen": [_chosen_row(item) for item in result["chosen"]],
            "select": result["select"],
            "tried_conditions": result["tried"],
        }
        if any(is_day_horizon(item.candidate.horizon_min) for item in result["chosen"]):
            record["carry_verified"] = config.portfolio.carry.verified
        report("確かめる期間の模擬")
        # 成績を表示・保存する前に使用を記録し、同じ組み合わせが同じ期間を2回使えないようにする
        key = _selection_key(result["chosen"])
        if not store.claim_selection_period(key, result["split_ms"], result["end_ms"]):
            raise ValueError(f"確かめる期間は、この組み合わせでは使用済みです: {key}")
        failed: list[tuple[Candidate, str]] = []
        confirm, days = _confirm(found, prices, config, result, failed)
        if failed:
            # 確かめる期間の結果で版を選び直さない
            record["failed_versions"] = [_row(item) | {"reason": why} for item, why in failed]
            raise ValueError(f"確かめる期間の模擬に失敗した版があります: {_failures(failed)}")
        minimum = config.portfolio.confirm_min_days
        if confirm["days"] < minimum:
            confirm["criteria"]["adopted"] = False
            record["unjudged"] = {
                "reason": "確かめる期間が短い",
                "days": confirm["days"],
                "min_days": minimum,
            }
        record |= {
            "confirm": confirm,
            "research": _research(prices, config, result, days),
            "adopted": confirm["criteria"]["adopted"],
        }
    except Exception as error:
        record |= {"status": "failed", "reason": _reason(error)}
    record["candidates"] = rows + rejected
    record["elapsed_seconds"] = time.monotonic() - started
    record = evaluate._plain(record)
    store.save_trial(record)
    return record


# {
#   "責務": {"_quality_filter": "入力の銘柄の品質の判定を通る版だけを残す"},
#   "処理": [
#     "入力の取引先と銘柄ごとに1回、品質のレポートと同じ基準で判定する",
#     "対象外の銘柄と、判定に失敗した銘柄の版は、理由を残して除く",
#     "bitFlyerの参考の判定は除かない"
#   ],
#   "引数": {
#     "store": "価格の保存先", "found": "候補", "data_config": "品質の基準を持つ設定",
#     "now_ms": "現在のUTCミリ秒", "reject": "版と理由を受け取って除く関数",
#     "report": "進み具合の文を受け取る関数"
#   },
#   "戻り値": ["残った候補", "銘柄ごとの品質の判定"],
#   "副作用": {"reject": "除いた版を知らせる"}
# }
def _quality_filter(
    store: Store,
    found: Sequence[Candidate],
    data_config: Config,
    now_ms: int,
    reject: Callable[[Candidate, str], None],
    report: Callable[[str], None],
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    # 銘柄ごとの除く理由。通る銘柄はNone
    reasons: dict[tuple[str, str], str | None] = {}
    judged: list[dict[str, Any]] = []
    usable = []
    for item in found:
        key = (item.venue, item.venue_symbol)
        if key not in reasons:
            name = f"{item.venue} {item.venue_symbol}"
            report(f"品質の判定: {name}")
            try:
                quality = symbol_quality(store, data_config, *key, now_ms)
            except Exception as error:
                reasons[key] = f"品質を判定できません: {name}: {_reason(error)}"
            else:
                judged.append(quality)
                reasons[key] = None
                if quality["verdict"] == "no":
                    detail = " / ".join(
                        f"{row['price_type']}: {text}"
                        for row in quality["series"]
                        for text in row["reasons"]
                    )
                    reasons[key] = f"品質の判定で対象外: {name}: {detail}"
        if reasons[key] is None:
            usable.append(item)
        else:
            reject(item, reasons[key])
    return usable, judged


# {
#   "責務": {"_selection_key": "選んだ版の組み合わせを、使用の記録の鍵にする"},
#   "処理": [
#     "選んだ版の取引先と名前を並べ、順番によらないようにする",
#     "取引先と名前のSHA256の先頭16桁に、portfolio:の接頭辞を付ける"
#   ],
#   "引数": {"chosen": "選んだ版と条件の一覧"},
#   "戻り値": {"key": "例: portfolio:0123456789abcdef。版の名前とは衝突しない"},
#   "補足": ["同じ版の組み合わせなら、条件を変えても同じ鍵になります"]
# }
def _selection_key(chosen: Sequence[Chosen]) -> str:
    names = sorted(f"{item.candidate.trade_venue}:{item.candidate.version}" for item in chosen)
    digest = hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()
    return f"portfolio:{digest[:16]}"


# {
#   "責務": {"_confirm": "選んだ組み合わせを、確かめる期間の判定の口座で模擬する"},
#   "処理": [
#     "確かめる期間の開いた日を、候補の条件を満たした版の行から求める(選ぶ期間と同じ決め方)",
#     "判定の口座を確かめる期間で模擬し、全体の基準を判定する"
#   ],
#   "引数": {
#     "found": "候補", "prices": "価格の対応表", "config": "設定", "result": "selectの結果",
#     "failed": "取引を作れない版と理由を足す一覧"
#   },
#   "戻り値": ["確かめる期間の成績。failedに版がある場合は使わない", "確かめる期間の開いた日"],
#   "副作用": {"failed": "失敗した版を書き足す"}
# }
def _confirm(
    found: Sequence[Candidate],
    prices: Mapping[str, Series],
    config: PredictConfig,
    result: Mapping[str, Any],
    failed: list[tuple[Candidate, str]],
) -> tuple[dict[str, Any], set[int]]:
    split_ms, end_ms = result["split_ms"], result["end_ms"]
    eligible = {row["version"] for row in result["candidates"] if row.get("eligible")}
    days = set().union(
        *(
            _open_days(item, _window(item, split_ms, end_ms))
            for item in found
            if item.version in eligible
        )
    )
    account = simulate_account(
        result["chosen"],
        prices,
        split_ms,
        end_ms,
        config,
        open_days=days,
        failed=failed,
        position_mode=config.portfolio.position_mode,
    )
    confirm = summary(account, config)
    confirm["criteria"] = confirm_criteria(account.daily, config)
    return confirm, days


# {
#   "責務": {"_research": "選んだ組み合わせを、研究の口座で両方の期間に模擬する"},
#   "処理": [
#     "期間ごとに研究の口座を模擬して、成績にまとめる",
#     "失敗した期間は成績を残さず、理由だけにする"
#   ],
#   "引数": {
#     "prices": "価格の対応表", "config": "設定", "result": "selectの結果",
#     "confirm_days": "確かめる期間の開いた日"
#   },
#   "戻り値": {"research": "selectとconfirmの成績。失敗した期間はreasonだけ"},
#   "補足": ["結果は選択と判定に使いません"]
# }
def _research(
    prices: Mapping[str, Series],
    config: PredictConfig,
    result: Mapping[str, Any],
    confirm_days: set[int],
) -> dict[str, Any]:
    start_ms, split_ms, end_ms = result["start_ms"], result["split_ms"], result["end_ms"]
    research = {}
    for name, low, high, open_days in (
        ("select", start_ms, split_ms, result["open_days"]),
        ("confirm", split_ms, end_ms, confirm_days),
    ):
        failed: list[tuple[Candidate, str]] = []
        try:
            account = simulate_account(
                result["chosen"],
                prices,
                low,
                high,
                config,
                open_days=open_days,
                research=True,
                failed=failed,
                position_mode=config.portfolio.position_mode,
            )
            # 版が欠けた模擬の成績は、組み合わせの成績ではないので残さない
            if failed:
                research[name] = {"reason": _failures(failed)}
            else:
                research[name] = summary(account, config)
        except Exception as error:
            research[name] = {"reason": _reason(error)}
    return research


# {
#   "責務": {"_failures": "失敗した版と理由の一覧を、1つの文にする"},
#   "処理": ["版の名前と理由をつなぐ"],
#   "引数": {"failed": "(版, 理由)の一覧"},
#   "戻り値": {"text": "文"}
# }
def _failures(failed: Sequence[tuple[Candidate, str]]) -> str:
    return "、".join(f"{item.version}: {reason}" for item, reason in failed)


# {
#   "責務": {"_chosen_row": "選んだ版と条件を、記録する表にする"},
#   "処理": ["版の情報と条件をまとめる"],
#   "引数": {"item": "選んだ版と条件"},
#   "戻り値": {"row": "記録する表"}
# }
def _chosen_row(item: Chosen) -> dict[str, Any]:
    candidate = item.candidate
    return _venue_row(candidate) | asdict(item.options)


# {
#   "責務": {"_venue_row": "版の見分ける項目に、入力の取引先と銘柄を加えた表にする"},
#   "処理": ["版の項目に取引先と銘柄を足す"],
#   "引数": {"candidate": "版"},
#   "戻り値": {"row": "表"}
# }
def _venue_row(candidate: Candidate) -> dict[str, Any]:
    venue = {
        "venue": candidate.venue,
        "venue_symbol": candidate.venue_symbol,
        "trade_venue": candidate.trade_venue,
        "reference": candidate.reference,
    }
    return _row(candidate) | venue


# {
#   "責務": {"_row": "版か学習の試行の、見分ける項目を表にする"},
#   "処理": ["版の名前、銘柄、取得元、時間幅、手法、方式を取り出す"],
#   "引数": {"item": "候補か学習の試行"},
#   "戻り値": {"row": "表"}
# }
def _row(item: Candidate | Mapping[str, Any]) -> dict[str, Any]:
    names = ("version", "symbol", "source", "horizon_min", "method", "decision")
    if isinstance(item, Candidate):
        return {name: getattr(item, name) for name in names}
    return {name: item.get(name) for name in names}


# {
#   "責務": {"_reason": "例外を、記録する理由の文にする"},
#   "処理": ["例外の種類と内容をつなぐ"],
#   "引数": {"error": "例外"},
#   "戻り値": {"reason": "理由の文"}
# }
def _reason(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"
