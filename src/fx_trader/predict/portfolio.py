# {
#   "責務": {"portfolio": "版の合図を1つの口座で模擬し、選ぶ期間だけで組み合わせを選ぶ"},
#   "補足": [
#     "注文は送りません",
#     "選ぶ期間の模擬は、価格を選ぶ期間の終わりまでに終わる足だけにしてから行います",
#     "1件の取引の結果は、価格、時間幅、条件、合図の値が同じなら版をまたいで1回だけ計算します",
#     "口座は、予測の時刻から約定か指値の期限まで、建玉の枠、証拠金、損失の見込みを確保します",
#     "暗号資産の現物の売りの合図は建てません",
#     "選ぶ期間までの版や銘柄の失敗は、理由を記録してその版を外し、残りで続けます",
#     "確かめる期間の模擬の失敗は、選び直さずに失敗の試行にします",
#     "損益は円にし、確定した損益は決済の時刻に反映します"
#   ]
# }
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

from fx_trader.equities import VENUE_EXCHANGE, YAHOO_SOURCE, trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict import evaluate
from fx_trader.predict.backtest import Costs, Trade
from fx_trader.predict.config import OVER_MAX_CANDIDATES, PredictConfig, rate_of, win_day_z
from fx_trader.predict.eligibility import Eligibility, exclusion_text, judge
from fx_trader.predict.execution import Plan, execute
from fx_trader.predict.metrics import daily_performance
from fx_trader.predict.registry import load_meta, load_signals
from fx_trader.predict.series import (
    Series,
    _quote_table,
    load_equity_series,
    load_series,
    spread_from_table,
)
from fx_trader.predict.sessions import FX_CRYPTO_RULE, SessionRule, rule_of
from fx_trader.storage import Store

_ENTRIES = ("market", "limit")
# 暗号資産の取引先。通貨の名前とグループの決め方がFXと違う
_CRYPTO_VENUES = ("gmo_crypto", "bitflyer")
# 暗号資産の取引先の銘柄が全部入るグループ
_CRYPTO_GROUP = "crypto"
# 円以外の損益を円に直す値の取得元
_RATE_SOURCE = "gmo_fx"
_HOME = "JPY"
# 上限の比較の計算の誤差の許し
_TOLERANCE = 1e-9
# これ以下の取引額は建てない(上限の残りが計算の誤差だけの場合)
_MIN_AMOUNT_SHARE = 1e-9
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
#     "r_var": "Rの母分散"
#   }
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


# {
#   "責務": {"Chosen": "口座で模擬する版と、その条件を保持する"},
#   "フィールド": {"candidate": "版", "options": "条件"}
# }
@dataclass(frozen=True, eq=False)
class Chosen:
    candidate: Candidate
    options: Options


# {
#   "責務": {"AccountResult": "口座の模擬の結果を保持する"},
#   "フィールド": {
#     "trades": "決済した取引。pnl_rateは円の損益", "versions": "取引ごとの版",
#     "positions": "建てた(指値を置いた)全部の記録。約定しない指値を含む",
#     "daily": "daily_performanceの結果", "placed_limits": "置いた指値の数",
#     "filled_limits": "約定した指値の数", "skipped": "建てなかった理由ごとの数",
#     "unlotted": "最小数量の設定がなく、切り下げなかった数"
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


# {
#   "責務": {"_Table": "1つの版と条件の、合図ごとの取引の結果を同じ長さの配列で保持する"},
#   "フィールド": {
#     "pred_ms": "予測の時刻", "direction": "向き", "rank": "期待値の大きさ÷費用",
#     "risk_unit": "1単位の損切りの幅と費用の合計", "price": "合図の足の終値",
#     "hour": "予測の時刻の日本時間の時", "filled": "建てたか", "entry_ms": "約定の足の開始",
#     "exit_ms": "決済の時刻", "entry_price": "建値", "exit_price": "決済の価格",
#     "pnl_unit": "手数料を引いた1単位の損益(価格の単位)", "release_ms": "枠を返す時刻",
#     "reason": "決済の理由", "weight": "建玉の重み(0以上)。重み付けを使わない合図は1"
#   }
# }
@dataclass(frozen=True, eq=False)
class _Table:
    pred_ms: np.ndarray
    direction: np.ndarray
    rank: np.ndarray
    risk_unit: np.ndarray
    price: np.ndarray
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


# {
#   "責務": {"_Account": "口座の予算と、区分ごとのレバレッジを保持する"},
#   "フィールド": {"budget": "予算(円)", "leverage": "区分とレバレッジの対応"}
# }
@dataclass(frozen=True)
class _Account:
    budget: float
    leverage: dict[str, float] = field(default_factory=dict)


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
    if venue not in _CRYPTO_VENUES:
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
#   "責務": {"_market_class": "取引先と銘柄の区分(fx、crypto_margin、crypto_spot)を決める"},
#   "処理": [
#     "gmo_cryptoは_JPYで終わる銘柄を証拠金、他を現物にする",
#     "bitflyerはFX_で始まる銘柄を証拠金、他を現物にする",
#     "株式の取引先(yahoo_jp、yahoo_us)はequity(現物でレバレッジ1、売りは建てない)にする",
#     "それ以外の取引先はfxにする"
#   ],
#   "引数": {"venue": "取引先", "symbol": "取引先の銘柄"},
#   "戻り値": {"name": "区分。研究の口座のレバレッジと、現物の売りの判定に使う"}
# }
def _market_class(venue: str, symbol: str) -> str:
    if venue in VENUE_EXCHANGE:
        return "equity"
    if venue == "gmo_crypto":
        margin = symbol.endswith("_JPY")
    elif venue == "bitflyer":
        margin = symbol.startswith("FX_")
    else:
        return "fx"
    return "crypto_margin" if margin else "crypto_spot"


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
    if venue in _CRYPTO_VENUES:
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
#   "処理": ["建て方、利益確定の幅、指値の有効な分をPlanにする"],
#   "引数": {"options": "条件", "config": "設定"},
#   "戻り値": {"plan": "Plan"}
# }
def _plan(options: Options, config: PredictConfig) -> Plan:
    return Plan(options.entry, options.take_profit_atr, config.portfolio.limit_minutes)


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
#   "責務": {"_usable": "予測の時刻に分かる値で、建てる対象になる合図の行を選ぶ"},
#   "処理": [
#     "行の指定と向きがあり、損切りの幅と費用が正で、期待値があり、重みが正の行を選ぶ",
#     "利益確定を置く場合は、幅が正の行だけにする",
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
#     "同じ価格、時間幅、条件、合図の値の結果は、使い回しの表から使う",
#     "約定しない合図の枠を返す時刻は、予測の時刻+1分(指値は+有効な分)にする"
#   ],
#   "引数": {
#     "candidate": "版", "plan": "1件の取引の条件", "series": "入力の1分足(切った後)",
#     "rows": "使う行はTrue", "costs": "費用の条件", "cache": "使い回しの表。Noneは使わない"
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
    )
    memo = cache.setdefault(scope, {}) if cache is not None else {}
    count = len(index)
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
            )
        trade = memo[key]
        if trade is None:
            continue
        filled[number] = True
        entry_ms[number], exit_ms[number] = trade.entry_ms, trade.exit_ms
        values[number] = (trade.entry_price, trade.exit_price, trade.pnl_rate * trade.entry_price)
        reason[number] = trade.reason
        release[number] = trade.exit_ms
    return _Table(
        pred_ms=ts_ms[index],
        direction=direction[index].astype(np.int8),
        rank=np.abs(ev[index]) / cost[index],
        risk_unit=stop[index] + cost[index],
        price=series.close[position].astype(np.float64),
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
    )


# {
#   "責務": {"_Rates": "円に直す値を、ある時刻に終わった足の終値で返す"},
#   "フィールド": {"prices": "価格の対応表", "ends": "通貨ごとの足の終わりの時刻と終値"}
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
    #   "処理": ["円は1", "他の通貨は、通貨と円の組の足の終わりで探す"],
    #   "引数": {"currency": "通貨", "ts_ms": "時刻"},
    #   "戻り値": {"rate": "円の値。足がなければNone"}
    # }
    def at(self, currency: str, ts_ms: int) -> float | None:
        if currency == _HOME:
            return 1.0
        if currency not in self.ends:
            series = self.prices.get(price_key(_RATE_SOURCE, f"{currency}_{_HOME}"))
            self.ends[currency] = (
                None if series is None else (series.ts_ms + MINUTE_MS, series.close)
            )
        ends = self.ends[currency]
        if ends is None:
            return None
        last = int(np.searchsorted(ends[0], ts_ms, side="right")) - 1
        return None if last < 0 else float(ends[1][last])


# {
#   "責務": {"_run_account": "版ごとの合図の結果を、時刻の順に1つの口座で模擬する"},
#   "処理": [
#     "除く時間帯の合図を除き、全部の版の合図を時刻と期待値÷費用の順に並べる",
#     "時刻ごとに、その時刻までの枠の返却と、確定した損益の反映を先に行う",
#     "同じ時刻に同じ通貨で向きが反対の合図は、両方建てない",
#     "現物の売りの合図は建てない",
#     "建玉の枠、日の損失、取引額の上限を調べる",
#     "上限で決めた取引額に重み(1を超える分は使わない)を掛け、最小数量に切り下げて建てる"
#   ],
#   "引数": {
#     "items": "(版, 条件, 結果の表)の一覧", "rates": "円に直す値", "config": "設定",
#     "account": "口座の予算とレバレッジ", "open_days": "市場が開いた取引日"
#   },
#   "戻り値": {"result": "口座の模擬の結果"}
# }
def _run_account(
    items: Sequence[tuple[Candidate, Options, _Table]],
    rates: _Rates,
    config: PredictConfig,
    account: _Account,
    open_days: Iterable[int],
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
    busy: set[str] = set()
    group_margin: Counter = Counter()
    margin_used = risk_used = 0.0
    realized: Counter = Counter()
    releases: list[tuple[int, int, dict, float | None, int]] = []
    placed = filled_limits = unlotted = 0
    assets = [asset_of(candidate.venue, candidate.venue_symbol) for candidate, _, _ in items]
    groups = [_group_of(candidate, settings.money_groups) for candidate, _, _ in items]
    lots = [_lot_size(candidate, config) for candidate, _, _ in items]
    leverage = [
        account.leverage.get(_market_class(candidate.trade_venue, candidate.venue_symbol), 1.0)
        for candidate, _, _ in items
    ]

    start = 0
    while start < len(rows):
        now = rows[start][0]
        stop = start
        while stop < len(rows) and rows[stop][0] == now:
            stop += 1
        # この時刻までに返す枠と、確定した損益を先に反映する
        while releases and releases[0][0] <= now:
            _, _, record, pnl, exit_ms = heapq.heappop(releases)
            busy.discard(record["asset"])
            group_margin[record["group"]] -= record["margin"]
            margin_used -= record["margin"]
            risk_used -= record["risk"]
            if pnl is not None:
                realized[trading_day(exit_ms)] += pnl
        batch = rows[start:stop]
        start = stop
        sides: dict[str, set[int]] = {}
        for _, _, number, i in batch:
            asset = assets[number]
            sides.setdefault(asset, set()).add(int(items[number][2].direction[i]))
        day_loss = max(0.0, -realized[trading_day(now)])
        for _, _, number, i in batch:
            candidate, chosen, table = items[number]
            asset = assets[number]
            if len(sides[asset]) > 1:
                skipped["opposite"] += 1
                continue
            if _spot_sell(candidate, int(table.direction[i])):
                skipped["spot_sell"] += 1
                continue
            if asset in busy:
                skipped["symbol_busy"] += 1
                continue
            if day_loss >= budget * settings.daily_loss_share * (1 - _TOLERANCE):
                skipped["daily_loss"] += 1
                continue
            currency = _currency_of(candidate)
            rate = rates.at(currency, now)
            if rate is None or not rate > 0:
                skipped["no_rate"] += 1
                continue
            price, risk_unit = float(table.price[i]), float(table.risk_unit[i])
            lever = leverage[number]
            # 取引額と証拠金は円。証拠金は取引額÷レバレッジ
            limits = {
                "risk": budget * chosen.risk_share * price / risk_unit,
                "symbol": budget * settings.symbol_share * lever,
                "open_risk": (budget * settings.open_risk_share - risk_used) * price / risk_unit,
                "group": (budget * settings.group_share - group_margin[groups[number]]) * lever,
                "budget": (budget - day_loss - margin_used) * lever,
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
            busy.add(asset)
            group_margin[record["group"]] += record["margin"]
            margin_used += record["margin"]
            risk_used += record["risk"]
            if chosen.entry == "limit":
                placed += 1
                filled_limits += int(record["filled"])
            pnl = None
            exit_ms = int(table.exit_ms[i])
            if record["filled"]:
                # 決済の時刻以前に終わった足の値で円に直す
                exit_rate = rates.at(currency, exit_ms)
                pnl = units * float(table.pnl_unit[i]) * (rate if exit_rate is None else exit_rate)
                record["pnl"] = pnl
                trades.append(
                    Trade(
                        int(table.entry_ms[i]),
                        exit_ms,
                        int(table.direction[i]),
                        float(table.entry_price[i]),
                        float(table.exit_price[i]),
                        pnl,
                        str(table.reason[i]),
                        size,
                    )
                )
                versions.append(candidate.version)
            heapq.heappush(releases, (record["release_ms"], len(positions), record, pnl, exit_ms))
    # 時刻の順に並べ直す(決済の順は建てた順と違う)
    order = sorted(range(len(trades)), key=lambda k: (trades[k].exit_ms, k))
    trades = [trades[k] for k in order]
    versions = [versions[k] for k in order]
    daily = daily_performance(trades, trading_day, open_days)
    return AccountResult(
        trades, versions, positions, daily, placed, filled_limits, skipped, unlotted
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
#     "期間内の合図の取引の結果を求める",
#     "開いた日が指定されなければ、選んだ版の行から求める",
#     "指定があれば、取引の結果を作れない版は理由を残して外す",
#     "1つの口座で模擬する"
#   ],
#   "引数": {
#     "chosen": "版と条件の一覧",
#     "prices": "price_keyと1分足の対応。円以外の通貨はgmo_fxの対円の足",
#     "start_ms": "合図の予測の時刻の開始(含む)",
#     "end_ms": "終了(含まない)。これ以後の価格は使わない",
#     "config": "設定", "open_days": "市場が開いた取引日", "cache": "取引の結果の使い回しの表",
#     "research": "研究の口座ならTrue",
#     "failed": "失敗した版と理由を足す一覧。Noneは例外をそのまま起こす"
#   },
#   "戻り値": {"result": "口座の模擬の結果"},
#   "副作用": {"failed": "失敗した版を書き足す"},
#   "エラー": {"KeyError": "版の入力の価格がない", "ValueError": "取引先の手数料の設定がない"}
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
) -> AccountResult:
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
            plan = _plan(item.options, config)
            table = _trade_table(candidate, plan, series, rows, _costs(candidate, config), cache)
        except Exception as error:
            if failed is None:
                raise
            failed.append((candidate, _reason(error)))
            continue
        items.append((candidate, item.options, table))
        days |= _open_days(candidate, rows)
    rates = _Rates({key: _cut(series, end_ms) for key, series in prices.items()})
    days = days if open_days is None else set(open_days)
    return _run_account(items, rates, config, _account(config, research), days)


# {
#   "責務": {"choose_options": "版の約定、利益確定、除く時間帯、取引額を選ぶ期間だけで決める"},
#   "処理": [
#     "約定2通りと利益確定の幅の全部を、1つの版だけの口座で模擬する",
#     "比べる時の取引額は、1回の上限の割合で求める",
#     "1日の平均損益が最大の条件を選ぶ。同じなら先の条件(成行、利益確定なし)",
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
    costs = _costs(candidate, config)
    days = _open_days(candidate, select_mask)
    best: tuple[float, Options, _Table] | None = None
    for entry in _ENTRIES:
        for width in settings.take_profit_atr:
            # 取引額の割合は決める前なので、1回の上限で比べる
            trial = Options(entry, width, (), settings.trade_risk_share)
            table = _trade_table(candidate, _plan(trial, config), series, select_mask, costs, cache)
            result = _run_account(
                [(candidate, trial, table)], rates, config, _account(config, False), days
            )
            mean = result.daily["mean"]
            score = -math.inf if mean is None else mean
            if best is None or score > best[0]:
                best = (score, trial, table)
    _, trial, table = best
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
    costs = _costs(candidate, config)
    days = _open_days(candidate, mask)
    table = _trade_table(candidate, _plan(fixed, config), series, mask, costs, cache)
    base = _run_account([(candidate, fixed, table)], rates, config, judge, days)
    tried = 1
    # 多数決も、同じ価格、費用、取引額の割合で、選ぶ期間の合図だけを模擬する
    voter = _voter(candidate)
    table = _trade_table(voter, _plan(fixed, config), series, mask, costs, cache)
    vote = _run_account([(voter, fixed, table)], rates, config, judge, days)
    pnl = [trade.pnl_rate for trade in base.trades]
    total = float(sum(pnl))
    vote_total = float(sum(trade.pnl_rate for trade in vote.trades))
    mean = base.daily["mean"]
    row = _venue_row(candidate) | {
        "status": "ok",
        "select_trades": len(pnl),
        "mean_trade_yen": float(np.mean(pnl)) if pnl else None,
        "daily_mean": mean,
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
    tried += len(_ENTRIES) * len(settings.take_profit_atr)
    row |= {"risk_share": chosen.risk_share, "r_count": chosen.r_count}
    row |= {"r_mean": chosen.r_mean, "r_var": chosen.r_var}
    if not chosen.risk_share > 0:
        return row, None, tried
    row["eligible"] = True
    kept = _trade_table(candidate, _plan(chosen, config), series, mask, costs, cache)
    return row, (candidate, chosen, kept, days, row), tried


# {
#   "責務": {"select": "選ぶ期間だけで、版の条件を決め、組み合わせを1つずつ足して選ぶ"},
#   "処理": [
#     "全候補の検証の期間の和を、選ぶ期間と確かめる期間に分ける",
#     "版ごとに価格を境目で切り、版の向きと多数決の向きを模擬して、候補の条件を調べる",
#     "条件を満たす版の、約定、利益確定、時間帯、取引額を決める。取引額が0の版は除く",
#     "版の判定で失敗した版は、理由を残して外す",
#     "候補が上限より多ければ、選ぶ期間の1日の平均損益の大きい順に、上限の数にする",
#     "候補から、目的が最も良くなる版を1つずつ足し、良くならないか上限の数になれば止める"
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
        tried += count
        rows.append(row)
        if item is not None:
            eligible.append(item)
    cache.clear()

    open_days = set().union(*(item[3] for item in eligible)) if eligible else set()
    # 順位は選ぶ期間の値だけで決める。同じ値は版の名前の順
    ranked = sorted(eligible, key=lambda item: (-item[4]["daily_mean"], item[0].version))
    for item in ranked[settings.max_candidates :]:
        item[4]["reason"] = OVER_MAX_CANDIDATES
    current: list[tuple[Candidate, Options, _Table]] = []
    result = _run_account(current, rates, config, judge, open_days)
    best_key = objective(result.daily, config)
    remaining = [item[:3] for item in eligible if "reason" not in item[4]]
    while remaining and len(current) < settings.max_selected:
        report(f"組み合わせの追加: {len(current) + 1}版目を候補{len(remaining)}版から選択")
        trial_best = None
        for number, item in enumerate(remaining):
            trial = _run_account([*current, item], rates, config, judge, open_days)
            tried += 1
            key = objective(trial.daily, config)
            if trial_best is None or key > trial_best[0]:
                trial_best = (key, number, trial)
        key, number, trial = trial_best
        if not key > best_key:
            break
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
#     "円以外の通貨の価格の銘柄は、gmo_fxの対円の足を読む",
#     "版の入力にも使う対円の足は、両方の期間を合わせて1回だけ読む",
#     "買値と売値の足を優先し、約定の足だけの取得元は境目より前の気配の表で気配を作る",
#     "読み込みに失敗した銘柄は、理由を残して続ける"
#   ],
#   "引数": {
#     "store": "価格の保存先", "found": "候補", "config": "設定",
#     "split_ms": "選ぶ期間の終わり。Noneは候補から求める",
#     "failures": "キーと失敗の理由を足す対応。Noneは例外をそのまま起こす",
#     "fallbacks": "仮定のスプレッドに版の表を使ったキーを足す集合",
#     "progress": "進み具合の文を受け取る関数。Noneは知らせない"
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
) -> dict[str, Series]:
    used = [item for item in found if len(item.signals["ts_ms"])]
    if not used:
        return {}
    if split_ms is None:
        split_ms = periods(used, config.portfolio.select_share)[1]
    # キーごとの(取得元, 銘柄)と、読む期間
    names: dict[str, tuple[str, str]] = {}
    spans: dict[str, tuple[int, int]] = {}
    tables: dict[str, Mapping] = {}
    assumed: set[str] = set()
    for item in used:
        key = price_key(item.venue, item.venue_symbol)
        first = int(item.signals["ts_ms"].min())
        wanted = [(key, (item.venue, item.venue_symbol), first - _LEAD_MS)]
        assumed.add(key)
        if item.spread_table:
            tables.setdefault(key, item.spread_table)
        currency = _currency_of(item)
        if currency != _HOME:
            symbol = f"{currency}_{_HOME}"
            rate = (price_key(_RATE_SOURCE, symbol), (_RATE_SOURCE, symbol))
            wanted.append((*rate, first - _LEAD_MS - _RATE_LEAD_MS))
        for name, pair, start in wanted:
            names[name] = pair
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
                    store, venue, symbol, *spans[key], spread, prefer_quotes=True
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
    rate = _Rates(prices).at(_currency_of(candidate), now)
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
    rate = price_key(_RATE_SOURCE, f"{currency}_{_HOME}")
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
#     "価格を読み、読めない版を除く。除いて境目が変われば読み直す",
#     "選ぶ期間で組み合わせを選び、版ごとの価格がない合図の数を記録する",
#     "選んだ結果を記録に入れてから、確かめる期間を1回模擬し、全体の基準を判定する",
#     "確かめる期間で取引を作れない版があれば、選び直さず、版と理由を残して失敗にする",
#     "確かめる期間の市場が開いた日が下限より少なければ、不採用にして理由と日数を残す",
#     "同じ組み合わせとrisk_shareで、研究の口座を両方の期間で模擬する(判定には使わない)",
#     "候補がなくなるか、他の失敗の場合も、理由を付けて記録する"
#   ],
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "設定",
#     "source": "取得元。カンマ区切りの文字か一覧", "now_ms": "現在のUTCミリ秒",
#     "progress": "進み具合の文を受け取る関数。Noneはすぐに表示する",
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
        report("確かめる期間の模擬")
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
        result["chosen"], prices, split_ms, end_ms, config, open_days=days, failed=failed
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
