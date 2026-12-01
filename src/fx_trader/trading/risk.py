# {
#   "責務": {"risk": "取引の可否、予算の配分、損切り、注文数量、決済の条件を計算する"},
#   "補足": [
#     "注文は送りません。計算だけをして、結果を返します。注文の送信は trader が行います",
#     "金額は円、価格は銘柄の通貨、数量は銘柄の単位です。方向は買いが1、売りが-1です",
#     "上限(1回の損失、同時の損失、1銘柄、1グループ)は、レバレッジを掛けても変えません",
#     "レバレッジの段階の決め方(区分ごとの成績)は未実装です。max_leverageが1の間は1倍だけです",
#     "経済指標の発表の前後を避ける条件は、設計書で第2段階の追加のため、まだありません",
#     "取引日の区切り、建てない時間帯、全決済の時刻は predict/sessions と同じ関数を使います"
#   ]
# }
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from fx_trader.config import ConfigError
from fx_trader.models import MINUTE_MS, Quote
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.decision import entry_cost
from fx_trader.predict.portfolio import _market_class
from fx_trader.predict.sessions import next_close_all, no_entry
from fx_trader.trading.records import Position

_HOUR_MS = 3_600_000
_DAY_MS = 24 * _HOUR_MS
_JST_MS = 9 * _HOUR_MS
# 市場ごとの、レバレッジの固定の段階
_STEPS = {
    "fx": (1.0, 2.0, 4.0, 8.0),
    "crypto_margin": (1.0, 2.0),
    "crypto_spot": (1.0,),
    "equity": (1.0,),
}
# 数量の切り下げの、誤差の許し
_TOLERANCE = 1e-9
# GMOコインの定期メンテナンス(日本時間の土曜9時から11時)。曜日は月曜が0
_GMO_WEEKDAY = 5
_GMO_FROM_MIN = 9 * 60
_GMO_UNTIL_MIN = 11 * 60
# bitFlyerの定期メンテナンス(日本時間の毎日4時から4時10分)
_BITFLYER_FROM_MIN = 4 * 60
_BITFLYER_UNTIL_MIN = 4 * 60 + 10
_GMO_VENUES = ("gmo_fx", "gmo_crypto")


# {
#   "責務": {"RiskConfig": "予算とリスクの設定を保持する。範囲外なら作れない"},
#   "フィールド": {
#     "budget_yen": "基準予算(円)。全業者の合計で、日中は変えない",
#     "trade_risk_share": "1回の損失の見込みの、基準予算に対する上限",
#     "open_risk_share": "同時に持つ建玉の損失の見込みの合計の上限",
#     "symbol_share": "1銘柄の証拠金の上限", "group_share": "1グループの証拠金の上限",
#     "daily_loss_share": "日の損失の上限(運用モードの停止ルールが使う値)",
#     "min_confidence": "取引する方向の自信の下限(初期値は設計書の58%)",
#     "atr_multiple": "損切りの幅のATRに対する倍率",
#     "max_leverage": "使ってよいレバレッジの上限。1は倍率なし。段階の決め方が実装されるまで1",
#     "maintenance_buffer_min": "業者の定期メンテナンスの前後に、新規注文を止める分"
#   },
#   "エラー": {"ConfigError": "値が範囲の外(起動を中止する)"}
# }
@dataclass(frozen=True)
class RiskConfig:
    budget_yen: float = 100_000.0
    trade_risk_share: float = 0.02
    open_risk_share: float = 0.06
    symbol_share: float = 0.4
    group_share: float = 0.6
    daily_loss_share: float = 0.1
    min_confidence: float = 0.58
    atr_multiple: float = 2.0
    max_leverage: float = 1.0
    maintenance_buffer_min: int = 10

    # {
    #   "責務": {"__post_init__": "値の範囲を確かめる"},
    #   "処理": [
    #     "予算は正の有限の数、割合は0より大きく1以下、自信は0.5より大きく1以下",
    #     "ATRの倍率は正、レバレッジの上限は1以上、メンテナンスの余裕は0以上か調べる"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    def __post_init__(self) -> None:
        # nanは比較がFalseになるので、一緒に除ける
        if not (math.isfinite(self.budget_yen) and self.budget_yen > 0):
            raise ConfigError(f"budget_yen は正の数にします: {self.budget_yen}")
        for name in (
            "trade_risk_share",
            "open_risk_share",
            "symbol_share",
            "group_share",
            "daily_loss_share",
        ):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ConfigError(f"{name} は0より大きく1以下にします: {value}")
        if not 0.5 < self.min_confidence <= 1:
            raise ConfigError(f"min_confidence は0.5より大きく1以下にします: {self.min_confidence}")
        if not (math.isfinite(self.atr_multiple) and self.atr_multiple > 0):
            raise ConfigError(f"atr_multiple は正の数にします: {self.atr_multiple}")
        if not (math.isfinite(self.max_leverage) and self.max_leverage >= 1):
            raise ConfigError(f"max_leverage は1以上にします: {self.max_leverage}")
        if self.maintenance_buffer_min < 0:
            raise ConfigError("maintenance_buffer_min は0以上にします")

    # {
    #   "責務": {"from_predict": "予測の設定と同じ値を引き継いで、リスクの設定を作る"},
    #   "処理": [
    #     "基準予算、損失と配分の割合、ATRの倍率を、予測の設定から写す",
    #     "他の値は初期値にする"
    #   ],
    #   "引数": {"config": "予測の設定"},
    #   "戻り値": {"risk": "リスクの設定"},
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    @classmethod
    def from_predict(cls, config: PredictConfig) -> RiskConfig:
        settings = config.portfolio
        return cls(
            budget_yen=settings.budget_yen,
            trade_risk_share=settings.trade_risk_share,
            open_risk_share=settings.open_risk_share,
            symbol_share=settings.symbol_share,
            group_share=settings.group_share,
            daily_loss_share=settings.daily_loss_share,
            atr_multiple=config.atr_multiple,
        )


# {
#   "責務": {"usable_margin": "新しく使える証拠金を返す"},
#   "処理": [
#     "基準予算から、当日の確定損失と、建玉に使っている証拠金を引く(利益は足さない)",
#     "業者の利用可能な残高のほうが少なければ、残高にする",
#     "残高が分からない(None、nan)なら0にする"
#   ],
#   "引数": {
#     "config": "リスクの設定", "realized_pnl_today": "当日の確定損益(円)。損失は負",
#     "margin_used": "建玉に使っている証拠金(円)",
#     "available_balance": "業者の利用可能な残高(円)。取得できなければNone"
#   },
#   "戻り値": {"margin": "使える証拠金(円)。0以下にはならない"},
#   "補足": ["0の場合は新規注文を出しません"]
# }
def usable_margin(
    config: RiskConfig,
    realized_pnl_today: float,
    margin_used: float,
    available_balance: float | None,
) -> float:
    if available_balance is None or not math.isfinite(available_balance):
        return 0.0
    if not (math.isfinite(realized_pnl_today) and math.isfinite(margin_used)):
        return 0.0
    base = config.budget_yen - max(0.0, -realized_pnl_today) - margin_used
    return max(0.0, min(base, available_balance))


# {
#   "責務": {"daily_loss_reached": "当日の損失が、日の損失の上限に達したかを返す"},
#   "処理": [
#     "確定損益と含み損益を合計し、損(負の合計の大きさ)を求める。利益は損を打ち消す",
#     "損が、基準予算×日の損失の割合以上なら、新規注文を止める条件に当てはまる"
#   ],
#   "引数": {
#     "config": "リスクの設定", "realized_pnl_today": "当日の確定損益(円。損失は負)",
#     "unrealized_pnl": "持っている建玉の含み損益(円。分からなければ0)"
#   },
#   "戻り値": {"reached": "達していれば真。値が有限でなければ安全側で真"},
#   "補足": [
#     "取引日は日本時間7時区切りです。呼び出し側が、その日の確定損益だけを渡します",
#     "上限は損失の保証ではありません。判定は新規注文の前だけで、すべりで超える場合があります"
#   ]
# }
def daily_loss_reached(
    config: RiskConfig, realized_pnl_today: float, unrealized_pnl: float = 0.0
) -> bool:
    if not (math.isfinite(realized_pnl_today) and math.isfinite(unrealized_pnl)):
        return True
    loss = -(realized_pnl_today + unrealized_pnl)
    return loss >= config.budget_yen * config.daily_loss_share * (1 - _TOLERANCE)


# {
#   "責務": {"risk_base": "損失の割合を掛ける元の額を返す"},
#   "処理": ["業者の残高の合計が基準予算より少なければ残高、他は基準予算にする"],
#   "引数": {"config": "リスクの設定", "total_balance": "業者の残高の合計(円)。分からなければNone"},
#   "戻り値": {"base": "元の額(円)。残高が分からなければ0"}
# }
def risk_base(config: RiskConfig, total_balance: float | None) -> float:
    if total_balance is None or not math.isfinite(total_balance):
        return 0.0
    return max(0.0, min(config.budget_yen, total_balance))


# {
#   "責務": {"EntryInput": "取引するかどうかの判定に必要な値を保持する"},
#   "フィールド": {
#     "symbol": "銘柄(建玉の重複を調べる単位)", "venue": "取引先", "ts_ms": "判断の時刻",
#     "direction": "予測の方向。上がるが1、下がるが-1、どちらとも言えないが0",
#     "confidence": "方向の自信(0から1)",
#     "expected_move": "予想値幅(符号付きの価格差。上がる予想が正)",
#     "price": "価格(中値)", "spread": "今のスプレッド(価格差)", "costs": "費用の条件",
#     "spread_limit": "同じ時間帯の過去のスプレッドの上位10%の境目。分からなければNone",
#     "open_symbols": "建玉か、結果が確定していない注文のある銘柄",
#     "other_directions": "時間幅の違う予測の方向の一覧",
#     "stopped": "運用モードの停止ルールに当てはまるか",
#     "check_edge": "自信と期待値の検査をするか。外部の戦略の候補だけFalse(値幅の予想がないため)"
#   }
# }
@dataclass(frozen=True)
class EntryInput:
    symbol: str
    venue: str
    ts_ms: int
    direction: int
    confidence: float
    expected_move: float
    price: float
    spread: float
    costs: Costs
    spread_limit: float | None
    open_symbols: frozenset[str]
    other_directions: tuple[int, ...]
    stopped: bool
    check_edge: bool = True


# {
#   "責務": {"EntryDecision": "取引の可否と、取引しない最初の理由を保持する"},
#   "フィールド": {
#     "allowed": "取引してよければTrue",
#     "reason": "取引しない最初の理由。可ならok",
#     "理由の一覧": "invalid、direction、confidence、ev_direction、ev_cost、spread_unknown、",
#     "理由の一覧(続き)": "spread、no_entry_time、maintenance、stopped、open_position、",
#     "理由の一覧(最後)": "opposite_horizon"
#   }
# }
@dataclass(frozen=True)
class EntryDecision:
    allowed: bool
    reason: str


# {
#   "責務": {"decide_entry": "設計書の条件をすべて満たす時だけ、取引してよいと判定する"},
#   "処理": [
#     "入力が有限か調べる",
#     "方向と自信の基準、予想値幅の向き、費用を引いた期待値を調べる",
#     "check_edgeがFalseなら、自信と期待値の検査は省く(外部の戦略の候補)",
#     "スプレッド、建てない時間帯と定期メンテナンス、停止ルールを調べる",
#     "同じ銘柄の建玉と、時間幅の違う予測の食い違いを調べる",
#     "最初に当てはまらなかった条件を、理由にする"
#   ],
#   "引数": {"entry": "判定の入力", "config": "リスクの設定"},
#   "戻り値": {"decision": "可否と理由"},
#   "補足": [
#     "期待値は、方向の向きにそろえた予想値幅から、往復の費用(建てる判定と同じ式)を引いた値です",
#     "期待値が0以下、予想値幅の向きが違う、スプレッドが境目以上、境目が不明な場合は取引しません"
#   ]
# }
def decide_entry(entry: EntryInput, config: RiskConfig) -> EntryDecision:
    numbers = (entry.confidence, entry.expected_move, entry.price, entry.spread)
    if not all(math.isfinite(value) for value in numbers) or not entry.price > 0:
        return EntryDecision(False, "invalid")
    if entry.direction not in (1, -1):
        return EntryDecision(False, "direction")
    if entry.check_edge:
        if not entry.confidence >= config.min_confidence:
            return EntryDecision(False, "confidence")
        aligned = entry.direction * entry.expected_move
        if not aligned > 0:
            return EntryDecision(False, "ev_direction")
        cost = float(entry_cost(entry.price, entry.spread, entry.costs))
        if not aligned - cost > 0:
            return EntryDecision(False, "ev_cost")
    if entry.spread_limit is None or not math.isfinite(entry.spread_limit):
        return EntryDecision(False, "spread_unknown")
    if not entry.spread < entry.spread_limit:
        return EntryDecision(False, "spread")
    if bool(no_entry(entry.ts_ms)):
        return EntryDecision(False, "no_entry_time")
    if in_maintenance(entry.venue, entry.ts_ms, config.maintenance_buffer_min):
        return EntryDecision(False, "maintenance")
    if entry.stopped:
        return EntryDecision(False, "stopped")
    if entry.symbol in entry.open_symbols:
        return EntryDecision(False, "open_position")
    if any(direction == -entry.direction for direction in entry.other_directions):
        return EntryDecision(False, "opposite_horizon")
    return EntryDecision(True, "ok")


# {
#   "責務": {"in_maintenance": "業者の定期メンテナンスの前後かを判定する"},
#   "処理": [
#     "GMOコインは日本時間の土曜9時から11時、bitFlyerは毎日4時から4時10分とする",
#     "前後に、指定の分の余裕を加える。知らない取引先はFalse"
#   ],
#   "引数": {"venue": "取引先", "ts_ms": "UTCのエポックミリ秒", "buffer_min": "前後の余裕(分)"},
#   "戻り値": {"closed": "新規注文を出さない時間ならTrue"}
# }
def in_maintenance(venue: str, ts_ms: int, buffer_min: int) -> bool:
    local = int(ts_ms) + _JST_MS
    minute = (local % _DAY_MS) // MINUTE_MS
    # 1970-01-01は木曜。月曜を0にする
    weekday = (local // _DAY_MS + 3) % 7
    if venue in _GMO_VENUES:
        return (
            weekday == _GMO_WEEKDAY
            and _GMO_FROM_MIN - buffer_min <= minute < _GMO_UNTIL_MIN + buffer_min
        )
    if venue == "bitflyer":
        return _BITFLYER_FROM_MIN - buffer_min <= minute < _BITFLYER_UNTIL_MIN + buffer_min
    return False


# {
#   "責務": {"AllocationCandidate": "配分の候補1件を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "group": "証拠金の上限をまとめるグループ",
#     "trust": "信頼度。大きいほど順位が高い。nanの候補は配分しない"
#   }
# }
@dataclass(frozen=True)
class AllocationCandidate:
    symbol: str
    group: str
    trust: float


# {
#   "責務": {"Allocation": "銘柄に割り当てた証拠金を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "group": "グループ", "rank": "順位(1が最上位)",
#     "margin": "割り当てた証拠金(円)。上限で0になる場合もある"
#   }
# }
@dataclass(frozen=True)
class Allocation:
    symbol: str
    group: str
    rank: int
    margin: float


# {
#   "責務": {"allocate": "取引の候補を信頼度の順に並べ、順位の高い銘柄ほど多く証拠金を割り当てる"},
#   "処理": [
#     "信頼度がnanの候補を除き、信頼度の高い順(同じなら銘柄の名前の順)に並べる",
#     "順位の重みを、候補の数から順に1つずつ減らした値にして、使える証拠金を重みで分ける",
#     "1銘柄は基準予算の40%、1グループは60%から、使っている分と割り当て済みの分を引いた残りまで",
#     "上限で切った分は、他の銘柄へ回さず残す",
#     "shares を渡した時は、順位の重みの代わりに、使える証拠金×銘柄の割合を割り当てる"
#   ],
#   "引数": {
#     "candidates": "候補", "config": "リスクの設定", "usable": "使える証拠金(usable_margin)",
#     "used_by_symbol": "銘柄ごとの、使っている証拠金",
#     "used_by_group": "グループごとの、使っている証拠金",
#     "shares": "銘柄ごとの、使える証拠金に対する割合(allocation の見直し)。なければ順位の重み"
#   },
#   "戻り値": {"allocations": "順位の順の配分。合計は使える証拠金以下"},
#   "補足": ["使わなかった予算は残します。無理に使い切りません"]
# }
def allocate(
    candidates: Sequence[AllocationCandidate],
    config: RiskConfig,
    usable: float,
    used_by_symbol: Mapping[str, float] | None = None,
    used_by_group: Mapping[str, float] | None = None,
    shares: Mapping[str, float] | None = None,
) -> list[Allocation]:
    used_symbol = used_by_symbol or {}
    group_left = {}
    ranked = sorted(
        (c for c in candidates if math.isfinite(c.trust)),
        key=lambda c: (-c.trust, c.symbol),
    )
    count = len(ranked)
    total = count * (count + 1) / 2
    usable = usable if math.isfinite(usable) and usable > 0 else 0.0
    result = []
    for number, item in enumerate(ranked):
        if item.group not in group_left:
            used = (used_by_group or {}).get(item.group, 0.0)
            group_left[item.group] = max(0.0, config.group_share * config.budget_yen - used)
        symbol_left = max(
            0.0, config.symbol_share * config.budget_yen - used_symbol.get(item.symbol, 0.0)
        )
        if shares is None:
            wanted = usable * (count - number) / total
        else:
            wanted = usable * max(0.0, shares.get(item.symbol, 0.0))
        margin = min(wanted, symbol_left, group_left[item.group])
        group_left[item.group] -= margin
        result.append(Allocation(item.symbol, item.group, number + 1, margin))
    return result


# {
#   "責務": {"allowed_leverages": "銘柄に使えるレバレッジの段階を返す"},
#   "処理": [
#     "FXは1、2、4、8倍、暗号資産の証拠金は1、2倍、現物は1倍の固定の段階にする",
#     "設定の上限を超える段階を除く"
#   ],
#   "引数": {"venue": "取引先", "symbol": "取引先の銘柄", "config": "リスクの設定"},
#   "戻り値": {"steps": "使える段階(小さい順)"}
# }
def allowed_leverages(venue: str, symbol: str, config: RiskConfig) -> tuple[float, ...]:
    steps = _STEPS[_market_class(venue, symbol)]
    return tuple(step for step in steps if step <= config.max_leverage)


# {
#   "責務": {"stop_width": "損切りの幅を、ATRから求める"},
#   "引数": {"atr": "時間幅の足のATR(価格差)", "config": "リスクの設定"},
#   "戻り値": {"width": "損切りの幅(価格差)。ATRが正の有限の値でなければNone"}
# }
def stop_width(atr: float, config: RiskConfig) -> float | None:
    if not (math.isfinite(atr) and atr > 0):
        return None
    return config.atr_multiple * atr


# {
#   "責務": {"stop_price": "損切りの価格を求める"},
#   "処理": ["建値から、向きと反対に幅だけ離す。価格が正の有限の値にならなければNone"],
#   "引数": {"entry_price": "建値", "side": "買いが1、売りが-1", "width": "損切りの幅(正)"},
#   "戻り値": {"price": "損切りの価格。作れなければNone(その建玉は建てない)"}
# }
def stop_price(entry_price: float, side: int, width: float) -> float | None:
    if side not in (1, -1) or not (math.isfinite(entry_price) and math.isfinite(width)):
        return None
    price = entry_price - side * width
    return price if width > 0 and price > 0 else None


# {
#   "責務": {"SizeInput": "注文数量の計算に必要な値を保持する"},
#   "フィールド": {
#     "venue": "取引先", "symbol": "銘柄", "price": "建値の見込み(銘柄の通貨)",
#     "stop_width": "損切りまでの値幅(価格差)", "cost": "往復の費用とすべりの見込み(価格差)",
#     "rate": "価格の通貨を円に直す値", "margin": "割り当てた証拠金(円)",
#     "leverage": "レバレッジ", "lot": "業者の最小数量。分からなければNone",
#     "risk_base": "損失の割合を掛ける元の額(risk_base)",
#     "open_risk_used": "今の建玉の損失の見込みの合計(円)",
#     "min_units": "建てる最小の単位数(最小数量の何個分か)。株は設定のmin_units、他は1",
#     "weight": "建玉の重み。上限で決めた数量に掛ける(1を超える分は使わない)。1なら重み付けなし"
#   }
# }
@dataclass(frozen=True)
class SizeInput:
    venue: str
    symbol: str
    price: float
    stop_width: float
    cost: float
    rate: float
    margin: float
    leverage: float
    lot: float | None
    risk_base: float
    open_risk_used: float
    min_units: int = 1
    weight: float = 1.0


# {
#   "責務": {"Sizing": "注文数量の計算結果を保持する"},
#   "フィールド": {
#     "units": "注文する数量。取引しない場合は0",
#     "reason": "ok、または取引しない理由(invalid、weight、leverage、no_lot、open_risk、lot等)",
#     "sized_by": "数量を決めた制約。lossは損失の上限、open_riskは同時の損失の上限、marginは証拠金",
#     "expected_loss": "損切りに届いた時の損失の見込み(円。費用を含む)",
#     "margin": "使う証拠金(円)"
#   }
# }
@dataclass(frozen=True)
class Sizing:
    units: float
    reason: str
    sized_by: str = ""
    expected_loss: float = 0.0
    margin: float = 0.0


# {
#   "責務": {"size_order": "注文数量を、損失の上限と証拠金の上限の小さいほうにする"},
#   "処理": [
#     "入力の範囲と、レバレッジが固定の段階か調べる",
#     "1回の損失の上限と、同時の損失の残りの小さいほうを、(損切りの幅+費用)÷で数量にする",
#     "割り当てた証拠金×レバレッジ÷価格を、数量にする",
#     "小さいほうに重み(1を超える分は使わない)を掛け、最小数量の単位に切り下げ、",
#     "最小数量に満たなければ取引しない"
#   ],
#   "引数": {"item": "入力", "config": "リスクの設定"},
#   "戻り値": {"sizing": "数量と、決めた制約。取引しない場合はunitsが0"},
#   "補足": [
#     "損失の見込みは上限の保証ではありません。急変やすべりで超える場合があります",
#     "最小数量が分からない場合は、取引しません(数量の単位を確かめられないため)"
#   ]
# }
def size_order(item: SizeInput, config: RiskConfig) -> Sizing:
    values = (item.price, item.stop_width, item.cost, item.rate, item.margin, item.risk_base)
    if not all(math.isfinite(value) for value in values + (item.open_risk_used,)):
        return Sizing(0.0, "invalid")
    if not (item.price > 0 and item.stop_width > 0 and item.cost >= 0 and item.rate > 0):
        return Sizing(0.0, "invalid")
    if not (item.margin > 0 and item.risk_base > 0):
        return Sizing(0.0, "invalid")
    # nanは比較がFalseになるので、一緒に除ける
    if not item.weight > 0:
        return Sizing(0.0, "weight")
    if item.leverage not in allowed_leverages(item.venue, item.symbol, config):
        return Sizing(0.0, "leverage")
    if item.lot is None or not item.lot > 0:
        return Sizing(0.0, "no_lot")
    open_left = config.open_risk_share * item.risk_base - item.open_risk_used
    if not open_left > 0:
        return Sizing(0.0, "open_risk")
    loss_per_unit = (item.stop_width + item.cost) * item.rate
    trade_cap = config.trade_risk_share * item.risk_base
    limits = {
        "loss": trade_cap / loss_per_unit,
        "open_risk": open_left / loss_per_unit,
        "margin": item.margin * item.leverage / (item.price * item.rate),
    }
    sized_by = min(limits, key=lambda name: limits[name])
    # 重みは上限で決めた数量に掛ける。掛けた後の数量は、上限を超えない
    units = math.floor(limits[sized_by] * min(item.weight, 1.0) / item.lot + _TOLERANCE) * item.lot
    if units < item.lot * (1 - _TOLERANCE):
        return Sizing(0.0, "lot", sized_by)
    # 粒度が粗くて、最小の単位数に満たない商品は建てない
    if units < item.lot * item.min_units * (1 - _TOLERANCE):
        return Sizing(0.0, "granularity", sized_by)
    margin = units * item.price * item.rate / item.leverage
    return Sizing(units, "ok", sized_by, units * loss_per_unit, margin)


# {
#   "責務": {"exit_reason": "建玉を決済する条件に当たるかを調べ、理由を返す"},
#   "処理": [
#     "利用者の操作は、いつでも決済する",
#     "緊急停止中は、利用者の操作以外の自動の決済をしない",
#     "停止ルール、全決済の時刻、損切りの価格、予想の時間幅の順に調べる"
#   ],
#   "引数": {
#     "position": "建玉", "quote": "今の価格", "now_ms": "今の時刻",
#     "stop_price": "損切りの価格。なければNone", "horizon_min": "予想の時間幅(分)。なければNone",
#     "stop_rule": "運用モードの停止ルールで決済が決まったか",
#     "user": "利用者が決済を操作したか", "emergency": "緊急停止中か"
#   },
#   "戻り値": {"reason": "user、stop_rule、close_all、stop、horizonのどれか。決済しない場合はNone"},
#   "補足": [
#     "損切りは、業者側の逆指値でも働きます。この関数は、ソフトが価格を見て決済する条件です",
#     "予想の時間幅は、建てた時刻から数えます。全決済の時刻は日本時間の3時30分です"
#   ]
# }
def exit_reason(
    position: Position,
    quote: Quote,
    now_ms: int,
    *,
    stop_price: float | None,
    horizon_min: int | None,
    stop_rule: bool = False,
    user: bool = False,
    emergency: bool = False,
) -> str | None:
    if user:
        return "user"
    if emergency:
        return None
    if stop_rule:
        return "stop_rule"
    if now_ms >= int(next_close_all(position.entry_ms)):
        return "close_all"
    if stop_price is not None:
        price = float(quote.bid) if position.side > 0 else float(quote.ask)
        if position.side * (price - stop_price) <= 0:
            return "stop"
    if horizon_min is not None and now_ms >= position.entry_ms + horizon_min * MINUTE_MS:
        return "horizon"
    return None
