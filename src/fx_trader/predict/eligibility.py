# {
#   "責務": {"eligibility": "株式とETFが、今の予算と価格で取引の対象にできるかを判定する"},
#   "補足": [
#     "費用が高い(値段が高い)株は、統計と記録は取るが、取引の対象からは除きます",
#     "判定は、最小数量で切り下げて建てられなければ建てない規則(portfolioとrisk)が土台です",
#     "予算や価格が変われば結果も変わるので、見直しの周期ごとに呼び直します",
#     "FXと暗号資産には使いません"
#   ]
# }
import math
from dataclasses import dataclass

# 数量の計算の誤差の許し。portfolioとtrading/riskと同じ値
_TOLERANCE = 1e-9
# 除外の理由の名前と、表示の言葉
BUDGET = "budget"
RISK = "risk"
GRANULARITY = "granularity"
REASON_TEXT = {BUDGET: "予算", RISK: "1回の損失", GRANULARITY: "粒度"}


# {
#   "責務": {"Eligibility": "取引の適格性の判定結果を表す"},
#   "フィールド": {
#     "eligible": "取引の対象にできるか",
#     "reason": "除外の理由(budget、risk、granularity)。適格ならNone",
#     "units": "上限の内で建てられる単位数(最小数量の何個分か)。0なら1単位も建てられない",
#     "unit_margin_yen": "1単位の必要証拠金(円)", "unit_loss_yen": "1単位の損失(円。費用を含む)"
#   }
# }
@dataclass(frozen=True)
class Eligibility:
    eligible: bool
    reason: str | None
    units: int
    unit_margin_yen: float
    unit_loss_yen: float


# {
#   "責務": {"judge": "1単位の必要証拠金と損失から、取引の適格性を判定する"},
#   "処理": [
#     "1単位の必要証拠金(価格×最小数量÷レバレッジ)と損失((損切りの幅+費用)×最小数量)を求める",
#     "1銘柄の証拠金の上限に1単位が収まらなければ、予算で除く",
#     "1回の損失の上限に1単位が収まらなければ、1回の損失で除く",
#     "2つの上限の内で建てられる単位数が下限未満なら、粒度で除く"
#   ],
#   "引数": {
#     "price_yen": "1株の価格(円)", "stop_width_yen": "1株の損切りの幅(円)",
#     "cost_yen": "1株の往復の費用の見込み(円)", "lot": "最小数量(株)",
#     "budget_yen": "基準予算(円)", "symbol_share": "1銘柄の証拠金の、基準予算に対する上限",
#     "trade_risk_share": "1回の損失の、基準予算に対する上限", "leverage": "レバレッジ(株は1)",
#     "min_units": "建てられる単位数の下限"
#   },
#   "戻り値": {"result": "判定結果"},
#   "エラー": {"ValueError": "価格、損切りの幅、最小数量、予算が正の有限の数でない"}
# }
def judge(
    *,
    price_yen: float,
    stop_width_yen: float,
    cost_yen: float,
    lot: float,
    budget_yen: float,
    symbol_share: float,
    trade_risk_share: float,
    leverage: float,
    min_units: int,
) -> Eligibility:
    values = (price_yen, stop_width_yen, lot, budget_yen, leverage)
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("価格、損切りの幅、最小数量、予算、レバレッジは正の有限の数にします")
    if not (math.isfinite(cost_yen) and cost_yen >= 0):
        raise ValueError("費用は0以上の有限の数にします")
    margin = price_yen * lot / leverage
    loss = (stop_width_yen + cost_yen) * lot
    by_margin = budget_yen * symbol_share / margin
    by_loss = budget_yen * trade_risk_share / loss
    units = math.floor(min(by_margin, by_loss) + _TOLERANCE)
    if by_margin < 1 - _TOLERANCE:
        return Eligibility(False, BUDGET, 0, margin, loss)
    if by_loss < 1 - _TOLERANCE:
        return Eligibility(False, RISK, 0, margin, loss)
    if units < min_units:
        return Eligibility(False, GRANULARITY, units, margin, loss)
    return Eligibility(True, None, units, margin, loss)


# {
#   "責務": {"exclusion_text": "除外の理由を、レポートと配分の表示の文にする"},
#   "処理": ["除外(理由: 予算)の形にする"],
#   "引数": {"reason": "budget、risk、granularityのどれか"},
#   "戻り値": {"text": "表示の文"}
# }
def exclusion_text(reason: str) -> str:
    return f"除外(理由: {REASON_TEXT[reason]})"
