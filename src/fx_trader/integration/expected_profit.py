# {
#   "責務": {
#     "expected_profit": "予想(流れごとの平均損益・確率)から、費用(手数料・実測スプレッド・滑り・遅れ)と金額(資金・倍率・最小注文)を入れた『期待損益(bp・円)』と区間を出し、注文の可否・金額をそれで決める層"
#   },
#   "補足": [
#     "予想は値段の予想にすぎない。最終は『いくら稼げるか』で、その層の評価は expected_profit_eval.py で常時行う(docs/features/expected-profit.md)",
#     "流れの損益(pnl_bp)は1単位を建てた時のbp。費用が損益に入っていない流れ(手数料0の先行遅行)には、取引数×1回の追加費用を引く",
#     "期待損益は、第t日より前の履歴だけから、減衰つきの平均を0へ縮めて出す(未来を使わない)。区間は 平均 ± z×標準偏差/√有効日数",
#     "決め方: 期待損益が費用の一定割合に届かなければ見送り、区間の下限が負なら下限が負の度合いに応じて金額を縮め、下限が正なら満額",
#     "GMO公開APIのティッカー(スプレッド中央値bp): BTC2.7 ETH5.7 XRP4.1 SOL5.1 DOGE2.1。レバレッジ手数料はBTC/ETH/BCH/LTC/XRPが0、他の9銘柄が片道3bp(config/gmo_symbols.toml)"
#   ]
# }
import re
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from fx_trader.integration.streams import StreamBook
from fx_trader.integration.weighting import _wstats, decay_weights

# GMO公開API ticker の実測スプレッド中央値(bp)
SPREAD_BP = {"BTC": 2.7, "ETH": 5.7, "XRP": 4.1, "SOL": 5.1, "DOGE": 2.1}
# GMOのレバレッジ暗号14銘柄の手数料(片道、bp)と最小注文数量は config/gmo_symbols.toml(公開APIで確認した値)
_GMO = tomllib.loads(
    (Path(__file__).resolve().parents[3] / "config" / "gmo_symbols.toml").read_text(
        encoding="utf-8"
    )
)
FEE_ONEWAY_BP = {k: float(v) for k, v in _GMO["fee_oneway_bp"].items()}
MIN_UNITS = {k: float(v) for k, v in _GMO["min_units"].items()}
# FX21組のAPI注文の手数料(片道、bp)
FX_FEE_ONEWAY_BP = {k: float(v) for k, v in _GMO["fx_fee_oneway_bp"].items()}
# 最小注文の建玉(円)。BTC・ETHは config/predict.toml の最小数量×概算の価格。他は未確認なので仮定(1000円)
MIN_ORDER_JPY = {"BTC": 15_000.0, "ETH": 5_000.0, "XRP": 1_000.0, "SOL": 1_000.0, "DOGE": 1_000.0}
# 区間の幅(標準誤差の倍数)。adaptive方式と同じ
EP_Z = 1.0
# 期待損益が、1日の費用のこの割合に届かなければ見送る(モデルの誤差の余裕)
EP_COST_MARGIN = 0.25
_FX_RE = re.compile(r"(?<![A-Z])([A-Z]{3}_[A-Z]{3})(?![A-Z])")
_SYMBOL_RE = re.compile(
    r"(?<![A-Z])(" + "|".join(sorted(FEE_ONEWAY_BP, key=len, reverse=True)) + r")(?![A-Z])"
)


# {
#   "責務": {"CostModel": "損益に入っていない費用の見積もり(手数料・スプレッド・滑り・遅れ)を保持する"},
#   "フィールド": {
#     "spread_bp": "銘柄ごとのスプレッド(bp)", "fee_bp": "銘柄ごとの片道手数料(bp)", "slip_bp": "1回あたりの追加の滑り(bp、仮定)",
#     "delay_haircut": "遅れによる粗利の目減り割合(0〜1)", "spread_included": "損益が約定価格で、スプレッドを既に含むか",
#     "scale": "費用全体の倍率(感度の測定用)"
#   }
# }
@dataclass(frozen=True)
class CostModel:
    spread_bp: dict = field(default_factory=lambda: dict(SPREAD_BP))
    fee_bp: dict = field(default_factory=lambda: dict(FEE_ONEWAY_BP))
    slip_bp: float = 1.0
    delay_haircut: float = 0.0
    spread_included: bool = True
    scale: float = 1.0

    # {
    #   "責務": {"per_trade_bp": "1回の取引(往復)に、損益へ追加で引く費用(bp)を返す"},
    #   "処理": ["往復の手数料 + 滑り + (損益にスプレッドが入っていなければ)スプレッド、に倍率を掛ける"],
    #   "引数": {"symbol": "銘柄(不明ならNone)"},
    #   "戻り値": {"cost": "bp。銘柄が不明なら0(費用後の流れとして扱う)"}
    # }
    def per_trade_bp(self, symbol: str | None) -> float:
        if symbol is None:
            return 0.0
        fee = self.fee_bp.get(symbol, FX_FEE_ONEWAY_BP.get(symbol, 0.0))
        c = 2.0 * fee + self.slip_bp
        if not self.spread_included:
            c += self.spread_bp.get(symbol, 0.0)
        return float(c * self.scale)


# {
#   "責務": {"symbol_of": "流れの名前から、GMOのレバレッジ暗号14銘柄の名前を取り出す"},
#   "引数": {"name": "流れの名前"},
#   "戻り値": {"symbol": "銘柄。見つからなければNone"}
# }
def symbol_of(name: str) -> str | None:
    fx = _FX_RE.search(name)
    if fx:
        if fx.group(1) not in FX_FEE_ONEWAY_BP:
            raise ValueError(
                f"費用の表にないFXの組です: {fx.group(1)}(config/gmo_symbols.toml に足してください)"
            )
        return fx.group(1)
    m = _SYMBOL_RE.search(name)
    return m.group(1) if m else None


# {
#   "責務": {"attach_costs": "損益に費用が入っていない流れに、取引数×1回の追加費用を引いた『費用後の表』を返す"},
#   "処理": [
#     "対象の流れ(names、省略は全部)で銘柄が分かるものに、1回の費用を決める",
#     "稼働した日の損益 = 粗利×(1-遅れの目減り) - 取引数×1回の費用。稼働しない日は0のまま",
#     "取引数・1回の費用・銘柄を表に付ける(方式epの期待費用と最小注文の判定に使う)"
#   ],
#   "引数": {"book": "StreamBook(trades付き)", "model": "CostModel", "names": "対象の流れの名前の集合。Noneは全部"},
#   "戻り値": {"book": "pnlが費用後になった StreamBook"},
#   "エラー": {"ValueError": "表に取引数(trades)が無い"}
# }
def attach_costs(book: StreamBook, model: CostModel, names=None) -> StreamBook:
    if book.trades is None:
        raise ValueError("取引数(trades)の無い表には費用を付けられません")
    syms = tuple(symbol_of(n) for n in book.names)
    cost = np.array(
        [
            model.per_trade_bp(s) if (names is None or n in names) else 0.0
            for n, s in zip(book.names, syms, strict=True)
        ]
    )
    haircut = np.array(
        [model.delay_haircut if (names is None or n in names) else 0.0 for n in book.names]
    )
    net = np.where(
        book.active, book.pnl * (1.0 - haircut[None, :]) - book.trades * cost[None, :], 0.0
    )
    return replace(book, pnl=net, cost_bp=cost, symbols=syms)


# {
#   "責務": {"forecast_window": "履歴の窓から、流れごとの翌日の期待損益(縮め後)・区間の下限・標準偏差・有効日数・期待費用を返す"},
#   "処理": [
#     "稼働日だけの、減衰つき平均・標準偏差・有効日数を求める",
#     "平均を 有効日数/(有効日数+shrink_k) で0へ縮める",
#     "下限 = 縮めた平均 - EP_Z×標準偏差/√(有効日数+shrink_k)",
#     "期待費用 = 減衰つきの平均の取引数 × 1回の費用(表に費用が無ければ0)"
#   ],
#   "引数": {"x": "履歴の損益(日×流れ、費用後)", "act": "稼働(日×流れ)", "trades": "履歴の取引数(日×流れ)かNone", "cost_bp": "流れごとの1回の費用かNone", "halflife": "半減期(日)", "shrink_k": "縮めの有効日数", "min_active": "予想に必要な稼働日数"},
#   "戻り値": {"forecast": "mu・lower・sd・ne・exp_cost・okの配列の辞書(長さ=流れ数)"},
#   "補足": ["稼働日が足りない流れは ok=False(期待損益0)"]
# }
def forecast_window(x, act, trades, cost_bp, halflife: float, shrink_k: float, min_active: int):
    n = x.shape[1]
    mu, lower, sd, ne, exp_cost = (np.zeros(n) for _ in range(5))
    ok = np.zeros(n, dtype=bool)
    dw = decay_weights(len(x), halflife)
    for j in range(n):
        a = act[:, j]
        if a.sum() < max(min_active, 2):
            continue
        m, s, e = _wstats(x[a, j], dw[a])
        if s <= 1e-9:
            continue
        mu[j] = m * e / (e + shrink_k)
        sd[j], ne[j] = s, e
        lower[j] = mu[j] - EP_Z * s / (e + shrink_k) ** 0.5
        if trades is not None and cost_bp is not None:
            exp_cost[j] = float((dw[a] * trades[a, j]).sum() / dw[a].sum() * cost_bp[j])
        ok[j] = True
    return {"mu": mu, "lower": lower, "sd": sd, "ne": ne, "exp_cost": exp_cost, "ok": ok}


# {
#   "責務": {"size_fraction": "期待損益と区間の下限から、金額の割合(0〜1)を決める"},
#   "処理": [
#     "期待損益が、期待費用×EP_COST_MARGIN以下なら0(見送り)",
#     "区間の下限が0以上なら1(満額)",
#     "下限が負なら 期待損益/(期待損益-下限)(区間のうち正の側の割合)に縮める"
#   ],
#   "引数": {"mu": "縮めた期待損益", "lower": "区間の下限", "exp_cost": "期待費用"},
#   "戻り値": {"frac": "金額の割合(配列)"}
# }
def size_fraction(mu, lower, exp_cost):
    mu, lower, exp_cost = (np.asarray(v, dtype=float) for v in (mu, lower, exp_cost))
    take = mu > EP_COST_MARGIN * exp_cost
    take &= mu > 0
    shrink = np.where(lower >= 0, 1.0, mu / np.maximum(mu - lower, 1e-12))
    return np.where(take, np.clip(shrink, 0.0, 1.0), 0.0)


# {
#   "責務": {"ep_weights": "方式ep: 費用後の期待損益と区間から、流れの重みの素点(ケリー型 × 金額の割合)を返す"},
#   "処理": [
#     "forecast_windowで期待損益・下限・期待費用を出す",
#     "素点 = 金額の割合 × 縮めた期待損益 ÷ 分散。日シャープが min_sharpe 未満の流れは0"
#   ],
#   "引数": {"book": "StreamBook(pnlは費用後。trades・cost_bpがあれば期待費用に使う)", "lo": "窓の開始", "t": "日の位置(この日より前だけを使う)", "policy": "Policy"},
#   "戻り値": {"score": "流れごとの素点(0以上)"}
# }
def ep_weights(book: StreamBook, lo: int, t: int, policy) -> np.ndarray:
    x, act = book.pnl[lo:t], book.active[lo:t]
    tr = None if book.trades is None else book.trades[lo:t]
    f = forecast_window(
        x, act, tr, book.cost_bp, policy.halflife_days, policy.shrink_k, policy.min_active
    )
    frac = size_fraction(f["mu"], f["lower"], f["exp_cost"])
    sharpe = np.where(f["sd"] > 0, f["mu"] / np.where(f["sd"] > 0, f["sd"], 1.0), 0.0)
    score = (
        frac
        * np.maximum(f["mu"], 0.0)
        / np.where(f["sd"] > 0, f["sd"], 1.0) ** (2.0 * policy.ep_risk)
    )
    if policy.ep_power != 1.0:
        score = score**policy.ep_power
    return np.where(f["ok"] & (sharpe >= policy.min_sharpe), score, 0.0)


# {
#   "責務": {"realloc_min_order": "1回の建玉が最小注文に届かない流れを、弱い順に外し、残りへ配り直す"},
#   "処理": [
#     "建玉 = 総額N × 重み。最小注文に届かない流れのうち、届かない度合いが最大(建玉/最小注文が最小)の1本を外す",
#     "残りを合計1へ戻して上限(cap_fn)をかけ直し、全部が届くまで繰り返す",
#     "1本も残せなければ全部0(予算が最小注文より小さい)"
#   ],
#   "引数": {"w": "重み(合計1以下)", "symbols": "流れごとの銘柄", "n_total": "1回の建玉の総額(円)", "cap_fn": "合計1の重みへ上限をかける関数"},
#   "戻り値": {"w": "配り直した重み"}
# }
def realloc_min_order(w, symbols, n_total: float, cap_fn):
    w = np.array(w, dtype=float)
    floor = np.array([MIN_ORDER_JPY.get(s, 0.0) if s else 0.0 for s in symbols])
    for _ in range(len(w)):
        bad = (w > 0) & (n_total * w < floor)
        if not bad.any():
            break
        ratio = np.where(bad, n_total * w / np.where(floor > 0, floor, 1.0), np.inf)
        w[int(np.argmin(ratio))] = 0.0
        if w.sum() <= 0:
            break
        w = cap_fn(w)
    return w


# {
#   "責務": {"yen_days": "重みを円の建玉に直し、最小注文と日の損失上限を入れた日ごとの円の損益を返す"},
#   "処理": [
#     "1回の建玉の総額 N = 割合 × 倍率 × 予算。流れjの1回の建玉 = N × 重みj",
#     "最小注文(銘柄ごと)に届かない流れは建てない",
#     "日の円の損益 = Σ 建玉 × 損益bp × 1e-4。日の損失は予算×cap で止める"
#   ],
#   "引数": {"net_pnl": "日×流れの費用後の損益(bp)", "weights": "日×流れの重み", "symbols": "流れごとの銘柄(Noneは制約なし)", "budget": "予算(円)", "frac": "1回の割合", "lev": "倍率", "cap": "日の損失上限(予算に対する割合)"},
#   "戻り値": {"yen": "日ごとの円の損益", "skipped": "最小注文で建てられなかった(日,流れ)の数"}
# }
def yen_days(net_pnl, weights, symbols, budget: float, frac: float, lev: float, cap: float):
    n_total = frac * lev * budget
    notional = weights * n_total
    floor = np.array(
        [MIN_ORDER_JPY.get(s, 0.0) if s else 0.0 for s in (symbols or [None] * weights.shape[1])]
    )
    can = (notional >= floor[None, :]) & (weights > 0)
    skipped = int(((weights > 0) & ~can).sum())
    yen = (np.where(can, notional, 0.0) * net_pnl * 1e-4).sum(1)
    return np.maximum(yen, -cap * budget), skipped


# {
#   "責務": {"plan_orders": "次の日の注文計画を、期待損益(bp・円・区間)と可否・金額つきで返す"},
#   "処理": [
#     "表の全期間を履歴として、各流れの期待損益・区間・期待費用を出す",
#     "重み(ep方式、上限適用)から1回の建玉(円)を決め、最小注文に届かなければ見送り",
#     "行ごとに 期待損益(円)= 建玉 × 期待bp(1日の合計) × 1e-4 と、下限の円も出す"
#   ],
#   "引数": {"book": "費用後のStreamBook", "policy": "Policy", "budget": "予算(円)", "frac": "1回の割合", "lev": "倍率"},
#   "戻り値": {"orders": "行の一覧。action は take/shrink/skip、reason は日本語の理由"},
#   "補足": ["注文は送らない。表示と記録のための計画"]
# }
def plan_orders(book: StreamBook, policy, budget: float, frac: float, lev: float) -> list[dict]:
    from fx_trader.integration.combiner import _cap_weights

    t = len(book.days)
    lo = max(0, t - policy.lookback_days)
    tr = None if book.trades is None else book.trades[lo:t]
    f = forecast_window(
        book.pnl[lo:t], book.active[lo:t], tr, book.cost_bp,
        policy.halflife_days, policy.shrink_k, policy.min_active,
    )  # fmt: skip
    fr = size_fraction(f["mu"], f["lower"], f["exp_cost"])
    w = ep_weights(book, lo, t, policy)
    w = _cap_weights(w / w.sum(), book.groups, policy) if w.sum() > 0 else w
    n_total = frac * lev * budget
    rows = []
    for j, name in enumerate(book.names):
        if not f["ok"][j]:
            continue
        sym = book.symbols[j] if book.symbols else None
        notional = float(w[j] * n_total)
        if f["mu"][j] <= 0 or fr[j] == 0:
            action, reason = "skip", "期待損益が費用の余裕に届かない"
        elif notional < (MIN_ORDER_JPY.get(sym, 0.0) if sym else 0.0):
            action, reason = "skip", "最小注文に届かない"
        elif f["lower"][j] < 0:
            action, reason = "shrink", "区間の下限が負なので金額を縮める"
        else:
            action, reason = "take", "区間の下限が正"
        # 日の損益bpは1日の合計なので、1回の建玉×1e-4を掛ければ円になる
        k = notional * 1e-4 if action != "skip" else 0.0
        rows.append(
            {
                "stream": name, "action": action, "reason": reason, "weight": float(w[j]),
                "notional_jpy": notional if action != "skip" else 0.0,
                "expected_bp": float(f["mu"][j]), "lower_bp": float(f["lower"][j]),
                "expected_cost_bp": float(f["exp_cost"][j]),
                "expected_yen": float(k * f["mu"][j]), "lower_yen": float(k * f["lower"][j]),
            }
        )  # fmt: skip
    return sorted(rows, key=lambda r: -r["expected_yen"])


# {
#   "責務": {"expected_from_forecast": "予想(上がる確率p・期待される値幅)から、費用と金額を入れた期待損益(bp・円)と区間、注文の可否・金額を出す(予想の層 predict/expected_value.py と decision.py の次の段)"},
#   "処理": [
#     "期待幅(bp) = (2p-1) × 予想される値幅(bp)。向きは符号(predict.decision.beyond_costと同じ規則で、費用を超える時だけ建てる)",
#     "往復の費用 = 手数料 + 滑り + スプレッド(中値の予想なので、損益にスプレッドは入っていない)。期待損益 = |期待幅| - 費用",
#     "標準誤差 = √((2×値幅)²×p(1-p)/標本数 + ((2p-1)×値幅×値幅の誤差率)²)。下限 = 期待損益 - z×標準誤差",
#     "金額の割合はsize_fraction(見送り・縮め・満額)。建玉 = 予算上限 × 割合。最小注文に届かなければ見送り",
#     "期待損益(円) = 建玉 × 期待損益(bp) × 1e-4。下限の円も出す"
#   ],
#   "引数": {
#     "prob_up": "上がる確率(配列)", "magnitude_bp": "予想される値幅(bp、配列)", "symbol": "銘柄(費用・最小注文の表引き)",
#     "model": "CostModel。省略は損益にスプレッドが入っていない前提", "n_eff": "確率の較正に使った有効な標本数", "mag_cv": "値幅の誤差率(予想の相対誤差)",
#     "max_notional_jpy": "1回の建玉の上限(円)", "z": "区間の幅(標準誤差の倍数)"
#   },
#   "戻り値": {"out": "side・edge_bp・cost_bp・net_bp・lower_bp・frac・notional_jpy・expected_yen・lower_yen・actionの辞書(配列)"},
#   "補足": ["actionは、take(下限が正)・shrink(下限が負で縮める)・skip(費用の余裕に届かない・最小注文に届かない)"]
# }
def expected_from_forecast(
    prob_up,
    magnitude_bp,
    symbol,
    model=None,
    n_eff=200.0,
    mag_cv=0.3,
    max_notional_jpy=200_000.0,
    z=EP_Z,
):
    from fx_trader.predict.decision import beyond_cost

    model = model or CostModel(spread_included=False)
    p = np.asarray(prob_up, dtype=float)
    m = np.asarray(magnitude_bp, dtype=float)
    cost = model.per_trade_bp(symbol)
    edge = (2.0 * p - 1.0) * m
    side = beyond_cost(edge, np.full_like(edge, cost))
    net = np.abs(edge) - cost
    se = np.sqrt(
        (2.0 * m) ** 2 * p * (1.0 - p) / max(n_eff, 1.0) + ((2.0 * p - 1.0) * m * mag_cv) ** 2
    )
    lower = net - z * se
    frac = np.where(side != 0, size_fraction(net, lower, np.full_like(net, cost)), 0.0)
    notional = frac * max_notional_jpy
    floor = MIN_ORDER_JPY.get(symbol, 0.0) if symbol else 0.0
    notional = np.where(notional >= floor, notional, 0.0)
    frac = np.where(notional > 0, frac, 0.0)
    action = np.where(frac == 0, "skip", np.where(lower < 0, "shrink", "take"))
    return {
        "side": side, "edge_bp": edge, "cost_bp": np.full_like(edge, cost), "net_bp": net,
        "lower_bp": lower, "frac": frac, "notional_jpy": notional,
        "expected_yen": notional * net * 1e-4, "lower_yen": notional * lower * 1e-4, "action": action,
    }  # fmt: skip


# {
#   "責務": {"decide_from_forecast": "他の層(ゲート工場など)が出した、較正済みの期待損益(純bp)・下限・期待費用を受け取り、建てる/縮める/見送るの金額と円の期待損益を返す(較正と場面の条件づけは呼ぶ側の責務)"},
#   "処理": ["size_fractionで金額の割合を決める", "建玉 = 割合 × 基準の建玉。最小注文(銘柄)に届かなければ見送り", "期待損益(円) = 建玉 × 純bp × 1e-4。下限の円も出す"],
#   "引数": {"mu_net_bp": "較正済みの期待損益(純、bp)", "lower_bp": "較正済みの区間の下限", "exp_cost_bp": "期待費用(bp)", "symbol": "銘柄(最小注文の表引き)", "notional_jpy": "基準の建玉(円)"},
#   "戻り値": {"out": "frac・notional_jpy・expected_yen・lower_yen・action(take/shrink/skip)の辞書"}
# }
def decide_from_forecast(mu_net_bp, lower_bp, exp_cost_bp, symbol, notional_jpy):
    mu, lo = np.asarray(mu_net_bp, dtype=float), np.asarray(lower_bp, dtype=float)
    frac = size_fraction(mu, lo, exp_cost_bp)
    floor = MIN_ORDER_JPY.get(symbol, 0.0) if symbol else 0.0
    notional = np.where(frac * notional_jpy >= floor, frac * notional_jpy, 0.0)
    frac = np.where(notional > 0, frac, 0.0)
    action = np.where(frac == 0, "skip", np.where(lo < 0, "shrink", "take"))
    return {
        "frac": frac, "notional_jpy": notional, "expected_yen": notional * mu * 1e-4,
        "lower_yen": notional * lo * 1e-4, "action": action,
    }  # fmt: skip
