"""段階Aの取引器。保存した予想だけを受けて、円の損益を測る。

設計: docs/features/stage-a-trader.md
予想の精度は fx_trader.predict.accuracy_stage_a_store.accuracy_table の表、円の損益はこの出力の表で、別々に持つ。
取引のルール(TradeRule)の値は測定の前に固定した定数を既定値に持つ(下の定数ブロック。根拠は設計書)。
保留(2026-08-29以降)の行は読まない。
"""

from __future__ import annotations

import datetime as dt
import json
import math
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fx_trader.costs import Cost, load_cost_model, load_fx_cost_model, roundtrip_cost_bp
from fx_trader.costs.canonical import VENUE, VENUE_FX
from fx_trader.predict.accuracy_stage_a import guard_period
from fx_trader.predict.accuracy_stage_a_store import TRADER_FIELDS, read_prediction_rows

# 取引器が読む行の項目(予想の項目に、判断時の円レート quote_jpy を足す)
ROW_FIELDS = (*TRADER_FIELDS, "quote_jpy")

SCOREBOARD_TOML = Path(__file__).resolve().parents[3] / "config" / "scoreboard.toml"
GMO_SYMBOLS_TOML = Path(__file__).resolve().parents[3] / "config" / "gmo_symbols.toml"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000

# --- 測定の前に固定した取引ルールの値(設計: docs/features/stage-a-trader.md) ---
# 建てる条件(測定の前に固定。設計: docs/features/prediction-entry.md の「期待値と費用」。確率だけの下限は置かない)
#   edge_bp = (2p - 1) x sigma_bp - roundtrip_cost_bp   (p は向きに合う予想の確率、sigma_bp は損切りと同じ直前20本の標準偏差のbp)
#   edge_bp > (EDGE_MARGIN - 1) x roundtrip_cost_bp の時だけ、予想の向きに建てる。満たさなければ skipped["edge_below_cost"]
EDGE_MARGIN = (
    1.0  # 余裕の倍率(config/predict.toml の edge_margin の既定と同じ。結果を見て調整しない)
)
EDGE_FORMULA = "(2p - 1) * sigma_bp > edge_margin * roundtrip_cost_bp"
STOP_STD_MULT = 1.0  # 損切りの幅 = 直前の変化の標準偏差のこの倍
STOP_STD_WINDOW = 20  # 標準偏差を取る直前の足の本数(建てる足より前だけ)
POSITION_SHARE = 1.0  # 1組あたりの建玉 = 資本のこの倍(元手10万円なら10万円相当)。判断・仮想の口座は1倍(docs/features/risk-and-allocation.md)
MAX_LEVERAGE = 1.0  # 倍率の上限(組ごとの資本。組をまたぐ資本の共有はしない)。2倍は別の研究用で、この測定には使わない
FX_MIN_UNITS = 100.0  # 為替の最小注文(単位)。config/forced_flows.toml の [money] min_units と同じ。切り下げ、届かなければ見送り(最小未満)
DAY_BOUNDARY_JST_HOUR = 7  # 最悪の日の区切り(日本時間7時。docs/requirements.md。保存はUTC)
DELAY_BARS = 0  # 約定の遅れ(足の本数)
JST_MS = 9 * HOUR_MS
SKIP_LABELS = {
    "direction": "向き0", "prob": "確率不足", "min_order": "最小未満", "ruin": "資本なし",
    "warmup": "損切り幅の履歴不足", "edge_below_cost": "費用に届かない", "no_rate": "換算の値が無い",
}  # fmt: skip


# {
#   "責務": "取引のルール。既定値は測定の前に固定した定数(EDGE_MARGIN など)",
#   "フィールド": {
#     "min_prob": "建てる確率の下限(向きに合う予想の確率)。既定None(確率だけの下限は置かない)",
#     "stop_log": "損切りの幅を固定する時の値(対数の変化、正)。Noneなら建てる足より前の stop_window 本の標準偏差の stop_k 倍",
#     "share": "資本に対する1回の建玉の割合(正)。既定1.0",
#     "min_units": "最小注文の数量(単位)。既定は為替の100(FX_MIN_UNITS)。Noneなら最小注文を使わない(仮定として出力に印を付ける)",
#     "stop_k": "損切りの幅の標準偏差に掛ける倍率。既定1.0",
#     "stop_window": "標準偏差を取る直前の本数。既定20",
#     "max_leverage": "倍率の上限(設定の上限とのうち小さい方)。既定1.0。Noneなら設定の上限だけ",
#     "cost_gate": "Trueなら費用を引いた期待の利幅(EDGE_FORMULA)が正の時だけ建てる。既定True",
#     "edge_margin": "費用に掛ける余裕の倍率(1以上)。既定1"
#   }
# }
@dataclass(frozen=True)
class TradeRule:
    min_prob: float | None = None
    stop_log: float | None = None
    share: float = POSITION_SHARE
    min_units: float | None = FX_MIN_UNITS
    stop_k: float = STOP_STD_MULT
    stop_window: int = STOP_STD_WINDOW
    max_leverage: float | None = MAX_LEVERAGE
    cost_gate: bool = True
    edge_margin: float = EDGE_MARGIN


# {
#   "責務": "資本と倍率の上限(config/scoreboard.toml の値)",
#   "フィールド": {"capital_jpy": "元手(円)", "leverage_limit": "倍率の上限"}
# }
@dataclass(frozen=True)
class Limits:
    capital_jpy: float
    leverage_limit: float


# {
#   "責務": {"load_limits": "元手と資産ごとの倍率の上限を設定から読む(数字を写さない)"},
#   "処理": ["scoreboard.toml を読み、capital_jpy と資産の leverage_limit を取り出す"],
#   "引数": {"asset": "fx|crypto", "path": "設定のパス。Noneなら既定"},
#   "戻り値": {"limits": "Limits"},
#   "エラー": {"KeyError": "知らない資産"}
# }
def load_limits(asset: str, path: Path | None = None) -> Limits:
    with open(path or SCOREBOARD_TOML, "rb") as f:
        cfg = tomllib.load(f)
    return Limits(float(cfg["capital_jpy"]), float(cfg["markets"][asset]["leverage_limit"]))


# {
#   "責務": {"min_units_for": "資産・銘柄ごとの最小注文の数量を返す"},
#   "処理": ["為替はFX_MIN_UNITS(100)", "暗号資産は config/gmo_symbols.toml の [min_units] を銘柄名(_JPYを外す)で引く"],
#   "引数": {"asset": "fx|crypto", "symbol": "銘柄", "path": "設定のパス。Noneなら既定"},
#   "戻り値": {"units": "最小注文の数量"},
#   "エラー": {"KeyError": "設定に無い暗号資産の銘柄"}
# }
def min_units_for(asset: str, symbol: str, path: Path | None = None) -> float:
    if asset == "fx":
        return FX_MIN_UNITS
    with open(path or GMO_SYMBOLS_TOML, "rb") as f:
        table = tomllib.load(f)["min_units"]
    return float(table[symbol.removesuffix("_JPY")])


# {
#   "責務": {"rule_for": "資産・銘柄に合う最小注文を入れた既定のTradeRuleを返す"},
#   "処理": ["min_units_for の値を min_units に入れ、他は固定の既定値のまま"],
#   "引数": {"asset": "fx|crypto", "symbol": "銘柄"},
#   "戻り値": {"rule": "TradeRule"}
# }
def rule_for(asset: str, symbol: str) -> TradeRule:
    return TradeRule(min_units=min_units_for(asset, symbol))


# {
#   "責務": {"quote_currency": "銘柄の見積通貨(為替はUSD_JPYのJPY、EUR_USDのUSD。暗号資産は円建て)"},
#   "処理": ["為替は銘柄の後ろの3字", "暗号資産は JPY"],
#   "引数": {"asset": "fx|crypto", "symbol": "銘柄"},
#   "戻り値": {"currency": "見積通貨の3字"}
# }
def quote_currency(asset: str, symbol: str) -> str:
    return symbol.split("_")[-1] if asset == "fx" else "JPY"


# {
#   "責務": {"_jpy_per_quote": "行の見積通貨を円に直す倍率を返す(円建ては1.0)"},
#   "処理": ["見積通貨がJPYなら1.0", "それ以外は行の quote_jpy(判断時の換算の値)を使う。無い・有限の正でなければ None"],
#   "引数": {"row": "取引器の行", "asset": "fx|crypto"},
#   "戻り値": {"rate": "円/見積通貨、または None(換算できない)"}
# }
def _jpy_per_quote(row: dict, asset: str) -> float | None:
    if quote_currency(asset, row["symbol"]) == "JPY":
        return 1.0
    rate = row.get("quote_jpy")
    if rate is None or not (math.isfinite(rate) and rate > 0):
        return None
    return float(rate)


# {
#   "責務": {"attach_quote_jpy": "各行に、判断時刻以前の最後の見積通貨の円レート(USD_JPY等の終値)を付ける。後の時刻の値は使わない"},
#   "処理": [
#     "見積通貨がJPYの行は quote_jpy=1.0",
#     "それ以外は rate_bars(同じ足の時刻 t_end と終値 c)で t_decide 以前の最後の足を探す",
#     "その足の終わりが t_decide より step_ms を超えて古ければ、換算しない(None)"
#   ],
#   "引数": {"rows": "取引器の行(asset,symbol,t_decide を使う)", "rate_bars": "見積通貨の円レートの足({t_end, c})。JPY建てなら None でよい", "step_ms": "足の長さ(ms)"},
#   "戻り値": {"rows": "quote_jpy を付けた行の新しいリスト"},
#   "補足": "見積通貨が非円で rate_bars が無い行は quote_jpy=None になる。取引器は最小注文が有効(min_units が正)な時だけ、これを no_rate として見送る(最小注文が無効なら換算を使わず建てる)"
# }
def attach_quote_jpy(rows: list[dict], rate_bars: dict | None, step_ms: int) -> list[dict]:
    t_end = np.asarray(rate_bars["t_end"]) if rate_bars is not None else None
    close = np.asarray(rate_bars["c"], dtype=float) if rate_bars is not None else None
    out = []
    for r in rows:
        q = dict(r)
        if quote_currency(r["asset"], r["symbol"]) == "JPY":
            q["quote_jpy"] = 1.0
        elif t_end is None or len(t_end) == 0:
            q["quote_jpy"] = None
        else:
            # 判断時刻以前の最後の足(右側で探す。後の足は使わない)
            i = int(np.searchsorted(t_end, r["t_decide"], side="right")) - 1
            if i < 0 or int(t_end[i]) < int(r["t_decide"]) - step_ms:
                q["quote_jpy"] = None
            else:
                v = float(close[i])
                q["quote_jpy"] = v if math.isfinite(v) and v > 0 else None
        out.append(q)
    return out


# {
#   "責務": {"default_cost": "費用の正本(roundtrip_cost_bp)で、1回の往復の費用の内訳を返す"},
#   "処理": ["FXは区分gmo_fx、暗号資産はgmo_leverage", "暗号資産の銘柄名の _JPY を外す", "費用は往復の正本の値をそのまま使う(始値に二重に足さない。遅れは0で、次の足の始値への約定がそれを表す)"],
#   "引数": {"asset": "fx|crypto", "symbol": "銘柄", "ts_ms": "建てた時刻", "notional": "建玉(円)", "hold_ms": "保有(ms)"},
#   "戻り値": {"cost": "Cost"}
# }
def default_cost(asset: str, symbol: str, ts_ms: int, notional: float, hold_ms: int) -> Cost:
    if asset == "fx":
        model, venue, name = _fx_model(), VENUE_FX, symbol
    else:
        model, venue, name = _crypto_model(), VENUE, symbol.removesuffix("_JPY")
    return roundtrip_cost_bp(name, venue, ts_ms, notional, hold_ms, model=model)


_MODELS: dict = {}


# {
#   "責務": {"_fx_model": "FXの費用の模型を1回だけ読む"},
#   "処理": ["未読なら load_fx_cost_model で読み、キャッシュを返す"],
#   "引数": [],
#   "戻り値": {"model": "CostModel"}
# }
def _fx_model():
    if "fx" not in _MODELS:
        _MODELS["fx"] = load_fx_cost_model()
    return _MODELS["fx"]


# {
#   "責務": {"_crypto_model": "暗号資産の費用の模型を1回だけ読む"},
#   "処理": ["未読なら load_cost_model で読み、キャッシュを返す"],
#   "引数": [],
#   "戻り値": {"model": "CostModel"}
# }
def _crypto_model():
    if "crypto" not in _MODELS:
        _MODELS["crypto"] = load_cost_model()
    return _MODELS["crypto"]


# {
#   "責務": {"_validate": "ルールと入力の行を検査する"},
#   "処理": ["ルールの値が有限の正か(edge_marginは有限の1以上)", "行は1組だけか", "判断の時刻の順で、決済が次の判断より前か", "保留の行が無いか", "次の足の始値o1が有限の正か(無ければ終値で代用せず止める)", "暦の足(期待の本数exp1が正でない)は未対応"],
#   "引数": {"rows": "予想の行", "rule": "TradeRule", "asset": "資産"},
#   "戻り値": {"rows": "取引器が読む項目だけを持つ行(判断の時刻順)"},
#   "エラー": {"ValueError": "値が不正・複数の組・重なり・始値の無い行・暦の足", "HoldoutError": "保留の行"}
# }
def _validate(rows: list[dict], rule: TradeRule, asset: str) -> list[dict]:
    for name in ("stop_log", "share", "stop_k", "max_leverage"):
        v = getattr(rule, name)
        if v is None and name in ("stop_log", "max_leverage"):
            continue
        if not (math.isfinite(v) and v > 0):
            raise ValueError(f"{name}は有限の正の値です")
    if not (math.isfinite(rule.edge_margin) and rule.edge_margin >= 1.0):
        raise ValueError("edge_marginは有限の1以上です")
    if rule.stop_window < 2:
        raise ValueError("stop_windowは2以上です")
    if rule.min_prob is not None and not (0.0 <= rule.min_prob <= 1.0):
        raise ValueError("min_probは0以上1以下です")
    if rule.min_units is not None and not (math.isfinite(rule.min_units) and rule.min_units >= 0):
        raise ValueError("min_unitsは0以上です")
    # 取引器は決まった項目だけを読む(答えの区分・当たり・答えの確率は見ない)
    rows = sorted(({k: r.get(k) for k in ROW_FIELDS} for r in rows), key=lambda r: r["t_decide"])
    if len({tuple(r[k] for k in ("asset", "symbol", "frame", "rep", "group")) for r in rows}) > 1:
        raise ValueError("取引器へ渡す予想は、1組(銘柄・足・持ち方・群)だけです")
    guard_period([r["t_exit"] for r in rows], asset)
    for a, b in zip(rows, rows[1:], strict=False):
        if a["t_exit"] > b["t_decide"]:
            raise ValueError("決済が次の判断より後です(建玉が重なります)")
    for r in rows:
        if r["t_exit"] <= r["t_decide"]:
            raise ValueError("決済の時刻が判断の時刻以前です")
        o1 = r.get("o1")
        if o1 is None or not (math.isfinite(o1) and o1 > 0):
            raise ValueError("次の足の始値(o1)が無い行があります。終値で代用しません")
        exp1, n1 = r.get("exp1"), r.get("n1")
        if exp1 is None or exp1 <= 0 or n1 is None:
            raise ValueError("暦の足は未対応です(期待の1分本数が決まらないため)")
    return rows


# {
#   "責務": {"run_trader": "保存した予想を判断の時刻順に進め、円の損益を測る"},
#   "処理": [
#     "資本に対し share を掛けた建玉。倍率の上限(設定とmax_leverageの小さい方)×資本を超えないよう切り詰める",
#     "損切りの幅は stop_log があればそれ、なければ建てる足より前の stop_window 本の変化の標準偏差×stop_k(足りない・0なら見送り)",
#     "最小注文(数量×判断時の価格×見積通貨の円レート)の単位へ切り下げ、届かなければ建てない。最小注文が有効(min_units が正)な時だけ、円レートが無い非円建ての行は建てず no_rate と数える(無効なら換算は不要で建てる)",
#     "向きが0、または確率が下限未満なら建てない",
#     "建値は次の足の始値o1(判断の足の終値で確定し、次の足の始値で約定する)",
#     "損切りの価格は判断の終値c0基準。次の足の始値が既に損切りを越えていれば始値で決済(窓あき、理由gap)",
#     "次の足の観測した高安が損切りに届けば損切りの価格で決済(理由stop)。順序は1分足の本数で判定する",
#     "次の足の1分が欠けていて(n1<exp1)損切りに届いたか分からない足は順序不明。unknown=favourableならc1で決済、unfavourableなら損切りの価格で決済(理由stop_unknown)",
#     "どちらも届かなければ足の終わりの終値c1で決済(理由bar_end)。損益は建値と決済の差で出す",
#     "費用は費用の正本の往復費用をそのまま引く(始値に二重に足さない)。損益で資本を複利にする",
#     "判断は、その行の予想の項目と、それ以前の決済の結果だけで決める(次の足の値は建てる判断に使わない)"
#   ],
#   "引数": {
#     "rows": "予想の行(1組)", "rule": "TradeRule", "asset": "fx|crypto", "limits": "Limits。Noneなら設定から読む",
#     "cost_fn": "(asset,symbol,ts_ms,notional,hold_ms)→Cost。Noneなら費用の正本",
#     "unknown": "順序不明の足の扱い。favourable(損切りを見ない)かunfavourable(損切りに届いたとみなす)"
#   },
#   "戻り値": {"result": "summary(件数・最悪の日・費用の内訳・順序不明と窓あきの件数・仮定の印),trades,daily。精度の項目は持たない"},
#   "エラー": {"ValueError": "不正な入力・始値の無い行・暦の足・unknownが不正", "HoldoutError": "保留の行"}
# }
def run_trader(
    rows: list[dict],
    rule: TradeRule,
    asset: str,
    limits: Limits | None = None,
    cost_fn: Callable[..., Cost] | None = None,
    unknown: str = "favourable",
) -> dict:
    if unknown not in ("favourable", "unfavourable"):
        raise ValueError("unknownは favourable か unfavourable です")
    limits = limits or load_limits(asset)
    cost_fn = cost_fn or default_cost
    rows = _validate(rows, rule, asset)
    equity = limits.capital_jpy
    trades: list[dict] = []
    skipped = {
        "direction": 0,
        "prob": 0,
        "min_order": 0,
        "ruin": 0,
        "warmup": 0,
        "edge_below_cost": 0,
        "no_rate": 0,
    }
    for i, r in enumerate(rows):
        if equity <= 0:
            skipped["ruin"] += 1
            continue
        side = int(r["pred_dir"])
        if side == 0:
            skipped["direction"] += 1
            continue
        if rule.min_prob is not None and (r["p_pred"] is None or r["p_pred"] < rule.min_prob):
            skipped["prob"] += 1
            continue
        stop_log = _stop_log(rows, i, rule)
        if stop_log is None:
            skipped["warmup"] += 1
            continue
        lev = min(limits.leverage_limit, rule.max_leverage or limits.leverage_limit)
        notional = min(rule.share, lev) * equity
        if rule.min_units:
            # 最小注文の単位(数量 x 価格)を円へ直す。価格は取引通貨の値なので、判断時の見積通貨の円レートを掛ける
            rate = _jpy_per_quote(r, asset)
            if rate is None:
                skipped["no_rate"] += 1  # 換算の値が無い時は建てない(USDを円として扱わない)
                continue
            unit_jpy = rule.min_units * r["c0"] * rate
            notional = math.floor(notional / unit_jpy + 1e-9) * unit_jpy
        if notional <= 0:
            skipped["min_order"] += 1
            continue
        hold_ms = int(r["t_exit"] - r["t_decide"])
        cost = cost_fn(asset, r["symbol"], int(r["t_decide"]), notional, hold_ms)
        edge_bp = None
        if rule.cost_gate:
            sigma = _sigma_log(rows, i, rule)
            if r["p_pred"] is None or sigma is None:
                skipped["warmup" if sigma is None else "prob"] += 1
                continue
            edge_bp = (2.0 * r["p_pred"] - 1.0) * sigma * 1e4 - rule.edge_margin * cost.total_bp
            if not edge_bp > 0:
                skipped["edge_below_cost"] += 1
                continue
        c0 = r["c0"]
        entry_px = r["o1"]  # 建値は次の足の始値
        stop_px = c0 * math.exp(-side * stop_log)  # 損切りの価格は判断の終値基準
        gap = entry_px <= stop_px if side > 0 else entry_px >= stop_px
        observed = r["lo1"] <= stop_px if side > 0 else r["hi1"] >= stop_px
        partial = r["n1"] < r["exp1"]  # 次の足の1分が欠けている
        order_unknown = partial and not gap and not observed
        if gap:
            exit_px, reason = entry_px, "gap"
        elif observed:
            exit_px, reason = stop_px, "stop"
        elif order_unknown and unknown == "unfavourable":
            exit_px, reason = stop_px, "stop_unknown"
        else:
            exit_px, reason = r["c1"], "bar_end"
        gross = notional * side * (exit_px / entry_px - 1.0)
        yen = {
            k: notional * getattr(cost, f"{k}_bp") / 1e4
            for k in ("fee", "spread", "slip", "carry", "delay")
        }
        cost_jpy = sum(yen.values())
        pnl = gross - cost_jpy
        equity += pnl
        trades.append(
            {
                "t_decide": r["t_decide"], "t_exit": r["t_exit"], "side": side, "stop_log": stop_log, "edge_bp": edge_bp,
                "notional_jpy": notional, "entry_px": entry_px, "exit_px": exit_px,
                "exit_reason": reason, "partial_bar": partial, "order_unknown": order_unknown,
                "gross_jpy": gross, "cost_jpy": cost_jpy, "cost_breakdown_jpy": yen,
                "pnl_jpy": pnl, "equity_jpy": equity,
                "spread_assumed": cost.spread_assumed, "slip_assumed": cost.slip_assumed,
                "fee_assumed": cost.fee_assumed, "carry_assumed": cost.carry_assumed,
            }
        )  # fmt: skip
    return {"summary": _summary(rows, trades, skipped, rule, limits), "trades": trades,
            "daily": _daily(trades)}  # fmt: skip


# {
#   "責務": {"run_trader_range": "順序不明の足を有利・不利の両方に扱い、資本の経路を2本とも回して範囲を出す"},
#   "処理": [
#     "run_traderを unknown=favourable と unfavourable で1回ずつ回す(資本は複利で経路ごとに別)",
#     "順序不明の件数と欠けた足の件数は、有利の経路の数字を出す"
#   ],
#   "引数": {"rows": "予想の行(1組)", "rule": "TradeRule", "asset": "fx|crypto", "limits": "Limits。Noneなら設定から読む", "cost_fn": "費用の関数。Noneなら費用の正本"},
#   "戻り値": {"range": "favourable・unfavourable(各run_traderの結果)、n_order_unknown、n_partial_bars"},
#   "エラー": {"ValueError": "run_traderと同じ", "HoldoutError": "保留の行"}
# }
def run_trader_range(
    rows: list[dict],
    rule: TradeRule,
    asset: str,
    limits: Limits | None = None,
    cost_fn: Callable[..., Cost] | None = None,
) -> dict:
    fav = run_trader(rows, rule, asset, limits, cost_fn, unknown="favourable")
    unf = run_trader(rows, rule, asset, limits, cost_fn, unknown="unfavourable")
    return {
        "favourable": fav,
        "unfavourable": unf,
        "n_order_unknown": fav["summary"]["n_order_unknown"],
        "n_partial_bars": fav["summary"]["n_partial_bars"],
    }


# {
#   "責務": {"_stop_log": "建てる足の損切りの幅(対数の変化)を、その足より前の情報だけで決める"},
#   "処理": ["stop_logが固定ならそれを返す", "なければ直前stop_window行のretの標準偏差(標準偏差の不偏推定)×stop_k", "行が足りない・有限でない・0ならNone"],
#   "引数": {"rows": "判断の時刻順の行", "i": "建てる行の番号", "rule": "TradeRule"},
#   "戻り値": {"stop_log": "正の幅、またはNone(見送り)"}
# }
def _stop_log(rows: list[dict], i: int, rule: TradeRule) -> float | None:
    if rule.stop_log is not None:
        return rule.stop_log
    sd = _sigma_log(rows, i, rule)
    width = None if sd is None else sd * rule.stop_k
    return width if width and width > 0 else None


# {
#   "責務": {"_sigma_log": "建てる足より前のstop_window本の変化(対数)の標準偏差を返す(損切りと費用の関門で共通)"},
#   "処理": ["直前stop_window行のretの標準偏差(不偏)", "行が足りない・有限でない・0ならNone"],
#   "引数": {"rows": "判断の時刻順の行", "i": "建てる行の番号", "rule": "TradeRule"},
#   "戻り値": {"sigma": "正の標準偏差(対数)、またはNone"}
# }
def _sigma_log(rows: list[dict], i: int, rule: TradeRule) -> float | None:
    if i < rule.stop_window:
        return None
    past = [rows[j]["ret"] for j in range(i - rule.stop_window, i)]
    if any(v is None or not math.isfinite(v) for v in past):
        return None
    m = sum(past) / len(past)
    sd = math.sqrt(sum((v - m) ** 2 for v in past) / (len(past) - 1))
    return sd if sd > 0 else None


# {
#   "責務": {"_daily": "決済した日(日本時間7時区切り)ごとの損益(円)の表を作る"},
#   "処理": ["決済の時刻を日本時間7時区切りの日に直して日ごとに損益を足す"],
#   "引数": {"trades": "取引の一覧"},
#   "戻り値": {"daily": "辞書の並び(date,pnl_jpy,n)"}
# }
def _daily(trades: list[dict]) -> list[dict]:
    days: dict[int, list[float]] = {}
    for t in trades:
        days.setdefault(
            (int(t["t_exit"]) + JST_MS - DAY_BOUNDARY_JST_HOUR * HOUR_MS) // DAY_MS, []
        ).append(t["pnl_jpy"])
    return [
        {
            "date": dt.datetime.fromtimestamp(d * DAY_MS / 1000, dt.UTC).date().isoformat(),  # 日本時間の日付
            "pnl_jpy": sum(v), "n": len(v),
        }
        for d, v in sorted(days.items())
    ]  # fmt: skip


# {
#   "責務": {"_summary": "件数・円・最悪の日・費用の内訳・仮定の印をまとめる"},
#   "処理": ["日ごとの表と費用の内訳の合計を作る", "最終の資本・損益・最悪の日・最大の倍率・仮定の印を集める"],
#   "引数": {"rows": "検査後の行", "trades": "取引", "skipped": "見送りの理由別の件数", "rule": "TradeRule", "limits": "Limits"},
#   "戻り値": {"summary": "辞書"}
# }
def _summary(rows, trades, skipped, rule: TradeRule, limits: Limits) -> dict:
    daily = _daily(trades)
    breakdown = {
        k: sum(t["cost_breakdown_jpy"][k] for t in trades)
        for k in ("fee", "spread", "slip", "carry", "delay")
    }
    final = trades[-1]["equity_jpy"] if trades else limits.capital_jpy
    return {
        "capital_jpy": limits.capital_jpy,
        "leverage_limit": limits.leverage_limit,
        "rule": {
            "min_prob": rule.min_prob, "stop_log": rule.stop_log, "share": rule.share,
            "min_units": rule.min_units, "stop_k": rule.stop_k,
            "stop_window": rule.stop_window, "max_leverage": rule.max_leverage,
            "cost_gate": rule.cost_gate, "edge_margin": rule.edge_margin, "edge_formula": EDGE_FORMULA,
        },
        "n_rows": len(rows),
        "n_trades": len(trades),
        "n_stops": sum(1 for t in trades if t["exit_reason"] == "stop"),
        "n_gaps": sum(1 for t in trades if t["exit_reason"] == "gap"),
        "n_order_unknown": sum(1 for t in trades if t["order_unknown"]),
        "n_partial_bars": sum(1 for t in trades if t["partial_bar"]),
        "skipped": skipped,
        "skipped_labels": SKIP_LABELS,
        "day_boundary": "JST 07:00",
        "final_equity_jpy": final,
        "net_pnl_jpy": final - limits.capital_jpy,
        "gross_pnl_jpy": sum(t["gross_jpy"] for t in trades),
        "cost_jpy": sum(t["cost_jpy"] for t in trades),
        "cost_breakdown_jpy": breakdown,
        "worst_day_jpy": min((d["pnl_jpy"] for d in daily), default=0.0),
        "ruined": final <= 0,
        "max_leverage": max((t["notional_jpy"] / (t["equity_jpy"] - t["pnl_jpy"]) for t in trades if t["equity_jpy"] - t["pnl_jpy"] > 0), default=0.0),
        "assumptions": {
            "spread_assumed": any(t["spread_assumed"] for t in trades),
            "slip_assumed": any(t["slip_assumed"] for t in trades),
            "fee_assumed": any(t["fee_assumed"] for t in trades),
            "carry_assumed": any(t["carry_assumed"] for t in trades),
            "min_order_assumed": rule.min_units is None,
            "fx_slip_not_measured": True,
            "delay_bars": DELAY_BARS,
            "entry": "next_bar_open",
            "stop_fill_at_stop_price": True,
            "gap_fill_at_open": True,
            "order_unknown_counted": True,
        },
    }  # fmt: skip


# {
#   "責務": {"run_trader_file": "保存した予想のJSONLを読んで取引器を回し(有利・不利の範囲)、結果をJSONに書く"},
#   "処理": ["JSONLを読む", "run_trader_range で有利・不利の2経路を回す", "out_path があればJSONに書く"],
#   "引数": {"pred_path": "JSONLのパス", "rule": "TradeRule。Noneなら rule_for(銘柄ごとの最小注文)", "asset": "fx|crypto", "out_path": "出力先。Noneなら書かない"},
#   "戻り値": {"result": "run_trader_rangeの結果(favourable・unfavourable・n_order_unknown・n_partial_bars)"},
#   "副作用": {"ファイル": "out_path にJSONを書く"}
# }
def run_trader_file(pred_path, rule: TradeRule | None, asset: str, out_path=None) -> dict:
    rows = read_prediction_rows(pred_path)
    if rule is None:  # 銘柄ごとの最小注文を入れた既定のルール
        rule = rule_for(asset, rows[0]["symbol"])
    result = run_trader_range(rows, rule, asset)
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result
