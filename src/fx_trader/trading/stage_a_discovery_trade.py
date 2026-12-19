"""段階Aの予想を、発見期間で方法を選び確認期間で1回だけ測る処理(純関数)。実行口は scripts/research/accuracy_stage_a_discovery_trade.py。"""
# ruff: noqa: E501

from __future__ import annotations

from collections.abc import Sequence

from fx_trader.trading.stage_a_aggregate import MethodSpec, aggregate_layers, candidate_specs
from fx_trader.trading.stage_a_discovery import (
    DiscoveryBoundaryError,
    DiscoveryRow,
    score_methods_on_discovery,
)
from fx_trader.trading.stage_a_rows import DEFAULT_NOTIONAL_JPY
from fx_trader.trading.stage_a_run_discovery import (
    ConfirmBoundaryError,
    evaluate_on_confirm,
)
from fx_trader.trading.stage_a_split import CONFIRM_START, confirm_end_ms, discovery_end_ms

# 発見期間でこの件数未満しか建てない方法は選ばない(設計: docs/features/stage-a-trader.md 測定計画)
MIN_DISCOVERY_TRADES = 100


# {
#   "責務": {"split_rows": "行を、境界の時刻で発見期間と確認期間に分ける"},
#   "処理": ["決済が確認期間の終わり(保留の始め)以降の行は常に拒否する", "決済が境界より前なら発見、判断が境界以降なら確認", "境界をまたぐ行は、drop_straddle=False なら拒否、True なら捨てて件数を返す"],
#   "引数": {"asset": "資産", "rows": "DiscoveryRow", "drop_straddle": "またぐ行を捨てるか"},
#   "戻り値": {"result": "(発見の行, 確認の行, またいで捨てた件数)"},
#   "エラー": {"ValueError": "未知の資産", "ConfirmBoundaryError": "保留に届く行、またはまたぐ行(drop_straddle=False)"}
# }
def split_rows(
    asset: str, rows: Sequence[DiscoveryRow], drop_straddle: bool = False
) -> tuple[list[DiscoveryRow], list[DiscoveryRow], int]:
    if asset not in CONFIRM_START:
        raise ValueError(f"未知の資産です: {asset!r}")
    edge, stop = discovery_end_ms(asset), confirm_end_ms()
    disc: list[DiscoveryRow] = []
    conf: list[DiscoveryRow] = []
    dropped = 0
    for r in rows:
        if r.t_exit >= stop:
            raise ConfirmBoundaryError("保留期間に届く行は読めません")
        if r.t_exit < edge:
            disc.append(r)
        elif r.t_decide >= edge:
            conf.append(r)
        elif drop_straddle:
            dropped += 1
        else:
            raise ConfirmBoundaryError("発見と確認の境界をまたぐ行は使えません")
    return disc, conf, dropped


# {
#   "責務": {"_count_entries": "指定した方法が、行の中で建てた件数を数える"},
#   "処理": ["行ごとに aggregate して enter の数を数える"],
#   "引数": {"spec": "方法", "rows": "行", "fit": "fit辞書"},
#   "戻り値": {"n": "建てた件数"}
# }
def _count_entries(spec: MethodSpec, rows: Sequence[DiscoveryRow], fit: dict) -> int:
    return sum(1 for r in rows if aggregate_layers(r.opinions, spec, r.t_decide, fit).enter)


# {
#   "責務": {"choose_with_min_trades": "発見期間の行だけで、最小件数を満たす方法のうち円が最大の1つを選ぶ"},
#   "処理": ["score_methods_on_discovery で採点する(境界以降の行はここで拒否される)", "発見期間の建てた件数が min_trades 未満の方法を除く", "残りから最大点(同点はkey順)を選ぶ"],
#   "引数": {"asset": "資産", "rows": "発見期間の行", "fit": "fit辞書", "specs": "候補", "min_trades": "最小件数"},
#   "戻り値": {"choice": "(key, 発見の合計bp, 発見の建てた件数)。残りが無ければNone"},
#   "エラー": {"DiscoveryBoundaryError": "行が発見期間の終わり以降"}
# }
def choose_with_min_trades(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec] | None = None,
    min_trades: int = MIN_DISCOVERY_TRADES,
) -> tuple[str, float, int] | None:
    fit = fit or {}
    use = list(specs) if specs is not None else candidate_specs()
    scores = score_methods_on_discovery(asset, rows, fit, use)
    by_key = {s.key: s for s in use}
    ok = {}
    for key, score in scores.items():
        n = _count_entries(by_key[key], rows, fit)
        if n >= min_trades:
            ok[key] = (score, n)
    if not ok:
        return None
    key = min(ok, key=lambda k: (-ok[k][0], k))
    return key, ok[key][0], ok[key][1]


# {
#   "責務": {"select_and_confirm": "1つの資産・銘柄の行で、発見期間に方法を選び、確認期間をその方法だけで測る"},
#   "処理": ["split_rows で分ける", "choose_with_min_trades で選ぶ", "選べたら evaluate_on_confirm で確認の合計を出し、取引件数・費用・総損益を数える", "bpを元手(notional_jpy)で円に直す"],
#   "引数": {"asset": "資産", "rows": "DiscoveryRow", "fit": "fit辞書", "specs": "候補", "min_trades": "最小件数", "notional_jpy": "建玉(円)", "drop_straddle": "またぐ行を捨てるか"},
#   "戻り値": {"result": "chosen、discovery_bp/yen、discovery_trades、confirm_trades、confirm_bp/yen、保有(gross)と費用の内訳、行数"},
#   "エラー": {"ConfirmBoundaryError": "境界の違反", "DiscoveryBoundaryError": "発見の違反"}
# }
def select_and_confirm(
    asset: str,
    rows: Sequence[DiscoveryRow],
    fit: dict | None = None,
    specs: Sequence[MethodSpec] | None = None,
    min_trades: int = MIN_DISCOVERY_TRADES,
    notional_jpy: float = DEFAULT_NOTIONAL_JPY,
    drop_straddle: bool = False,
) -> dict:
    disc, conf, dropped = split_rows(asset, rows, drop_straddle)
    out = {
        "chosen": None,
        "n_discovery_rows": len(disc),
        "n_confirm_rows": len(conf),
        "n_straddle_dropped": dropped,
        "discovery_bp": None,
        "discovery_yen": None,
        "discovery_trades": 0,
        "confirm_trades": 0,
        "confirm_bp": None,
        "confirm_yen": None,
        "confirm_gross_bp": None,
        "confirm_cost_bp": None,
        "confirm_gross_yen": None,
        "confirm_cost_yen": None,
    }
    choice = choose_with_min_trades(asset, disc, fit, specs, min_trades)
    if choice is None:
        return out
    key, disc_bp, disc_n = choice
    total_bp = evaluate_on_confirm(asset, key, conf, fit, specs)
    use = list(specs) if specs is not None else candidate_specs()
    spec = next(s for s in use if s.key == key)
    n = 0
    gross = cost = 0.0
    for r in conf:
        d = aggregate_layers(r.opinions, spec, r.t_decide, fit or {})
        if d.enter:
            n += 1
            gross += d.side * r.realized_bp
            cost += r.cost_bp
    k = notional_jpy / 1e4
    out.update(
        chosen=key,
        discovery_bp=disc_bp,
        discovery_yen=disc_bp * k,
        discovery_trades=disc_n,
        confirm_trades=n,
        confirm_bp=total_bp,
        confirm_yen=total_bp * k,
        confirm_gross_bp=gross,
        confirm_cost_bp=cost,
        confirm_gross_yen=gross * k,
        confirm_cost_yen=cost * k,
    )
    return out


__all__ = [
    "MIN_DISCOVERY_TRADES",
    "ConfirmBoundaryError",
    "DiscoveryBoundaryError",
    "choose_with_min_trades",
    "select_and_confirm",
    "split_rows",
]
