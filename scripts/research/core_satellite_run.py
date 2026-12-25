# 核と衛星（core-satellite）の方式を、保存データで測る。
# config/core_satellite.toml の事前登録どおりに合否を付ける（版1）。
# 方式: 初日に元手を一括で買い、「持つ分」（期末まで売らない）と「売る分」に分ける。
#       売る分は利益の目標で売り、売った現金は売値から下がったら買い戻す。
# 比べる相手: 一括で持つ版（持つ分100%）。
# 入力: --data で指定したデータの框の fx_trader.sqlite3、yahoo_aux.sqlite3、external.sqlite3（読み取り専用）、
#       config/gmo_symbols.toml、config/spread_profile_gmo_fx.toml、config/core_satellite.toml
# 出力: results/core_satellite/v1.json（市場ごとの全版の表、一括との差の区間、合否）
# 使い方: python scripts/research/core_satellite_run.py --data <データの框> [--out 出力先]
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "research"))

from accumulate_sell_run import _EPOCH, build_markets, load_config  # noqa: E402
from fx_trader.predict.accumulate_sell import max_drawdown_jpy, total_on_axis  # noqa: E402
from fx_trader.predict.core_satellite import simulate_core_satellite  # noqa: E402
from fx_trader.predict.trend_trade import block_interval  # noqa: E402

CONFIG = REPO / "config" / "core_satellite.toml"
OUT = REPO / "results" / "core_satellite" / "v1.json"


# {
#   "責務": {"load_core_config": "核と衛星の事前登録の設定を、市場の表と一緒に読む"},
#   "処理": [
#     "core_satellite.toml を読み、市場の表（銘柄・費用・最小数量）は accumulate_sell_run の load_config を使う",
#     "accumulate_sell_run の build_markets が参照する acc に、この事前登録を入れる"
#   ],
#   "引数": {},
#   "戻り値": {"cfg": "build_markets に渡す設定（acc・gmo_min・fx_spread）"}
# }
def load_core_config() -> dict:
    cfg = load_config()
    cfg["acc"] = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    return cfg


# {
#   "責務": {"version_label": "版の名前を、持つ分の割合と売る分の規則から作る"},
#   "処理": ["持つ分の割合（％）と、目標・買い戻しの下落幅（％）を並べた名前にする"],
#   "引数": {"hold": "持つ分の割合（0以上1未満）", "target": "利益の目標（割合）", "dip": "買い戻しの下落幅（割合）"},
#   "戻り値": {"name": "版の名前"}
# }
def version_label(hold: float, target: float, dip: float) -> str:
    return f"持つ{round(hold * 100)}%・目標{round(target * 100)}%・買い戻し{round(dip * 100)}%下落"


# {
#   "責務": {"run_market": "1市場の全版（一括で持つ版と、持つ分×規則の版）を、銘柄ごとに模擬して市場の合計にまとめる"},
#   "処理": [
#     "市場の枠 = 元手 ÷ 銘柄数。銘柄ごとに、枠を初日に一括で入金する",
#     "比べる相手（持つ分100%）と、持つ分×規則の版を銘柄ごとに模擬する",
#     "日の損益を市場の日の軸（和集合）に足し、費用の後の円、最大の下落、売買回数、件数を作る"
#   ],
#   "引数": {"market": "build_markets の市場", "capital": "市場の元手（円）", "sweep": "設定の hold_fracs・rules"},
#   "戻り値": {"res": "版の名前 → 指標の辞書と市場の日の損益（_pnl）。比べる相手は「一括で持つ」"}
# }
def run_market(market: dict, capital: float, sweep: dict) -> dict:
    series = market["series"]
    symbols = list(series)
    if not symbols:
        return {}
    slot = capital / len(symbols)
    axis = np.unique(np.concatenate([series[s]["days"] for s in symbols]))
    specs: dict[str, tuple[float, float | None, float | None]] = {"一括で持つ": (1.0, None, None)}
    for hold in sweep["hold_fracs"]:
        for target, dip in sweep["rules"]:
            specs[version_label(hold, target, dip)] = (hold, target, dip)
    out: dict[str, dict] = {}
    for label, (hold, target, dip) in specs.items():
        runs = []
        per_symbol: dict[str, float] = {}
        totals = {
            "invested": 0.0,
            "final": 0.0,
            "realized": 0.0,
            "buys": 0,
            "buy_failed": 0,
            "sells": 0,
            "hold_failed": 0,
        }
        for sym in symbols:
            s = series[sym]
            run = simulate_core_satellite(
                s["days"],
                s["opens"],
                s["closes"],
                slot=slot,
                cost=s["cost"],
                unit=s.get("unit_by_day", s["unit"]),
                hold_frac=hold,
                target=target,
                dip=dip,
            )
            runs.append((s["days"], run))
            per_symbol[sym] = run.final_value - run.invested
            totals["invested"] += run.invested
            totals["final"] += run.final_value
            totals["realized"] += run.realized
            totals["buys"] += run.buys
            totals["buy_failed"] += run.buy_failed
            totals["sells"] += run.sells
            totals["hold_failed"] += run.hold_failed
        pnl = total_on_axis(axis, runs)
        net = totals["final"] - totals["invested"]
        out[label] = {
            "spec": {"hold": hold, "target": target, "dip": dip},
            "費用の後の円": net,
            "実現した円": totals["realized"],
            "含み損益の円": net - totals["realized"],
            "最大の下落（円）": max_drawdown_jpy(pnl),
            "投入の合計（円）": totals["invested"],
            "買付回数": totals["buys"],
            "買えなかった回": totals["buy_failed"],
            "持つ分が買えなかった銘柄数": totals["hold_failed"],
            "全部売った回数": totals["sells"],
            "銘柄ごとの円": per_symbol,
            "_pnl": pnl,
        }
    return out


# {
#   "責務": {"judge_market": "1市場の版ごとに、一括で持つ版との日の損益の差の下限で合否を付ける"},
#   "処理": [
#     "版ごとに、一括で持つ版との日の損益の差を取る",
#     "20日ブロックの再標本で差の平均の片側の下限を求める（Bonferroni: 版の数×比べる相手の数で水準を割る）",
#     "下限が0より大きい版だけを合格とする"
#   ],
#   "引数": {"res": "run_market の結果", "measure": "[measure] の設定"},
#   "戻り値": {"verdicts": "版の名前 → {平均の差・下限・合否・水準}"}
# }
def judge_market(res: dict, measure: dict) -> dict:
    m = measure["sell_versions"] * measure["comparisons"]
    alpha_adj = measure["alpha"] / m
    base = res["一括で持つ"]["_pnl"]
    verdicts: dict[str, dict] = {}
    for label, r in res.items():
        if label == "一括で持つ":
            continue
        diff = r["_pnl"] - base
        bi = block_interval(
            diff,
            np.arange(len(diff)) // measure["block_days"],
            measure["bootstrap_n"],
            measure["bootstrap_seed"],
            2.0 * alpha_adj,
        )
        verdicts[label] = {
            "平均の差（円/日）": bi["mean"],
            "下限": bi["lower"],
            "合格": bool(bi["lower"] > 0),
            "Bonferroni後の片側水準": alpha_adj,
        }
    return verdicts


# {
#   "責務": {"main": "事前登録の設定で4市場を測り、結果のJSONを書く"},
#   "処理": [
#     "設定の格子（持つ分×規則）の件数が sell_versions と一致するかを確かめる",
#     "市場ごとに元手を入れて全版を走らせ、合否を付け、JSONにする（日の損益の配列は除く）"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data データの框、--out 出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["格子の件数が sell_versions と違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    cfg = load_core_config()
    acc = cfg["acc"]
    sweep = {"hold_fracs": acc["hold_fracs"], "rules": acc["rules"]}
    n_versions = len(sweep["hold_fracs"]) * len(sweep["rules"])
    if n_versions != acc["measure"]["sell_versions"]:
        raise ValueError(
            f"sell_versions({acc['measure']['sell_versions']}) が設定の格子({n_versions})と違います"
        )
    markets = build_markets(cfg, args.data)
    report: dict = {
        "version": acc["version"],
        "registered": acc["registered"],
        "end": acc["end"],
        "価格の範囲": "価格のみ。配当・分配金は含まない（株・ETFも同じ）",
        "markets": {},
    }
    for name, mk in markets.items():
        res = run_market(mk, acc["capital_jpy"], sweep)
        verdicts = judge_market(res, acc["measure"]) if res else {}
        report["markets"][name] = {
            "銘柄": {
                s: {
                    "始め": str(_EPOCH + dt.timedelta(days=int(v["days"][0]))),
                    "終わり": str(_EPOCH + dt.timedelta(days=int(v["days"][-1]))),
                    "日数": int(len(v["days"])),
                    "往復の費用（割合）": 2 * v["cost"],
                    "最小数量": v["unit"],
                    "単位が未確認": bool(v.get("unit_unresolved", False)),
                }
                for s, v in mk["series"].items()
            },
            "除外": mk["excluded"],
            "版": {k: {kk: vv for kk, vv in v.items() if kk != "_pnl"} for k, v in res.items()},
            "合否": verdicts,
        }
        print(
            f"{name}: 銘柄{len(mk['series'])} 版{len(res)} "
            f"合格{sum(v['合格'] for v in verdicts.values())}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
