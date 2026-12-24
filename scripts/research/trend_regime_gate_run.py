# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)
# {
#   "責務": {"trend_regime_gate_run": "版2の費用の門の取引を局面（6通り）で分け、前半で選んだ局面だけを後半で確かめる（事前登録: config/regime_gate.toml）"},
#   "処理": [
#     "版2の門の取引（費用の正本・中央値）を trend_cost_gate_run の関数でそのまま作り、版2の数字（件数・費用の後の円）を再現して確かめる",
#     "銘柄ごとに、1時間足を格子へ並べ直して既存の局面（integration/regime.py）を作り、建値の1時間前の局面を取引に付ける",
#     "決済が境目より前の取引で区画（市場×局面）の件数と費用の後の円を作り、件数 ≥ 200 かつ > 0 の区画を選ぶ",
#     "後半（建値が境目以後）の版2の取引から、選んだ区画の取引を残し、版2の後半全体と同じ件数の無作為抽出（帰無）と比べる",
#     "(a) 版2の後半より多い (b) 帰無の95%点より多い (c) プラス、かつ件数が足りる時だけ合格とする"
#   ],
#   "補足": [
#     "条件の正本: config/regime_gate.toml。設計と検証記録: docs/verification/20261224-regime-gate.md",
#     "入力は E:/program_files/soft/claude/tmp/fx_cache（読み取りのみ）。2026-08-29より前の足だけを読む",
#     "実行: .venv/Scripts/python.exe scripts/research/trend_regime_gate_run.py --out results/regime_gate/v1.json"
#   ]
# }
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.costs import load_cost_model, load_fx_cost_model
from fx_trader.predict.regime_gate import (
    MS_PER_DAY,
    build_regime,
    null_sums,
    select_cells,
    split_trades,
)
from fx_trader.predict.trend_duration import TrendConfig
from trend_age_trade_run import CACHE, CONFIG, GMO_SYMBOLS, cutoff_ms, load_fx, load_gmo
from trend_cost_gate_run import cost_list_pair, gate_arm

REPO = Path(__file__).resolve().parents[2]
REGIME_CONFIG = REPO / "config" / "regime_gate.toml"
TREND_V2_RESULT = REPO / "results" / "trend_duration" / "trade_v2.json"
OUT = REPO / "results" / "regime_gate" / "v1.json"
MS_PER_HOUR = 3_600_000
MARKETS = ("fx", "crypto")


# {
#   "責務": {"utc_ms": "YYYY-MM-DD（UTC 0時）をミリ秒にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def utc_ms(day: str) -> int:
    return cutoff_ms(day)


# {
#   "責務": {"cell_key": "取引の市場と判断時点の局面から、区画のキーを作る"},
#   "引数": {"market": "fx か crypto", "label": "局面（0〜6）"},
#   "戻り値": {"key": "(市場, 局面) の組"}
# }
def cell_key(market: str, label: int) -> tuple[str, int]:
    return (market, int(label))


# {
#   "責務": {"cell_table": "取引の列を区画ごとの件数と費用の後の円にまとめる"},
#   "処理": ["費用の後の円は、感度の表（sens_net）があればその値、無ければ取引の中央値の値を使う"],
#   "引数": {"rows": "(区画キー, 取引) の列", "sens_net": "取引の id → 感度の費用の後の円（省略可）"},
#   "戻り値": {"stats": "区画キー → {n, net}（取引の無い区画は含まない）"}
# }
def cell_table(rows, sens_net: dict | None = None) -> dict:
    out: dict = {}
    for key, tr in rows:
        cur = out.setdefault(key, {"n": 0, "net": 0.0})
        cur["n"] += 1
        cur["net"] += float(tr.net_jpy) if sens_net is None else sens_net[id(tr)]
    return out


# {
#   "責務": {"main": "版2の取引を局面で絞り、事前登録の合否を付けて結果のJSONを書く"},
#   "処理": [
#     "設定を読み、版2の門の取引を作り、版2の数字を再現する",
#     "局面の表を作り、取引ごとに判断時の局面を付ける",
#     "前半で区画を選び、後半で選んだ区画の取引を帰無と比べる",
#     "中央値で選んだ同じ取引の、感度（config/trend_duration.toml の [trade] cost_sensitivity_quantile、p75）の費用の後の円も集計して出す（合否には使わない）",
#     "結果と合否を JSON に書く"
#   ],
#   "引数": {"argv": "コマンドライン引数（None なら sys.argv）"},
#   "戻り値": {"code": "終了コード（0。版2の再現に失敗した時は1）"}
# }
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--regime-config", type=Path, default=REGIME_CONFIG)
    args = p.parse_args(argv)

    cfgf = tomllib.loads(args.config.read_text(encoding="utf-8"))
    rg = tomllib.loads(args.regime_config.read_text(encoding="utf-8"))
    tr = cfgf["trade"]
    tv = cfgf["trade_v2"]
    h1 = cfgf["timeframes"]["h1"]
    tcfg = TrendConfig(
        lag=h1["lag"],
        scale_window=h1["scale_window"],
        horizon=h1["horizon"],
        rho=h1["rho"],
        band=h1["band"],
        min_ref=h1["min_ref"],
        cap=h1["cap"],
    )
    limit_ms = cutoff_ms(rg["end"])
    slot = tr["capital_jpy"] / tr["slots"]
    min_tbl = tomllib.loads(GMO_SYMBOLS.read_text(encoding="utf-8"))["min_units"]
    fx_syms = cfgf["markets"]["fx"]["symbols"]
    cr_syms = cfgf["markets"]["crypto"]["symbols"]
    fx_series = {s: load_fx(s, limit_ms, CACHE) for s in fx_syms}
    cr_series = {s: load_gmo(s, limit_ms, CACHE) for s in cr_syms}
    cr_names = {s: s.split("_")[0] for s in cr_syms}
    cr_min = {s: min_tbl[s.split("_")[0]] for s in cr_syms}
    fx_model = load_fx_cost_model(slip_roundtrip_bp=0.0)
    cr_model = load_cost_model()
    fx_names = {s: s for s in fx_syms}
    median = tr["cost_quantile"]

    # 版2の門の取引（版2と同じ関数・同じ費用）
    fx_g = gate_arm(
        fx_series, tcfg, slot, fx_model, {}, fx_names, limit_ms, tv["shift_bars"], tv["min_ref"]
    )
    cr_g = gate_arm(
        cr_series, tcfg, slot, cr_model, cr_min, cr_names, limit_ms, tv["shift_bars"], tv["min_ref"]
    )
    sens_q = tr["cost_sensitivity_quantile"]
    fx_pair = cost_list_pair(fx_g["gate"]["trades"], fx_names, fx_model, (median, sens_q))
    cr_pair = cost_list_pair(cr_g["gate"]["trades"], cr_names, cr_model, (median, sens_q))
    gate = {"fx": fx_pair[median], "crypto": cr_pair[median]}
    # 感度（75%点）: 中央値で選んだ同じ取引の、感度の費用の後の円（合否には使わない）
    sens_net: dict = {}
    for pair in (fx_pair, cr_pair):
        for t_med, t_sens in zip(pair[median], pair[sens_q]):
            if (t_med.symbol, t_med.entry_ms) != (t_sens.symbol, t_sens.entry_ms):
                raise ValueError("感度の取引の並びが中央値の取引と一致しません")
            sens_net[id(t_med)] = float(t_sens.net_jpy)

    # 版2の再現の確認（結果ファイルの腕 gate と同じ件数・費用の後の円になること）
    v2 = json.loads(TREND_V2_RESULT.read_text(encoding="utf-8"))["腕"]["gate"]
    all_gate = gate["fx"] + gate["crypto"]
    net_now = float(sum(t.net_jpy for t in all_gate))
    reproduced = len(all_gate) == v2["件数"] and abs(net_now - v2["費用の後_円"]) < 1e-3
    report: dict = {
        "版2の再現": {"件数": len(all_gate), "費用の後_円": net_now, "一致": reproduced}
    }
    if not reproduced:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("版2の再現に失敗しました")
        return 1

    # 局面: 銘柄ごとに、建値の1時間前の日の局面（d−1日までの値だけで決まる）
    step = rg["grid_step_ms"]
    tables = {}
    for s, v in list(fx_series.items()) + list(cr_series.items()):
        tables[s] = build_regime(
            v["t"], v["close"], step, int(v["t"][-1]), rg["label_history"], rg["label_min_days"]
        )
    market_of = {s: "fx" for s in fx_syms} | {s: "crypto" for s in cr_syms}

    rows = []
    for m in MARKETS:
        for tr_ in gate[m]:
            label = int(tables[tr_.symbol].label_at(np.array([tr_.entry_ms - step]))[0])
            rows.append((cell_key(m, label), tr_))

    # 前半（選ぶ）と後半（確かめる）、またぐ取引
    pre_rows, post_rows, straddle = [], [], {}
    for m in MARKETS:
        mkt = [(k, t) for k, t in rows if k[0] == m]
        pre, post, n_str = split_trades([t for _, t in mkt], utc_ms(rg["split_date"][m]))
        straddle[m] = n_str
        pre_ids = {id(t) for t in pre}
        post_ids = {id(t) for t in post}
        pre_rows += [(k, t) for k, t in mkt if id(t) in pre_ids]
        post_rows += [(k, t) for k, t in mkt if id(t) in post_ids]

    pre_stats = cell_table(pre_rows)
    selected = select_cells({k: v for k, v in pre_stats.items() if k[1] != 0}, rg["min_n_pre"])
    post_all = [t for _, t in post_rows]
    post_all_net = np.array([t.net_jpy for t in post_all], dtype=float)
    local = [(k, t) for k, t in post_rows if k in selected]
    n_local = len(local)
    local_net = float(sum(t.net_jpy for _, t in local))
    blocks = len({(t.entry_ms // MS_PER_DAY) // rg["block_days"] for _, t in local})
    post_total = float(post_all_net.sum())
    sens_local = float(sum(sens_net[id(t)] for _, t in local))
    sens_post = float(sum(sens_net[id(t)] for t in post_all))

    if not selected:
        status = "選ぶ局面なし"
        p95 = None
        null_pass = None
    else:
        nulls = null_sums(post_all_net, n_local, rg["null_seeds"], rg["null_draws"])
        p95 = float(np.quantile(nulls, 0.95))
        conds = {
            "a_版2後半より多い": local_net > post_total,
            "b_帰無95%点より多い": local_net > p95,
            "c_プラス": local_net > 0,
        }
        null_pass = all(conds.values())
        if n_local < rg["min_n"] or blocks < rg["min_blocks"]:
            status = "件数不足"
        else:
            status = "合格" if null_pass else "不合格"
        report["条件"] = conds

    report.update(
        {
            "version": rg["version"],
            "registered": rg["registered"],
            "境目": rg["split_date"],
            "前半の区画": {f"{k[0]}_局面{k[1]}": v for k, v in sorted(pre_stats.items())},
            "選んだ区画": sorted(f"{k[0]}_局面{k[1]}" for k in selected),
            "後半の区画": {
                f"{k[0]}_局面{k[1]}": v for k, v in sorted(cell_table(post_rows).items())
            },
            "感度の費用分位": sens_q,
            "感度（合否には使わない）": {
                "前半の区画": {
                    f"{k[0]}_局面{k[1]}": v
                    for k, v in sorted(cell_table(pre_rows, sens_net).items())
                },
                "選んだ局面の後半": {"件数": n_local, "費用の後_円": sens_local},
                "版2の後半": {"件数": len(post_all), "費用の後_円": sens_post},
            },
            "またぐ取引の件数": straddle,
            "局面0（不明）の取引の件数": int(sum(1 for k, _ in rows if k[1] == 0)),
            "選んだ局面の後半": {"件数": n_local, "週ブロック": blocks, "費用の後_円": local_net},
            "版2の後半": {"件数": len(post_all), "費用の後_円": post_total},
            "帰無の95%点_円": p95,
            "判定": status,
            "未計上": [
                "スワップ（持ち越しの受け払い）",
                "為替の最小注文",
                "為替の滑り（0bpの仮定）",
            ],
            "注意": "版2の結果を見た後の版。合格しても前向きの候補とだけ書く",
        }
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
