# {
#   "責務": {"trend_cost_gate_run": "版2の費用の門を、費用の後の円で測り、事前登録（config/trend_duration.toml の [trade_v2]）の合否を付ける。比べる相手は版1の腕 age と、費用を見ない帰無（1週間ずらした取引）"},
#   "処理": [
#     "[trade] と [trade_v2] を読み、為替と暗号資産の1時間足を2026-08-29より前だけ読む（読み取りのみ）",
#     "版1の3つの腕（age・median・fixed）を、trend_age_trade_run の関数でそのまま作る（版1の数字を再現するため）",
#     "門の腕: 腕 age の取引のうち、判断時点の期待の値幅（同じ市場の完了した流れ）が往復の費用（中央値、建てる時刻と保有で出す）を上回るものだけ建てる",
#     "帰無: 門の腕の取引を、同じ銘柄・向き・保有のまま shift_bars 本ずらす（期間の外は落として件数の差を記録）。費用は正本で出し、門はかけない",
#     "日ごとの円を作り、版1の3つの検定と版2の3つの検定（K=6、Bonferroni）の区間を出し、G1 と G2 の下限が0を超えるかで合否を付ける"
#   ],
#   "補足": [
#     "条件の正本: config/trend_duration.toml の [trade_v2]（結果を見た後に変えない）。設計: docs/features/trend-duration.md",
#     "入力は E:/program_files/soft/claude/tmp/fx_cache（読み取りのみ）。費用の表は時刻ごとの24時間プロファイルで、未来の足を使わない",
#     "実行: .venv/Scripts/python.exe scripts/research/trend_cost_gate_run.py --out results/trend_duration/trade_v2.json"
#   ]
# }
from __future__ import annotations

import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.costs import load_cost_model, load_fx_cost_model
from fx_trader.predict.trend_duration import TrendConfig, direction_and_age
from fx_trader.predict.trend_trade import (
    MS_PER_DAY,
    MS_PER_HOUR,
    block_interval,
    completed_pool,
    daily_pnl,
    expected_bp_table,
    holds_for_symbol,
    shifted_trades,
    simulate_symbol,
)
from trend_age_trade_run import (
    CACHE,
    CONFIG,
    GMO_SYMBOLS,
    costed_list,
    cutoff_ms,
    joined_trades,
    load_fx,
    load_gmo,
    run_group,
    verdict,
    with_costs,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "trend_duration" / "trade_v2.json"


# {
#   "責務": {"cost_list": "取引の列に、費用の正本で出した分位の往復費用(bp)を付けて、円の欄を埋める"},
#   "処理": ["銘柄の表の名前・建てる時刻・保有・建玉から、費用の表を1回で作る", "分位ごとの total_bp を取引に付ける"],
#   "引数": {"trades": "取引の列", "names": "取引ごとの表の名前", "model": "費用の正本のモデル", "quantile": "価格差の分位"},
#   "戻り値": {"trades": "円の欄を埋めた取引の列（空なら空）"}
# }
def cost_list(trades, names, model, quantile: str):
    if not trades:
        return []
    ts = np.array([t.entry_ms for t in trades], dtype=np.int64)
    hold_ms = np.array([t.hold * MS_PER_HOUR for t in trades], dtype=np.int64)
    size = np.array([t.notional for t in trades], dtype=float)
    table = model.table(names, ts, hold_ms, size, venue=model.venue, quantile=quantile)
    return with_costs(trades, table["total_bp"].to_numpy(dtype=float))


# {
#   "責務": {"gate_arm": "1つの市場の門の腕と帰無の取引を作る（費用の門は判断時点の期待の値幅と往復費用で決める）"},
#   "処理": [
#     "市場の完了した流れから基準を作り、腕 age の保有を出す（版1の腕 age と同じ）",
#     "判断時点ごとに、同じ市場の期待の値幅(bp)と往復の費用(bp、中央値)を出し、その差（余白）を作る",
#     "余白が正の判断だけ建てる（simulate_symbol の margin_bp）",
#     "門の腕の取引を、同じ銘柄・向き・保有のまま shift 本ずらして帰無を作る（期間外は落とす）"
#   ],
#   "引数": {
#     "series": "銘柄 → {t, open, close}", "cfg": "流れの固定値", "slot": "1枠の建玉（円）",
#     "model": "費用の正本のモデル", "min_units": "銘柄 → 最小注文（無い時は適用しない）",
#     "cost_names": "銘柄 → 費用の表の名前", "limit_ms": "読む最後の時刻(ms)", "shift": "帰無のずらし本数",
#     "min_ref": "期待の値幅の最小の参照数"
#   },
#   "戻り値": {"gate": "門の腕 {trades, stats, expected_none}", "null": "帰無 {trades, dropped}"}
# }
def gate_arm(series, cfg, slot, model, min_units, cost_names, limit_ms, shift, min_ref):
    closes = {s: v["close"] for s, v in series.items()}
    opens = {s: v["open"] for s, v in series.items()}
    times = {s: v["t"] for s, v in series.items()}
    pool = completed_pool(closes, times, cfg)
    dirs, ages, holds = {}, {}, {}
    for s, v in series.items():
        d, a = direction_and_age(v["close"], cfg)
        dirs[s], ages[s] = d, a
        holds[s] = holds_for_symbol(d, a, v["t"], pool, "age", 0)
    cfg_ref = TrendConfig(
        lag=cfg.lag,
        scale_window=cfg.scale_window,
        horizon=cfg.horizon,
        rho=cfg.rho,
        band=cfg.band,
        min_ref=min_ref,
        cap=cfg.cap,
    )
    expected = expected_bp_table(closes, opens, times, dirs, ages, cfg_ref)

    gate_trades, gate_stats, null_raw, null_dropped = [], {}, [], 0
    margins = {}
    for s, v in series.items():
        t_ms = v["t"]
        n = len(t_ms)
        hold = holds[s]
        cost = np.full(n, np.nan)
        cand = np.flatnonzero((dirs[s] != 0) & np.isfinite(hold))
        cand = cand[cand < n - 1]
        if cand.size:
            bars = np.maximum(1, np.floor(hold[cand] + 0.5)).astype(np.int64)
            table = model.table(
                [cost_names[s]] * cand.size,
                t_ms[cand + 1].astype(np.int64),
                bars * MS_PER_HOUR,
                np.full(cand.size, float(slot)),
                venue=model.venue,
                quantile="median",
            )
            cost[cand] = table["total_bp"].to_numpy(dtype=float)
        margin = expected[s] - cost
        margins[s] = margin
        limit = int(np.searchsorted(t_ms, limit_ms, side="left"))
        trades = simulate_symbol(
            s,
            v["open"],
            t_ms,
            dirs[s],
            hold,
            limit=limit,
            notional=slot,
            min_units=min_units.get(s),
            stats=gate_stats,
            margin_bp=margin,
        )
        gate_trades += trades
        moved, dropped = shifted_trades(
            trades, v["open"], t_ms, shift, limit, min_units=min_units.get(s)
        )
        null_raw += moved
        null_dropped += dropped
    return {
        "gate": {"trades": gate_trades, "stats": gate_stats},
        "null": {"trades": null_raw, "dropped": null_dropped},
    }


# {
#   "責務": {"main": "版2の費用の門の取引を測り、結果のJSONを書く"},
#   "処理": [
#     "設定を読み、版1の3つの腕と版2の門・帰無を同じ市場の取引として作る",
#     "中央値と75%点の費用の後の円を集計し、日ごとの円から6つの区間を出す（K=6）",
#     "G1 と G2 の下限が0を超え、件数が足りる時だけ合格とする"
#   ],
#   "引数": {"argv": "コマンドライン引数（None なら sys.argv）"},
#   "戻り値": {"code": "終了コード（0）"}
# }
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--config", type=Path, default=CONFIG)
    args = p.parse_args(argv)

    cfgf = tomllib.loads(args.config.read_text(encoding="utf-8"))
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
    limit_ms = cutoff_ms(tv["end"])
    slot = tr["capital_jpy"] / tr["slots"]
    min_tbl = tomllib.loads(GMO_SYMBOLS.read_text(encoding="utf-8"))["min_units"]
    quantiles = (tr["cost_quantile"], tr["cost_sensitivity_quantile"])

    fx_syms = cfgf["markets"]["fx"]["symbols"]
    cr_syms = cfgf["markets"]["crypto"]["symbols"]
    fx_series = {s: load_fx(s, limit_ms, CACHE) for s in fx_syms}
    cr_series = {s: load_gmo(s, limit_ms, CACHE) for s in cr_syms}
    cr_names = {s: s.split("_")[0] for s in cr_syms}
    cr_min = {s: min_tbl[s.split("_")[0]] for s in cr_syms}

    fx_model = load_fx_cost_model(slip_roundtrip_bp=0.0)
    cr_model = load_cost_model()
    fx_names = {s: s for s in fx_syms}

    # 版1の腕（版1の数字を再現するため、版1と同じ関数で作る）
    fx_v1 = run_group(
        fx_series, tcfg, slot, fx_model, {}, fx_names, limit_ms, tr["hold_fixed_bars"], quantiles
    )
    cr_v1 = run_group(
        cr_series,
        tcfg,
        slot,
        cr_model,
        cr_min,
        cr_names,
        limit_ms,
        tr["hold_fixed_bars"],
        quantiles,
    )

    # 版2の門と帰無
    fx_g = gate_arm(
        fx_series, tcfg, slot, fx_model, {}, fx_names, limit_ms, tv["shift_bars"], tv["min_ref"]
    )
    cr_g = gate_arm(
        cr_series, tcfg, slot, cr_model, cr_min, cr_names, limit_ms, tv["shift_bars"], tv["min_ref"]
    )
    gate_fx = cost_list_pair(fx_g["gate"]["trades"], fx_names, fx_model, quantiles)
    gate_cr = cost_list_pair(cr_g["gate"]["trades"], cr_names, cr_model, quantiles)
    null_fx = cost_list_pair(fx_g["null"]["trades"], fx_names, fx_model, quantiles)
    null_cr = cost_list_pair(cr_g["null"]["trades"], cr_names, cr_model, quantiles)

    first_ms = min(
        int(v["t"][0]) for v in list(fx_series.values()) + list(cr_series.values()) if len(v["t"])
    )
    day0 = first_ms // MS_PER_DAY
    last_day = (limit_ms - 1) // MS_PER_DAY
    n_days = int(last_day - day0 + 1)
    block_days = tv["block_days"]
    blocks = np.arange(n_days) // block_days

    # 比べる腕（版1の3つ＋版2の門・帰無）の、中央値の費用での取引
    arms = {
        "age": (costed_list(fx_v1["age"], quantiles[0]), costed_list(cr_v1["age"], quantiles[0])),
        "median": (
            costed_list(fx_v1["median"], quantiles[0]),
            costed_list(cr_v1["median"], quantiles[0]),
        ),
        "fixed": (
            costed_list(fx_v1["fixed"], quantiles[0]),
            costed_list(cr_v1["fixed"], quantiles[0]),
        ),
        "gate": (gate_fx[quantiles[0]], gate_cr[quantiles[0]]),
        "null": (null_fx[quantiles[0]], null_cr[quantiles[0]]),
    }
    daily = {k: daily_pnl(joined_trades(v), day0, n_days) for k, v in arms.items()}
    summary = {}
    for k, (fx_t, cr_t) in arms.items():
        allm = fx_t + cr_t
        summary[k] = {
            "件数": len(allm),
            "件数_為替": len(fx_t),
            "件数_暗号資産": len(cr_t),
            "粗い損益_円": float(sum(t.gross_jpy for t in allm)),
            "費用_円": float(sum(t.cost_jpy for t in allm)),
            "費用の後_円": float(sum(t.net_jpy for t in allm)),
            "費用の後_円_為替": float(sum(t.net_jpy for t in fx_t)),
            "費用の後_円_暗号資産": float(sum(t.net_jpy for t in cr_t)),
            "平均保有本数": float(np.mean([t.hold for t in allm])) if allm else float("nan"),
        }
    # 75%点の費用の後（感度のみ。合否には使わない）
    sens = {
        "age": costed_list(fx_v1["age"], quantiles[1]) + costed_list(cr_v1["age"], quantiles[1]),
        "gate": gate_fx[quantiles[1]] + gate_cr[quantiles[1]],
        "null": null_fx[quantiles[1]] + null_cr[quantiles[1]],
    }
    for k, trs in sens.items():
        summary[k]["費用の後_円_75%点"] = float(sum(t.net_jpy for t in trs))

    g, a_, med, fx_ = daily["gate"], daily["age"], daily["median"], daily["fixed"]
    nl = daily["null"]
    tests = {
        "P_age平均": a_,
        "Q_age_minus_median": a_ - med,
        "R_age_minus_fixed": a_ - fx_,
        "G1_gate平均": g,
        "G2_gate_minus_null": g - nl,
        "G3_gate_minus_age": g - a_,
    }
    adj = tv["alpha"] / tv["K"]
    boot = {
        k: block_interval(v, blocks, tv["bootstrap_n"], tv["bootstrap_seed"], adj)
        for k, v in tests.items()
    }
    gate_days = set()
    for t in arms["gate"][0] + arms["gate"][1]:
        gate_days.add((t.exit_ms // MS_PER_DAY - day0) // block_days)
    n_gate = summary["gate"]["件数"]
    result = {
        "version": tv["version"],
        "registered": tv["registered"],
        "期間": {
            "読む最後の日の次の日": tv["end"],
            "最後の日": dt.datetime.fromtimestamp((limit_ms - 1) / 1000, dt.timezone.utc)
            .date()
            .isoformat(),
        },
        "枠": {"元手円": tr["capital_jpy"], "枠数": tr["slots"], "1枠円": slot},
        "腕": summary,
        "帰無の落とした件数": {
            "為替": fx_g["null"]["dropped"],
            "暗号資産": cr_g["null"]["dropped"],
        },
        "門の件数の内訳": {"為替": fx_g["gate"]["stats"], "暗号資産": cr_g["gate"]["stats"]},
        "検定": boot,
        "件数": {
            "決済件数_gate": n_gate,
            "取引のある週ブロック数_gate": len(gate_days),
            "K": tv["K"],
        },
        "判定": verdict(
            [boot["G1_gate平均"]["lower"], boot["G2_gate_minus_null"]["lower"]],
            n_gate,
            len(gate_days),
            tv["min_n"],
            tv["min_blocks"],
        ),
        "未計上": ["スワップ（持ち越しの受け払い）", "為替の最小注文", "為替の滑り（0bpの仮定）"],
        "注意": "版2は版1の結果を見た後の版。合格しても前向きの候補とだけ書く。費用は中央値の価格差を主とし、75%点は感度",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(result["判定"])
    return 0


# {
#   "責務": {"cost_list_pair": "取引の列に、中央値と75%点の費用を付けて、分位ごとの取引の辞書にする"},
#   "引数": {"trades": "取引の列", "names": "銘柄 → 表の名前", "model": "費用の正本", "quantiles": "分位の組"},
#   "戻り値": {"by_q": "分位 → 円の欄を埋めた取引の列"}
# }
def cost_list_pair(trades, names, model, quantiles):
    return {q: cost_list(trades, [names[t.symbol] for t in trades], model, q) for q in quantiles}


if __name__ == "__main__":
    raise SystemExit(main())
