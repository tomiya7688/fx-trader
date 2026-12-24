# {
#   "責務": {"trend_age_trade_run": "流れの向きに乗る取引を、費用の正本の費用の後の円で測り、事前登録（config/trend_duration.toml の [trade]）の合否を付ける。比べる相手は全体の中央値の保有と固定本数の保有"},
#   "処理": [
#     "[trade] を読み、為替（fxcm の中値）と暗号資産（GMO の約定）の1時間足を、2026-08-29より前だけ読む（読み取りのみ）",
#     "銘柄ごとに向きと経過を出し、腕 age（経過の長さだけの基準）・腕 median（全体の中央値）・腕 fixed（60本）で保有を決めて取引を模擬する",
#     "費用は費用の正本（canonical）で往復のbpを出し、円の損益から引く。主の値は中央値、感度に75%点を出す",
#     "決済日（UTC）ごとの円の合計を作り、腕 age と他の腕の差を時間ブロックの再標本化（7日、2,000回、seed固定）で区間にする",
#     "Bonferroni（K=3）で補正し、3つの区間の下限がすべて0を超え件数が足りる時だけ合格とする"
#   ],
#   "補足": [
#     "条件の正本: config/trend_duration.toml の [trade]（結果を見た後に変えない）。設計: docs/features/trend-duration.md",
#     "入力は E:/program_files/soft/claude/tmp/fx_cache（raw_cache.py が作ったキャッシュ。読み取りのみ）",
#     "スワップ（持ち越しの受け払い）は正本に無いため数えない。為替の最小注文は未確認のため適用しない",
#     "実行: .venv/Scripts/python.exe scripts/research/trend_age_trade_run.py --out results/trend_duration/trade_v1.json"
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
    ARMS,
    MS_PER_DAY,
    MS_PER_HOUR,
    block_interval,
    completed_pool,
    daily_pnl,
    holds_for_symbol,
    simulate_symbol,
    with_costs,
)

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "config" / "trend_duration.toml"
GMO_SYMBOLS = REPO / "config" / "gmo_symbols.toml"
CACHE = Path("E:/program_files/soft/claude/tmp/fx_cache")
OUT = REPO / "results" / "trend_duration" / "trade_v1.json"


# {
#   "責務": {"cutoff_ms": "読む最後の日の次の日（この時刻より前だけ読む）の時刻(ms)を作る"},
#   "引数": {"day": "YYYY-MM-DD（UTC）"},
#   "戻り値": {"ms": "UTC 0時のミリ秒"}
# }
def cutoff_ms(day: str) -> int:
    d = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


# {
#   "責務": {"load_fx": "為替1時間足の中値（終値と始値）を、キャッシュの買値と売値から作り、時刻で揃える"},
#   "処理": ["買値と売値の両方がある時刻だけを使い、終値と始値のそれぞれの平均を中値にする", "cutoff より前だけを残す"],
#   "引数": {"symbol": "通貨ペア", "cutoff": "読む最後の時刻(ms)", "cache": "キャッシュの場所"},
#   "戻り値": {"t": "時刻(ms)", "open": "中値の始値", "close": "中値の終値"}
# }
def load_fx(symbol: str, cutoff: int, cache: Path = CACHE) -> dict:
    b = np.load(cache / f"fxcm_{symbol}_bid_1h.npz")
    a = np.load(cache / f"fxcm_{symbol}_ask_1h.npz")
    tb = {int(t): i for i, t in enumerate(b["t"])}
    ta = {int(t): i for i, t in enumerate(a["t"])}
    common = sorted(t for t in tb if t in ta and t < cutoff)
    ib = np.array([tb[t] for t in common], dtype=int)
    ia = np.array([ta[t] for t in common], dtype=int)
    t = np.array(common, dtype=np.int64)
    close = (b["c"][ib].astype(float) + a["c"][ia].astype(float)) / 2
    open_ = (b["o"][ib].astype(float) + a["o"][ia].astype(float)) / 2
    return {"t": t, "open": open_, "close": close}


# {
#   "責務": {"load_gmo": "暗号資産の1時間足の約定の始値と終値を、キャッシュから読む"},
#   "処理": ["cutoff より前だけを残す"],
#   "引数": {"symbol": "銘柄（例 BTC_JPY）", "cutoff": "読む最後の時刻(ms)", "cache": "キャッシュの場所"},
#   "戻り値": {"t": "時刻(ms)", "open": "始値", "close": "終値"}
# }
def load_gmo(symbol: str, cutoff: int, cache: Path = CACHE) -> dict:
    z = np.load(cache / f"gmo_crypto_{symbol}_trade_1h.npz")
    t = z["t"].astype(np.int64)
    keep = np.argsort(t)
    t = t[keep]
    m = t < cutoff
    return {
        "t": t[m],
        "open": z["o"][keep][m].astype(float),
        "close": z["c"][keep][m].astype(float),
    }


# {
#   "責務": {"run_group": "1つの市場（為替または暗号資産）の全銘柄を、3つの腕で取引にして、費用の後の円を作る"},
#   "処理": [
#     "市場の完了した流れを1つの基準（Pool）にまとめる",
#     "銘柄ごとに向き・経過・腕の保有を出し、取引を模擬する（銘柄あたり1枠の建玉）",
#     "取引の費用を正本で一括して出し、中央値と75%点の費用の後の円を作る"
#   ],
#   "引数": {
#     "series": "銘柄 → {t, open, close}", "cfg": "足の流れの固定値", "slot": "1枠の建玉（円）",
#     "model": "費用の正本のモデル", "min_units": "銘柄 → 最小注文（暗号資産のみ。無い時は適用しない）",
#     "cost_names": "銘柄 → 費用の表の名前", "limit_ms": "読む最後の時刻(ms)", "fixed_bars": "固定の本数",
#     "quantiles": "費用の分位の列"
#   },
#   "戻り値": {"arms": "腕 → {trades, stats, cost}"}
# }
def run_group(series, cfg, slot, model, min_units, cost_names, limit_ms, fixed_bars, quantiles):
    closes = {s: v["close"] for s, v in series.items()}
    times = {s: v["t"] for s, v in series.items()}
    pool = completed_pool(closes, times, cfg)
    result = {}
    for arm in ARMS:
        trades, stats = [], {}
        for s, v in series.items():
            t_ms = v["t"]
            direction, age = direction_and_age(v["close"], cfg)
            hold = holds_for_symbol(direction, age, t_ms, pool, arm, fixed_bars)
            limit = int(np.searchsorted(t_ms, limit_ms, side="left"))
            trades += simulate_symbol(
                s,
                v["open"],
                t_ms,
                direction,
                hold,
                limit=limit,
                notional=slot,
                min_units=min_units.get(s),
                stats=stats,
            )
        arm_out = {"trades": trades, "stats": stats, "cost": {}}
        if trades:
            names = [cost_names[t.symbol] for t in trades]
            ts = np.array([t.entry_ms for t in trades], dtype=np.int64)
            hold_ms = np.array([t.hold * MS_PER_HOUR for t in trades], dtype=np.int64)
            size = np.array([t.notional for t in trades], dtype=float)
            for q in quantiles:
                table = model.table(names, ts, hold_ms, size, venue=model.venue, quantile=q)
                arm_out["cost"][q] = table
        result[arm] = arm_out
    return result


# {
#   "責務": {"costed_list": "取引に、分位ごとの費用(bp)を付けた列を返す"},
#   "引数": {"arm_out": "run_group の腕の結果", "quantile": "価格差の分位"},
#   "戻り値": {"trades": "円の欄を埋めた取引"}
# }
def costed_list(arm_out, quantile):
    trades = arm_out["trades"]
    if not trades:
        return []
    return with_costs(trades, arm_out["cost"][quantile]["total_bp"].to_numpy(dtype=float))


# {
#   "責務": {"verdict": "件数と3つの区間の下限から、事前登録の合否を付ける"},
#   "引数": {"lowers": "3つの区間の下限の列", "n": "腕 age の決済件数", "blocks": "取引のある週ブロックの数", "min_n": "必要な件数", "min_blocks": "必要なブロック数"},
#   "戻り値": {"status": "合格・不合格・件数不足"}
# }
def verdict(lowers, n, blocks, min_n, min_blocks) -> str:
    if n < min_n or blocks < min_blocks:
        return "件数不足"
    return "合格" if all(x > 0 for x in lowers) else "不合格"


# {
#   "責務": {"main": "取引の測定を行い、結果のJSONを書く"},
#   "処理": [
#     "設定を読み、為替と暗号資産の1時間足を読み、費用の正本のモデルを作る",
#     "2市場を3つの腕で模擬し、中央値費用と75%点費用の円を集計する",
#     "日ごとの円を作り、腕 age と他の腕の差の区間を Bonferroni 補正で出し、合否を付けて書き出す"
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
    limit_ms = cutoff_ms(tr["end"])
    slot = tr["capital_jpy"] / tr["slots"]
    min_tbl = tomllib.loads(GMO_SYMBOLS.read_text(encoding="utf-8"))["min_units"]
    quantiles = (tr["cost_quantile"], tr["cost_sensitivity_quantile"])

    fx_syms = cfgf["markets"]["fx"]["symbols"]
    cr_syms = cfgf["markets"]["crypto"]["symbols"]
    fx_series = {s: load_fx(s, limit_ms) for s in fx_syms}
    cr_series = {s: load_gmo(s, limit_ms) for s in cr_syms}
    cr_names = {s: s.split("_")[0] for s in cr_syms}
    cr_min = {s: min_tbl[s.split("_")[0]] for s in cr_syms}

    fx_model = load_fx_cost_model(slip_roundtrip_bp=0.0)
    cr_model = load_cost_model()
    fx_res = run_group(
        fx_series,
        tcfg,
        slot,
        fx_model,
        {},
        {s: s for s in fx_syms},
        limit_ms,
        tr["hold_fixed_bars"],
        quantiles,
    )
    cr_res = run_group(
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

    first_ms = min(
        int(v["t"][0]) for v in list(fx_series.values()) + list(cr_series.values()) if len(v["t"])
    )
    day0 = first_ms // MS_PER_DAY
    last_day = (limit_ms - 1) // MS_PER_DAY
    n_days = int(last_day - day0 + 1)
    block_days = tr["block_days"]
    blocks = np.arange(n_days) // block_days

    summary: dict = {}
    daily: dict = {}
    for arm in ARMS:
        all_trades = {}
        for q in quantiles:
            fx_t = costed_list(fx_res[arm], q)
            cr_t = costed_list(cr_res[arm], q)
            all_trades[q] = (fx_t, cr_t)
        fx_t, cr_t = all_trades[quantiles[0]]
        d = daily_pnl(fx_t + cr_t, day0, n_days)
        daily[arm] = d
        allm = fx_t + cr_t
        summary[arm] = {
            "件数": len(allm),
            "件数_為替": len(fx_t),
            "件数_暗号資産": len(cr_t),
            "粗い損益_円": float(sum(t.gross_jpy for t in allm)),
            "費用_円": float(sum(t.cost_jpy for t in allm)),
            "費用の後_円": float(sum(t.net_jpy for t in allm)),
            "費用の後_円_為替": float(sum(t.net_jpy for t in fx_t)),
            "費用の後_円_暗号資産": float(sum(t.net_jpy for t in cr_t)),
            "粗い損益_円_為替": float(sum(t.gross_jpy for t in fx_t)),
            "粗い損益_円_暗号資産": float(sum(t.gross_jpy for t in cr_t)),
            "費用の後_円_75%点": float(
                sum(t.net_jpy for t in joined_trades(all_trades[quantiles[1]]))
            ),
            "勝ち率": float(np.mean([t.net_jpy > 0 for t in allm])) if allm else float("nan"),
            "平均保有本数": float(np.mean([t.hold for t in allm])) if allm else float("nan"),
            "件数の内訳_為替": fx_res[arm]["stats"],
            "件数の内訳_暗号資産": cr_res[arm]["stats"],
        }

    p_diff = daily["age"]
    q_diff = daily["age"] - daily["median"]
    r_diff = daily["age"] - daily["fixed"]
    adj = tr["alpha"] / 3
    boot = {
        "P_age平均": block_interval(p_diff, blocks, tr["bootstrap_n"], tr["bootstrap_seed"], adj),
        "Q_age_minus_median": block_interval(
            q_diff, blocks, tr["bootstrap_n"], tr["bootstrap_seed"], adj
        ),
        "R_age_minus_fixed": block_interval(
            r_diff, blocks, tr["bootstrap_n"], tr["bootstrap_seed"], adj
        ),
    }
    age_trades = summary["age"]["件数"]
    trade_days = set()
    for q_list in (
        costed_list(fx_res["age"], quantiles[0]),
        costed_list(cr_res["age"], quantiles[0]),
    ):
        for t in q_list:
            trade_days.add((t.exit_ms // MS_PER_DAY - day0) // block_days)
    result = {
        "version": tr["version"],
        "registered": tr["registered"],
        "期間": {
            "為替の始まり": int(fx_series[fx_syms[0]]["t"][0]),
            "暗号資産の始まり": int(cr_series[cr_syms[0]]["t"][0]),
            "読む最後の日の次の日": tr["end"],
            "最後の日": dt.datetime.fromtimestamp((limit_ms - 1) / 1000, dt.timezone.utc)
            .date()
            .isoformat(),
        },
        "枠": {"元手円": tr["capital_jpy"], "枠数": tr["slots"], "1枠円": slot},
        "腕": summary,
        "検定": boot,
        "件数": {"決済件数_age": age_trades, "取引のある週ブロック数_age": len(trade_days)},
        "判定": verdict(
            [boot[k]["lower"] for k in boot],
            age_trades,
            len(trade_days),
            tr["min_n"],
            tr["min_blocks"],
        ),
        "未計上": ["スワップ（持ち越しの受け払い）", "為替の最小注文", "為替の滑り（0bpの仮定）"],
        "注意": "費用は中央値の価格差を主とし、75%点は感度。判定には使わない",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(result["判定"])
    return 0


# {
#   "責務": {"joined_trades": "為替と暗号資産の取引の列を1つにつなぐ"},
#   "引数": {"pair": "(為替の取引の列, 暗号資産の取引の列)"},
#   "戻り値": {"trades": "2つを連結した列"}
# }
def joined_trades(pair):
    return list(pair[0]) + list(pair[1])


if __name__ == "__main__":
    raise SystemExit(main())
