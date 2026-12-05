"""配分の候補 L1-V3 を、続きを作れる流れと、取引の追加費用で確かめます。

条件は docs/verification/20261205-regime-forwardable.md で測定の前に固定しました。
2026-08-29以降の損益は使いません(続く流れの判定は、値の有無だけを見ます)。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import apply_pool
from fx_trader.integration.market_context import align
from fx_trader.integration.regime_attrib import difference_table
from fx_trader.integration.regime_forward import breakeven_bp, charge_trades, continuing

sys.path.insert(0, str(Path(__file__).parent))
import regime_alloc_run as base_run  # noqa: E402

COSTS = (0.0, 0.5, 1.0, 2.0)
# 損益は銘柄の平均、取引数は合計なので、取引あたりの費用を引けない束
NO_COST = ("newC_pool",)


# {
#   "責務": {"measure": "流れの表1つについて、FuとL1-V3の成績と、円環のずらしの帰無の確率を返す"},
#   "引数": {"full": "打ち切りの日までの日×流れ", "label": "局面を使う区間の局面の列", "nulls": "帰無の回数"},
#   "戻り値": {"result": "Fu、L1-V3、差の円、年ごとの日シャープの差、帰無の確率、合否"}
# }
def measure(full: pd.DataFrame, label, nulls: int) -> dict:
    mean = ra.overall_mean(full.to_numpy())
    at = full.index >= base_run.FIRST
    m, mean, days = full.to_numpy()[at], mean[at], full.index.to_numpy()[at]
    ev = days >= base_run.START
    fu = ra.portfolio(m, *ra.weights("Fu", m, label, mean=mean))[ev]

    def v3(lab):
        return ra.portfolio(m, *ra.weights("V3", m, lab, mean=mean))[ev]

    real = v3(label)
    observed = ra.sharpe(real) - ra.sharpe(fu)
    years = pd.to_datetime(days[ev], unit="D").year
    wins = {
        int(y): float(ra.sharpe(real[years == y]) - ra.sharpe(fu[years == y]))
        for y in sorted(set(years))
    }
    out = {
        "streams": int(m.shape[1]),
        "Fu": base_run.summary(fu, days[ev]),
        "L1-V3": base_run.summary(real, days[ev]),
        "diff_yen": float((real - fu).sum() * base_run.YEN_PER_BP),
        "sharpe_diff": float(observed),
        "sharpe_diff_by_year": wins,
    }
    if nulls:
        null = np.array(
            [
                [ra.sharpe(v3(np.roll(label, int(s)))) - ra.sharpe(fu)]
                for s in ra.null_shifts(len(m), nulls, seed=0)
            ]
        )
        out["p"] = float(ra.p_values([observed], null)[0][0])
        out["passed"] = bool(
            out["p"] < 0.05 and out["diff_yen"] > 0 and sum(v > 0 for v in wins.values()) >= 3
        )
    return out


# {
#   "責務": {"main": "版ごとに、終わる流れの寄与、続く流れだけの成績、取引の追加費用の感度を測って保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="配分の候補を続く流れで確かめる")
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--nulls", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("results/integration/sized"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    integrate = base_run.load_script("streams_integrate")
    load = integrate._load_matrix_mod().load_matrix
    cache = integrate.matrix_cache(args.folder, 200)
    tcache = cache.with_name(f"{cache.stem}_trades.pkl")
    # 控えはこの道具の仲間が手元で書いたファイルだけを読む(外部から受け取らない)
    raw = pd.read_pickle(cache) if cache.exists() else load(args.folder, 200)
    trades = pd.read_pickle(tcache) if tcache.exists() else load(args.folder, 200, value="trades")
    if not cache.exists():
        raw.to_pickle(cache)
    if not tcache.exists():
        trades.to_pickle(tcache)
    raw = raw.sort_index()
    bdays, level, _, _ = base_run.btc_context(args.db)
    result = {}
    for pool in ("strict", "clean"):
        whole = apply_pool(raw, pool)
        alive = continuing(whole, base_run.CUT)
        full = whole[whole.index <= base_run.CUT]
        days = full.index.to_numpy()[full.index >= base_run.FIRST]
        label = align(bdays, level, days)
        ev = days >= base_run.START
        years = pd.to_datetime(days[ev], unit="D").year
        have = full[full.index >= base_run.START].notna()
        group = np.where(alive, "続く", "終わる")
        live = {
            name: {
                int(y): float(have.loc[:, group == name][years == y].sum(axis=1).mean())
                for y in sorted(set(years))
            }
            for name in ("続く", "終わる")
        }
        # 全部の流れでのL1-V3とFuの差を、続く流れと終わる流れへ分ける
        mean = ra.overall_mean(full.to_numpy())
        at = full.index >= base_run.FIRST
        m, mean = full.to_numpy()[at], mean[at]
        base = ra.weights("Fu", m, label, mean=mean)
        other = ra.weights("V3", m, label, mean=mean)
        start = int(np.searchsorted(days, base_run.START))
        split = {}
        for y in sorted(set(years)):
            yday = np.where(pd.to_datetime(days, unit="D").year == y, 1, 0)
            for r in difference_table(m, base, other, group, yday, start=start):
                if r["regime"] == 1:
                    split.setdefault(r["bundle"], {})[int(y)] = r["diff"] * base_run.YEN_PER_BP
        out = {
            "streams_all": int(len(alive)),
            "streams_continuing": int(alive.sum()),
            "live_per_day_by_year": live,
            "full_diff_split_yen": split,
            "continuing": measure(full.loc[:, alive], label, args.nulls),
            "ending": measure(full.loc[:, ~alive], label, 0),
        }
        print(
            f"{pool}: 全{len(alive)}本、続く{alive.sum()}本、差の分け方 { {k: round(sum(v.values())) for k, v in split.items()} }"
        )
        c = out["continuing"]
        print(
            f"  続く流れ: Fu {c['Fu']['total_yen']:+.0f}円 L1-V3 {c['L1-V3']['total_yen']:+.0f}円 "
            f"p{c.get('p', float('nan')):.3f} 年 { {k: round(v, 3) for k, v in c['sharpe_diff_by_year'].items()} } "
            f"{'合格' if c.get('passed') else '否'}"
        )
        # 取引の追加費用: 費用を引いてから、版と平均と重みを作り直す
        usable = alive & ~whole.columns.str.split("|").str[0].isin(NO_COST)
        names = whole.columns[usable]
        sweep = {}
        for cost in COSTS:
            charged = apply_pool(charge_trades(raw[names], trades, cost), pool)
            charged = charged[charged.index <= base_run.CUT]
            sweep[str(cost)] = measure(charged, label, args.nulls)
            s = sweep[str(cost)]
            print(
                f"  費用{cost}bp({len(names)}本): Fu {s['Fu']['total_yen']:+.0f}円 "
                f"L1-V3 {s['L1-V3']['total_yen']:+.0f}円 p{s.get('p', float('nan')):.3f}",
                flush=True,
            )
        out["cost_sweep"] = sweep
        out["breakeven_bp_diff"] = breakeven_bp(COSTS, [sweep[str(c)]["diff_yen"] for c in COSTS])
        out["breakeven_bp_level"] = breakeven_bp(
            COSTS, [sweep[str(c)]["L1-V3"]["total_yen"] for c in COSTS]
        )
        print(
            f"  差が0の費用 {out['breakeven_bp_diff']} / 版の合計が0の費用 {out['breakeven_bp_level']}"
        )
        result[pool] = out
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "regime_forwardable.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
