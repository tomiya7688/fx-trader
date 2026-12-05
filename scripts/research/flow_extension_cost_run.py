"""延ばした流れの後の期間の赤字を、費用と費用の前の損益に分けます。

結果を見た後の分析です。合否は docs/verification/20261205-flow-extension.md の固定のままで、変えません。
費用の前の版は `method_flows_run.py --charge-scale 0` で作ります。
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration import regime_alloc as ra
from fx_trader.integration.admissibility import refusal, size_factor
from fx_trader.integration.market_context import align
from fx_trader.integration.regime_attrib import bundle_pnl
from fx_trader.integration.stream_extension import reproduced, with_cost

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regime_alloc_run as base_run  # noqa: E402
from flow_extension_run import CHECK_UPTO, CUT, GROUPS, OOS_FROM, YEN_PER_BP, money  # noqa: E402

SHARES = (0.0, 0.25, 0.5, 1.0)  # 費用の倍率
EDGE = 2.0  # 探索の次の手: 元の期間の費用の前の平均が、費用の平均のこの倍を超える流れだけにする
REGIMES = {1: "静か", 2: "中", 3: "荒い"}


# {
#   "責務": {"load": "照合に通った流れの、差し引きと費用の日の表を返す(台帳の大きさの係数を掛ける)"},
#   "引数": {"old": "元の流れのフォルダ", "new": "延ばした版", "gross": "費用の前の版"},
#   "戻り値": {"net": "日×流れの差し引き(bp)", "cost": "日×流れの費用(bp)"}
# }
def load(old: Path, new: Path, gross: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    net, cost = {}, {}
    for g in GROUPS:
        file = f"flow_{g}.csv.gz"
        before, after = pd.read_csv(old / file), pd.read_csv(new / file)
        same = reproduced(before, after, CHECK_UPTO)
        used = [s for s in same if same[s] and refusal(f"flow_{g}|{s}", "strict") is None]
        a = after[after.stream.isin(used) & (after.day <= CUT)]
        full = pd.read_csv(gross / file)
        full = full[full.stream.isin(used) & (full.day <= CUT)]
        for s, t in with_cost(a, full).groupby("stream"):
            name = f"flow_{g}|{s}"
            t = t.set_index("day")
            net[name] = t.pnl_bp * size_factor(name)
            cost[name] = t.cost_bp * size_factor(name)
    n = pd.DataFrame(net).sort_index()
    return n, pd.DataFrame(cost).reindex(index=n.index, columns=n.columns)


# {
#   "責務": {"allocate": "日の表からFuの重みで配り、流れの束ごとの日の寄与を返す"},
#   "引数": {"table": "重みを作る日の表", "value": "配った重みで合計する日の表"},
#   "戻り値": {"names": "束の名前", "part": "日×束の寄与(bp)"}
# }
def allocate(table: pd.DataFrame, value: pd.DataFrame):
    m = table.to_numpy()
    w, denom = ra.weights("Fu", m, np.zeros(len(m), dtype=int))
    bundles = table.columns.str.split("|").str[0].to_numpy()
    return bundle_pnl(value.to_numpy(), w, denom, bundles)


# {
#   "責務": {"equal_mean": "稼働している流れの等配分の日の列を返す"},
#   "引数": {"table": "日の表"},
#   "戻り値": {"bp": "日の損益"}
# }
def equal_mean(table: pd.DataFrame) -> np.ndarray:
    m = table.to_numpy()
    return np.nansum(m, axis=1) / np.maximum(np.isfinite(m).sum(axis=1), 1)


# {
#   "責務": {"main": "費用の分解、費用の倍率ごとの成績、手法と局面の表、週明けの流れ、探索の次の手を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONとCSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="延ばした流れの費用の分解")
    ap.add_argument("--old", type=Path, default=Path("results/streams"))
    ap.add_argument("--new", type=Path, default=Path("results/streams_ext"))
    ap.add_argument("--gross", type=Path, required=True)
    ap.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    net, cost = load(args.old, args.new, args.gross)
    gross = net + cost
    days = net.index.to_numpy()
    periods = {"before": days <= CHECK_UPTO, "after": days >= OOS_FROM}
    report = {"streams_used": int(net.shape[1]), "periods": {}, "cost_share": {}}

    # 差し引きの重みのまま、円を差し引き、費用、費用の前に分ける
    names, part_net = allocate(net, net)
    _, part_cost = allocate(net, cost)
    for label, sel in periods.items():
        rows = {}
        for j, n in enumerate(names):
            a = float(part_net[sel, j].sum() * YEN_PER_BP)
            c = float(part_cost[sel, j].sum() * YEN_PER_BP)
            rows[str(n)] = {"net_yen": round(a), "cost_yen": round(c), "gross_yen": round(a + c)}
        report["periods"][label] = rows

    # 費用の倍率を縮め、直近の成績の重みも作り直す
    for share in SHARES:
        t = net + (1.0 - share) * cost
        _, part = allocate(t, t)
        report["cost_share"][str(share)] = {
            label: {"fu": money(part[sel].sum(axis=1)), "equal": money(equal_mean(t)[sel])}
            for label, sel in periods.items()
        }

    # 手法の束と、BTCの荒さの3区分(前日までの値)
    bdays, level, _, _ = base_run.btc_context(args.db)
    label = align(bdays, level, days)
    rows = []
    for j, n in enumerate(names):
        for period, sel in periods.items():
            for code, regime in REGIMES.items():
                pick = sel & (label == code)
                a = float(part_net[pick, j].sum() * YEN_PER_BP)
                c = float(part_cost[pick, j].sum() * YEN_PER_BP)
                rows.append(
                    {
                        "period": period,
                        "bundle": str(n),
                        "regime": regime,
                        "days": int(pick.sum()),
                        "net_yen": round(a),
                        "cost_yen": round(c),
                        "gross_yen": round(a + c),
                    }
                )

    # 探索(結果を見た後): BTCの荒さで不得意の流れを外す版(R25のL1-V3)を、延ばした流れに当てる
    m = net.to_numpy()
    w, denom = ra.weights("V3", m, label)
    report["regime_drop"] = {
        name: {
            "net": money(ra.portfolio(m, w, denom)[sel]),
            "gross": money(ra.portfolio(gross.to_numpy(), w, denom)[sel]),
        }
        for name, sel in periods.items()
    }

    # Fuは稼働の日が足りない週明けの流れに配らないので、等配分で別に出す
    gap = net.columns[net.columns.str.startswith("flow_gap|")]
    report["gap_equal"] = {"streams": int(len(gap))}
    for name, sel in periods.items():
        report["gap_equal"][name] = {
            "net": money(equal_mean(net[gap])[sel]),
            "gross": money(equal_mean(gross[gap])[sel]),
        }

    # 探索(結果を見た後): 元の期間の費用の前の平均が費用の倍を超える流れ
    b, f = periods["before"], periods["after"]
    keep = net.columns[(gross[b].mean() > EDGE * cost[b].mean()) & (cost[b].mean() > 0)]
    picked = {"streams": int(len(keep))}
    if len(keep):
        _, part = allocate(net[keep], net[keep])
        picked.update(
            {
                name: {
                    "fu": money(part[sel].sum(axis=1)),
                    "equal": money(equal_mean(net[keep])[sel]),
                }
                for name, sel in periods.items()
            }
        )
    report["edge_over_cost"] = picked

    # 費用の前の符号が、後の期間にも続くか
    past, future = gross[b].mean(), gross[f].mean()
    both = past.notna() & future.notna()
    report["gross_persistence"] = {
        "past_positive": int((both & (past > 0)).sum()),
        "past_positive_then_positive": float((future[both & (past > 0)] > 0).mean()),
        "past_negative": int((both & (past <= 0)).sum()),
        "past_negative_then_positive": float((future[both & (past <= 0)] > 0).mean()),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "flow_extension_cost.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(args.out / "flow_extension_regime.csv", index=False)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
