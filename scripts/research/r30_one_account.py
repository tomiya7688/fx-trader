"""R30: キャリー(MXN円)と決済日の仲値の後の売りを、GMOの外国為替FXの1口座で同時に持つ(Issue #67)。

固定値: config/r30_one_account.toml(結果を見る前に固定)。費用と期間の扱いは R27
(config/stream_money_table.toml、scripts/research/stream_money_table.py)と同じ関数を使う。
入力: results/fx_em_carry/daily.csv、results/streams/flow_settlement.csv。
円は元手10万円。2つの流れの日の円を暦日で足し、単独と組み合わせを同じ物差しで比べる。
出力: 標準出力と results/flows/r30_one_account.json。投資の助言ではありません。
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_money_table as smt  # noqa: E402

from fx_trader.costs import canonical_net_bp, load_fx_cost_model  # noqa: E402

ROOT = smt.ROOT
CAPITAL = smt.CAPITAL


# {
#   "責務": {"carry_series": "キャリーの日の割合(建玉=元手、費用の正本の後)を暦日の列にする"},
#   "処理": ["R27と同じく持つ日の印を戻す", "倍率の建玉で費用表を作り、建て替えの費用を引く", "close_at_end が真で末日に持ち高が残るなら、末日に決済の片道費用を引く", "暦日へ並べる"],
#   "引数": {"cfg": "R27の固定値", "path": "キャリーの日のCSV", "lev": "キャリーの倍率", "key": "main か stress", "a": "最初の暦日の番号", "b": "終わりの暦日の番号(含まない)", "end": "この日付以後の行は持ち高を戻す前に除く。Noneは全部の行", "close_at_end": "真なら末日の持ち高を決済する費用を引く（既定は偽で、既存の呼出しは変わらない）"},
#   "戻り値": {"result": "暦日ごとの割合の配列"}
# }
def carry_series(
    cfg: dict,
    path: Path,
    lev: float,
    key: str,
    a: int,
    b: int,
    end: str | None = None,
    close_at_end: bool = False,
) -> np.ndarray:
    c = cfg["carry"]
    d = pd.read_csv(path)
    if end is not None:
        d = d[d["day"] < end]
    name = c["symbol"].split("_")[0]
    half = c["old_roundtrip_bp"] / 2 / 1e4
    daily, held = smt.recover_held(
        d[f"{name}:always"].to_numpy(), d[f"{name}:filtered"].to_numpy(), half
    )
    number = np.array(
        [(dt.date.fromisoformat(x) - smt.EPOCH).days for x in d["day"]], dtype=np.int64
    )
    ts = number * 86_400_000 + c["execution_hour_utc"] * 3_600_000
    model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
    table = model.table(
        [c["symbol"]] * len(d), ts, 0, lev * CAPITAL, venue="gmo_fx", quantile=c[f"{key}_quantile"]
    )
    cost = table["total_bp"].to_numpy() / 2 / 1e4
    net = smt.carry_pnl(daily, held, cost)
    if close_at_end:
        net = charge_exit_at_end(net, held, cost)
    return smt.calendar_series(number, net, a, b)


# {
#   "責務": {"charge_exit_at_end": "末日に持ち高が残る時、その日の損益から決済の片道費用を引く（持ち続けの末日の費用と揃える）"},
#   "処理": ["末日の持ち高が0なら何もしない", "末日の持ち高 × 末日の片道費用を、末日の損益から引く"],
#   "引数": {"net": "費用の後の日の損益の割合", "held": "持ち高（0か1）", "cost": "片道の費用の割合（日ごと）"},
#   "戻り値": {"result": "末日だけ決済費用を引いた損益の配列（新しい配列）"}
# }
def charge_exit_at_end(net: np.ndarray, held: np.ndarray, cost: np.ndarray) -> np.ndarray:
    out = np.array(net, dtype=np.float64)
    if len(out) and held[-1] != 0:
        out[-1] -= held[-1] * cost[-1]
    return out


# {
#   "責務": {"settlement_series": "決済日の流れの1回の割合(費用の正本の後)を暦日の列にする"},
#   "処理": ["R27と同じく表の手数料を足し戻し、正本の手数料と滑りを引く", "暦日へ並べる"],
#   "引数": {"cfg": "R27の固定値", "path": "決済日の流れのCSV", "key": "main か stress", "a": "最初の暦日の番号", "b": "終わりの暦日の番号(含まない)"},
#   "戻り値": {"result": "暦日ごとの割合の配列(建玉=元手)"}
# }
def settlement_series(cfg: dict, path: Path, key: str, a: int, b: int) -> np.ndarray:
    c = cfg["settlement"]
    s = pd.read_csv(path)
    s = s[(s["day"] >= a) & (s["day"] < b)]
    model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
    table = model.table(["USD_JPY"] * len(s), 0, 0, 1e6, venue="gmo_fx", spread_in_price=True)
    net = canonical_net_bp(
        s["pnl_bp"].to_numpy(), float(table["fee_bp"].iloc[0]), table["total_bp"]
    )
    return smt.calendar_series(s["day"].to_numpy(), np.asarray(net) * 1e-4, a, b)


# {
#   "責務": {"judge": "固定した合否で、1口座で持つ価値があるかを返す"},
#   "引数": {"combo": "組み合わせの主の版", "stress": "組み合わせの辛い版", "singles": "単独の主の版の年の円の一覧", "max_half": "途中で半分を割る確率の上限"},
#   "戻り値": {"result": "合格か不合格と理由"}
# }
def judge(combo: dict, stress: dict, singles: list[float], max_half: float) -> str:
    year = combo["固定の建玉の年の円"]
    half = combo["分布"]["途中で半分を割る確率"]
    if year <= max(singles):
        return "不合格: 組み合わせが単独を超えない"
    if stress["固定の建玉の年の円"] <= 0:
        return "不合格: 辛い版が正でない"
    if half >= max_half:
        return f"不合格: 途中で半分を割る確率が{half:.4f}"
    return "合格"


# {
#   "責務": {"main": "倍率の組ごとに、単独と1口座の組み合わせを同じ物差しで測る"},
#   "処理": ["固定値を読む", "倍率の上限を確かめる", "2つの流れの暦日の列を作る", "単独と和の円・最悪日・落ち込み・t値・分布を出す", "固定した合否を付ける"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out の結果を書く"},
#   "エラー": ["倍率の和が口座の上限を超える時(ValueError)"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/r30_one_account.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / "config/r30_one_account.toml").read_text(encoding="utf-8"))
    a, b = ((dt.date.fromisoformat(cfg[k]) - smt.EPOCH).days for k in ("after", "before"))
    dist = base["distribution"]
    out: dict = {"固定値": cfg, "期間の暦日": b - a, "組": {}}
    for lc, ls in cfg["pairs"]:
        if lc + ls > cfg["account_leverage_cap"]:
            raise ValueError(f"倍率の和{lc + ls}が口座の上限を超えます")
        res: dict = {}
        for key in ("main", "stress"):
            rc = carry_series(base, args.carry, lc, key, a, b) * lc
            rs = settlement_series(base, args.settlement, key, a, b) * ls
            # 割合は建玉=元手に倍率を掛けた後の値なので、money_row には倍率1で渡す
            res[key] = {
                "キャリー単独": smt.money_row(rc, 1.0, 365.0, dist["paths"], dist["seed"]),
                "決済日単独": smt.money_row(rs, 1.0, 365.0, dist["paths"], dist["seed"]),
                "1口座の和": smt.money_row(rc + rs, 1.0, 365.0, dist["paths"], dist["seed"]),
                "日の円の相関(両方が0でない日)": float(
                    np.corrcoef(rc[(rc != 0) & (rs != 0)], rs[(rc != 0) & (rs != 0)])[0, 1]
                )
                if ((rc != 0) & (rs != 0)).sum() > 2
                else None,
                "両方が動いた日数": int(((rc != 0) & (rs != 0)).sum()),
            }
        m = res["main"]
        verdict = judge(
            m["1口座の和"],
            res["stress"]["1口座の和"],
            [m["キャリー単独"]["固定の建玉の年の円"], m["決済日単独"]["固定の建玉の年の円"]],
            cfg["max_half_prob"],
        )
        label = f"キャリー{lc:g}倍+決済日{ls:g}倍"
        out["組"][label] = {"主の版": res["main"], "辛い版": res["stress"], "判定": verdict}
        for key in ("main", "stress"):
            for part in ("キャリー単独", "決済日単独", "1口座の和"):
                r = res[key][part]
                d = r["分布"]
                print(
                    f"{label} {key} {part}: 年 {r['固定の建玉の年の円']:+,.0f}円 "
                    f"最悪日 {r['固定の建玉の最悪日の円']:,.0f} 落ち込み {r['固定の建玉の最大の落ち込みの円']:,.0f} "
                    f"t={r['日の円のHACのt値']:.2f} 1年後中央 {d['1年後の円_中央']:,.0f} "
                    f"5%点 {d['1年後の円_5%点']:,.0f} 半分 {d['途中で半分を割る確率']:.4f}"
                )
            print(
                f"  相関 {res[key]['日の円の相関(両方が0でない日)']} 両方の日 {res[key]['両方が動いた日数']}"
            )
        print(f"  判定: {verdict}")
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
