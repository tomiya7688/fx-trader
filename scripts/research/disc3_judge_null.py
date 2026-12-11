"""3規則の前向き判定を毎日見た時の誤りの合格を測り、固定した選び方で直し案を1つ選ぶ(読み取りだけ)。

条件は config/disc3_judge_null.toml(模擬を回す前に固定)。
入力: disc3_forward_run.py が作る取引表(過去を含む disc3_trades_all.csv)。data_end より前だけを使います。
実行: .venv/Scripts/python.exe scripts/research/disc3_judge_null.py --trades <disc3_trades_all.csv>
"""

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis import judge_null as jn
from fx_trader.analysis.audit import _pool_paths
from fx_trader.discovery.forward_judge import HYPOTHESES
from fx_trader.discovery.forward_judge_v2 import daily_arrays, with_canonical

RULES = list(HYPOTHESES)
# 前向き(2026-12-03〜12-10)の1日の件数。件数だけを使い、損益は使いません
FORWARD_PER_DAY = {"disc_spike60": 18.6, "disc_bounce60": 10.7, "disc_crowd240": 56.1}
DAY_MS = 86_400_000
NUMBER_OF_LOOKS = {
    "daily_min30": 336,
    "obf30_120": 91,
    "look60": 1,
    "look120": 1,
    "looks30_60": 2,
    "looks60_120": 2,
}


# {
#   "責務": {"day_number": "日付(UTC)を、取引表と同じ22時区切りの日の番号にする"},
#   "引数": {"date": "ISOの日付"},
#   "戻り値": ["日の番号"]
# }
def day_number(date: str) -> int:
    return int(pd.Timestamp(date, tz="UTC").timestamp() * 1000) // DAY_MS


# {
#   "責務": {"load": "取引表を読み、data_endより前の遅れ5分だけにして、正本の費用の後の値を足す"},
#   "引数": {"path": "取引表", "cfg": "設定"},
#   "戻り値": ["列netとnet_canonicalを持つ表"]
# }
def load(path: Path, cfg: dict) -> pd.DataFrame:
    t = pd.read_csv(path)
    end_ms = day_number(cfg["data_end"]) * DAY_MS
    t = t[(t["delay"] == cfg["delay"]) & (t["ts"] < end_ms)].reset_index(drop=True)
    return with_canonical(t)


# {
#   "責務": {"pool": "1規則の、first日からlast日の手前までの全部の暦日の集計を作る(取引のない日は0)"},
#   "引数": {"t": "取引表", "rule": "規則名", "first": "最初の日", "last": "終わりの日(含まない)", "col": "損益の列"},
#   "戻り値": ["(日,4)の配列"]
# }
def pool(t: pd.DataFrame, rule: str, first: int, last: int, col: str) -> np.ndarray:
    _, regime, values = HYPOTHESES[rule]
    g = t[(t["rule"] == rule) & (t["day"] >= first) & (t["day"] < last)]
    arrays = daily_arrays(
        g[col].to_numpy(),
        g[regime].astype(str).isin(values).to_numpy(),
        g["day"].to_numpy() - first,
        last - first,
    )
    return np.stack(arrays, axis=1)


# {
#   "責務": {"select": "固定した選び方で、候補を1つ選ぶ"},
#   "処理": [
#     "2つの密度の両方で、3規則のどれかの合格が目標以下の候補を残す",
#     "過去のままの優位の合格率(3規則と2密度の平均)が最大のものを取る",
#     "差が2ポイント以内なら見る回数の少ないものにする"
#   ],
#   "引数": {"res": "模擬の結果", "target": "誤りの上限", "horizon": "日数"},
#   "戻り値": ["{候補の表, 採用(無ければNone)}"]
# }
def select(res: dict, target: float, horizon: int) -> dict:
    table = {}
    for name in NUMBER_OF_LOOKS:
        null = [res[d]["null"][name][horizon]["any"] for d in ("pool", "busy")]
        power = [np.mean(res[d]["past"][name][horizon]["rule"]) for d in ("pool", "busy")]
        table[name] = {"null": null, "power": float(np.mean(power)), "ok": max(null) <= target}
    ok = [n for n, v in table.items() if v["ok"]]
    if not ok:
        return {"candidates": table, "adopted": None}
    best = max(table[n]["power"] for n in ok)
    near = [n for n in ok if table[n]["power"] >= best - 0.02]
    adopted = min(near, key=lambda n: (NUMBER_OF_LOOKS[n], -table[n]["power"]))
    return {"candidates": table, "adopted": adopted}


# {
#   "責務": {"main": "2つの密度で、優位なし・過去のまま・半分の合格の確率を測り、保存する"},
#   "処理": ["取引表を読む", "密度ごとに再抽出して判定する", "長い期間の規則ごとの値と、最も不利な帰無も出す", "候補を選ぶ"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/disc3_judge_null.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_judge_null.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    cands = cfg["candidates"]
    alpha = cfg["alpha_family"] / len(RULES)
    horizons = [8, *cfg["horizons"]]  # 8日は今の記録の長さ(参考。選び方には使わない)
    t = load(args.trades, cfg)
    first, last = day_number(cfg["joint_start"]), day_number(cfg["data_end"])
    run = {
        "n_paths": cfg["paths"],
        "mean_block": cfg["mean_block"],
        "seed": cfg["seed"],
        "alpha": alpha,
    }
    joint = {c: [pool(t, r, first, last, c) for r in RULES] for c in ("net", "net_canonical")}
    totals = sum(a[:, 0] + a[:, 2] for a in joint["net"])
    picked = {
        "pool": np.arange(last - first),
        "busy": jn.busy_days(totals, cfg["busy_target_per_day"]),
    }
    res: dict = {}
    info: dict = {}
    for density, days in picked.items():
        base = {c: [a[days] for a in joint[c]] for c in joint}
        effects = {
            "null": [jn.shift_effect(a, 0.0) for a in base["net"]],
            "null_canonical": [jn.shift_effect(a, 0.0) for a in base["net_canonical"]],
            "past": base["net"],
            "half": [jn.shift_effect(a, 0.5) for a in base["net"]],
            "past_canonical": base["net_canonical"],
        }
        res[density] = {k: jn.simulate(v, cands, horizons, **run) for k, v in effects.items()}
        res[density]["null_no_better"] = jn.simulate(
            effects["null"], cands, horizons, need_better=False, **run
        )
        idx = _pool_paths(
            len(days), 365, cfg["paths"], cfg["mean_block"], np.random.default_rng(cfg["seed"])
        )
        info[density] = {
            "元の日": int(len(days)),
            "規則": {
                r: {
                    "1日の件数": float((a[:, 0] + a[:, 2]).mean()),
                    "内の割合": float(a[:, 0].sum() / (a[:, 0] + a[:, 2]).sum()),
                    "内の平均bp": float(a[:, 1].sum() / a[:, 0].sum()),
                    "外の平均bp": float(a[:, 3].sum() / a[:, 2].sum()),
                    "内の平均bp_正本の費用": float(c[:, 1].sum() / c[:, 0].sum()),
                    "365日の内の取引日の中央値": float(np.median((a[idx, 0] > 0).sum(axis=1))),
                }
                for r, a, c in zip(RULES, base["net"], base["net_canonical"], strict=True)
            },
        }
    long_pool = {}
    for r in RULES:
        start = int(t[t["rule"] == r]["day"].min())
        a = pool(t, r, start, last, "net")
        long_pool[r] = {
            "元の日": last - start,
            "null": jn.simulate([jn.shift_effect(a, 0.0)], cands, horizons, **run),
            "past": jn.simulate([a], cands, horizons, **run),
        }
    # 事後の感度(選び方には使わない): 規則ごとに、前向きの件数の密度まで活発な日だけにした優位なし
    dense = {}
    for r in RULES:
        a = pool(t, r, int(t[t["rule"] == r]["day"].min()), last, "net")
        days = jn.busy_days(a[:, 0] + a[:, 2], FORWARD_PER_DAY[r])
        b = jn.shift_effect(a[days], 0.0)
        shown = {k: cands[k] for k in ("v1", "look120")}
        dense[r] = {
            "元の日": int(len(days)),
            "1日の件数": float((b[:, 0] + b[:, 2]).mean()),
            "null": jn.simulate([b], shown, horizons, **run),
        }
    selection = select(res, cfg["fwer_target"], 365)
    out = {
        "config": str(args.config.as_posix()),
        "入力のsha256": hashlib.sha256(args.trades.read_bytes()).hexdigest(),
        "入力の件数": int(len(t)),
        "info": info,
        "joint": res,
        "long_pool": long_pool,
        "事後_規則ごとの前向きの密度": dense,
        "selection": selection,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for density in res:
        print(density, info[density])
        for effect, by in res[density].items():
            for name, h in by.items():
                cells = " ".join(
                    f"{d}d={v['any']:.3f}[{'/'.join(f'{x:.3f}' for x in v['rule'])}]"
                    for d, v in h.items()
                )
                print(f"  {effect:15s} {name:12s} {cells}")
    for r, v in long_pool.items():
        for effect in ("null", "past"):
            line = " ".join(f"{n}={h[365]['any']:.3f}" for n, h in v[effect].items())
            print("long", r, v["元の日"], effect, line)
    for r, v in dense.items():
        for n, h in v["null"].items():
            shown = {d: x["any"] for d, x in h.items()}
            print("dense", r, v["元の日"], round(v["1日の件数"], 1), n, shown)
    print(json.dumps(selection, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
