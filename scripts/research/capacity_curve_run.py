# {
#   "責務": {"capacity_curve_run": "建玉の大きさごとの往復の滑りを銘柄ごとに測り、再投資した時の1年の円を出す"},
#   "処理": [
#     "控えの約定(GMOのレバレッジ)を銘柄ごとに読む",
#     "約定の向きに60秒で25bp以上動いた約定を入りとし(60秒に1件)、比べに無作為の分の約定も取る",
#     "入りと、180秒後の反対側の出で、建玉の格子ごとに約定を1秒歩いて滑りを足す",
#     "規則4(狭い6銘柄)の1件の値幅から滑りを引き、10万円・倍率2で1年の複利を回す"
#   ],
#   "引数": {"--cache": "約定の控え", "--out": "結果のJSON"},
#   "補足": ["設定は config/capacity_curve.toml。設計: docs/features/sizing-and-capacity.md"]
# }
import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.integration.sizing import interp_slip_bp, walk_fill_bp
from fx_trader.sources.gmo_trades import parse_trades

ROOT = Path(__file__).resolve().parents[2]
LIQUID = ("BTC_JPY", "ETH_JPY", "SOL_JPY", "DOGE_JPY", "ADA_JPY", "XRP_JPY")


# {
#   "責務": {"_load": "銘柄の控えを全部読み、時刻順につなぐ"},
#   "引数": {"cache": "控え", "symbol": "銘柄"},
#   "戻り値": {"arrays": "(時刻, 価格, 数量, 買い主導)。無ければNone"}
# }
def _load(cache: Path, symbol: str):
    parts = [parse_trades(p.read_bytes()) for p in sorted(cache.glob(f"*_{symbol}.csv.gz"))]
    parts = [p for p in parts if len(p.t_s)]
    if not parts:
        return None
    t = np.concatenate([p.t_s for p in parts])
    order = np.argsort(t, kind="stable")
    cols = [np.concatenate([getattr(p, f) for p in parts])[order] for f in ("price", "size", "buy")]
    return t[order], cols[0], cols[1], cols[2].astype(bool), len(parts)


# {
#   "責務": {"_entries": "入りの約定の番号を選ぶ(動く場面と、無作為の分)"},
#   "処理": [
#     "動く場面: その約定の向きに、move_s秒後の最後の約定の価格がmove_bp以上動いた約定。前の入りからmove_s秒あける",
#     "無作為: 各分の最初の約定から、同じ数だけ乱数で選ぶ"
#   ],
#   "引数": {"t": "時刻", "p": "価格", "buy": "買い主導", "cfg": "設定", "rng": "乱数"},
#   "戻り値": {"entries": "{'move': 番号, 'random': 番号}"}
# }
def _entries(t, p, buy, cfg, rng) -> dict[str, np.ndarray]:
    later = np.searchsorted(t, t + float(cfg["move_s"]), side="right") - 1
    sign = np.where(buy, 1.0, -1.0)
    moved = sign * (p[later] / p - 1.0) * 1e4 >= float(cfg["move_bp"])
    picked, last = [], -np.inf
    for k in np.flatnonzero(moved):
        if t[k] - last >= float(cfg["move_s"]):
            picked.append(k)
            last = t[k]
    move = np.array(picked, dtype=int)
    minute = np.floor(t / 60.0)
    first_of_minute = np.flatnonzero(np.r_[True, minute[1:] != minute[:-1]])
    size = min(len(move), len(first_of_minute))
    random = np.sort(rng.choice(first_of_minute, size=size, replace=False)) if size else move[:0]
    return {"move": move, "random": random}


# {
#   "責務": {"_round_trip": "入りの番号ごとに、格子の建玉の往復の滑り(bp)を出す"},
#   "処理": [
#     "入りはその約定から同じ側を歩く",
#     "出は hold_s 秒後以後の最初の反対側の約定から歩く。無ければその入りは除く"
#   ],
#   "引数": {"t": "時刻", "p": "価格", "q": "数量", "buy": "買い主導", "ks": "入りの番号", "cfg": "設定"},
#   "戻り値": {"slip": "(入りの数, 格子の数)の配列"}
# }
def _round_trip(t, p, q, buy, ks, cfg) -> np.ndarray:
    grid = [float(g) for g in cfg["grid_jpy"]]
    walk = float(cfg["walk_s"])
    rows = []
    for k in ks:
        start = np.searchsorted(t, t[k] + float(cfg["hold_s"]), side="left")
        opposite = np.flatnonzero(buy[start : start + 5000] != buy[k])
        if not opposite.size:
            continue
        x = start + int(opposite[0])
        rows.append(
            [
                walk_fill_bp(t, p, q, buy, int(k), g, walk) + walk_fill_bp(t, p, q, buy, x, g, walk)
                for g in grid
            ]
        )
    return np.array(rows).reshape(-1, len(grid))


# {
#   "責務": {"_compound": "1件の値幅から建玉に応じた滑りを引き、日ごとに複利で回す"},
#   "処理": ["建玉=資金×倍率。1日の伸び=件数×(値幅−滑り(建玉))×倍率÷1万"],
#   "引数": {"slip_row": "格子ごとの滑り(銘柄の平均)", "grid": "格子", "spec": "規則の値", "gross": "1件の値幅"},
#   "戻り値": {"path": "日ごとの資金", "peak_daily": "最大の日の伸び", "cap": "滑りが値幅の半分になる建玉"}
# }
def _compound(slip_row, grid, spec, gross) -> dict:
    equity = float(spec["start_jpy"])
    lev, n = float(spec["leverage"]), float(spec["trades_per_day"])
    path = [equity]
    for _ in range(int(spec["days"])):
        slip = float(interp_slip_bp([equity * lev], slip_row, grid)[0])
        equity *= 1.0 + n * (gross - slip) * lev / 1e4
        path.append(equity)
    fine = np.geomspace(grid[0], grid[-1], 400)
    slips = interp_slip_bp(fine, slip_row, grid)
    half = fine[slips >= gross / 2]
    zero = fine[slips >= gross]
    # 円の日の伸びが最大になる建玉(件数×(値幅−滑り)×建玉)
    yen = n * (gross - slips) * fine / 1e4
    return {
        "end_jpy": path[-1],
        "day_90": path[90],
        "day_180": path[180],
        "cap_half_notional": float(half[0]) if half.size else None,
        "cap_zero_notional": float(zero[0]) if zero.size else None,
        "best_notional": float(fine[int(np.argmax(yen))]),
        "best_daily_yen": float(yen.max()),
    }


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/sizing/capacity_curve.json"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "gmo_trades_lev")
    parser.add_argument("--out", type=Path, default=ROOT / "results/sizing/capacity_curve.json")
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config" / "capacity_curve.toml").read_text("utf-8"))
    grid = [float(g) for g in cfg["grid_jpy"]]
    rng = np.random.default_rng(20261203)
    out: dict = {"grid_jpy": grid, "symbols": {}, "made": dt.date.today().isoformat()}
    for symbol in cfg["symbols"]:
        loaded = _load(args.cache, symbol)
        if loaded is None:
            continue
        t, p, q, buy, days = loaded
        item = {"days": days, "trades": int(len(t))}
        for kind, ks in _entries(t, p, buy, cfg, rng).items():
            slip = _round_trip(t, p, q, buy, ks, cfg)
            item[kind] = {
                "entries": int(len(slip)),
                "per_day": float(len(slip) / days),
                "median": np.median(slip, axis=0).tolist() if len(slip) else None,
                "mean": slip.mean(axis=0).tolist() if len(slip) else None,
            }
        out["symbols"][symbol] = item
        print(symbol, item["move"]["entries"], item["move"]["mean"], flush=True)
    spec = cfg["rule4_liquid"]
    out["compound"] = {}
    for kind in ("move", "random"):
        for stat in ("mean", "median"):
            rows = [
                out["symbols"][s][kind][stat]
                for s in LIQUID
                if s in out["symbols"] and out["symbols"][s][kind][stat]
            ]
            row = np.mean(rows, axis=0)
            for name, gross in (("gross", float(spec["gross_bp"])), ("half", spec["gross_bp"] / 2)):
                out["compound"][f"{kind}:{stat}:{name}"] = {
                    "slip_row": row.tolist(),
                    **_compound(row, grid, spec, float(gross)),
                }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), "utf-8")
    for key, val in out["compound"].items():
        print(
            key,
            f"1年 {val['end_jpy']:,.0f}円 90日 {val['day_90']:,.0f} 180日 {val['day_180']:,.0f}",
            f"半分の建玉 {val['cap_half_notional']} 最良の建玉 {val['best_notional']:,.0f}",
            f"最良の日 {val['best_daily_yen']:,.0f}円",
        )


if __name__ == "__main__":
    main()
