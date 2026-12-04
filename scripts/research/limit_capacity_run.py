# {
#   "責務": {"limit_capacity_run": "規則4の入りで指値を置く版の容量曲線(P1)と、厚い日ゲート(P2)を、成行と同じ枠で測る"},
#   "処理": [
#     "控えの約定を日ごと・銘柄ごとに読み、入り(先読みの定義と、先読みなしの補助)ごとに成行の滑りと指値の約定を測る",
#     "建玉の格子ごとに、成行・指値(約定した件だけ、未約定を0円で含む全体)の1入りあたりの費用後のbpと円を出す",
#     "日ごとの円の系列を作り、90/180/365日と全期間の日平均・年・最悪日・最大の落ち込みを出す",
#     "前の取れている日の出来高・スプレッド・ボラで厚い日を決め、建玉を2〜3倍にした時の日平均円を、乱数の日と比べる"
#   ],
#   "引数": {"--cache": "約定の控え", "--out": "結果のJSON", "--step-days": "日の間隔(既定は設定の値。奇数日が揃ったら1)", "--offset-days": "最初の日のずらし"},
#   "副作用": {"ファイル": "results/sizing/limit_capacity.json"},
#   "補足": ["固定: config/limit_capacity.toml。約定は公開約定の通過で判定した楽観側の上限。設計: docs/features/sizing-and-capacity.md"]
# }
import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.integration.limit_fill import (
    EntryTable,
    causal_entries,
    effective_bp,
    entry_table,
    forward_entries,
)
from fx_trader.sources.gmo_trades import parse_trades

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"_day_features": "1日1銘柄の約定から、出来高(円)・スプレッド(bp)・1分ボラ(bp)を出す"},
#   "引数": {"t,p,q,buy": "約定の列"},
#   "戻り値": {"feat": "(出来高, スプレッド, ボラ)"}
# }
def _day_features(t, p, q, buy) -> tuple[float, float, float]:
    vol = float((p * q).sum())
    flip = np.flatnonzero(buy[1:] != buy[:-1]) + 1
    spread = float(np.mean(np.abs(p[flip] - p[flip - 1]) / p[flip - 1]) * 1e4) if flip.size else 0.0
    minute = np.floor(t / 60.0).astype(np.int64)
    last = np.r_[minute[1:] != minute[:-1], True]
    px = p[last]
    ret = np.diff(np.log(px)) * 1e4 if len(px) > 2 else np.zeros(1)
    return vol, spread, float(ret.std())


# {
#   "責務": {"_stat_row": "テーブルの集合(日×銘柄)から、1つのテーブルにまとめて効きを出す"},
#   "引数": {"tabs": "テーブル", "ks": "k", "gross": "値幅", "stat": "集計", "cfg": "設定"},
#   "戻り値": {"out": "effective_bpの結果"}
# }
def _pool(tabs, n_k, n_g) -> EntryTable:
    return EntryTable.concat(tabs, n_k, n_g)


# {
#   "責務": {"_window_stats": "日の円の系列から、日平均・年・最悪日・最大の落ち込みを出す"},
#   "引数": {"y": "日の円(日付順、取れている日だけ)"},
#   "戻り値": {"stats": "日平均、年(×365、再投資なし)、最悪日、最大の落ち込み(累計の山からの下げ)、日数"}
# }
def _stats(y: np.ndarray) -> dict:
    if not len(y):
        return {"days": 0, "mean": None, "year": None, "worst": None, "max_dd": None}
    cum = np.cumsum(y)
    peak = np.maximum.accumulate(np.r_[0.0, cum])[1:]
    return {
        "days": int(len(y)),
        "mean": float(y.mean()),
        "year": float(y.mean() * 365),
        "worst": float(y.min()),
        "max_dd": float((peak - cum).max()),
    }


# {
#   "責務": {"_window_mask": "最後の日からW日以内の日のマスクを返す(0は全期間)"},
#   "引数": {"dates": "日付の列", "last": "最後の日", "w": "日数"},
#   "戻り値": {"mask": "bool配列"}
# }
def _window_mask(dates, last, w: int) -> np.ndarray:
    if w == 0:
        return np.ones(len(dates), bool)
    return np.array([(last - d).days < w for d in dates])


# {
#   "責務": {"_ratios": "日ごとの特徴を、前の取れている日の値÷それ以前の取れている日の中央値の比にする(その日の値は使わない)"},
#   "引数": {"feat": "(日数, 特徴数)", "min_hist": "最小の履歴の日数"},
#   "戻り値": {"ratio": "(日数, 特徴数)。履歴が足りない日はnan"}
# }
def _ratios(feat: np.ndarray, min_hist: int) -> np.ndarray:
    out = np.full(feat.shape, np.nan)
    for d in range(1, len(feat)):
        prev = d - 1
        if prev >= min_hist:
            out[d] = feat[prev] / np.median(feat[:prev], axis=0)
    return out


# {
#   "責務": {"_rule_mask": "『特徴 >= 数 and 特徴 <= 数』の形のゲートの規則を、日のマスクにする(evalは使わない)"},
#   "引数": {"rule": "規則の文字列", "ratios": "特徴名→日ごとの比(nanは偽)"},
#   "戻り値": {"mask": "bool配列"}
# }
def _rule_mask(rule: str, ratios: dict) -> np.ndarray:
    mask = None
    for part in rule.split(" and "):
        name, op, num = part.split()
        x = ratios[name]
        with np.errstate(invalid="ignore"):
            cur = (x >= float(num)) if op == ">=" else (x <= float(num))
        cur = np.where(np.isnan(x), False, cur)
        mask = cur if mask is None else mask & cur
    return mask


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/sizing/limit_capacity.json"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "gmo_trades_lev")
    parser.add_argument("--out", type=Path, default=ROOT / "results/sizing/limit_capacity.json")
    parser.add_argument("--step-days", type=int, default=None)
    parser.add_argument("--offset-days", type=int, default=0)
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config" / "limit_capacity.toml").read_text("utf-8"))
    base = tomllib.loads((ROOT / "config" / "capacity_curve.toml").read_text("utf-8"))
    step = args.step_days or int(base["step_days"])
    first = dt.date.fromisoformat(base["first"]) + dt.timedelta(days=args.offset_days)
    last = dt.date.fromisoformat(base["last"])
    lim, gate, frame = cfg["limit"], cfg["gate"], cfg["frame"]
    # TOMLの表の配列[[gate.defs]]の後ろに書いた値(shuffles・seed・windows_days)は、最後の規則の表に入る。ここで gate へ戻す
    for key in ("shuffles", "seed", "windows_days", "scale_trades_by_day_signals"):
        if key not in gate:
            gate[key] = gate["defs"][-1][key]
    mults = [float(m) for m in gate["multipliers"]]
    base_n = float(gate["base_notional_jpy"])
    grid = sorted({float(g) for g in lim["grid_jpy"]} | {base_n * m for m in mults})
    cfg_grid = [float(g) for g in lim["grid_jpy"]]
    ks = [float(k) for k in lim["k_bp"]]
    symbols = list(frame["liquid"])
    days = []
    d = first
    while d <= last:
        days.append(d)
        d += dt.timedelta(days=step)
    tabs = {v: {} for v in ("fwd", "causal")}  # (日の番号, 銘柄) -> テーブル
    feat = np.full((len(days), len(symbols), 3), np.nan)
    used = []
    for di, day in enumerate(days):
        got = False
        for si, sym in enumerate(symbols):
            path = args.cache / f"{day:%Y%m%d}_{sym}.csv.gz"
            if not path.exists():
                continue
            tr = parse_trades(path.read_bytes())
            if len(tr.t_s) < 100:
                continue
            t, p, q, buy = tr.t_s, tr.price, tr.size, tr.buy
            feat[di, si] = _day_features(t, p, q, buy)
            for name, fn in (("fwd", forward_entries), ("causal", causal_entries)):
                idx = fn(t, p, buy, float(base["move_bp"]), float(base["move_s"]))
                tabs[name][(di, si)] = entry_table(
                    t,
                    p,
                    q,
                    buy,
                    idx,
                    grid,
                    ks,
                    float(lim["hold_s"]),
                    float(lim["walk_s"]),
                    float(lim["window_s"]),
                )
            got = True
        if got:
            used.append(di)
        print(day, got, flush=True)
    n_k, n_g = len(ks), len(grid)
    gi = {g: i for i, g in enumerate(grid)}
    out = {
        "made": dt.date.today().isoformat(),
        "days_used": len(used),
        "step_days": step,
        "grid_jpy": grid,
        "k_bp": ks,
        "symbols": symbols,
    }

    def tables(name, di_sel=None, si_sel=None):
        return _pool(
            [
                v
                for (di, si), v in tabs[name].items()
                if (di_sel is None or di in di_sel) and (si_sel is None or si == si_sel)
            ],
            n_k,
            n_g,
        )

    def pack(e) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e.items()}

    # --- 容量曲線(銘柄ごと、全期間) ---
    gross = float(frame["gross_bp"])
    per_sym: dict = {}
    for name in ("fwd", "causal"):
        per_sym[name] = {}
        for si, sym in enumerate(symbols):
            tab = tables(name, si_sel=si)
            per_sym[name][sym] = {
                "entries": int(len(tab.ret)),
                "per_day": len(tab.ret) / max(len(used), 1),
                "mean_ret_bp": float(tab.ret.mean()) if len(tab.ret) else None,
            }
            for stat in ("mean", "median"):
                for gname, g in (
                    (("g", gross), ("half", float(frame["gross_bp_half"])))
                    if name == "fwd"
                    else (("measured", None),)
                ):
                    per_sym[name][sym][f"{stat}:{gname}"] = pack(effective_bp(tab, ks, g, stat))
    out["per_symbol"] = per_sym
    # 6銘柄の等配分(基準と同じ)の1入りあたりの効き
    pooled: dict = {}
    for name in ("fwd", "causal"):
        for stat in ("mean", "median"):
            for gname in ("g", "half") if name == "fwd" else ("measured",):
                rows = [
                    per_sym[name][s][f"{stat}:{gname}"]
                    for s in symbols
                    if per_sym[name][s]["entries"]
                ]
                agg = {}
                for key in ("market", "fill_rate", "adv", "limit_filled", "limit_all"):
                    agg[key] = np.nanmean(
                        [np.array(r[key], dtype=float) for r in rows], axis=0
                    ).tolist()
                n_day = float(frame["trades_per_day"])
                agg["yen_market"] = [
                    n_day * v * g_ / 1e4 for v, g_ in zip(agg["market"], grid, strict=True)
                ]
                agg["yen_limit_all"] = [
                    [n_day * v * g_ / 1e4 for v, g_ in zip(row, grid, strict=True)]
                    for row in agg["limit_all"]
                ]
                pooled[f"{name}:{stat}:{gname}"] = agg
    out["pooled"] = pooled
    # 6銘柄が同時に別の建玉を持てる場合の上限(建玉は格子の最大=30万円まで。基準の772円と同じ式を、30万円に頭打ちして)
    ceil = {}
    top = [i for i, g in enumerate(grid) if g <= max(cfg_grid)]
    for key in ("median:g", "mean:g"):
        mk = limim = 0.0
        lim_best = [0.0] * n_k
        for s in symbols:
            r = per_sym["fwd"][s][key]
            mk += max(frame["trades_per_day"] / 6 * r["market"][i] * grid[i] / 1e4 for i in top)
            for a in range(n_k):
                lim_best[a] += max(
                    frame["trades_per_day"] / 6 * r["limit_all"][a][i] * grid[i] / 1e4 for i in top
                )
        ceil["fwd:" + key] = {"market": mk, "limit_all_by_k": lim_best}
    out["ceiling_6sym_simultaneous_le_300k"] = ceil

    # --- 日の系列 ---
    sig = np.array(
        [
            sum(
                len(tabs["fwd"][(di, si)].ret)
                for si in range(len(symbols))
                if (di, si) in tabs["fwd"]
            )
            for di in range(len(days))
        ],
        float,
    )
    scale = {di: sig[di] / sig[used].mean() for di in used}
    dates = [days[di] for di in used]
    glob = {
        name: {
            si: effective_bp(tables(name, si_sel=si), ks, gross if name == "fwd" else None, "mean")
            for si in range(len(symbols))
        }
        for name in ("fwd", "causal")
    }

    # 日×銘柄の効き(日の値。逆選択だけは銘柄の全期間の値を使う)
    def day_yen(name: str, g_bp: float | None, strat: str, n_idx: int) -> np.ndarray:
        # strat: 'market' または k の番号(文字列)
        ys = []
        for di in used:
            tot = 0.0
            for si in range(len(symbols)):
                tab = tabs[name].get((di, si))
                ref = tables(name, si_sel=si)
                if tab is None or not len(tab.ret):
                    ef = glob[name][si]
                else:
                    ef = effective_bp(tab, ks, g_bp, "mean", adv_tab=ref)
                v = ef["market"][n_idx] if strat == "market" else ef["limit_all"][int(strat)][n_idx]
                if np.isnan(v):
                    v = 0.0
                tot += frame["trades_per_day"] / 6 * scale[di] * v * grid[n_idx] / 1e4
            ys.append(tot)
        return np.array(ys)

    def day_yen_own(strat: str, n_idx: int) -> np.ndarray:
        # 補足用: 逆選択を、その日・その銘柄の入りだけで測る(adv_tab を省く)
        ys = []
        for di in used:
            tot = 0.0
            for si in range(len(symbols)):
                tab = tabs["fwd"].get((di, si))
                if tab is None or not len(tab.ret):
                    v = 0.0
                else:
                    ef = effective_bp(tab, ks, gross, "mean")
                    v = (
                        ef["market"][n_idx]
                        if strat == "market"
                        else ef["limit_all"][int(strat)][n_idx]
                    )
                    v = 0.0 if np.isnan(v) else v
                tot += frame["trades_per_day"] / 6 * scale[di] * v * grid[n_idx] / 1e4
            ys.append(tot)
        return np.array(ys)

    series: dict = {}
    windows = [int(w) for w in gate["windows_days"]]
    wmask = {w: _window_mask(dates, last, w) for w in windows}
    for gname, g_bp in (("g", gross), ("half", float(frame["gross_bp_half"]))):
        for strat in ["market"] + [str(a) for a in range(n_k)]:
            for n_idx, nj in enumerate(grid):
                y = day_yen("fwd", g_bp, strat, n_idx)
                series[f"{gname}|{strat}|{int(nj)}"] = y
    out["window_stats"] = {
        key: {str(w): _stats(y[wmask[w]]) for w in windows}
        for key, y in series.items()
        if key.startswith("g|") or key.startswith("half|")
    }
    # 先読みなしの補助は、控えの実測の値動きで(値幅は仮定しない)
    aux = {}
    for strat in ["market"] + [str(a) for a in range(n_k)]:
        for n_idx, nj in enumerate(grid):
            aux[f"{strat}|{int(nj)}"] = _stats(day_yen("causal", None, strat, n_idx))
    out["causal_variant_day_stats"] = aux
    # 補足（リスク用。合否には使わない）: 逆選択を、その日の約定だけから測り直す。
    # 既定の値は銘柄の全期間の平均で、日の揺れが消えるため、最悪日と最大の落ち込みが過小になる。
    # ここでは日ごとに自分の入りだけで測り、約定が無い日は0円とする。
    own: dict = {}
    for strat in ["market"] + [str(a) for a in range(n_k)]:
        for n_idx, nj in enumerate(grid):
            if int(nj) not in (300000, 100000, 30000):
                continue
            own[f"{strat}|{int(nj)}"] = _stats(day_yen_own(strat, n_idx))
    out["risk_own_day_adverse"] = own

    # --- 厚い日ゲート ---
    f3 = np.stack(
        [
            np.nansum(feat[used][:, :, 0], axis=1),
            np.nanmean(feat[used][:, :, 1], axis=1),
            np.nanmean(feat[used][:, :, 2], axis=1),
        ],
        axis=1,
    )
    ratio = _ratios(f3, int(gate["min_history_days"]))
    vr, sr, br = ratio[:, 0], ratio[:, 1], ratio[:, 2]
    masks = {}
    for gd in gate["defs"]:
        with np.errstate(invalid="ignore"):
            masks[gd["name"]] = _rule_mask(
                gd["rule"], {"volume_ratio": vr, "spread_ratio": sr, "vol_ratio": br}
            )
    rng = np.random.default_rng(int(gate["seed"]))
    gres: dict = {}
    best_k = max(range(n_k), key=lambda a: series[f"g|{a}|{int(base_n)}"].mean())
    for strat_name, strat in (("market", "market"), (f"limit_k{ks[best_k]}", str(best_k))):
        y_base = series[f"g|{strat}|{int(base_n)}"]
        for m in mults:
            y_mult = series[f"g|{strat}|{int(base_n * m)}"]
            for gname, mask in masks.items():
                row = {"frac": float(mask.mean()), "windows": {}}
                for w in windows:
                    wm = wmask[w]
                    flat = y_base[wm].mean()
                    gated = np.where(mask, y_mult, y_base)[wm]
                    k_on = int(mask[wm].sum())
                    null = []
                    if k_on:
                        for _ in range(int(gate["shuffles"])):
                            pick = np.zeros(wm.sum(), bool)
                            pick[rng.choice(wm.sum(), k_on, replace=False)] = True
                            null.append(np.where(pick, y_mult[wm], y_base[wm]).mean())
                    row["windows"][str(w)] = {
                        "flat_mean": float(flat),
                        "gated": _stats(gated),
                        "ratio": float(gated.mean() / flat) if flat > 0 else None,
                        "thick_days": k_on,
                        "null_q95": float(np.quantile(null, 0.95)) if null else None,
                        "null_mean": float(np.mean(null)) if null else None,
                    }
                gres[f"{strat_name}|x{m:g}|{gname}"] = row
    out["gate"] = {
        "features_ratio_days_valid": int(np.isfinite(vr).sum()),
        "best_limit_k_at_base": ks[best_k],
        "results": gres,
        "prev_day_note": f"前の日は取れている日の直前(間隔{step}日)",
    }
    # --- 合否(config/limit_capacity.toml の固定どおり) ---
    v = cfg["verdict"]
    cand = [(a, g) for a in range(n_k) for g in cfg_grid]
    mk_best = max(cfg_grid, key=lambda g: series[f"g|market|{int(g)}"].mean())
    lim_best = max(cand, key=lambda c: series[f"g|{c[0]}|{int(c[1])}"].mean())
    mk_y, li_y = (
        series[f"g|market|{int(mk_best)}"].mean(),
        series[f"g|{lim_best[0]}|{int(lim_best[1])}"].mean(),
    )
    mk_h = max(series[f"half|market|{int(g)}"].mean() for g in cfg_grid)
    li_h = series[f"half|{lim_best[0]}|{int(lim_best[1])}"].mean()
    ia = gi[lim_best[1]]
    out["verdict"] = {
        "market_best_notional": mk_best,
        "market_best_yen_per_day": float(mk_y),
        "limit_best_k": ks[lim_best[0]],
        "limit_best_notional": lim_best[1],
        "limit_best_yen_per_day": float(li_y),
        "ratio": float(li_y / mk_y) if mk_y > 0 else None,
        "half_gross_limit": float(li_h),
        "half_gross_market_best": float(mk_h),
        "filled_only_bp_at_best": float(pooled["fwd:mean:g"]["limit_filled"][lim_best[0]][ia]),
        "P1_pass": bool(
            mk_y > 0
            and li_y >= v["p1_min_ratio_vs_market"] * mk_y
            and li_h >= mk_h
            and pooled["fwd:mean:g"]["limit_filled"][lim_best[0]][ia] >= 0
        ),
        "target_yen_per_day": float(frame["target_yen_per_day"]),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    print(json.dumps(out["verdict"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
