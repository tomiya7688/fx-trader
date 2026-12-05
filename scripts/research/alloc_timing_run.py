"""配分の時期の力を、固定した条件(config/alloc_timing.toml)で測り、JSONへ書きます(R39)。"""

import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.analysis.capital_metrics import capital_metrics, max_drawdown, ruin_probability
from fx_trader.analysis.inference_overfit import (
    hac_tstat,
    holm,
    newey_west_variance,
    stationary_bootstrap_ci,
)
from fx_trader.integration import alloc_timing as at
from fx_trader.integration.admissibility import apply_pool

CAPITAL = 100_000.0


# {
#   "責務": {"load_matrix": "流れのフォルダから日x流れの行列を作る(streams_integrate.py と同じ読み方)"},
#   "引数": {"folder": "流れのフォルダ"},
#   "戻り値": {"m": "日順の行列"}
# }
def load_matrix(folder: Path) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location(
        "sc", Path(__file__).with_name("stream_cluster.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_matrix(folder, 200).sort_index()


# {
#   "責務": {"money": "固定の建玉10万円の円と、再投資した場合の元手の成績をまとめる"},
#   "引数": {"pnl": "日の損益(bp)", "cfg": "dataの設定"},
#   "戻り値": {"table": "円、年率シャープ、最大の下げ、最悪の日、複利の最後の元手と下げ、半分割れの確率、年率20%にそろえた値"}
# }
def money(pnl: np.ndarray, cfg: dict) -> dict:
    yen = pnl * cfg["yen_per_bp"]
    cum = np.concatenate([[0.0], np.cumsum(yen)])
    r = pnl / 1e4
    years = len(pnl) / cfg["days_per_year"]
    return {
        "total_yen": float(yen.sum()),
        "yen_per_year": float(yen.sum() / years),
        "annual_sharpe": at.sharpe(pnl) * float(np.sqrt(cfg["days_per_year"])),
        "max_dd_yen": float((np.maximum.accumulate(cum) - cum).max()),
        "worst_day_yen": float(yen.min()),
        "compound_final_yen": float(CAPITAL * np.prod(1.0 + r)),
        "compound_max_dd": max_drawdown(r)[0],
        "ruin_half_1y": ruin_probability(r),
        "vol20": capital_metrics(pnl),
    }


# {
#   "責務": {"effect": "日の列(bp)の平均を、年の円、HACのt値、区間、見える最小の効果にする"},
#   "引数": {"d": "日の列", "data": "dataの設定", "dec": "decompositionの設定"},
#   "戻り値": {"effect": "円の単位の値"}
# }
def effect(d: np.ndarray, data: dict, dec: dict) -> dict:
    scale = data["yen_per_bp"] * data["days_per_year"]
    test = hac_tstat(d)
    ci = stationary_bootstrap_ci(d, mean_block=dec["mean_block"], b=dec["bootstrap"])
    low, high = ci["ci"]
    se = float(np.sqrt(newey_west_variance(d) / len(d)))
    return {
        "yen_per_year": float(d.mean() * scale),
        "ci_yen_per_year": [float(low * scale), float(high * scale)],
        "hac_t": test["t"],
        "p": test["p"],
        "detectable_yen_per_year": float(dec["power_z"] * se * scale),
    }


# {
#   "責務": {"measure": "1つの版の流れで、円、分解、時期の帰無、独立にずらす帰無を測る"},
#   "引数": {"m": "版を当てた行列(最後の日まで)", "cfg": "設定の全部", "independent": "独立の帰無を回すか"},
#   "戻り値": {"result": "配分ごとの値"}
# }
def measure(m: pd.DataFrame, cfg: dict, independent: bool) -> dict:
    data, dec = cfg["data"], cfg["decomposition"]
    first, last = data["first_day"], data["last_day"]
    x = m.loc[first:last]
    scores = at.allocator_scores(m)
    pnl = {"A": at.equal_weight(x)}
    weights = {}
    for name in data["allocators"]:
        weights[name] = at.normalized_weights(m, scores[name], first, last)
        pnl[name] = at.portfolio(weights[name], x)
    out = {"streams": int(m.shape[1]), "days": len(x), "allocators": {}}
    out["allocators"]["A"] = {"money": money(pnl["A"], data)}
    for name in data["allocators"]:
        parts = at.decompose(weights[name], x)
        fixed = at.fixed_portfolio(weights[name], x)
        out["allocators"][name] = {
            "lost_mass": at.lost_mass(weights[name], x, cfg["timing_null"]["min_shift"]),
            "score_shift_null": at.score_shift_null(
                scores[name].loc[first:last], x, cfg["timing_null"]["min_shift"]
            ),
            "fixed": money(fixed, data),
            "timing_renorm": effect(pnl[name] - fixed, data, dec),
            "money": money(pnl[name], data),
            "minus_A": effect(pnl[name] - pnl["A"], data, dec),
            "static": effect(parts["static"], data, dec),
            "timing": effect(parts["timing"], data, dec),
            "shift_null": at.shift_null(weights[name], x, cfg["timing_null"]["min_shift"]),
        }
    if not independent:
        return out
    names = ["A", *data["allocators"]]
    rows = {n: {"sharpe": [], "sd": [], "mean": []} for n in names}
    for seed in range(1, cfg["diagnostic"]["independent_runs"] + 1):
        rolled = at.roll_each(m, seed)
        rx = rolled.loc[first:last]
        rs = at.allocator_scores(rolled)
        for n in names:
            p = (
                at.equal_weight(rx)
                if n == "A"
                else at.portfolio(at.normalized_weights(rolled, rs[n], first, last), rx)
            )
            rows[n]["sharpe"].append(at.sharpe(p))
            rows[n]["sd"].append(float(p.std(ddof=1)))
            rows[n]["mean"].append(float(p.mean()))
    ind = {}
    for n in names:
        v = {k: np.array(val) for k, val in rows[n].items()}
        real = pnl[n]
        ind[n] = {
            "real_sharpe": at.sharpe(real),
            "real_sd": float(real.std(ddof=1)),
            "real_mean": float(real.mean()),
            "null_sharpe_median": float(np.median(v["sharpe"])),
            "null_sd_median": float(np.median(v["sd"])),
            "null_mean_median": float(np.median(v["mean"])),
            "share_null_ge_real_sharpe": float((v["sharpe"] >= at.sharpe(real)).mean()),
            "share_null_ge_real_mean": float((v["mean"] >= real.mean()).mean()),
            "first11_ge_real_sharpe": int((v["sharpe"][:11] >= at.sharpe(real)).sum()),
        }
    out["independent_null"] = ind
    return out


# {
#   "責務": {"holm_table": "8本の確率とHolmの補正の結果を保存の形にする"},
#   "引数": {"keys": "版と配分の組", "raw": "補正前の確率", "adjusted": "holm の返り値"},
#   "戻り値": {"table": "keys、raw_p、holm"}
# }
def holm_table(keys, raw, adjusted) -> dict:
    return {
        "keys": [f"{p}|{n}" for p, n in keys],
        "raw_p": raw,
        "holm": {k: np.asarray(v).tolist() for k, v in adjusted.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("config/alloc_timing.toml"))
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/alloc_timing.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    data = cfg["data"]
    base = load_matrix(args.folder)
    result = {"config": cfg, "pools": {}, "sensitivity": {}, "reproduction": {}}
    for pool in data["pools"]:
        m = apply_pool(base, pool).loc[: data["last_day"]]
        result["pools"][pool] = measure(m, cfg, independent=True)
        # 保存済みの日の表と一致するか(部品の式が streams_integrate.py と同じことの確認)
        saved = pd.read_csv(args.folder / f"pool_{pool}" / "integration_daily.csv", index_col=0)
        saved = saved.loc[data["first_day"] : data["last_day"]]
        x = m.loc[data["first_day"] :]
        scores = at.allocator_scores(m)
        diff = {"A": float(np.abs(at.equal_weight(x) - saved["A"].to_numpy()).max())}
        for n in data["allocators"]:
            w = at.normalized_weights(m, scores[n], data["first_day"])
            diff[n] = float(np.abs(at.portfolio(w, x) - saved[n].to_numpy()).max())
        result["reproduction"][pool] = diff
        keep = [c for c in m.columns if c.split("|")[0] not in cfg["sensitivity"]["drop_files"]]
        result["sensitivity"][pool] = measure(m[keep], cfg, independent=False)
        print(pool, "done", flush=True)
    keys = [(p, n) for p in data["pools"] for n in data["allocators"]]
    raw = [result["pools"][p]["allocators"][n]["shift_null"]["p_sharpe"] for p, n in keys]
    adjusted = holm(raw, alpha=cfg["timing_null"]["level"])  # rules: holm_tableが全部の鍵を保存
    result["family"] = holm_table(keys, raw, adjusted)
    raw2 = [result["pools"][p]["allocators"][n]["score_shift_null"]["p_sharpe"] for p, n in keys]
    # holm の戻り値は鍵を選ばず、holm_table が全部の鍵を保存します
    adjusted2 = holm(raw2, cfg["timing_null"]["level"])  # rules: holm_tableが全部の鍵を保存
    result["family_score_shift"] = holm_table(keys, raw2, adjusted2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8"
    )
    print("書き出し:", args.out)


if __name__ == "__main__":
    main()
