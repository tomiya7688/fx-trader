"""R27で費用の正本を通して残った2候補を、選んだことの割引と、確かめるのに必要な回数で測る(R28)。

流れと費用は R27(stream_money_table.py)の関数と固定値をそのまま使います。
固定値: config/candidate_robustness.toml(DSRを計算する前に固定)。
入力: results/fx_em_carry/daily.csv、results/streams/flow_settlement.csv。
円は元手10万円で、建玉を変えない足し算です。注文は送りません。投資の助言ではありません。
実行: python scripts/research/candidate_robustness_run.py
"""

import argparse
import datetime as dt
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from fx_trader.analysis import inference_overfit as io
from fx_trader.analysis.capital_metrics import max_drawdown, ruin_probability
from fx_trader.costs import canonical_net_bp, load_fx_cost_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_money_table as table  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CAPITAL = 100_000


# {
#   "責務": {"selection_row": "1本の損益の列の、選びを割り引いた値を出す"},
#   "処理": [
#     "自己相関を考えた実効の標本数を使う",
#     "試行間のシャープの分散は、優位のない独立な試行の推定の分散(1/(実効の数-1))にする",
#     "固定した試行数ごとのDSRと、基準を保つ最大の試行数を出す"
#   ],
#   "引数": {"x": "損益の列", "trials": "試行数の列", "level": "DSRの基準"},
#   "戻り値": {"row": "標本数、実効の標本数、シャープ、HACのt値、PSR、DSR、分岐点の試行数"}
# }
def selection_row(x, trials, level=0.95):
    x = np.asarray(x, dtype=float)
    n = io.hac_effective_n(x)
    sr = io.sharpe_ratio(x)
    skew, kurt = io.moments(x)
    var_sr = 1.0 / (n - 1)
    return {
        "n": int(len(x)),
        "effective_n": n,
        "sharpe_per_obs": sr,
        "t_hac": io.hac_tstat(x)["t"],
        "skew": skew,
        "kurt": kurt,
        "psr": io.psr(sr, 0.0, n, skew, kurt),
        "dsr": {str(k): io.dsr(sr, k, var_sr, n, skew, kurt) for k in trials},
        "breakeven_trials": io.dsr_breakeven_trials(sr, var_sr, n, skew, kurt, level),
    }


# {
#   "責務": {"needed_observations": "平均が正であることを、固定した検定で見つけるのに要る観測の数"},
#   "処理": ["独立な観測の数を検出力の式で出し、実効の割合で割って元の単位の数にする"],
#   "引数": {"sr": "1観測のシャープ", "alpha": "片側の有意水準", "power": "検出力", "efficiency": "実効の標本数/標本数"},
#   "戻り値": {"count": "観測の数。シャープが0以下なら無限大"}
# }
def needed_observations(sr, alpha, power, efficiency=1.0):
    if not sr > 0:
        return float("inf")
    independent = ((stats.norm.ppf(1 - alpha) + stats.norm.ppf(power)) / sr) ** 2
    return math.ceil(independent / efficiency)


# {
#   "責務": {"joint_calendar": "複数の流れの日の値を、同じ期間の全部の暦日へそろえる"},
#   "引数": {"streams": "名前→(日の番号, 値)", "first": "最初の日の番号", "end": "終わりの日の番号(含まない)"},
#   "戻り値": {"days": "日の番号", "joint": "名前→暦日の値(値のない日は0)"}
# }
def joint_calendar(streams, first, end):
    joint = {
        name: table.calendar_series(np.asarray(day), np.asarray(value), first, end)
        for name, (day, value) in streams.items()
    }
    return np.arange(first, end), joint


# {
#   "責務": {"money": "元手と同じ元手比の日の列を、固定の建玉の円と危険にする"},
#   "引数": {"r": "暦日ごとの元手に対する割合", "boot": "再標本の固定値"},
#   "戻り値": {"found": "年の円と95%区間、最悪日、最大の落ち込み、年率シャープ、半分になる確率"}
# }
def money(r, boot):
    yen = np.asarray(r, dtype=float) * CAPITAL
    curve = np.concatenate([[0.0], np.cumsum(yen)])
    ci = io.stationary_bootstrap_ci(
        yen, mean_block=boot["mean_block"], b=boot["draws"], seed=boot["seed"]
    )["ci"]
    spread = yen.std(ddof=1)
    return {
        "yen_per_year": float(yen.mean() * 365),
        "yen_per_year_ci95": [ci[0] * 365, ci[1] * 365],
        "worst_day_yen": float(yen.min()),
        "max_drawdown_yen": float((np.maximum.accumulate(curve) - curve).max()),
        "sharpe_annual": float(yen.mean() / spread * math.sqrt(365)) if spread > 0 else 0.0,
        "compound_max_drawdown": max_drawdown(yen / CAPITAL)[0],
        "half_loss_probability": ruin_probability(yen / CAPITAL),
    }


# {
#   "責務": {"carry_series": "R27と同じ作り方で、ペソ円キャリー(見送りあり)の日の割合を作る"},
#   "引数": {"cfg": "R27の固定値", "path": "日の損益のCSV", "lev": "倍率"},
#   "戻り値": {"dates": "日付", "net": "版→日の割合(建玉=元手の1倍)", "raw": "CSVの全部の列"}
# }
def carry_series(cfg, path, lev):
    c = cfg["carry"]
    raw = pd.read_csv(path)
    name = c["symbol"].split("_")[0]
    daily, held = table.recover_held(
        raw[f"{name}:always"].to_numpy(),
        raw[f"{name}:filtered"].to_numpy(),
        c["old_roundtrip_bp"] / 2 / 1e4,
    )
    dates = [dt.date.fromisoformat(x) for x in raw["day"]]
    number = np.array([(x - table.EPOCH).days for x in dates], dtype=np.int64)
    ts = number * 86_400_000 + c["execution_hour_utc"] * 3_600_000
    net = {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
        costs = model.table(
            [c["symbol"]] * len(raw),
            ts,
            0,
            lev * CAPITAL,
            venue="gmo_fx",
            quantile=c[f"{key}_quantile"],
        )
        net[key] = table.carry_pnl(daily, held, costs["total_bp"].to_numpy() / 2 / 1e4)
    return number, net, raw


# {
#   "責務": {"settlement_series": "R27と同じ作り方で、決済日の売りの1回ごとの費用後bpを作る"},
#   "引数": {"cfg": "R27の固定値", "path": "日の流れのCSV"},
#   "戻り値": {"day": "日の番号", "net": "版→1回の費用後bp"}
# }
def settlement_series(cfg, path):
    c = cfg["settlement"]
    s = pd.read_csv(path)
    a, b = ((dt.date.fromisoformat(c[k]) - table.EPOCH).days for k in ("after", "before"))
    s = s[(s["day"] >= a) & (s["day"] < b)]
    value = s["pnl_bp"].to_numpy()
    net = {}
    for key in ("main", "stress"):
        model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
        costs = model.table(["USD_JPY"] * len(s), 0, 0, 1e6, venue="gmo_fx", spread_in_price=True)
        net[key] = canonical_net_bp(value, float(costs["fee_bp"].iloc[0]), costs["total_bp"])
    return s["day"].to_numpy(), net


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/audit/candidate_robustness.json"
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/candidate_robustness.toml").read_text(encoding="utf-8"))
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    lev_c, lev_s = cfg["carry_leverage"], cfg["settlement_leverage"]
    day_c, carry, raw = carry_series(base, args.carry, lev_c)
    day_s, settle = settlement_series(base, args.settlement)
    out = {"capital_yen": CAPITAL, "config": cfg, "selection": {}, "money": {}}

    # 選びの割引: キャリーは営業日の列、決済日は1回ごとの列
    for period in base["carry"]["periods"]:
        a, b = ((dt.date.fromisoformat(x) - table.EPOCH).days for x in period)
        keep = (day_c >= a) & (day_c < b)
        years = (day_c[keep][-1] - day_c[keep][0]) / 365.25
        per_year = keep.sum() / years
        for key in ("main", "stress"):
            row = selection_row(carry[key][keep], cfg["trials"]["carry"], cfg["level"])
            row["obs_per_year"] = float(per_year)
            row["needed_obs"] = needed_observations(
                row["sharpe_per_obs"], cfg["alpha"], cfg["power"], row["effective_n"] / row["n"]
            )
            row["needed_years"] = row["needed_obs"] / per_year
            out["selection"][f"carry_{period[0][:4]}_{key}"] = row
    span = (day_s[-1] - day_s[0]) / 365.25
    per_year = len(day_s) / span
    for key in ("main", "stress"):
        row = selection_row(settle[key], cfg["trials"]["settlement"], cfg["level"])
        row["mean_bp"] = float(settle[key].mean())
        row["obs_per_year"] = float(per_year)
        row["needed_obs"] = needed_observations(
            row["sharpe_per_obs"], cfg["alpha"], cfg["power"], row["effective_n"] / row["n"]
        )
        row["needed_years"] = row["needed_obs"] / per_year
        out["selection"][f"settlement_{key}"] = row
    # 残る幅が0になる、追加の往復の滑り
    out["settlement_breakeven_extra_slip_bp"] = float(settle["main"].mean())

    # 稼ぎ: 両方の流れがある共通の期間の全部の暦日
    first = int(max(day_s[0], day_c[0]))
    end = int(min(day_s[-1], day_c[-1])) + 1
    for key in ("main", "stress"):
        _, joint = joint_calendar(
            {
                "carry": (day_c, carry[key] * lev_c),
                "settlement": (day_s, settle[key] * 1e-4 * lev_s),
            },
            first,
            end,
        )
        joint["both"] = joint["carry"] + joint["settlement"]
        found = {name: money(r, cfg["bootstrap"]) for name, r in joint.items()}
        found["correlation_daily"] = float(np.corrcoef(joint["carry"], joint["settlement"])[0, 1])
        on = joint["settlement"] != 0
        found["correlation_on_settlement_days"] = float(
            np.corrcoef(joint["carry"][on], joint["settlement"][on])[0, 1]
        )
        out["money"][key] = found
    out["common_period"] = [
        str(table.EPOCH + dt.timedelta(days=first)),
        str(table.EPOCH + dt.timedelta(days=end - 1)),
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "config"}, ensure_ascii=False, indent=1))
    print("CSVの列", list(raw.columns))


if __name__ == "__main__":
    main()
