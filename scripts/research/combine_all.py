"""results/streams の全部の日損益の流れを、過去の日だけで選んで束ね、日の勝率と利益を測る。

決まり(docs/features/multi-method-portfolio.md)は、結果を見る前に固定した。注文は送らない。
実行: python scripts/research/combine_all.py [--json 出力] (selftest は毎回実行する)
"""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import dsr, dsr_breakeven_trials, moments, sharpe_ratio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integration_scale_run import _EXCLUDE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "results" / "streams"
# 流れを選び直した結果と統合の結果の列は、ほかの列の二重になるので入れない
SKIP = ("combo_walkforward_all", "combo_walkforward_selected", "integration_daily")
# 保留の期間の始まり(2026-08-29)。これ以降は読まない
END_DAY = 20694
EVAL_FIRST = 17897  # 2019-01-01
LOOKBACK, MIN_ACTIVE, NOTIONAL_YEN = 730, 120, 200_000
# 洗い出しで有望とされた名前の一部。全期間を見て選んだので、上限の見積もりにだけ使う
CURATED = ("capitulation", "disc_bounce", "disc_spike", "disc_crowd", "ev_", "donchian", "turtle",
           "supertrend", "ichimoku", "S09", "lowvol")  # fmt: skip


# {
#   "責務": {"load": "流れの日損益を、日×流れの行列にする"},
#   "引数": {"root": "流れのファイルのフォルダ"},
#   "戻り値": ["流れの名前", "日", "日×流れの損益(bp)", "日×流れの建てた印"]
# }
def load(root: Path = ROOT):
    rows = {}
    for path in sorted(root.glob("*.csv*")):
        # 実際には取れない仮定の流れは、統合の道具と同じ一覧で外す
        if path.name.startswith(SKIP) or path.name.split(".")[0] in _EXCLUDE:
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                day = int(float(row["day"]))
                if day >= END_DAY:
                    continue
                key = f"{path.name.split('.')[0]}:{row['stream']}"
                rows.setdefault(key, {})[day] = (float(row["pnl_bp"]), float(row["trades"]) > 0)
    names = sorted(rows)
    days = np.arange(min(min(v) for v in rows.values()), END_DAY)
    pnl = np.zeros((len(days), len(names)))
    active = np.zeros_like(pnl, dtype=bool)
    for column, name in enumerate(names):
        for day, (value, traded) in rows[name].items():
            if np.isfinite(value):
                pnl[day - days[0], column] = value
                active[day - days[0], column] = traded
    return names, days, pnl, active


# {
#   "責務": {"weights": "1つの判断日の重みを、その日より前の損益だけで決める"},
#   "処理": [
#     "直近730日で建てた日が120日以上の流れについて、建てた日の平均のt値を求める",
#     "t値が下限以上の流れを、t値の順に並べる",
#     "相関の上限がある時は、選んだ流れと過去の相関が高いものを飛ばす",
#     "過去のぶれの逆数で重みを付け、合計を1にする"
#   ],
#   "引数": {"pnl": "過去の損益", "active": "過去の建てた印", "least": "t値の下限",
#            "alike": "相関の上限かNone", "keep": "流れの数の上限", "allowed": "候補の真偽"},
#   "戻り値": {"w": "流れごとの重み。選ぶ流れがなければ全部0"}
# }
def weights(pnl, active, least, alike, keep, allowed):
    pnl, active = pnl[-LOOKBACK:], active[-LOOKBACK:]
    count = active.sum(axis=0)
    total = pnl.sum(axis=0)
    mean = total / np.maximum(count, 1)
    square = (np.where(active, pnl - mean, 0.0) ** 2).sum(axis=0)
    spread = np.sqrt(square / np.maximum(count - 1, 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        t = mean / (spread / np.sqrt(np.maximum(count, 1)))
    daily = pnl.std(axis=0)
    usable = allowed & (count >= MIN_ACTIVE) & (daily > 0) & (np.nan_to_num(t, nan=-1e9) >= least)
    picked = []
    order = np.flatnonzero(usable)[np.argsort(-t[usable], kind="stable")]
    if len(order):
        part = pnl[:, order] - pnl[:, order].mean(axis=0)
        part /= np.sqrt((part**2).sum(axis=0))
        related = part.T @ part
        for position, column in enumerate(order):
            near = [related[position, other] for other, _ in picked]
            if alike is None or not near or max(near) <= alike:
                picked.append((position, column))
            if len(picked) >= keep:
                break
    w = np.zeros(pnl.shape[1])
    for _, column in picked:
        w[column] = 1.0 / daily[column]
    return w / w.sum() if w.sum() else w


# {
#   "責務": {"run": "月の初めごとに重みを決め直して、束ねた日の損益を作る"},
#   "引数": {"days": "日", "pnl": "損益", "active": "建てた印", "rule": "weightsの設定"},
#   "戻り値": ["日の損益(bp)", "建てた印", "日ごとの流れの数"]
# }
def run(days, pnl, active, **rule):
    month = days.astype("datetime64[D]").astype("datetime64[M]")
    out, traded, used = np.zeros(len(days)), np.zeros(len(days), bool), np.zeros(len(days), int)
    for current in np.unique(month[days >= EVAL_FIRST]):
        rows = np.flatnonzero(month == current)
        w = weights(pnl[: rows[0]], active[: rows[0]], **rule)
        out[rows] = pnl[rows] @ w
        traded[rows] = (active[rows] & (w > 0)).any(axis=1)
        used[rows] = (w > 0).sum()
    return out, traded, used


# {
#   "責務": {"measure": "束ねた日の損益を、日の勝率と金額にする"},
#   "引数": {"days": "日", "value": "損益(bp)", "traded": "建てた印", "trials": "試した数",
#            "spread_of_sharpe": "流れの日のシャープの分散"},
#   "戻り値": {"found": "値の辞書"}
# }
def measure(days, value, traded, trials, spread_of_sharpe):
    inside = (days >= EVAL_FIRST) & traded
    x = value[inside]
    sharpe = sharpe_ratio(x)
    skew, kurt = moments(x)
    curve = np.cumsum(value[days >= EVAL_FIRST])
    years = days.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    yearly = {
        int(y): [round(float((value[inside & (years == y)] > 0).mean()), 3),
                 round(float(value[inside & (years == y)].mean() * NOTIONAL_YEN * 1e-4), 1)]
        for y in np.unique(years[inside])
    }  # fmt: skip
    return {
        "days": int(len(x)),
        "win": round(float((x > 0).mean()), 4),
        "yen_per_day": round(float(x.mean() * NOTIONAL_YEN * 1e-4), 2),
        "daily_sharpe": round(float(sharpe), 4),
        "t": round(float(sharpe * np.sqrt(len(x))), 2),
        "drawdown_yen": round(float((np.maximum.accumulate(curve) - curve).max() * NOTIONAL_YEN * 1e-4)),
        "worst_day_yen": round(float(x.min() * NOTIONAL_YEN * 1e-4)),
        "dsr": round(float(dsr(sharpe, trials, spread_of_sharpe, len(x), skew, kurt)), 3),
        "breakeven_trials": dsr_breakeven_trials(sharpe, spread_of_sharpe, len(x), skew, kurt),
        "yearly_win_yen": yearly,
    }  # fmt: skip


# {
#   "責務": {"stream_sharpes": "流れごとの日のシャープを、束と同じ数え方(評価の期間の建てた日だけ)で返す"},
#   "処理": ["建てた日がMIN_ACTIVE未満の流れは除く", "建てた日の損益だけでシャープを出す", "残りが2本未満ならValueError"],
#   "引数": {"days": "日", "pnl": "日×流れの損益(bp)", "active": "日×流れの建てた印"},
#   "戻り値": ["流れの日のシャープの配列"]
# }
def stream_sharpes(days, pnl, active):
    later = days >= EVAL_FIRST
    kept = np.flatnonzero(active[later].sum(axis=0) >= MIN_ACTIVE)
    if len(kept) < 2:
        raise ValueError("試行間の分散には、評価の期間に建てた日の足りる流れが2本以上要ります")
    return np.array([sharpe_ratio(pnl[later & active[:, j], j]) for j in kept])


# {
#   "責務": {"selftest": "仕込んだ良い流れが選ばれ、後の損益を書き換えても前の結果が変わらないことを確かめる"},
#   "引数": {},
#   "戻り値": []
# }
def selftest():
    rng = np.random.default_rng(0)
    days = np.arange(EVAL_FIRST - 800, EVAL_FIRST + 200)
    pnl = rng.normal(0, 10, (len(days), 20))
    pnl[:, 3] += 3.0
    active = np.ones_like(pnl, dtype=bool)
    rule = dict(least=2.0, alike=0.5, keep=30, allowed=np.ones(20, bool))
    w = weights(pnl[:800], active[:800], **rule)
    assert w[3] > 0, w
    first, *_ = run(days, pnl, active, **rule)
    changed = pnl.copy()
    changed[900:] = 1000.0
    second, *_ = run(days, changed, active, **rule)
    assert np.array_equal(first[:900], second[:900])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    selftest()
    names, days, pnl, active = load()
    every = np.ones(len(names), bool)
    curated = np.array([any(word.lower() in n.lower() for word in CURATED) for n in names])
    later = days >= EVAL_FIRST
    # 試行間のばらつきは、束のシャープと同じ単位(建てた日だけ)で測る
    sharpes = stream_sharpes(days, pnl, active)
    spread_of_sharpe = float(np.var(sharpes, ddof=1))
    forms = {
        "A t2以上・相関0.5まで": dict(least=2.0, alike=0.5, keep=30, allowed=every),
        "B t2以上・相関の制限なし": dict(least=2.0, alike=None, keep=30, allowed=every),
        "C t1以上・相関0.3まで": dict(least=1.0, alike=0.3, keep=30, allowed=every),
        "D 平均が正の全部": dict(least=0.0, alike=None, keep=len(names), allowed=every),
        "E 有望と後で知った名前(上限の見積もり)": dict(
            least=-1e9, alike=None, keep=len(names), allowed=curated
        ),
    }
    report = {
        "streams": len(names),
        "curated": int(curated.sum()),
        "streams_in_spread": len(sharpes),
        "spread_of_sharpe": spread_of_sharpe,
        "forms": {},
    }
    print(f"流れ{len(names)} 有望の名前{curated.sum()}")
    for name, rule in forms.items():
        value, traded, used = run(days, pnl, active, **rule)
        found = measure(days, value, traded, len(names), spread_of_sharpe)
        found["median_streams"] = int(np.median(used[traded & later]))
        report["forms"][name] = found
        print(name, {k: v for k, v in found.items() if k != "yearly_win_yen"})
        print("   年ごと[勝率,円/日]", found["yearly_win_yen"])
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
