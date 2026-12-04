"""先行遅行の取引を、考えられる条件の全部（単独と2つの組）で切り、前半で選んで後半(未使用)で確かめる。

- 対象: 取引表(xlag_trades_run.py)。設定ごと(見る長さ・保有・閾値)に、銘柄ごと1ポジションで取った取引。
- 条件: 特徴量ごとの下位・上位(1/3と1/5)、銘柄、曜日、時間帯。外部要因(建玉・資金調達率など前日の値)も入れる。
- 手順: 時刻で前半・後半に分ける。閾値と選択は前半だけ。後半は一度だけ使う。
- 多重検定: 前半のp値にBenjamini-Hochbergをかけ、通ったものだけを「選択」とする。試した条件の数も報告する。
"""

import argparse
import importlib.util
import itertools
import json
import sys
import tomllib
from math import erf, sqrt
from pathlib import Path

import numpy as np

SLIP_BP = 1.0
FEATURES = [
    "vol10m",
    "vol1h",
    "spread60",
    "intensity60",
    "lead_move60",
    "follow_move60",
    "usd_move1h",
    "abs_dev",
]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"take_first": "銘柄ごとに、前の保有が終わってから最初の合図だけを取る"},
#   "引数": {"entry": "約定秒", "hold": "保有秒"},
#   "戻り値": ["採った行の添字"]
# }
def take_first(entry: np.ndarray, hold: int) -> np.ndarray:
    order = np.argsort(entry, kind="stable")
    keep, free = [], -1
    for i in order:
        if entry[i] >= free:
            keep.append(i)
            free = entry[i] + hold
    return np.asarray(keep, dtype=int)


# {
#   "責務": {"pvalue": "平均が0以下という帰無の片側p値(正規近似)"},
#   "引数": {"x": "値の配列"},
#   "戻り値": ["p値"]
# }
def pvalue(x: np.ndarray) -> tuple[float, float]:
    n = x.size
    sd = x.std(ddof=1) if n > 1 else 0.0
    if sd == 0:
        return 0.0, 1.0
    t = x.mean() / (sd / sqrt(n))
    return t, 0.5 * (1 - erf(t / sqrt(2)))


# {
#   "責務": {"conditions": "訓練の分位で、条件(名前→真偽の配列)の辞書を作る"},
#   "処理": ["数値特徴は下位・上位の1/3と1/5", "銘柄・曜日は等しい", "外部要因も数値特徴として扱う"],
#   "引数": {"cols": "特徴名→配列", "train": "訓練の真偽", "cats": "カテゴリ名→配列"},
#   "戻り値": ["条件の辞書"]
# }
def conditions(cols: dict, train: np.ndarray, cats: dict) -> dict:
    out = {}
    for name, v in cols.items():
        ok = np.isfinite(v[train])
        if ok.sum() < 200:
            continue
        q = np.quantile(v[train][ok], [0.2, 1 / 3, 2 / 3, 0.8])
        with np.errstate(invalid="ignore"):
            out[f"{name}<=下1/3"] = v <= q[1]
            out[f"{name}>=上1/3"] = v >= q[2]
            out[f"{name}<=下1/5"] = v <= q[0]
            out[f"{name}>=上1/5"] = v >= q[3]
    for name, v in cats.items():
        for k in np.unique(v):
            out[f"{name}=={k}"] = v == k
    return out


# {
#   "責務": {"bh": "Benjamini-Hochbergで、FDR=qで棄却するp値の添字を返す"},
#   "引数": {"p": "p値の配列", "q": "FDR"},
#   "戻り値": ["通った添字"]
# }
def bh(p: np.ndarray, q: float = 0.1) -> np.ndarray:
    m = p.size
    order = np.argsort(p)
    ok = p[order] <= q * (np.arange(1, m + 1) / m)
    if not ok.any():
        return np.array([], dtype=int)
    return order[: np.max(np.nonzero(ok)[0]) + 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-thr", type=float, default=16.0)
    ap.add_argument("--fdr", type=float, default=0.1)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ev = _load("evrun", Path(__file__).with_name("xlag_ev_run.py"))
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    settings = {}
    for k, item in enumerate(
        s for s in cfg["symbols"] if (args.trades / f"{s['name']}.npz").exists()
    ):
        z = np.load(args.trades / f"{item['name']}.npz")
        way = z["way"]
        ext = ev.external_matrix(args.metrics, item["lead"], z["signal_s"], way, 0)
        fee = item["fee_bp_side"]
        for look in np.unique(z["look"]):
            for hold in np.unique(z["hold"]):
                for thr in np.unique(z["thr"]):
                    if thr < args.min_thr:
                        continue
                    m = (z["look"] == look) & (z["hold"] == hold) & (z["thr"] == thr)
                    if not m.any():
                        continue
                    idx = np.nonzero(m)[0]
                    keep = idx[take_first(z["entry_s"][idx], int(hold))]
                    part = {
                        "entry": z["entry_s"][keep],
                        "net": z["pnl_bp"][keep] - 2.0 * fee - SLIP_BP,
                        "sym": np.full(keep.size, k),
                        "weekday": z["weekday"][keep],
                        "hour": (z["hour_jst"][keep] // 6),
                    }
                    for f in FEATURES:
                        v = z[f][keep].astype(float)
                        if f in ("lead_move60", "follow_move60", "usd_move1h"):
                            v = v * way[keep]
                        part[f] = v
                    for j, name in enumerate(ev.EXTERNAL):
                        part["ext_" + name] = ext[keep, 2 * j]
                        part["ext_" + name + "_向き"] = ext[keep, 2 * j + 1]
                    settings.setdefault((int(look), int(hold), float(thr)), []).append(part)
    report = {"settings": [], "tested": 0}
    for key, parts in sorted(settings.items()):
        d = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
        net = d.pop("net")
        entry = d.pop("entry")
        cut = np.quantile(entry, 0.5)
        train, test = entry <= cut, entry > cut
        cats = {"銘柄": d.pop("sym"), "曜日": d.pop("weekday"), "時間帯": d.pop("hour")}
        conds = conditions(d, train, cats)
        names = list(conds)
        # 単独と2つの組(同じ特徴どうしは除く)
        singles = {n: conds[n] for n in names}
        pairs = {}
        base = lambda n: n.split("<=")[0].split(">=")[0].split("==")[0]  # noqa: E731
        for a, b in itertools.combinations(names, 2):
            if base(a) == base(b):
                continue
            pairs[f"{a} かつ {b}"] = conds[a] & conds[b]
        allc = {**singles, **pairs}
        rows = []
        for n, mask in allc.items():
            tr = mask & train
            if tr.sum() < 80:
                continue
            t, p = pvalue(net[tr])
            rows.append((n, mask, t, p, int(tr.sum()), float(net[tr].mean())))
        report["tested"] += len(rows)
        ps = np.array([r[3] for r in rows])
        sel = bh(ps, args.fdr) if rows else np.array([], dtype=int)
        chosen = [rows[i] for i in sel if rows[i][5] > 0]
        outs = []
        for n, mask, t, p, ntr, mtr in chosen:
            te = mask & test
            outs.append(
                {
                    "条件": n,
                    "前半n": ntr,
                    "前半平均": mtr,
                    "前半t": t,
                    "後半n": int(te.sum()),
                    "後半平均": float(net[te].mean()) if te.sum() >= 20 else None,
                }
            )
        outs.sort(key=lambda r: -r["前半t"])
        valid = [r for r in outs if r["後半平均"] is not None]
        base_test = float(net[test].mean())
        report["settings"].append(
            {
                "look": key[0],
                "hold": key[1],
                "thr": key[2],
                "試した条件数": len(rows),
                "FDR通過": len(chosen),
                "後半の全部の平均": base_test,
                "通過の後半平均の中央": float(np.median([r["後半平均"] for r in valid]))
                if valid
                else None,
                "通過のうち後半が基準超": int(sum(r["後半平均"] > base_test for r in valid)),
                "通過のうち後半が正": int(sum(r["後半平均"] > 0 for r in valid)),
                "上位": outs[:12],
            }
        )
        s = report["settings"][-1]
        print(
            f"look{key[0]} hold{key[1]} thr{key[2]:g}: 試{s['試した条件数']} 通過{s['FDR通過']} "
            f"後半全部{base_test:.1f} 通過の後半中央{s['通過の後半平均の中央']} "
            f"後半が基準超{s['通過のうち後半が基準超']}/{len(valid)} 正{s['通過のうち後半が正']}/{len(valid)}"
        )
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("試した条件の延べ数", report["tested"])


if __name__ == "__main__":
    main()
