"""保存済みの段階Aの上下の予想の自信を過去の結果だけで較正し、費用の後の円の変化を測る。

設計: docs/verification/20261223-confidence-calibration.md
発見期間の行だけを使う。予想の保存ファイルを読むだけで、学習はしない。
結果: results/discovery/confidence_calibration.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fx_trader.costs.canonical import VENUE_FX, load_fx_cost_model
from fx_trader.trading.stage_a_split import confirm_end_ms, discovery_end_ms

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "confidence_calibration.json"
DEFAULT_PREDS = "F:/fx_trader/data/stage_a_preds"
DAY_MS = 86_400_000
FRAMES = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000,
    "12h": 43_200_000, "1d": DAY_MS, "1w": 7 * DAY_MS,
}  # fmt: skip
CAPITAL = 100_000
MIN_SETTLED = 100  # 較正に要る、結果の分かった行の数
FORECAST_ROWS = 20  # 値幅の見込みに使う行の数
BINS = 500
ARMS = ("raw", "platt", "iso", "rate")
EDGES = (0.5, 0.52, 0.55, 0.6, 0.7, 0.8)  # 表示の区画の境
BLOCK_DAYS = 20
REPS = 10_000
SEED = 20261223


# {
#   "責務": {"prepare_rows": "使える行の数と、各行の結果が分かる時刻を出す"},
#   "処理": [
#     "行jの結果が分かる時刻は次の行の時刻(実際の決済より早くならない)",
#     "結果が分かる時刻がend_ms(含まない)より前で、t+足が保留の始めより前の行だけを先頭から使う"
#   ],
#   "引数": {"t": "判断の時刻(昇順)", "frame_ms": "足の長さ", "end_ms": "使う期間の終わり"},
#   "戻り値": ["使う行の数n", "先頭n行の結果が分かる時刻"],
#   "エラー": ["時刻が昇順でない時(ValueError)"]
# }
def prepare_rows(t, frame_ms: int, end_ms: int):
    t = np.asarray(t, dtype=np.int64)
    if np.any(np.diff(t) <= 0):
        raise ValueError("時刻は昇順にします")
    known = t[1:]
    ok = (known < end_ms) & (t[:-1] + frame_ms < confirm_end_ms())
    n = int(np.count_nonzero(ok))
    return n, known[:n]


# {
#   "責務": {"pava": "重みつきの単調回帰(下がらない値)を出す"},
#   "処理": ["前の塊の平均が次の塊より大きい間は、まとめる"],
#   "引数": {"y": "値の列", "w": "正の重みの列"},
#   "戻り値": ["下がらない値の列"]
# }
def pava(y, w):
    means, weights, sizes = [], [], []
    for value, weight in zip(np.asarray(y).tolist(), np.asarray(w).tolist()):
        size = 1
        while means and means[-1] >= value:
            previous = weights.pop()
            value = (means.pop() * previous + value * weight) / (previous + weight)
            weight += previous
            size += sizes.pop()
        means.append(value)
        weights.append(weight)
        sizes.append(size)
    return np.repeat(means, sizes)


# {
#   "責務": {"platt": "区画の件数から、当たりのロジスティック回帰の傾きと切片を出す"},
#   "処理": [
#     "重みつきのニュートン法。尤度が下がる歩みは半分にする",
#     "係数に1e-8の小さい罰を付けて、完全に分かれる場合も有限にする"
#   ],
#   "引数": {
#     "z": "区画の対数オッズ", "w": "区画の件数", "hits": "区画の当たりの数",
#     "start": "初めの(傾き,切片)"
#   },
#   "戻り値": ["(傾き, 切片)"]
# }
def platt(z, w, hits, start=(0.0, 0.0)):
    x = np.stack([z, np.ones_like(z)])

    # {
    #   "責務": {"loss": "係数の負の対数尤度(小さい罰を含む)を出す"},
    #   "引数": {"beta": "(傾き,切片)"},
    #   "戻り値": ["損失"]
    # }
    def loss(beta):
        eta = beta @ x
        return float(np.sum(w * np.logaddexp(0.0, eta) - hits * eta) + 5e-9 * beta @ beta)

    beta = np.array(start, dtype=np.float64)
    current = loss(beta)
    for _ in range(50):
        q = 0.5 * (1 + np.tanh(0.5 * (beta @ x)))
        grad = x @ (w * q - hits) + 1e-8 * beta
        hess = (x * (w * q * (1 - q))) @ x.T + 1e-8 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-6 and not (trial := loss(beta - scale * step)) <= current:
            scale /= 2
        if scale <= 1e-6:
            break
        beta, current = beta - scale * step, trial
        if np.max(np.abs(scale * step)) < 1e-7:
            break
    return float(beta[0]), float(beta[1])


# {
#   "責務": {"walk_forward": "各行より前に結果が分かった行だけで、較正した確率を作る"},
#   "処理": [
#     "UTCの日の始めごとに、その時刻までに結果が分かった行を区画の件数へ足して当てはめ直す",
#     "その日の行に使う。件数がMIN_SETTLED未満の間はNaN",
#     "単調回帰は区画の平均pの間を線で結び0.01〜0.99に収める。Plattの傾きが0以下なら過去の的中率"
#   ],
#   "引数": {
#     "t": "判断の時刻(昇順)", "p": "表示の確率(0.5〜1)", "hit": "当たり1、外れ0、値動きなし-1",
#     "known": "結果が分かる時刻"
#   },
#   "戻り値": ["platt・iso・rate(過去の的中率)の配列の辞書"]
# }
def walk_forward(t, p, hit, known) -> dict:
    n = len(t)
    p = np.asarray(p, dtype=np.float64)
    hit = np.asarray(hit)
    cell = np.clip(((p - 0.5) * 2 * BINS).astype(np.int64), 0, BINS - 1)
    order = np.argsort(known, kind="stable")
    order = order[hit[order] >= 0]
    known_sorted = np.asarray(known)[order]
    starts = np.flatnonzero(np.r_[True, np.diff(t // DAY_MS) != 0]) if n else np.zeros(0, int)
    ends = np.r_[starts[1:], n]
    ready = np.searchsorted(known_sorted, t[starts] // DAY_MS * DAY_MS, side="right")
    count, hits, total = np.zeros(BINS), np.zeros(BINS), np.zeros(BINS)
    out = {name: np.full(n, np.nan) for name in ("platt", "iso", "rate")}
    done, beta = 0, (0.0, 0.0)
    fit = None
    for first, last, upto in zip(starts.tolist(), ends.tolist(), ready.tolist()):
        if upto > done:
            new = order[done:upto]
            count += np.bincount(cell[new], minlength=BINS)
            hits += np.bincount(cell[new], weights=hit[new], minlength=BINS)
            total += np.bincount(cell[new], weights=p[new], minlength=BINS)
            done, fit = upto, None
        if done < MIN_SETTLED:
            continue
        if fit is None:
            used = count > 0
            w, h = count[used], hits[used]
            x = total[used] / w
            z = np.log(np.clip(x, 0.5, 1 - 1e-6) / (1 - np.clip(x, 0.5, 1 - 1e-6)))
            rate = h.sum() / w.sum()
            beta = platt(z, w, h, beta)
            fit = (x, np.clip(pava(h / w, w), 0.01, 0.99), rate, beta)
        x, iso, rate, (a, b) = fit
        part = slice(first, last)
        out["rate"][part] = rate
        out["iso"][part] = np.interp(p[part], x, iso)
        if a > 0:
            q = np.clip(p[part], 0.5, 1 - 1e-6)
            out["platt"][part] = 0.5 * (1 + np.tanh(0.5 * (a * np.log(q / (1 - q)) + b)))
        else:
            out["platt"][part] = rate
    return out


# {
#   "責務": {"move_forecast": "その時点までに結果が分かった直近の行の値幅の平均を出す"},
#   "引数": {"t": "判断の時刻", "move": "絶対値幅(bp)", "known": "結果が分かる時刻"},
#   "戻り値": ["見込み(bp)。行がFORECAST_ROWSに満たない間はNaN"]
# }
def move_forecast(t, move, known):
    order = np.argsort(known, kind="stable")
    total = np.r_[0.0, np.cumsum(np.asarray(move, dtype=np.float64)[order])]
    k = np.searchsorted(np.asarray(known)[order], t, side="right")
    mean = (total[k] - total[np.maximum(k - FORECAST_ROWS, 0)]) / FORECAST_ROWS
    return np.where(k >= FORECAST_ROWS, mean, np.nan)


# {
#   "責務": {"block_means": "日の系列を20日のかたまりで再標本化し、平均の標本を出す"},
#   "処理": ["循環のかたまりの始めを引き、全系列で同じ日を使う"],
#   "引数": {"x": "系列×日の配列", "block": "かたまりの日数", "reps": "回数", "seed": "乱数の種"},
#   "戻り値": ["回×系列の平均"]
# }
def block_means(x, block: int = BLOCK_DAYS, reps: int = REPS, seed: int = SEED):
    x = np.asarray(x, dtype=np.float64)
    days = x.shape[1]
    rng = np.random.default_rng(seed)
    blocks = -(-days // block)
    wrapped = np.concatenate([x, x[:, :block]], axis=1)
    total = np.concatenate([np.zeros((len(x), 1)), np.cumsum(wrapped, axis=1)], axis=1)
    tail = days - block * (blocks - 1)
    out = np.empty((reps, len(x)))
    for r in range(reps):
        start = rng.integers(0, days, blocks)
        length = np.full(blocks, min(block, days))
        length[-1] = tail
        out[r] = (total[:, start + length] - total[:, start]).sum(axis=1) / days
    return out


# {
#   "責務": {"cost_by_hour": "銘柄の往復の費用(bp)を日本時間の24時で引く表を作る"},
#   "引数": {"model": "為替の費用の模型", "symbol": "銘柄"},
#   "戻り値": ["UTCの時(0〜23)を添字にした費用の配列"],
#   "エラー": ["価格差か手数料の表に銘柄がない時(ValueError)"]
# }
def cost_by_hour(model, symbol: str):
    ts = np.arange(24, dtype=np.int64) * 3_600_000
    table = model.table([symbol] * 24, ts, 0, CAPITAL, VENUE_FX)
    if table[["spread_assumed", "fee_assumed"]].to_numpy().any():
        raise ValueError(f"費用の表にない銘柄か時刻があります: {symbol}")
    return table["total_bp"].to_numpy()


# {
#   "責務": {"measure_file": "1つの予想ファイルを較正し、日ごとの円と区画の件数を出す"},
#   "処理": [
#     "発見期間の行だけを取り出し、残りは使わない",
#     "較正の値と値幅の見込みがそろい、データの穴でない行で全部の案を比べる",
#     "(2q-1)×m>費用の行だけ、予想の向きに10万円を建てる",
#     "件数と採点は判断の日、円と取引数は結果が分かる日(次の予想の行の時刻。実際の決済以降)に数える"
#   ],
#   "引数": {
#     "path": "npzのパス", "frame_ms": "足の長さ", "asset": "fx", "cost": "UTCの時ごとの費用(bp)",
#     "day0": "日の添字の始め", "days": "日の数"
#   },
#   "戻り値": [
#     "円・取引数・ブライアの和(案×日)、件数(日)、区画(案×区画×[件数,表示の和,当たり])、",
#     "元の確率の細かい区画(件数,当たり,案ごとの表示の和)"
#   ]
# }
def measure_file(path, frame_ms: int, asset: str, cost, day0: int, days: int) -> dict:
    with np.load(path) as z:
        t, p, d, r = z["t"], z["p"], z["d"], z["r"]
        n, known = prepare_rows(t, frame_ms, discovery_end_ms(asset))
        t = t[:n].astype(np.int64)
        p = p[:n].astype(np.float64)
        d = d[:n].astype(np.float64)
        r = r[:n].astype(np.float64)
    if not (np.isfinite(p).all() and np.isfinite(r).all() and np.all(np.abs(d) == 1)):
        raise ValueError(f"確率・向き・値動きに欠けがあります: {path}")
    hit = np.where(r == 0, -1, (r * d > 0).astype(np.int8))
    q = {"raw": p, **walk_forward(t, p, hit, known)}
    move = move_forecast(t, np.abs(r) * 1e4, known)
    use = np.isfinite(q["iso"]) & np.isfinite(move)
    use &= known - t <= max(4 * DAY_MS, int(1.5 * frame_ms))
    day = (t // DAY_MS - day0)[use]
    booked = (known // DAY_MS - day0)[use]
    gross = (d * np.expm1(r) * CAPITAL)[use]
    c = cost[(t // 3_600_000 % 24)][use]
    move, p, hit = move[use], p[use], hit[use]
    scored = hit >= 0
    yen, trades, brier = (np.zeros((len(ARMS), days)) for _ in range(3))
    bins = np.zeros((len(ARMS), len(EDGES) + 1, 3))
    fine_cell = np.clip(((p - 0.5) * 2 * BINS).astype(np.int64), 0, BINS - 1)
    fine = np.zeros((BINS, 2 + len(ARMS)))
    fine[:, 0] = np.bincount(fine_cell[scored], minlength=BINS)
    fine[:, 1] = np.bincount(fine_cell[scored], weights=hit[scored], minlength=BINS)
    for i, name in enumerate(ARMS):
        value = q[name][use]
        on = (2 * value - 1) * move > c
        yen[i] = np.bincount(booked[on], weights=gross[on] - c[on] * CAPITAL / 1e4, minlength=days)
        trades[i] = np.bincount(booked[on], minlength=days)
        error = (value[scored] - hit[scored]) ** 2
        brier[i] = np.bincount(day[scored], weights=error, minlength=days)
        slot = np.searchsorted(EDGES, value[scored], side="right")
        for k, weights in enumerate((None, value[scored], hit[scored])):
            bins[i, :, k] = np.bincount(slot, weights=weights, minlength=len(EDGES) + 1)
        fine[:, 2 + i] = np.bincount(fine_cell[scored], weights=value[scored], minlength=BINS)
    return {
        "yen": yen,
        "trades": trades,
        "brier": brier,
        "scored": np.bincount(day[scored], minlength=days).astype(np.float64),
        "rows": np.bincount(day, minlength=days).astype(np.float64),
        "bins": bins,
        "fine": fine,
    }


# {
#   "責務": {"_interval": "標本の95%区間を出す"},
#   "引数": {"sample": "標本の配列"},
#   "戻り値": ["[下限, 上限]"]
# }
def _interval(sample) -> list:
    return [float(v) for v in np.nanquantile(sample, [0.025, 0.975])]


# {
#   "責務": {"_top_decile": "元の確率の上位10%(区画単位の近似)の表示と的中率を出す"},
#   "引数": {"fine": "細かい区画の件数・当たり・案ごとの表示の和"},
#   "戻り値": ["件数・的中率・案ごとの平均の表示"]
# }
def _top_decile(fine) -> dict:
    above = np.cumsum(fine[::-1, 0])
    k = int(np.searchsorted(above, 0.1 * above[-1])) + 1
    top = fine[::-1][:k].sum(axis=0)
    return {
        "rows": int(top[0]),
        "hit": float(top[1] / top[0]),
        "shown": {name: float(top[2 + i] / top[0]) for i, name in enumerate(ARMS)},
    }


# {
#   "責務": {"summarize": "ファイルの結果を束ね、ブライア・区画・円と区間を出す"},
#   "処理": [
#     "円はファイルの平均(各ファイルを10万円で動かした平均)の日の系列にする",
#     "最初の行か決済の日から最後の日まで、行のない日も0として残した暦日で再標本化する",
#     "案の差は同じ日の組で取る。評価できる行がなければ未評価(evaluated: false)を返す",
#     "年数はその暦日の数÷365.25。最大ドローダウンと破産は単利の累積、複利は日ごとの再投資"
#   ],
#   "引数": {"files": "measure_fileの結果の列"},
#   "戻り値": ["指標の辞書"]
# }
def summarize(files: list) -> dict:
    total = {k: sum(f[k] for f in files) for k in files[0]}
    if not total["rows"].any():
        return {"files": len(files), "rows": 0, "evaluated": False}
    at = np.flatnonzero((total["rows"] > 0) | (total["trades"].sum(axis=0) > 0))
    span = slice(at[0], at[-1] + 1)
    calendar_days = int(at[-1] - at[0] + 1)
    years = calendar_days / 365.25
    per_year = 365.25
    daily = total["yen"][:, span] / len(files)
    means = block_means(daily)
    error = total["brier"][:, span]
    scored = total["scored"][span]
    sums = block_means(np.vstack([error, scored]))
    # 行が1つも入らない再標本は比が定義できないので除く
    with np.errstate(invalid="ignore"):
        brier_samples = sums[:, :-1] / sums[:, -1:]
    each = np.array([f["yen"].sum(axis=1) / years for f in files])
    arms = {}
    for i, name in enumerate(ARMS):
        x = daily[i]
        cum = np.cumsum(x)
        growth = float(np.prod(1 + np.maximum(x / CAPITAL, -1.0)))
        row = {
            "yen_per_year": float(x.sum() / years),
            "yen_ci": _interval(means[:, i] * per_year),
            "median_file_yen": float(np.median(each[:, i])),
            "positive_files": int(np.sum(each[:, i] > 0)),
            "ruined_files": int(sum(np.min(np.cumsum(f["yen"][i])) <= -CAPITAL for f in files)),
            "trades_per_year": float(total["trades"][i].sum() / len(files) / years),
            "mdd": float(np.max(np.maximum(np.maximum.accumulate(cum), 0.0) - cum)),
            "sharpe": float(x.mean() / x.std() * np.sqrt(per_year)) if x.std() > 0 else None,
            "compound_per_year": growth ** (1 / years) - 1,
            "ruin": bool(np.min(cum) <= -CAPITAL),
            "brier": float(error[i].sum() / scored.sum()),
            "bins": [
                {"rows": int(n), "shown": float(s / n), "hit": float(h / n)} if n else {"rows": 0}
                for n, s, h in total["bins"][i]
            ],
        }
        if name != "raw":
            row["diff_yen_per_year"] = float((x - daily[0]).sum() / years)
            row["diff_yen_ci"] = _interval((means[:, i] - means[:, 0]) * per_year)
            row["diff_brier"] = row["brier"] - float(error[0].sum() / scored.sum())
            row["diff_brier_ci"] = _interval(brier_samples[:, i] - brier_samples[:, 0])
            row["improved_files"] = int(np.sum(each[:, i] > each[:, 0]))
        arms[name] = row
    return {
        "files": len(files),
        "years": float(years),
        "days": calendar_days,
        "rows": int(total["rows"].sum()),
        "scored_rows": int(scored.sum()),
        "top10": _top_decile(total["fine"]),
        "arms": arms,
    }


# {
#   "責務": {"run": "全部の上下の予想ファイルを測り、足ごとと全体の要約を書き出す"},
#   "引数": {"preds": "予想の保存フォルダ", "out": "出力先"},
#   "戻り値": ["結果の辞書"],
#   "副作用": ["outへJSONを書く"],
#   "エラー": ["対象のファイルがない時(FileNotFoundError)"]
# }
def run(preds: Path, out: Path) -> dict:
    model = load_fx_cost_model()
    day0 = 0
    days = discovery_end_ms("fx") // DAY_MS + 1
    found: dict[str, list] = {}
    for path in sorted(preds.glob("fx_*_bin2_*.npz")):
        _, base, quote, frame = path.name.split("_bin2_")[0].split("_")
        if frame not in FRAMES:
            continue
        cost = cost_by_hour(model, f"{base}_{quote}")
        result = measure_file(path, FRAMES[frame], "fx", cost, day0, days)
        found.setdefault(frame, []).append(result)
        print(path.stem, flush=True)
    if not found:
        raise FileNotFoundError(f"予想のファイルがありません: {preds}")
    report = {
        "discovery_end_ms": discovery_end_ms("fx"),
        "edges": list(EDGES),
        "frames": {f: summarize(found[f]) for f in FRAMES if f in found},
        "all": summarize([x for f in FRAMES if f in found for x in found[f]]),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return report


# {
#   "責務": {"main": "引数を読んで測定を実行する"},
#   "引数": {},
#   "戻り値": ["終了コード0"]
# }
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, default=Path(DEFAULT_PREDS))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.preds, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
