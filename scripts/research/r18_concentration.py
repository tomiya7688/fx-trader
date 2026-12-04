"""R18: 先行遅行の稼ぎが、1つの銘柄・数日・遅れの仮定にどれだけ頼るかを測る。

固定値は config/r18_concentration.toml。取引表(手元だけ)と生の約定(手元だけ)を読み、
集計だけを results/analysis/r18_concentration.json に保存する。発注はしない。
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fx_trader.analysis import inference_overfit as io  # noqa: E402
from fx_trader.flows import xlag  # noqa: E402

COLS = ("signal_s", "entry_s", "way", "hold", "pnl_bp", "vol1h", "lead_move60")


# {"責務": "同じ場所の研究スクリプトを部品として読み込む",
#  "処理": ["ファイル名からモジュールを作る"],
#  "引数": {"name": "拡張子なしのファイル名"},
#  "戻り値": "モジュール"}
def sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sweep = sibling("xlag_rule2_sweep")
r17 = sibling("r17_growth_frontier")


# {"責務": "UTCの日付の文字列を秒にする",
#  "処理": ["日の始まりの時刻にする"],
#  "引数": {"text": "YYYY-MM-DD"},
#  "戻り値": "秒"}
def epoch(text: str) -> int:
    return int(dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC).timestamp())


# {"責務": "銘柄ごとの取引表から、固定の見る長さと閾値の行だけを集める",
#  "処理": ["表を読んで行を絞る"],
#  "引数": {"folder": "取引表の場所", "symbols": "銘柄名の列", "look": "見る秒数", "thr": "閾値bp"},
#  "戻り値": "銘柄名から列の辞書への対応"}
def load_tables(folder: Path, symbols, look: int, thr: float) -> dict:
    out = {}
    for name in symbols:
        with np.load(folder / f"{name}.npz") as z:
            keep = (z["look"] == look) & (z["thr"] == thr)
            out[name] = {k: z[k][keep] for k in COLS}
    return out


# {"責務": "規則の合図を選び、全銘柄で1つの口座として取引と日次を作る",
#  "処理": ["検証開始より前の合図で分位を決める", "期間と条件で絞る", "決済が終わるまで次を取らない", "決済日に損益と件数を計上する"],
#  "引数": {"tables": "銘柄ごとの表", "fees": "銘柄ごとの片道手数料bp", "rule": "vol_quantileとmove_quantile", "hold": "保有秒", "cfg": "固定値"},
#  "戻り値": "取った取引(銘柄・費用後bp・合図と決済の秒)と日次bp・日次件数の辞書"}
def account(tables: dict, fees: dict, rule: dict, hold: int, cfg: dict) -> dict:
    names, parts = [], []
    for name in sorted(tables):
        t = tables[name]
        keep = t["hold"] == hold
        part = {k: t[k][keep] for k in COLS}
        part["net"] = part["pnl_bp"] - 2.0 * fees[name] - cfg["slip_bp"]
        parts.append(part)
        names.append(np.full(int(keep.sum()), name))
    t = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    symbol = np.concatenate(names)
    move = t["lead_move60"] * t["way"]
    start, end = epoch(cfg["test_start"]), epoch(cfg["test_end"])
    pre = t["signal_s"] < start
    vmax = np.quantile(t["vol1h"][pre], rule["vol_quantile"])
    mmin = np.quantile(move[pre], rule["move_quantile"])
    m = (t["signal_s"] >= start) & (t["signal_s"] < end) & (t["vol1h"] <= vmax) & (move >= mmin)
    idx = np.nonzero(m)[0]
    close = t["entry_s"] + t["hold"]
    keep = idx[sweep.take_first(t["signal_s"][idx], close[idx])]
    d0, n = start // 86400, (end - start) // 86400
    daily, _ = sweep.evaluate(t["net"][keep], close[keep], d0, n)
    count, _ = sweep.evaluate(np.ones(keep.size), close[keep], d0, n)
    return {
        "symbol": symbol[keep],
        "net": t["net"][keep],
        "signal_s": t["signal_s"][keep],
        "entry_s": t["entry_s"][keep],
        "daily_bp": daily,
        "trades": count,
    }


# {"責務": "利益の大きい日を0にした日次を返す",
#  "処理": ["大きい順にk日を選び、損益と件数を0にする"],
#  "引数": {"daily": "日次bp", "trades": "日次件数", "k": "0にする日数"},
#  "戻り値": "(日次bp, 日次件数)"}
def drop_top_days(daily: np.ndarray, trades: np.ndarray, k: int):
    top = np.argsort(daily)[::-1][:k]
    d, c = daily.copy(), trades.copy()
    d[top] = 0.0
    c[top] = 0.0
    return d, c


# {"責務": "1つの口座の結果を、1件・日次・円の分布・集中の指標にまとめる",
#  "処理": ["件数と1件の値幅", "日次の強さ", "選択と確認の期間の円", "建玉の滑りを入れた1年後の分布", "大きい日を除いた分布", "銘柄の内訳"],
#  "引数": {"a": "accountの結果", "cfg": "固定値", "slip": "建玉の滑りの表"},
#  "戻り値": "集計の辞書"}
def describe(a: dict, cfg: dict, slip) -> dict:
    daily, trades, lev = a["daily_bp"] * 1e-4, a["trades"], cfg["leverage"]
    start, mid = epoch(cfg["test_start"]), epoch(cfg["select_end"])
    cut = (mid - start) // 86400
    yen = r17.CAPITAL_JPY * lev
    total = float(a["net"].sum())
    k = cfg["criteria"]["c5_drop_days"]
    d_drop, c_drop = drop_top_days(daily, trades, k)
    order = np.argsort(daily)[::-1]
    return {
        "件数": int(a["net"].size),
        "1件の費用後bp": float(a["net"].mean()),
        "1件の中央bp": float(np.median(a["net"])),
        "勝ち件の割合": float(np.mean(a["net"] > 0)),
        "強さ": r17.summarize(daily, 365.0),
        "日平均円_選択": float(yen * daily[:cut].mean()),
        "日平均円_確認": float(yen * daily[cut:].mean()),
        "上位日の利益の割合": float(daily[order[:k]].sum() / daily.sum())
        if daily.sum() > 0
        else None,
        "分布_滑りあり": r17.year_distribution(daily, trades, 365.0, lev, slip),
        "分布_滑りあり_優位半分": r17.year_distribution(
            daily, trades, 365.0, lev, slip, mean_scale=0.5
        ),
        "分布_滑りあり_大きい日を除く": r17.year_distribution(d_drop, c_drop, 365.0, lev, slip),
        "銘柄": {
            str(s): {
                "件数": int(np.sum(a["symbol"] == s)),
                "1件bp": float(a["net"][a["symbol"] == s].mean()),
                "利益の割合": float(a["net"][a["symbol"] == s].sum() / total) if total else None,
            }
            for s in np.unique(a["symbol"])
        },
    }


# {"責務": "216設定の中で、指定の規則の過学習の割引(DSR)を測る",
#  "処理": ["閾値・保有・見る長さ・分位の全設定の日次を作る", "指定の設定のシャープを試行数と設定間の散らばりで割り引く"],
#  "引数": {"folder": "取引表の場所", "symbols": "銘柄名の列", "fees": "手数料", "targets": "名前から(vol分位, move分位, 保有)への対応", "cfg": "固定値"},
#  "戻り値": "設定数と、名前ごとのDSRと日シャープ"}
def deflated(folder: Path, symbols, fees: dict, targets: dict, cfg: dict) -> dict:
    series, keys = [], []
    for look in (600, 3600):
        for thr in (8.0, 12.0, 16.0, 24.0, 32.0):
            tables = load_tables(folder, symbols, look, thr)
            for hold in (30, 60, 120, 180, 300):
                for qv, qm in sweep.QUANTILES:
                    rule = {"vol_quantile": qv, "move_quantile": qm}
                    series.append(account(tables, fees, rule, hold, cfg)["daily_bp"])
                    keys.append((look, thr, hold, round(qv, 2), round(qm, 2)))
    m = np.stack(series, 1)
    sr = m.mean(0) / np.where(m.std(0) > 0, m.std(0), np.inf)
    var = float(np.var(sr, ddof=1))
    out = {"設定数": m.shape[1], "PBO": io.cscv_pbo(m, 16)["pbo"]}
    for name, (qv, qm, hold) in targets.items():
        i = keys.index((cfg["look_s"], cfg["threshold_bp"], hold, round(qv, 2), round(qm, 2)))
        sk, ku = io.moments(m[:, i])
        out[name] = {
            "日シャープ": float(sr[i]),
            "DSR": io.dsr(float(sr[i]), m.shape[1], var, m.shape[0], sk, ku),
        }
    return out


# {"責務": "同じ時刻に買いと売りの両方を模擬し、向きの値動きを打ち消して往復の代金を出す",
#  "処理": ["全部の合図を買いで建てる版と売りで建てる版を作る", "両方が約定した合図だけで、損益の平均の符号を反転する"],
#  "引数": {"index": "合図の秒の番号(昇順)", "sides": "向きごとの約定", "start": "格子の最初の秒", "count": "秒数", "hold": "保有秒", "latency": "遅れミリ秒", "wait": "待つ上限秒"},
#  "戻り値": "(合図の秒の番号, 往復の代金bp)"}
def round_trip_cost(index, sides, start, count, hold, latency, wait):
    got = []
    for way in (1.0, -1.0):
        _, pnl, sig = xlag.fills_ms_detail(
            index,
            np.full(index.size, way),
            sides,
            start,
            count,
            hold,
            latency,
            wait,
            exclusive=False,
        )
        got.append((sig, pnl))
    both, i, j = np.intersect1d(got[0][0], got[1][0], return_indices=True)
    return both, -(got[0][1][i] + got[1][1][j]) / 2.0


# {"責務": "生の約定から、遅れごとの取引表と、合図の時刻と無作為の時刻の往復の代金を作る",
#  "処理": ["月ごとに先行と追随を読む", "固定の閾値の合図を作り、遅れと保有ごとに約定を模擬する", "最短の保有以外も同じ形で往復の代金を測る", "銘柄ごとに結合する"],
#  "引数": {"data": "生データの場所", "db": "米ドル円の保存先", "trade_cfg": "取引表の固定値", "cfg": "固定値"},
#  "戻り値": "(遅れから銘柄の表への対応, 銘柄ごとの往復の代金)"}
def rebuild(data: Path, db: Path, trade_cfg: dict, cfg: dict):
    run = sibling("xlag_trades_run")
    hist = run._hist
    first, last = (dt.date.fromisoformat(trade_cfg[k]) for k in ("start", "end"))
    months = hist._months(first, last)
    usd_t, usd_c = hist._usdjpy(
        db, trade_cfg["usdjpy_source"], months[0][0], months[-1][1] + hist.TAIL_S
    )
    st, wait = cfg["stress"], trade_cfg["max_wait_s"]
    holds = sorted(set(cfg["rule2"]["holds_s"]) | set(cfg["rule4"]["holds_s"]))
    test0 = epoch(cfg["test_start"])
    rng = np.random.default_rng(st["seed"])
    tables = {lat: {} for lat in st["latency_ms"]}
    costs = {}
    for item in trade_cfg["symbols"]:
        name = item["name"]
        rows = {lat: {k: [] for k in COLS} for lat in st["latency_ms"]}
        cost = {}
        for low, high in months:
            start = low - hist.WARM_S
            count = high - low + hist.WARM_S + hist.TAIL_S
            trades = hist._trades(data / "gmo" / item["follow"], start, count)
            if trades is None:
                continue
            lead, read = hist._lead(data / "bn" / item["lead"], start, count)
            if read == 0:
                continue
            book = xlag.book(*trades, start, count)
            sides = xlag.by_side(trades, start, count)
            usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
            lead = lead * usd
            dev = xlag.deviation(lead, book.mid, cfg["look_s"])
            feats = run.features(lead, book, dev, usd, start)
            index, way = xlag.signals(lead, book.mid, cfg["look_s"], cfg["threshold_bp"])
            for lat in st["latency_ms"]:
                for hold in holds:
                    entry, pnl, sig = xlag.fills_ms_detail(
                        index, way, sides, start, count, hold, lat, wait, exclusive=False
                    )
                    when = entry + start
                    keep = (when >= low) & (when < high)
                    e, s = entry[keep], sig[keep]
                    r = rows[lat]
                    r["entry_s"].append(when[keep])
                    r["signal_s"].append(s + start)
                    r["way"].append(way[np.searchsorted(index, s)])
                    r["hold"].append(np.full(e.size, hold))
                    r["pnl_bp"].append(pnl[keep])
                    r["vol1h"].append(feats["vol1h"][s])
                    r["lead_move60"].append(feats["lead_move60"][s])
            if low < test0:
                continue
            random = np.sort(
                rng.choice(np.arange(low - start, high - start), st["placebo_per_month"], False)
            )
            for hold in holds:
                for label, at in (("合図", np.unique(index)), ("無作為", random)):
                    sec, c = round_trip_cost(
                        at, sides, start, count, hold, st["latency_ms"][0], wait
                    )
                    inside = (sec + start >= low) & (sec + start < high)
                    cost.setdefault((hold, label), []).append((sec[inside] + start, c[inside]))
            print(
                f"done {name} {dt.date(1970, 1, 1) + dt.timedelta(days=low // 86400)}", flush=True
            )
        for lat in st["latency_ms"]:
            tables[lat][name] = {k: np.concatenate(v) for k, v in rows[lat].items()}
        costs[name] = {
            key: (np.concatenate([a for a, _ in v]), np.concatenate([b for _, b in v]))
            for key, v in cost.items()
        }
    return tables, costs


# {"責務": "採った取引の時刻の往復の代金と、約定までの待ちを銘柄ごとにまとめる",
#  "処理": ["合図の秒で代金を突き合わせる", "銘柄ごとの平均と中央値を出す"],
#  "引数": {"a": "accountの結果", "costs": "銘柄ごとの往復の代金", "hold": "保有秒"},
#  "戻り値": "銘柄ごとの辞書"}
def cost_at_trades(a: dict, costs: dict, hold: int) -> dict:
    out = {}
    for name in np.unique(a["symbol"]):
        mine = a["symbol"] == name
        wait = a["entry_s"][mine] - a["signal_s"][mine]
        row = {
            "約定までの秒_中央": float(np.median(wait)),
            "約定まで4秒超の割合": float(np.mean(wait > 3)),
        }
        sec, c = costs[str(name)][(hold, "合図")]
        _, i, _ = np.intersect1d(sec, a["signal_s"][mine], return_indices=True)
        if i.size:
            row["採った取引の往復の代金bp_平均"] = float(c[i].mean())
            row["採った取引の往復の代金bp_中央"] = float(np.median(c[i]))
            row["代金を測れた件数"] = int(i.size)
        for label in ("合図", "無作為"):
            v = costs[str(name)][(hold, label)][1]
            row[f"全部の{label}の往復の代金bp_平均"] = float(v.mean())
            row[f"全部の{label}の往復の代金bp_中央"] = float(np.median(v))
        out[str(name)] = row
    return out


# {"責務": "固定した合否を判定する",
#  "処理": ["C1からC5を、保存する数値から判定する"],
#  "引数": {"out": "測定の結果", "cfg": "固定値"},
#  "戻り値": "合否の辞書"}
def judge(out: dict, cfg: dict) -> dict:
    c = cfg["criteria"]
    cases = out["口座"]
    r4 = cases["規則4_狭い6銘柄_180秒"]
    nobch = [cases[f"条件規則2_BCH除外_{h}秒"] for h in cfg["rule2"]["holds_s"]]
    c4_keys = ["規則4_狭い6銘柄_180秒"] + [
        f"条件規則2_BCH除外_{h}秒" for h in cfg["rule2"]["holds_s"]
    ]
    slow = out["遅れ"]["1000"]
    c5 = {
        k: cases[k]["分布_滑りあり_大きい日を除く"]["1年後の円_中央"] >= r17.CAPITAL_JPY
        for k in cases
    }
    bch = [
        out["往復の代金"][f"条件規則2_全銘柄_{h}秒"]["BCH"]["採った取引の往復の代金bp_平均"]
        for h in cfg["rule2"]["holds_s"]
    ]
    return {
        "C1_規則4_優位半分の中央": r4["分布_滑りあり_優位半分"]["1年後の円_中央"]
        >= c["c1_median_jpy"],
        "C2_BCH除外の1件": all(x["1件の費用後bp"] >= c["c2_per_trade_bp"] for x in nobch),
        "C3_BCHの価格差は値に入っている": all(x >= c["c3_embedded_bp"] for x in bch),
        "C4_遅れ1秒": all(slow[k]["1件の費用後bp"] >= c["c4_per_trade_bp"] for k in c4_keys),
        "C5_大きい日を除いても元手以上": c5,
    }


# {"責務": "全部の測定を実行して集計を保存する",
#  "処理": ["取引表で口座を作る", "銘柄を1つずつ外す", "DSRを測る", "生の約定で遅れと往復の代金を測り、500ミリ秒が取引表と一致するか確かめる", "合否を判定して保存する"],
#  "引数": [],
#  "戻り値": []}
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/r18_concentration.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/r18_concentration.toml").read_text(encoding="utf-8"))
    trade_cfg = tomllib.loads((ROOT / "config/xlag_trades.toml").read_text(encoding="utf-8"))
    fees = {s["name"]: s["fee_bp_side"] for s in trade_cfg["symbols"]}
    every = sorted(fees)
    narrow = cfg["rule4"]["narrow"]
    nobch = [s for s in every if s != "BCH"]
    slip = r17.load_slip("median")
    look, thr = cfg["look_s"], cfg["threshold_bp"]

    # 規則の一覧: 名前 -> (規則, 保有秒, 銘柄)
    plan = {}
    for h in cfg["rule2"]["holds_s"]:
        plan[f"条件規則2_全銘柄_{h}秒"] = (cfg["rule2"], h, every)
        plan[f"条件規則2_BCH除外_{h}秒"] = (cfg["rule2"], h, nobch)
        plan[f"条件規則2_狭い6銘柄_{h}秒"] = (cfg["rule2"], h, narrow)
    for h in cfg["rule4"]["holds_s"]:
        plan[f"規則4_狭い6銘柄_{h}秒"] = (cfg["rule4"], h, narrow)
        plan[f"規則4_全銘柄_{h}秒"] = (cfg["rule4"], h, every)

    base = load_tables(args.trades, every, look, thr)
    run_case = lambda tables, key: account(  # noqa: E731
        {s: tables[s] for s in plan[key][2]}, fees, plan[key][0], plan[key][1], cfg
    )
    accounts = {key: run_case(base, key) for key in plan}
    out = {"固定値": cfg, "口座": {k: describe(a, cfg, slip) for k, a in accounts.items()}}

    out["銘柄を1つ外す"] = {}
    for key in ("条件規則2_全銘柄_60秒", "条件規則2_全銘柄_180秒", "規則4_狭い6銘柄_180秒"):
        rule, hold, symbols = plan[key]
        rows = {}
        for drop in symbols:
            a = account({s: base[s] for s in symbols if s != drop}, fees, rule, hold, cfg)
            dist = r17.year_distribution(
                a["daily_bp"] * 1e-4, a["trades"], 365.0, cfg["leverage"], slip
            )
            rows[drop] = {
                "件数": int(a["net"].size),
                "1件bp": float(a["net"].mean()),
                "1年後の円_中央": dist["1年後の円_中央"],
            }
        out["銘柄を1つ外す"][key] = rows

    r2, r4 = cfg["rule2"], cfg["rule4"]
    targets = {
        "条件規則2_60秒": (r2["vol_quantile"], r2["move_quantile"], 60),
        "条件規則2_180秒": (r2["vol_quantile"], r2["move_quantile"], 180),
        "規則4_180秒": (r4["vol_quantile"], r4["move_quantile"], 180),
    }
    out["DSR"] = {
        label: deflated(args.trades, symbols, fees, targets, cfg)
        for label, symbols in (("全銘柄", every), ("BCH除外", nobch), ("狭い6銘柄", narrow))
    }
    print("rebuild start", flush=True)

    tables, costs = rebuild(args.data, args.db, trade_cfg, cfg)
    out["遅れ"], out["往復の代金"] = {}, {}
    for lat, tabs in tables.items():
        rows = {}
        for key in plan:
            a = run_case(tabs, key)
            if lat == cfg["stress"]["latency_ms"][0]:
                # 作り直した表が取引表と同じ口座になるかを確かめて記録する
                ref = accounts[key]
                same = a["net"].size == ref["net"].size and np.allclose(
                    a["daily_bp"], ref["daily_bp"]
                )
                out.setdefault("取引表との一致", {})[key] = {
                    "一致": bool(same),
                    "件数_作り直し": int(a["net"].size),
                    "件数_取引表": int(ref["net"].size),
                    "日次の差の最大bp": float(np.max(np.abs(a["daily_bp"] - ref["daily_bp"]))),
                }
                out["往復の代金"][key] = cost_at_trades(a, costs, plan[key][1])
            dist = r17.year_distribution(
                a["daily_bp"] * 1e-4, a["trades"], 365.0, cfg["leverage"], slip
            )
            half = r17.year_distribution(
                a["daily_bp"] * 1e-4, a["trades"], 365.0, cfg["leverage"], slip, mean_scale=0.5
            )
            rows[key] = {
                "件数": int(a["net"].size),
                "1件の費用後bp": float(a["net"].mean()),
                "1年後の円_中央": dist["1年後の円_中央"],
                "1年後の円_中央_優位半分": half["1年後の円_中央"],
                "元本割れの確率": dist["元本割れの確率"],
            }
        out["遅れ"][str(lat)] = rows
    out["合否"] = judge(out, cfg)
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print(json.dumps(out["合否"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
