"""R18の追記(結果を見た後の分解。合否に使わない): 取引表との不一致の原因と、返しを直した版の中身。

生の約定(手元だけ)から遅れ500ミリ秒の2つの版(元の待ち・返しの上限なし)の行を作り直し、
取引表と行で照合し、返しの待ちの分布と、待ち別・しきい値別の成績を集計する。発注はしない。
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

from fx_trader.flows import xlag  # noqa: E402

DELAY_EDGES_S = (10, 60, 600)


# {"責務": "同じ場所の研究スクリプトを部品として読み込む",
#  "処理": ["ファイル名からモジュールを作る"],
#  "引数": {"name": "拡張子なしのファイル名"},
#  "戻り値": "モジュール"}
def sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


r18 = sibling("r18_concentration")


# {"責務": "遅れ500ミリ秒の2つの版の行を、全銘柄・全月で作る",
#  "処理": ["月ごとに先行と追随を読み、固定の閾値の合図を作る", "版と保有ごとに約定を模擬して行を結合する"],
#  "引数": {"data": "生データの場所", "db": "米ドル円の保存先", "trade_cfg": "取引表の固定値", "cfg": "R18の固定値"},
#  "戻り値": "版名から銘柄の表への対応"}
def rows_500(data: Path, db: Path, trade_cfg: dict, cfg: dict) -> dict:
    run = r18.sibling("xlag_trades_run")
    hist = run._hist
    first, last = (dt.date.fromisoformat(trade_cfg[k]) for k in ("start", "end"))
    months = hist._months(first, last)
    usd_t, usd_c = hist._usdjpy(
        db, trade_cfg["usdjpy_source"], months[0][0], months[-1][1] + hist.TAIL_S
    )
    holds = sorted(set(cfg["rule2"]["holds_s"]) | set(cfg["rule4"]["holds_s"]))
    latency = cfg["stress"]["latency_ms"][0]
    out = {kind: {} for kind in ("original", "exit_any")}
    for item in trade_cfg["symbols"]:
        name = item["name"]
        rows = {kind: {k: [] for k in r18.COLS} for kind in out}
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
            for kind, r in rows.items():
                for hold in holds:
                    sig, side, entry, leave, pnl, _ = r18.fills_split(
                        index, way, sides, start, count, hold, latency, *cfg["fills"][kind]
                    )
                    keep = (entry + start >= low) & (entry + start < high)
                    s = sig[keep]
                    r["signal_s"].append(s + start)
                    r["entry_s"].append(entry[keep] + start)
                    r["close_s"].append(leave[keep] + start)
                    r["way"].append(side[keep])
                    r["hold"].append(np.full(s.size, hold))
                    r["pnl_bp"].append(pnl[keep])
                    r["vol1h"].append(feats["vol1h"][s])
                    r["lead_move60"].append(feats["lead_move60"][s])
        for kind, r in rows.items():
            out[kind][name] = {k: np.concatenate(v) for k, v in r.items()}
        print(f"done {name}", flush=True)
    return out


# {"責務": "取引表と作り直しの行が、合図の秒・保有・値幅まで同じかを銘柄ごとに調べる",
#  "処理": ["合図の秒と保有で並べて比べる"],
#  "引数": {"base": "取引表", "mine": "作り直しの元の版"},
#  "戻り値": "銘柄ごとの辞書"}
def match_rows(base: dict, mine: dict) -> dict:
    out = {}
    for name in sorted(base):
        a, b = base[name], mine[name]
        i = np.lexsort((a["signal_s"], a["hold"]))
        j = np.lexsort((b["signal_s"], b["hold"]))
        keep_a = i[np.isin(a["hold"][i], np.unique(b["hold"]))]
        same = keep_a.size == j.size
        row = {"件数_取引表": int(keep_a.size), "件数_作り直し": int(j.size)}
        if same:
            row["合図の秒が全部同じ"] = bool(
                np.array_equal(a["signal_s"][keep_a], b["signal_s"][j])
            )
            row["建ての秒が全部同じ"] = bool(np.array_equal(a["entry_s"][keep_a], b["entry_s"][j]))
            row["値幅の差の最大bp"] = float(
                np.max(np.abs(a["pnl_bp"][keep_a] - b["pnl_bp"][j]), initial=0.0)
            )
        out[name] = row
    return out


# {"責務": "決済の秒を建て+保有に置き換えた表を作る",
#  "処理": ["表を写して決済の秒だけを置き換える"],
#  "引数": {"tables": "銘柄の表"},
#  "戻り値": "銘柄の表"}
def close_at_hold(tables: dict) -> dict:
    return {s: {**t, "close_s": t["entry_s"] + t["hold"]} for s, t in tables.items()}


# {"責務": "指定のしきい値(検証前の分位の値)を固定して口座を作る",
#  "処理": ["別の表の検証前の合図からしきい値の値を取る", "対象の表をそのしきい値で絞り、1つの口座にする"],
#  "引数": {"tables": "採点する表", "ref": "しきい値を決める表", "fees": "手数料", "rule": "分位", "hold": "保有秒", "cfg": "固定値"},
#  "戻り値": "取った取引の銘柄・合図と建てと返しの秒・費用前と費用後bp・待ち秒の辞書"}
def account_fixed(tables: dict, ref: dict, fees: dict, rule: dict, hold: int, cfg: dict) -> dict:
    start, end = r18.epoch(cfg["test_start"]), r18.epoch(cfg["test_end"])
    vol, move = [], []
    for name in sorted(ref):
        t = ref[name]
        pre = (t["hold"] == hold) & (t["signal_s"] < start)
        vol.append(t["vol1h"][pre])
        move.append((t["lead_move60"] * t["way"])[pre])
    vmax = np.quantile(np.concatenate(vol), rule["vol_quantile"])
    mmin = np.quantile(np.concatenate(move), rule["move_quantile"])
    parts = []
    for name in sorted(tables):
        t = tables[name]
        m = (t["hold"] == hold) & (t["signal_s"] >= start) & (t["signal_s"] < end)
        m &= (t["vol1h"] <= vmax) & (t["lead_move60"] * t["way"] >= mmin)
        parts.append(
            {
                "symbol": np.full(int(m.sum()), name),
                "entry_s": t["entry_s"][m],
                "pnl_bp": t["pnl_bp"][m],
                "signal_s": t["signal_s"][m],
                "close_s": t["close_s"][m],
                "net": t["pnl_bp"][m] - 2.0 * fees[name] - cfg["slip_bp"],
                "delay": (t["close_s"] - t["entry_s"] - t["hold"])[m],
            }
        )
    t = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(t["signal_s"], kind="stable")
    t = {k: v[order] for k, v in t.items()}
    keep = r18.sweep.take_first(t["signal_s"], t["close_s"])
    return {k: v[keep] for k, v in t.items()}


# {"責務": "取った取引を返しの待ちの長さで分けて集計する",
#  "処理": ["待ちの区分ごとに件数の割合と1件の費用後を出す"],
#  "引数": {"a": "account_fixedの結果"},
#  "戻り値": "区分ごとの辞書"}
def by_delay(a: dict) -> dict:
    edges = (-np.inf, *DELAY_EDGES_S, np.inf)
    labels = ("10秒以内", "10秒超60秒以内", "60秒超600秒以内", "600秒超")
    out = {
        "件数": int(a["net"].size),
        "1件の費用後bp": float(a["net"].mean()) if a["net"].size else None,
        "待ちの中央秒": float(np.median(a["delay"])) if a["delay"].size else None,
    }
    for low, high, label in zip(edges[:-1], edges[1:], labels, strict=True):
        m = (a["delay"] > low) & (a["delay"] <= high)
        out[label] = {
            "件数の割合": float(m.mean()) if m.size else None,
            "1件の費用後bp": float(a["net"][m].mean()) if m.any() else None,
        }
    return out


# {"責務": "照合と分解を実行して保存する",
#  "処理": ["行を作り直して照合する", "決済の秒を置き換えた口座が取引表の口座と一致するか調べる", "2つの版を、それぞれの分位と元の版の分位で分解する"],
#  "引数": [],
#  "戻り値": []}
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trades", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/r18_exit_split.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads((ROOT / "config/r18_concentration.toml").read_text(encoding="utf-8"))
    trade_cfg = tomllib.loads((ROOT / "config/xlag_trades.toml").read_text(encoding="utf-8"))
    fees = {s["name"]: s["fee_bp_side"] for s in trade_cfg["symbols"]}
    every, narrow = sorted(fees), cfg["rule4"]["narrow"]
    base = r18.load_tables(args.trades, every, cfg["look_s"], cfg["threshold_bp"])
    made = rows_500(args.data, args.db, trade_cfg, cfg)
    out = {"行の照合": match_rows(base, made["original"]), "口座の照合": {}, "返しの待ち": {}}
    plan = {
        **{f"条件規則2_全銘柄_{h}秒": (cfg["rule2"], h, every) for h in cfg["rule2"]["holds_s"]},
        **{
            f"条件規則2_BCH除外_{h}秒": (cfg["rule2"], h, [s for s in every if s != "BCH"])
            for h in cfg["rule2"]["holds_s"]
        },
        "規則4_狭い6銘柄_180秒": (cfg["rule4"], 180, narrow),
    }
    replaced = close_at_hold(made["original"])
    for key, (rule, hold, symbols) in plan.items():
        pick = lambda tables: {s: tables[s] for s in symbols}  # noqa: B023, E731
        a = r18.account(pick(base), fees, rule, hold, cfg)
        b = r18.account(pick(replaced), fees, rule, hold, cfg)
        out["口座の照合"][key] = {
            "決済を建て+保有にすると取引表と一致": bool(
                a["net"].size == b["net"].size and np.allclose(a["daily_bp"], b["daily_bp"])
            ),
            "件数_取引表": int(a["net"].size),
            "件数_置き換え": int(b["net"].size),
        }
        original = pick(made["original"])
        fixed = pick(made["exit_any"])
        out["返しの待ち"][key] = {
            "元の版": by_delay(account_fixed(original, original, fees, rule, hold, cfg)),
            "返し上限なし": by_delay(account_fixed(fixed, fixed, fees, rule, hold, cfg)),
            "返し上限なし_元の版のしきい値": by_delay(
                account_fixed(fixed, original, fees, rule, hold, cfg)
            ),
        }
        # 口座の制約を外した合図ごとの比べ: 元の版で残った合図と、捨てた合図
        start, end = r18.epoch(cfg["test_start"]), r18.epoch(cfg["test_end"])
        kept, lost = [], []
        ref_pre = [
            (t["vol1h"][p], (t["lead_move60"] * t["way"])[p])
            for t in original.values()
            for p in [(t["hold"] == hold) & (t["signal_s"] < start)]
        ]
        vmax = np.quantile(np.concatenate([v for v, _ in ref_pre]), rule["vol_quantile"])
        mmin = np.quantile(np.concatenate([m for _, m in ref_pre]), rule["move_quantile"])
        for s in symbols:
            t = fixed[s]
            m = (t["hold"] == hold) & (t["signal_s"] >= start) & (t["signal_s"] < end)
            m &= (t["vol1h"] <= vmax) & (t["lead_move60"] * t["way"] >= mmin)
            o = original[s]
            had = np.isin(t["signal_s"][m], o["signal_s"][o["hold"] == hold])
            net = t["pnl_bp"][m] - 2.0 * fees[s] - cfg["slip_bp"]
            kept.append(net[had])
            lost.append(net[~had])
        kept, lost = np.concatenate(kept), np.concatenate(lost)
        out["返しの待ち"][key]["合図ごと"] = {
            "残った合図の件数": int(kept.size),
            "残った合図の1件bp": float(kept.mean()),
            "捨てた合図の件数": int(lost.size),
            "捨てた合図の1件bp": float(lost.mean()),
        }
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print(json.dumps(out["口座の照合"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
