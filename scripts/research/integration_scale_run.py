# {
#   "責務": {"integration_scale_run": "実際には取れない仮定の流れを外した全体で、流れの変動をそろえる前後の統合を比べる"},
#   "補足": [
#     "外す流れと理由は _EXCLUDE にあります。残りの流れにも、後から見つけた規則や、約定の仮定が甘い板貼りが含まれます",
#     "対象日と方針は、手法の棚卸し(inventory_integrate.py)にそろえます。発注はしません"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import dsr, hac_tstat
from fx_trader.engine.retests import wilson_lower
from fx_trader.flows import capital
from fx_trader.integration.combiner import Policy, run_combiner, run_meta
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.risk_scale import scale_book
from fx_trader.integration.streams import Stream, build_book, load_streams

# 実際には取れない仮定の流れ。理由は docs/features/crypto-streams.md と new-methods.md
_EXCLUDE = {
    "ll25_lev_sp0": "レバレッジで売買差0の仮定",
    "ll25_lev_sp50": "売買差を半分だけ払う仮定",
    "ll25_lev_sp0_ext": "レバレッジで売買差0の仮定(SOL・DOGEを足した版)",
    "ll25_lev_sp50_ext": "売買差を半分だけ払う仮定(SOL・DOGEを足した版)",
    "ll25_spot_fee0": "現物で手数料0の仮定",
    "crypto_leadlag_multi_fee0": "現物の価格にレバレッジの手数料0を当てた無効な組み合わせ",
    "newB_basis": "最後の約定の価格の跳ね返りによる見かけ",
}
# 板貼りは約定の仮定が未確認なので、外した版も測ります
_MAKER = ("mm_streams", "mm_hedged_streams", "impA_mm_vt")
_METHODS = ("equal", "topk", "ebtopk", "select", "ewma", "hedge")


# {
#   "責務": {"_load": "期間内の流れを、ファイル名を前置して読む"},
#   "引数": {"folder": "流れのフォルダ", "first": "最初の日の番号", "last": "最後の日の番号"},
#   "戻り値": {"found": "ファイル名ごとのStreamの一覧"}
# }
def _load(folder: Path, first: int, last: int) -> dict[str, list[Stream]]:
    found = {}
    for path in sorted(folder.glob("*.csv*")):
        tag = path.name.split(".")[0]
        kept = []
        for s in load_streams(path):
            inside = (s.days >= first) & (s.days <= last)
            if inside.any():
                kept.append(
                    Stream(
                        f"{tag}|{s.name}",
                        s.group,
                        s.days[inside],
                        s.pnl_bp[inside],
                        s.trades[inside],
                    )
                )
        found[tag] = kept
    return found


# {
#   "責務": {"_stats": "元手の円の損益と落ち込み、日のシャープ、勝率(補足)を出す"},
#   "補足": ["建玉は元手と同じ(重みの合計は1以下)で、流れごとの倍率はそろえる時の上限までです。最小の注文数量は見ていません"],
#   "引数": {"day": "日の番号", "pnl": "日の損益", "active": "建てた日", "capital_jpy": "元手(円)"},
#   "戻り値": {"found": "成績の辞書"}
# }
def _stats(day: np.ndarray, pnl: np.ndarray, active: np.ndarray, capital_jpy: float) -> dict:
    days = day.size
    m = daily_metrics(pnl, active)
    if m["days"] == 0:
        return {"days": 0}
    won = int((pnl[active] > 0).sum())
    realized = np.where(active, pnl, 0.0)
    yen = capital.yen_summary(day, realized, capital_jpy, 1.0)
    spread = realized.std(ddof=1)
    return {
        "all_days_sharpe": float(realized.mean() / spread) if spread > 0 else 0.0,
        "t_hac": hac_tstat(realized)["t"],
        "skew": float(((realized - realized.mean()) ** 3).mean() / spread**3)
        if spread > 0
        else 0.0,
        "kurt": float(((realized - realized.mean()) ** 4).mean() / spread**4)
        if spread > 0
        else 3.0,
        "score_days": int(days),
        "total_jpy": yen["total_jpy"],
        "worst_day_jpy": yen["worst_day_jpy"],
        "max_drawdown_jpy": yen["max_drawdown_jpy"],
        "days": m["days"],
        "win": m["win_rate"],
        "low": m["win_low"],
        "sharpe": m["sharpe"],
        "mean_bp": m["mean_bp"],
        "worst_bp": m["worst_bp"],
        "all_days_win": won / days,
        "all_days_low": max(wilson_lower(won, days), 0.0),
    }


# {
#   "責務": {"main": "集合ごと、変動をそろえる前後ごとに、方式とメタ選びを測る"},
#   "処理": [
#     "実際に取れる仮定の流れだけの集合と、板貼りを外した集合を作る",
#     "採点の初日は暖機の後にそろえる",
#     "そのままの表と、過去だけで変動をそろえた表の両方に、同じ方式を当てる"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="流れの変動をそろえる前後の統合を比べます")
    parser.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2025, 12, 1))
    parser.add_argument("--score-after", type=int, default=60, help="採点を始めるまでの日数")
    parser.add_argument("--target-bp", type=float, default=50.0)
    parser.add_argument(
        "--cap", type=float, default=2.0, help="倍率の上限。暗号資産の2倍に合わせます"
    )
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--out", type=Path, default=Path("results/analysis/integration_scale.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    first = (args.start - dt.date(1970, 1, 1)).days
    last = (args.end - dt.date(1970, 1, 1)).days
    files = _load(args.streams_dir, first, last)
    sets = {
        "realistic": [s for tag, v in files.items() if tag not in _EXCLUDE for s in v],
        "realistic_no_maker": [
            s for tag, v in files.items() if tag not in _EXCLUDE and tag not in _MAKER for s in v
        ],
    }
    base = Policy(warmup_days=20, min_active=10, lookback_days=60, halflife_days=20.0)
    result = {
        "excluded": _EXCLUDE,
        "start": args.start.isoformat(),
        "end": args.end.isoformat(),
        "target_bp": args.target_bp,
        "cap": args.cap,
        "capital_jpy": args.capital,
        "sets": {},
    }
    for name, streams in sets.items():
        raw = build_book(streams)
        scaled = scale_book(raw, args.target_bp, lookback=60, min_active=10, cap=args.cap)
        cell = {"streams": len(streams)}
        for label, book in (("raw", raw), ("scaled", scaled)):
            scored = book.days >= first + args.score_after
            rows = {}
            for method in _METHODS:
                done = run_combiner(book, Policy(**{**base.__dict__, "method": method}))
                rows[method] = _stats(
                    book.days[scored], done.pnl[scored], done.active[scored], args.capital
                )
                print(f"{name} {label} {method} {rows[method]}", flush=True)
            meta, _ = run_meta(book, base, methods=_METHODS)
            rows["meta"] = _stats(
                book.days[scored], meta.pnl[scored], meta.active[scored], args.capital
            )
            print(f"{name} {label} meta {rows['meta']}", flush=True)
            cell[label] = rows
        result["sets"][name] = cell
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    # 試した全部の腕の中で一番良いものが、試した数を考えても正かを調べます
    arms = [
        (f"{name}/{label}/{method}", row)
        for name, cell in result["sets"].items()
        for label in ("raw", "scaled")
        for method, row in cell[label].items()
        if row["days"]
    ]
    sharpes = np.array([row["all_days_sharpe"] for _, row in arms])
    best, row = max(arms, key=lambda a: a[1]["all_days_sharpe"])
    result["best"] = {
        "arm": best,
        "trials": len(arms),
        "dsr": dsr(
            row["all_days_sharpe"],
            len(arms),
            float(sharpes.var(ddof=1)),
            row["score_days"],
            row["skew"],
            row["kurt"],
        ),
    }
    print("best", result["best"], flush=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
