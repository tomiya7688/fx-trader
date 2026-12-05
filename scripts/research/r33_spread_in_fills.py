# {
#   "責務": {"r33_spread_in_fills": "先行遅行の取引表が使う公開約定の価格に、GMOの気配の幅が入っているかを測る"},
#   "補足": [
#     "固定値は config/r33_spread_in_fills.toml(結果を見る前にコミット)",
#     "約定の直前の気配は、取引所の時刻が約定より厳密に前の、記録した最良の気配です",
#     "設計と結果: docs/reports/r33-spread-in-fills.md"
#   ]
# }
import argparse
import json
import sqlite3
import tomllib
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np

from fx_trader.http import RateLimiter
from fx_trader.sources import gmo_trades

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"match_quotes": "約定ごとに、直前(厳密に前)で古すぎない気配の番号を返す"},
#   "引数": {"trade_ms": "約定の時刻", "top_ms": "気配の時刻(昇順)", "max_age_ms": "古さの上限"},
#   "処理": ["二分探索で厳密に前の最後の気配を選び、古すぎれば-1にする"],
#   "戻り値": {"index": "気配の番号。無ければ-1"}
# }
def match_quotes(trade_ms: np.ndarray, top_ms: np.ndarray, max_age_ms: int) -> np.ndarray:
    trade_ms = np.asarray(trade_ms, dtype=np.int64)
    top_ms = np.asarray(top_ms, dtype=np.int64)
    if not len(top_ms):
        return np.full(len(trade_ms), -1)
    index = np.searchsorted(top_ms, trade_ms, side="left") - 1
    fresh = (index >= 0) & (trade_ms - top_ms[np.maximum(index, 0)] <= max_age_ms)
    return np.where(fresh, index, -1)


# {
#   "責務": {"half_spreads": "約定ごとの、効いた半値幅と気配の半値幅をbpで返す"},
#   "引数": {"buy": "成立させた側が買いか", "price": "約定価格", "bid": "買値", "ask": "売値"},
#   "処理": ["効いた半値幅は、中値より不利な向きを正にした約定価格と中値の差", "気配の半値幅は(売値-買値)の半分"],
#   "戻り値": ["効いた半値幅(bp)", "気配の半値幅(bp)"]
# }
def half_spreads(
    buy: np.ndarray, price: np.ndarray, bid: np.ndarray, ask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mid = (bid + ask) / 2
    sign = np.where(buy, 1.0, -1.0)
    return sign * (price - mid) / mid * 1e4, (ask - bid) / 2 / mid * 1e4


# {
#   "責務": {"summarize": "1銘柄の合否と代表値を返す"},
#   "引数": {
#     "eff": "効いた半値幅(bp)", "half": "気配の半値幅(bp)", "min_matched": "判定に要る件数",
#     "min_ratio": "半値幅の比の下限", "min_adverse": "中値より不利な約定の割合の下限"
#   },
#   "処理": ["合計の比と不利な側の割合を出し、件数が足りる時だけ判定する"],
#   "戻り値": {"summary": "件数、比、割合、中央値、往復の平均、判定"}
# }
def summarize(
    eff: np.ndarray, half: np.ndarray, min_matched: int, min_ratio: float, min_adverse: float
) -> dict:
    n = len(eff)
    judged = n >= min_matched and float(np.sum(half)) > 0
    ratio = float(np.sum(eff) / np.sum(half)) if n and np.sum(half) > 0 else None
    share = float(np.mean(eff > 0)) if n else None
    return {
        "n": n,
        "judged": bool(judged),
        "ratio": ratio,
        "adverse_share": share,
        "median_effective_half_bp": float(np.median(eff)) if n else None,
        "median_quoted_half_bp": float(np.median(half)) if n else None,
        "mean_round_trip_effective_bp": float(2 * np.mean(eff)) if n else None,
        "embedded": bool(judged and ratio >= min_ratio and share >= min_adverse),
    }


# {
#   "責務": {"verdict": "銘柄ごとの判定を1つの総合にまとめる"},
#   "引数": {"by_symbol": "銘柄→summarize の結果"},
#   "処理": ["判定できた銘柄が1つ以上あり、すべて合格なら入っている"],
#   "戻り値": {"text": "入っている か 確かめられない"}
# }
def verdict(by_symbol: dict) -> str:
    judged = [s for s in by_symbol.values() if s["judged"]]
    return "入っている" if judged and all(s["embedded"] for s in judged) else "確かめられない"


# {
#   "責務": {"overall": "データがそろった時だけ総合の判定を返す"},
#   "引数": {"by_symbol": "銘柄→summarize の結果", "clock_ok": "時計の検査", "missing": "無かった日"},
#   "処理": ["時計が合わないか、公開ファイルの無い日があれば無効、そろっていれば verdict"],
#   "戻り値": {"text": "入っている か 確かめられない か 無効"}
# }
def overall(by_symbol: dict, clock_ok: bool, missing: list[str]) -> str:
    return verdict(by_symbol) if clock_ok and not missing else "無効"


# {
#   "責務": {"clock_offsets": "同じ価格と数量の約定の組から、記録と公開ファイルの時刻の差を集める"},
#   "引数": {
#     "public": "(時刻ミリ秒, 価格, 数量)の列", "live": "同じ形の記録の列", "window_ms": "組にする時刻の幅"
#   },
#   "処理": ["公開の約定ごとに、価格と数量が同じで時刻が最も近い記録を選ぶ"],
#   "戻り値": {"offsets": "記録の時刻-公開の時刻(ミリ秒)の列"}
# }
def clock_offsets(public: list, live: list, window_ms: int) -> list[int]:
    times: dict[tuple[float, float], list[int]] = {}
    for ms, price, size in live:
        times.setdefault((price, size), []).append(ms)
    offsets = []
    for ms, price, size in public:
        found = times.get((price, size))
        if not found:
            continue
        nearest = min(found, key=lambda t: abs(t - ms))
        if abs(nearest - ms) <= window_ms:
            offsets.append(int(nearest - ms))
    return offsets


# {
#   "責務": {"load_public": "固定した日の公開約定をまとめて読む(無ければ取得して保存する)"},
#   "引数": {"symbol": "銘柄", "days": "日の文字列", "cache": "保存先", "limiter": "呼び出し間隔"},
#   "処理": ["日ごとに読み、無い日は飛ばして日を記録する"],
#   "戻り値": ["時刻ミリ秒", "価格", "数量", "買いか", "無かった日"]
# }
def load_public(symbol: str, days: list[str], cache: Path, limiter: RateLimiter):
    parts, missing = [], []
    for text in days:
        trades = gmo_trades.fetch_day(symbol, date.fromisoformat(text), limiter, cache_dir=cache)
        if trades is None:
            missing.append(text)
            continue
        parts.append(trades)
    empty = np.zeros(0)
    seconds = np.concatenate([t.t_s for t in parts] or [empty])
    price = np.concatenate([t.price for t in parts] or [empty])
    size = np.concatenate([t.size for t in parts] or [empty])
    buy = np.concatenate([t.buy for t in parts] or [empty.astype(bool)])
    order = np.argsort(seconds, kind="stable")
    ms = np.rint(seconds[order] * 1000).astype(np.int64)
    return ms, price[order], size[order], buy[order].astype(bool), missing


# {
#   "責務": {"measure_symbol": "1銘柄の突き合わせと合否を出す"},
#   "引数": {"link": "先行遅行の記録への接続", "symbol": "銘柄", "public": "load_public の結果", "cfg": "固定値"},
#   "処理": [
#     "気配と記録の約定を取引所の時刻の順に読む",
#     "気配の記録の期間内の公開約定に、直前の気配を当てる",
#     "固定の古さと感度の古さで要約し、時計の差を集める"
#   ],
#   "戻り値": {"result": "要約、感度、件数、時計の差"}
# }
def measure_symbol(link: sqlite3.Connection, symbol: str, public: tuple, cfg: dict) -> dict:
    ms, price, size, buy, missing = public
    tops = np.array(
        link.execute(
            "SELECT exch_ms, bid, ask FROM tops WHERE symbol=? ORDER BY exch_ms, recv_ms", (symbol,)
        ).fetchall(),
        dtype=np.float64,
    ).reshape(-1, 3)
    top_ms = tops[:, 0].astype(np.int64)
    if len(top_ms):
        inside = (ms > top_ms[0]) & (ms <= top_ms[-1])
    else:
        inside = np.zeros(len(ms), dtype=bool)
    ms, price, size, buy = ms[inside], price[inside], size[inside], buy[inside]
    ages = {}
    for age in [cfg["max_age_ms"], *cfg["sensitivity_age_ms"]]:
        index = match_quotes(ms, top_ms, age)
        hit = index >= 0
        eff, half = half_spreads(buy[hit], price[hit], tops[index[hit], 1], tops[index[hit], 2])
        ages[str(age)] = summarize(
            eff, half, cfg["min_matched"], cfg["min_ratio"], cfg["min_adverse_share"]
        )
    live = []
    if len(ms):
        live = sorted(
            set(
                link.execute(
                    "SELECT exch_ms, price, size FROM fills WHERE symbol=? AND recv_ms BETWEEN ? AND ?",
                    (symbol, int(ms[0]) - 60_000, int(ms[-1]) + 60_000),
                ).fetchall()
            )
        )
    pairs = list(zip(ms.tolist(), price.tolist(), size.tolist(), strict=True))
    offsets = clock_offsets(pairs, live, cfg["clock_window_ms"])
    return {
        "public_trades": int(len(ms)),
        "missing_days": missing,
        "main": ages[str(cfg["max_age_ms"])],
        "by_age": ages,
        "clock_pairs": len(offsets),
        "clock_median_ms": float(np.median(offsets)) if offsets else None,
    }


# {
#   "責務": {"main": "全銘柄を測り、時計の検査と総合の判定を保存する"},
#   "引数": [],
#   "処理": ["固定値を読む", "銘柄ごとに測る", "時計の差が上限を超えるか日が欠ければ無効にする", "JSONへ保存する"],
#   "戻り値": {"code": "測定が有効なら0、無効なら1"},
#   "副作用": {"ネットワーク": "未保存の日の公開約定の取得", "ファイル": "結果のJSONと約定の保存"}
# }
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=Path("data/leadlag.sqlite3"))
    parser.add_argument("--cache", type=Path, default=Path("data/gmo_trades"))
    parser.add_argument("--config", type=Path, default=ROOT / "config/r33_spread_in_fills.toml")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/r33_spread_in_fills.json"
    )
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    limiter = RateLimiter(gmo_trades.MIN_DELAY_S)
    symbols = {}
    uri = f"file:{args.records.resolve().as_posix()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as link:
        for symbol in cfg["symbols"]:
            public = load_public(symbol, cfg["days"], args.cache, limiter)
            symbols[symbol] = measure_symbol(link, symbol, public, cfg)
            s = symbols[symbol]["main"]
            print(symbol, symbols[symbol]["public_trades"], s, symbols[symbol]["clock_median_ms"])
    medians = [s["clock_median_ms"] for s in symbols.values() if s["clock_median_ms"] is not None]
    clock_ok = bool(medians) and max(abs(m) for m in medians) <= cfg["max_clock_offset_ms"]
    missing = sorted({day for s in symbols.values() for day in s["missing_days"]})
    result = overall({k: v["main"] for k, v in symbols.items()}, clock_ok, missing)
    out = {
        "config": cfg,
        "clock_ok": clock_ok,
        "verdict": result,
        "symbols": symbols,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("時計", clock_ok, "無い日", missing, "総合", result)
    return 1 if result == "無効" else 0


if __name__ == "__main__":
    raise SystemExit(main())
