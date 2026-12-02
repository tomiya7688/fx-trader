# {
#   "責務": {"xlag_trades_run": "取引所間の価格差の合図ごとに、費用前の値幅と、合図の時点で分かる特徴量を、銘柄ごとの取引の表にする"},
#   "補足": [
#     "条件は config/xlag_trades.toml。閾値を低く(8bp)して多く拾い、絞るかはモデルが決める",
#     "特徴量は合図の秒までの値だけ。取引の表は手元にだけ保存する(実データから作った値なので公開しない)"
#   ]
# }
import argparse
import datetime as dt
import importlib.util
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import xlag

_spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("flow_xlag_run.py"))
_hist = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_hist)


# {
#   "責務": {"window_mean": "秒の列の、直近 width 秒の平均(NaNは無視。その秒までの値だけ)を返す"},
#   "引数": {"x": "秒の列(NaNあり)", "width": "秒数"},
#   "戻り値": ["各秒の直近の平均。有効な値が無ければNaN"]
# }
def window_mean(x: np.ndarray, width: int) -> np.ndarray:
    valid = np.isfinite(x)
    csum = np.concatenate([[0.0], np.cumsum(np.where(valid, x, 0.0))])
    ccnt = np.concatenate([[0], np.cumsum(valid)])
    idx = np.arange(x.size)
    lo = np.maximum(idx + 1 - width, 0)
    total = csum[idx + 1] - csum[lo]
    count = ccnt[idx + 1] - ccnt[lo]
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


# {
#   "責務": {"features": "合図の秒ごとの特徴量を作る(その秒までの値だけ)"},
#   "引数": {
#     "lead": "先行側の円の価格(秒)", "book": "追随側のBook", "dev": "偏差(bp)", "usd": "米ドル円(秒)",
#     "start": "格子の最初の秒"
#   },
#   "戻り値": ["特徴量の列の辞書(秒の格子と同じ長さ)"]
# }
def features(lead, book, dev, usd, start: int) -> dict:
    mid = book.mid
    logm = np.log(np.where(mid > 0, mid, np.nan))
    r = np.diff(logm, prepend=np.nan) * 1e4
    r = np.where(np.isfinite(r), r, 0.0)
    sq = r * r
    out = {}
    for width, name in ((600, "vol10m"), (3600, "vol1h")):
        out[name] = np.sqrt(window_mean(sq, width))
    spread = (book.buy_first - book.sell_first) / np.where(mid > 0, mid, np.nan) * 1e4
    out["spread60"] = window_mean(np.abs(spread), 60)
    seen = (np.isfinite(book.buy_first) | np.isfinite(book.sell_first)).astype(float)
    out["intensity60"] = window_mean(seen, 60)
    loglead = np.log(np.where(lead > 0, lead, np.nan))
    for width in (60,):
        out["lead_move60"] = (loglead - np.roll(loglead, width)) * 1e4
        out["follow_move60"] = (logm - np.roll(logm, width)) * 1e4
    usdlog = np.log(np.where(usd > 0, usd, np.nan))
    out["usd_move1h"] = (usdlog - np.roll(usdlog, 3600)) * 1e4
    out["abs_dev"] = np.abs(dev)
    sec = start + np.arange(mid.size)
    jst = (sec + 9 * 3600) % 86400
    out["hour_jst"] = (jst // 3600).astype(float)
    out["weekday"] = (((sec + 9 * 3600) // 86400 + 3) % 7).astype(float)
    return out


# {
#   "責務": {"main": "銘柄ごとに取引の表を作り、npzで保存する"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["保存先にnpzを書く"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--symbols", nargs="*", default=None)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    first, last = (dt.date.fromisoformat(cfg[k]) for k in ("start", "end"))
    months = _hist._months(first, last)
    usd_t, usd_c = _hist._usdjpy(
        args.db, cfg["usdjpy_source"], months[0][0], months[-1][1] + _hist.TAIL_S
    )
    args.out.mkdir(parents=True, exist_ok=True)
    wait, latency = cfg["max_wait_s"], cfg["latency_ms"]
    for item in cfg["symbols"]:
        name = item["name"]
        if args.symbols and name not in args.symbols:
            continue
        rows: dict[str, list] = {}
        for low, high in months:
            start = low - _hist.WARM_S
            count = high - low + _hist.WARM_S + _hist.TAIL_S
            trades = _hist._trades(args.data / "gmo" / item["follow"], start, count)
            if trades is None:
                continue
            lead, read = _hist._lead(args.data / "bn" / item["lead"], start, count)
            if read == 0:
                continue
            book = xlag.book(*trades, start, count)
            sides = xlag.by_side(trades, start, count)
            usd = xlag.usdjpy_by_second(usd_t, usd_c, start, count)
            lead = lead * usd
            for look in cfg["lookback_s"]:
                dev = xlag.deviation(lead, book.mid, look)
                feats = features(lead, book, dev, usd, start)
                for thr in cfg["threshold_bp"]:
                    index, way = xlag.signals(lead, book.mid, look, thr)
                    for hold in cfg["hold_s"]:
                        entry, pnl, sig = xlag.fills_ms_detail(
                            index, way, sides, start, count, hold, latency, wait, exclusive=False
                        )
                        when = entry + start
                        keep = (when >= low) & (when < high)
                        e, s = entry[keep], sig[keep]
                        direction = way[np.searchsorted(index, s)]
                        cols = {
                            "entry_s": when[keep],
                            "signal_s": s + start,
                            "way": direction,
                            "look": np.full(e.size, look),
                            "hold": np.full(e.size, hold),
                            "thr": np.full(e.size, thr),
                            "pnl_bp": pnl[keep],
                            "price": book.mid[e],
                            "dev_signed": dev[s],
                        }
                        for key, series in feats.items():
                            cols[key] = series[s]
                        for key, val in cols.items():
                            rows.setdefault(key, []).append(val)
            print(
                f"done {name} {dt.date(1970, 1, 1) + dt.timedelta(days=low // 86400)}", flush=True
            )
        if rows:
            np.savez(args.out / f"{name}.npz", **{k: np.concatenate(v) for k, v in rows.items()})
            print(f"saved {name} {sum(v.size for v in rows['pnl_bp'])}", flush=True)


if __name__ == "__main__":
    main()
