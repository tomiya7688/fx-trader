"""遅れに強い3規則の仮想取引(評価モード)と、局面別(荒さ・時間帯・曜日)の得意不得意の表を作る(発注はしない)。

- 入力: GMO暗号資産の1分足(データベース)、Binance先物のロング/ショート比のCSV(あれば)。
- 判断: 毎時、BTC・ETH・XRP・SOL。入りは判断の5分後(遅れ20分も別に出す)。費用は往復2bp。
- 前向き: config/disc3_forward.toml の forward_start 以後の判断だけを「前向き」として別に集計する。それ以前は「過去(再計算)」。
- 出力: results/discovery/disc3_forward.json(規則別の成績と局面別の表)、disc3_trades.csv(判断ごとの仮想取引)。
"""

import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.discovery import forward3 as f3
from fx_trader.discovery.panel import SYMBOLS, T0_MS, _agg

HOLD = {"disc_spike60": 12, "disc_bounce60": 12, "disc_crowd240": 48}
MAX_TRADE_AGE_H = 6
MAX_METRICS_AGE_H = 72


# {
#   "責務": {"load_gmo": "銘柄ごとにGMOの約定の1分足を5分の格子(終値・出来高)にする。気配の足は混ぜない"},
#   "引数": {"db": "データベースのパス", "end_ms": "格子の終わり"},
#   "戻り値": ["{銘柄: (終値, 出来高)}"]
# }
def load_gmo(db: Path, end_ms: int, symbols=SYMBOLS) -> dict:
    nbins = int((end_ms - T0_MS) // f3.BIN_MS)
    out = {}
    for s in symbols:
        with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as c:
            r = np.array(
                c.execute(
                    "select start_ms, cast(open as real), cast(high as real), cast(low as real),"
                    " cast(close as real), cast(coalesce(volume,'0') as real) from bars"
                    " where source='gmo_crypto' and symbol=? and timeframe='1m' and price_type='trade'"
                    " and start_ms<? order by start_ms",
                    (s, end_ms),
                ).fetchall(),
                dtype=float,
            )
        a = _agg(r[:, 0].astype(np.int64), r[:, 1], r[:, 2], r[:, 3], r[:, 4], [r[:, 5]], nbins)
        out[s] = (a["close"], np.where(a["n"] > 0, a["extras"][0], np.nan), a["n"])
    return out


# {
#   "責務": {"load_crowd": "Binance先物の全体のロング/ショート比(5分)を、1時間の平均にして返す"},
#   "引数": {"folder": "metricsの置き場", "symbol": "Binanceの銘柄"},
#   "戻り値": ["時間の開始(UTCミリ秒)と平均のSeries。無ければ空"]
# }
def load_crowd(folder: Path, symbol: str) -> pd.Series:
    files = sorted((folder / symbol).glob("*.csv"))
    if not files:
        return pd.Series(dtype=float)
    d = pd.concat(
        [pd.read_csv(f, usecols=["create_time", "count_long_short_ratio"]) for f in files]
    )
    t = pd.to_datetime(d["create_time"], utc=True)
    hourly = d.set_index(t)["count_long_short_ratio"].astype(float).resample("1h").mean()
    return pd.Series(
        hourly.to_numpy(),
        index=((hourly.index - pd.Timestamp(0, tz="UTC")) // pd.Timedelta("1ms")).to_numpy(),
    )


# {
#   "責務": {"crowd_at": "判断時点ごとに、直前に確定した1時間の値を返す(古い値は欠けにする)"},
#   "引数": {"hourly": "load_crowdの結果", "ts_ms": "判断時点"},
#   "戻り値": ["判断時点ごとの値(無ければNaN)"]
# }
def crowd_at(hourly: pd.Series, ts_ms: np.ndarray) -> np.ndarray:
    return f3.latest_closed(hourly, ts_ms)


# {
#   "責務": {"stale_inputs": "入力が止まっている銘柄を、理由の一覧にする。比率の日次ファイルは約1日遅れて公開されるので、長めに許す"},
#   "引数": {"seen": "銘柄ごとの最後の約定の足と最後の比率の時刻(UTCミリ秒、無ければNone)", "now_ms": "現在"},
#   "戻り値": ["理由の一覧(問題がなければ空)"]
# }
def stale_inputs(seen: dict, now_ms: int) -> list[str]:
    out = []
    for s, v in seen.items():
        for key, name, limit in (
            ("trade_ms", "約定の足", MAX_TRADE_AGE_H),
            ("metrics_ms", "ロング/ショート比", MAX_METRICS_AGE_H),
        ):
            if key not in v:
                continue
            if v[key] is None:
                out.append(f"{s}: {name}がありません")
            elif now_ms - v[key] > limit * f3.HOUR_MS:
                age = (now_ms - v[key]) / f3.HOUR_MS
                out.append(f"{s}: {name}が{age:.0f}時間前で止まっています(上限{limit}時間)")
    return out


# {
#   "責務": {"summarize": "仮想取引の費用後の損益(bp)から、件数・平均・的中・日でまとめたt値を返す"},
#   "引数": {"net": "費用後の損益", "day": "日の番号"},
#   "戻り値": ["指標の辞書"]
# }
def summarize(net: np.ndarray, day: np.ndarray) -> dict:
    if net.size == 0:
        return {"n": 0}
    sums = pd.Series(net).groupby(day).sum()
    t = (
        float(sums.mean() / (sums.std(ddof=1) / np.sqrt(len(sums))))
        if len(sums) > 2 and sums.std() > 0
        else None
    )
    return {
        "n": int(net.size),
        "平均bp": float(net.mean()),
        "的中": float((net > 0).mean()),
        "日のt": t,
    }


# {
#   "責務": {"write_outputs": "結果と取引表を保存する。入力が古い時は別名の結果だけを残す"},
#   "引数": {"path": "結果の場所", "t": "判断ごとの仮想取引", "out": "結果の辞書", "main_symbols": "発見の4銘柄か"},
#   "戻り値": []
# }
def write_outputs(path: Path, t: pd.DataFrame, out: dict, *, main_symbols: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(out, ensure_ascii=False, indent=1, default=float)
    if out["入力の不足"]:  # 古い入力の結果で、本体の結果と取引表を上書きしない
        path.with_suffix(".stale.json").write_text(body, encoding="utf-8")
        return
    if main_symbols:
        t[t["期間"] == "前向き"].to_csv(path.with_name("disc3_trades.csv"), index=False)
        t.to_csv(path.with_name("disc3_trades_all.csv"), index=False)  # 過去も含む(信頼の軸用)
    else:  # 他の銘柄の取引表は、本線を上書きせず、コミット対象外の置き場へ出す
        t.to_csv(Path("E:/program_files/soft/claude/tmp/disc3_oos_trades.csv"), index=False)
    path.write_text(body, encoding="utf-8")
    path.with_suffix(".stale.json").unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=None, help="data/binance_metrics/metrics")
    ap.add_argument("--config", type=Path, default=Path("config/disc3_forward.toml"))
    ap.add_argument("--out", type=Path, default=Path("results/discovery/disc3_forward.json"))
    ap.add_argument(
        "--symbols",
        default=",".join(SYMBOLS),
        help="銘柄(カンマ区切り)。発見に使わなかった銘柄での検証用。既定は発見の4銘柄",
    )
    args = ap.parse_args()
    syms = args.symbols.split(",")
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    fwd_ms = int(
        dt.datetime.fromisoformat(cfg["forward_start"]).replace(tzinfo=dt.UTC).timestamp() * 1000
    )
    end_ms = int(dt.datetime.now(dt.UTC).timestamp() * 1000) // f3.BIN_MS * f3.BIN_MS
    gmo = load_gmo(args.db, end_ms, syms)
    rows = []
    seen = {}
    for s in syms:
        close, vol, n = gmo[s]
        # 格子は最後の約定の足で切る(その先を前の値で埋めた収益を作らない)
        filled_bins = np.flatnonzero(n > 0)
        size = int(filled_bins[-1]) + 1 if filled_bins.size else 0
        close, vol, n = close[:size], vol[:size], n[:size]
        seen[s] = {"trade_ms": T0_MS + size * f3.BIN_MS if size else None}
        feat = f3.symbol_features(close, vol)
        nb = close.size
        idx = np.arange(f3.STEP * 100, nb - 100, f3.STEP)
        idx = idx[n[idx] > 0]
        ts = T0_MS + idx.astype(np.int64) * f3.BIN_MS + f3.BIN_MS
        sub = {k: v[idx] for k, v in feat.items() if k != "filled"}
        crowd = None
        if args.metrics is not None:
            hourly = load_crowd(args.metrics, f"{s}USDT")
            crowd = f3.trailing_z(crowd_at(hourly, ts)) if not hourly.empty else None
            seen[s]["metrics_ms"] = (
                int(hourly.dropna().index[-1]) + f3.HOUR_MS if not hourly.empty else None
            )
        pos = f3.positions(sub, crowd)
        strg = f3.strengths(sub, crowd)
        std_hi = f3.trailing_threshold(sub["std96"], 2 / 3)
        std_lo = f3.trailing_threshold(sub["std96"], 1 / 3)
        reg = np.where(
            sub["std96"] <= std_lo, "静か", np.where(sub["std96"] > std_hi, "荒れ", "中")
        )
        jst = ((ts // 3_600_000) + 9) % 24
        dow = ((ts // 86_400_000) + 4) % 7  # 0=月曜
        for rule, p in pos.items():
            for delay, tag in ((1, "5分"), (4, "20分")):
                y = f3.forward_return(feat["filled"], idx, HOLD[rule], delay)
                ok = (p != 0) & np.isfinite(y)
                net = p * y - f3.COST_BP
                for i in np.nonzero(ok)[0]:
                    rows.append(
                        (
                            int(ts[i]),
                            s,
                            rule,
                            tag,
                            int(p[i]),
                            float(net[i]),
                            str(reg[i]),
                            int(jst[i] // 6 * 6),
                            int(dow[i]),
                            float(strg[rule][i]),
                        )
                    )
    t = pd.DataFrame(
        rows,
        columns=["ts", "sym", "rule", "delay", "dir", "net", "荒さ", "JST時間帯", "曜日", "強さ"],
    )
    t["day"] = (t["ts"] + 2 * 3600 * 1000) // 86_400_000
    t["期間"] = np.where(t["ts"] >= fwd_ms, "前向き", "過去")
    out: dict = {
        "forward_start": cfg["forward_start"],
        "作成": dt.datetime.now(dt.UTC).isoformat(),
        "入力の確定": seen,
        "入力の不足": stale_inputs(seen, end_ms),
        "規則": {},
    }
    for (rule, delay), g in t.groupby(["rule", "delay"]):
        entry = {
            "全期間(過去)": summarize(
                g[g["期間"] == "過去"]["net"].to_numpy(), g[g["期間"] == "過去"]["day"].to_numpy()
            ),
            "前向き": summarize(
                g[g["期間"] == "前向き"]["net"].to_numpy(),
                g[g["期間"] == "前向き"]["day"].to_numpy(),
            ),
            "局面別(過去)": {},
        }
        past = g[g["期間"] == "過去"]
        for col in ("荒さ", "JST時間帯", "曜日", "sym"):
            entry["局面別(過去)"][col] = {
                str(k): summarize(v["net"].to_numpy(), v["day"].to_numpy())
                for k, v in past.groupby(col)
            }
        out["規則"][f"{rule}|{delay}"] = entry
        a, b = entry["全期間(過去)"], entry["前向き"]
        print(
            f"{rule} 遅れ{delay}: 過去 n={a.get('n')} 平均{a.get('平均bp', 0):+.1f}bp t={a.get('日のt')} | 前向き n={b.get('n')} 平均{b.get('平均bp', 0):+.1f}bp"
        )
    write_outputs(args.out, t, out, main_symbols=syms == list(SYMBOLS))
    for s, v in seen.items():
        print(
            s,
            " ".join(
                f"{k}={dt.datetime.fromtimestamp(x / 1000, dt.UTC):%m-%d %H:%M}"
                if x
                else f"{k}=なし"
                for k, x in v.items()
            ),
        )
    if out["入力の不足"]:
        for line in out["入力の不足"]:
            print("入力の不足:", line)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
