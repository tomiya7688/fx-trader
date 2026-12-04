# ruff: noqa: E501
"""第2弾の新データ収集: Bybit(先物)・OKX(先物)・bitbank(国内)の約定を、1秒ごとの疎な配列に集計して保存する。

使い方: nice -n 10 .venv/bin/python scripts/collect/newc_ticks.py <bybit|okx|bitbank> [開始日 終了日]
出力: data/newC/<出所>_<銘柄>/<年-月>.npz (t=秒, first, last, buy_qty, sell_qty, n)。リポジトリには入れない。
UAは fx-trader-research。完了した月は飛ばす(再開できる)。
"""

from __future__ import annotations

import gzip
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "newC"
H = {"User-Agent": "fx-trader-research"}
SYMS = {
    "bybit": ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT"],
    "okx": ["BTC-USDT-SWAP", "ETH-USDT-SWAP"],
    "bitbank": ["btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy", "doge_jpy"],
}


# {
#   "責務": {"agg_sec": "約定の(時刻ms・価格・数量・向き)を、1秒ごとの最初・最後の価格と売買別数量・件数に集計する(約定のある秒だけ)"},
#   "引数": {"t_ms": "時刻ms", "price": "価格", "qty": "数量", "is_buy": "買い手主導ならTrue"},
#   "戻り値": {"d": "t,first,last,buy_qty,sell_qty,n の配列の辞書"}
# }
def agg_sec(t_ms, price, qty, is_buy) -> dict[str, np.ndarray]:
    t_ms = np.asarray(t_ms, dtype=np.int64)
    o = np.argsort(t_ms, kind="stable")
    t_ms, price, qty, is_buy = (
        t_ms[o],
        np.asarray(price)[o],
        np.asarray(qty)[o],
        np.asarray(is_buy)[o],
    )
    s = t_ms // 1000
    u, st, cnt = np.unique(s, return_index=True, return_counts=True)
    last_i = st + cnt - 1
    buy = np.add.reduceat(np.where(is_buy, qty, 0.0), st)
    sell = np.add.reduceat(np.where(is_buy, 0.0, qty), st)
    return {
        "t": u.astype(np.int64),
        "first": price[st].astype(np.float64),
        "last": price[last_i].astype(np.float64),
        "buy_qty": buy.astype(np.float64),
        "sell_qty": sell.astype(np.float64),
        "n": cnt.astype(np.int32),
    }


def get(url: str, tries: int = 4):
    for k in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=90)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        import time

        time.sleep(2 + 3 * k)
    return None


def day_bybit(sym: str, day: str):
    raw = get(f"https://public.bybit.com/trading/{sym}/{sym}{day}.csv.gz")
    if raw is None:
        return None
    df = pd.read_csv(
        io.BytesIO(gzip.decompress(raw)), usecols=["timestamp", "side", "size", "price"]
    )
    return agg_sec(
        df["timestamp"].to_numpy() * 1000, df["price"], df["size"], (df["side"] == "Buy").to_numpy()
    )


def day_okx(sym: str, day: str):
    raw = get(
        f"https://www.okx.com/cdn/okex/traderecords/trades/daily/{day.replace('-', '')}/{sym}-trades-{day}.zip"
    )
    if raw is None:
        return None
    z = zipfile.ZipFile(io.BytesIO(raw))
    df = pd.read_csv(z.open(z.namelist()[0]), usecols=["side", "price", "size", "created_time"])
    return agg_sec(
        df["created_time"].to_numpy(), df["price"], df["size"], (df["side"] == "buy").to_numpy()
    )


def day_bitbank(sym: str, day: str):
    raw = get(f"https://public.bitbank.cc/{sym}/transactions/{day.replace('-', '')}")
    if raw is None:
        return None
    import json

    j = json.loads(raw)
    if j.get("success") != 1:
        return None
    tr = j["data"]["transactions"]
    if not tr:
        return None
    return agg_sec(
        [x["executed_at"] for x in tr],
        [float(x["price"]) for x in tr],
        [float(x["amount"]) for x in tr],
        [x["side"] == "buy" for x in tr],
    )


FN = {"bybit": day_bybit, "okx": day_okx, "bitbank": day_bitbank}


def main() -> None:
    src = sys.argv[1]
    d0 = sys.argv[2] if len(sys.argv) > 2 else "2025-01-01"
    d1 = sys.argv[3] if len(sys.argv) > 3 else "2026-11-30"
    days = pd.date_range(d0, d1).strftime("%Y-%m-%d").tolist()
    months = sorted({d[:7] for d in days})
    only = sys.argv[4] if len(sys.argv) > 4 else None
    for sym in SYMS[src]:
        if only and sym != only:
            continue
        for mo in months:
            path = OUT / f"{src}_{sym}" / f"{mo}.npz"
            if path.exists():
                continue
            ds = [d for d in days if d.startswith(mo)]
            with ThreadPoolExecutor(4) as ex:
                res = list(ex.map(lambda d: FN[src](sym, d), ds))
            parts = [r for r in res if r is not None]
            if not parts:
                print(src, sym, mo, "no data", flush=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path, **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            )
            print(src, sym, mo, f"{len(parts)}/{len(ds)}days", flush=True)


if __name__ == "__main__":
    main()
