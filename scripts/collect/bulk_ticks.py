# 約定データの一括収集: 日ごとに公開の約定を取り、1秒の集計にして保存する(再開できる)
# 保存先: data/ticks1s/{出所}_{銘柄}/{年-月}.npz (data/ は gitignore。データそのものはリポジトリに入れない)
# 出所: bn=Binance現物のaggTrades、bnf=Binance先物(um)のaggTrades、gmo=GMOコインの約定(現物か _JPY)
# 1秒ごとの列: t(秒), last(最後の価格), buy_qty, sell_qty, n(約定数)、gmoは 売買別の 最初/最後の価格 と数量
# 使い方: python bulk_ticks.py 開始日 終了日 出所 銘柄 [銘柄...]   例: python bulk_ticks.py 2025-01-01 2025-12-31 gmo BTC_JPY ETH_JPY
import datetime as dt
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("TICKS_ROOT", "data/ticks1s"))
UA = "fx-trader-research"


def fetch(url: str, path: Path) -> bool:
    if path.exists() and path.stat().st_size > 500:
        return True
    subprocess.run(["curl", "-s", "-m", "300", "-A", UA, "-o", str(path), url], check=False)
    return path.exists() and path.stat().st_size > 500


def agg_binance(raw: bytes, name: str) -> dict[str, np.ndarray]:
    df = pd.read_csv(io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read(name)), header=None)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():
        df = df.iloc[1:]
    t = df[5].astype(np.int64).values
    t = np.where(t > 10**14, t // 1000, t)  # マイクロ秒の日があるため、ミリ秒にそろえる
    sec = t // 1000
    price = df[1].astype(float).values
    qty = df[2].astype(float).values
    sell = df[6].astype(str).str.lower().isin(["true", "1"]).values  # 買い手がメイカー=売りが主導
    u, inv = np.unique(sec, return_inverse=True)
    last_idx = np.zeros(len(u), dtype=np.int64)
    last_idx[inv] = np.arange(len(inv))  # 同じ秒の最後
    return {
        "t": u.astype(np.int64),
        "last": price[last_idx],
        "buy_qty": np.bincount(inv, np.where(sell, 0.0, qty), minlength=len(u)),
        "sell_qty": np.bincount(inv, np.where(sell, qty, 0.0), minlength=len(u)),
        "n": np.bincount(inv, minlength=len(u)).astype(np.int32),
    }


def agg_gmo(path: Path) -> dict[str, np.ndarray]:
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["timestamp"]).dt.floor("ms").astype("datetime64[ms]").astype("int64")
    sec = (ts // 1000).values
    price = df["price"].astype(float).values
    size = df["size"].astype(float).values
    buy = df["side"].values == "BUY"
    u, inv = np.unique(sec, return_inverse=True)
    out = {"t": u.astype(np.int64)}
    for nm, m in (("buy", buy), ("sell", ~buy)):
        first = np.full(len(u), np.nan)
        last = np.full(len(u), np.nan)
        idx = np.where(m)[0]
        # 最初と最後の価格(時刻順に並んでいる前提。念のため時刻で整列済みとして扱う)
        order = idx[np.argsort(ts[idx], kind="stable")]
        first[inv[order[::-1]]] = price[order[::-1]]
        last[inv[order]] = price[order]
        out[f"{nm}_first"], out[f"{nm}_last"] = first, last
        out[f"{nm}_qty"] = np.bincount(inv[idx], size[idx], minlength=len(u))
        out[f"{nm}_n"] = np.bincount(inv[idx], minlength=len(u)).astype(np.int32)
    return out


def save_month(src: str, sym: str, month: str, days: dict[str, dict]) -> None:
    d = ROOT / f"{src}_{sym}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{month}.npz"
    old = {}
    if f.exists():
        z = np.load(f, allow_pickle=True)
        old = {k: z[k] for k in z.files}
    keys = set()
    for v in days.values():
        keys |= set(v)
    merged = {k: [] for k in keys}
    if old:
        for k in keys:
            if k in old:
                merged[k].append(old[k])
    for v in days.values():
        for k in keys:
            merged[k].append(v[k])
    cat = {k: np.concatenate(v) for k, v in merged.items() if v}
    order = np.argsort(cat["t"], kind="stable")
    np.savez_compressed(f, **{k: v[order] for k, v in cat.items()})


def main() -> None:
    start, end, src = (
        dt.date.fromisoformat(sys.argv[1]),
        dt.date.fromisoformat(sys.argv[2]),
        sys.argv[3],
    )
    syms = sys.argv[4:]
    work = Path(os.environ.get("TICKS_WORK", "/tmp/bulk_ticks_work"))
    work.mkdir(parents=True, exist_ok=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / f"manifest_{src}.jsonl"
    done = set()
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            r = json.loads(line)
            done.add((r["sym"], r["day"]))
    for sym in syms:
        month_days: dict[str, dict] = {}
        cur_month = None
        d = start
        while d <= end:
            month = f"{d:%Y-%m}"
            if cur_month and month != cur_month and month_days:
                save_month(src, sym, cur_month, month_days)
                month_days = {}
            cur_month = month
            key = (sym, str(d))
            if key not in done:
                try:
                    if src == "gmo":
                        p = work / f"g_{sym}_{d}.csv.gz"
                        ok = fetch(
                            f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz",
                            p,
                        )
                        res = agg_gmo(p) if ok else None
                        if p.exists():
                            p.unlink()
                    else:
                        base = "spot" if src == "bn" else "futures/um"
                        s = sym
                        p = work / f"b_{src}_{sym}_{d}.zip"
                        ok = fetch(
                            f"https://data.binance.vision/data/{base}/daily/aggTrades/{s}/{s}-aggTrades-{d}.zip",
                            p,
                        )
                        res = agg_binance(p.read_bytes(), f"{s}-aggTrades-{d}.csv") if ok else None
                        if p.exists():
                            p.unlink()
                    if res is not None and len(res["t"]):
                        month_days[str(d)] = res
                        with manifest.open("a") as f:
                            f.write(
                                json.dumps({"sym": sym, "day": str(d), "n": int(len(res["t"]))})
                                + "\n"
                            )
                        print(src, sym, d, len(res["t"]), flush=True)
                    else:
                        print(src, sym, d, "データなし", flush=True)
                except Exception as e:  # 1日の失敗で止めない
                    print(src, sym, d, "失敗", repr(e)[:120], flush=True)
            d += dt.timedelta(days=1)
        if month_days:
            save_month(src, sym, cur_month, month_days)


if __name__ == "__main__":
    main()
