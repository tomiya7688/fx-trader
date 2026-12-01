# 板貼り(マーケットメイク)の測定用に、GMO現物の約定(1件ずつ)とBinance現物の1秒足を、日ごとに取って小さいnpzにして保存する(再開できる)
# 保存先: data/mm/gmo/{銘柄}/{日}.npz (t_ms, price, size, side) と data/mm/bn/{銘柄}USDT/{日}.npz (t0, close)  ※ data/ は gitignore
# 使い方: python mm_ticks.py gmo|bn 開始日 終了日 銘柄 [銘柄...]   例: python mm_ticks.py gmo 2025-01-01 2025-11-30 BTC ETH XRP
# 日の区切り: GMOの日ファイルは日本時間6:00(UTC前日21:00)始まり。時刻はUTCとして扱い、連続した列のまま保存する。
import datetime as dt
import gzip
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("MM_ROOT", "data/mm"))
UA = "fx-trader-research"


# {
#   "責務": {"fetch": "URLを一時ファイルに取る。取れたらTrue"},
#   "引数": {"url": "取得先", "path": "保存先(一時)"},
#   "戻り値": "取得に成功しサイズが十分ならTrue"
# }
def fetch(url: str, path: Path) -> bool:
    subprocess.run(["curl", "-s", "-m", "300", "-A", UA, "-o", str(path), url], check=False)
    return path.exists() and path.stat().st_size > 300


# {
#   "責務": {"parse_gmo": "GMOの約定CSV(gz)を、時刻・価格・数量・向きの配列にする"},
#   "引数": {"raw": "gzのバイト列"},
#   "戻り値": "dict(t_ms: 整数ミリ秒, price, size, side: +1買い手主導/-1売り手主導)。時刻順"
# }
def parse_gmo(raw: bytes) -> dict:
    df = pd.read_csv(io.BytesIO(gzip.decompress(raw)))
    ts = pd.to_datetime(df["timestamp"]).astype("datetime64[ms]").astype("int64").values
    o = np.argsort(ts, kind="stable")
    return {
        "t_ms": ts[o],
        "price": df["price"].astype(float).values[o],
        "size": df["size"].astype(float).values[o],
        "side": np.where(df["side"].values[o] == "BUY", 1, -1).astype(np.int8),
    }


# {
#   "責務": {"parse_bn": "Binanceの1秒足(zip)から、終値の列と開始秒を取り出す"},
#   "引数": {"raw": "zipのバイト列", "name": "zip内のCSV名"},
#   "戻り値": "dict(t0: 開始のUTC秒, close: 1秒ごとの終値float32。欠けた秒は直前の値で埋める)"
# }
def parse_bn(raw: bytes, name: str) -> dict:
    df = pd.read_csv(
        io.BytesIO(zipfile.ZipFile(io.BytesIO(raw)).read(name)), header=None, usecols=[0, 4]
    )
    t = df[0].astype(np.int64).values
    t = np.where(t > 10**14, t // 1000, t) // 1000  # マイクロ秒の日はミリ秒に直してから秒へ
    c = df[4].astype(float).values
    t0 = int(t[0])
    n = int(t[-1] - t0 + 1)
    out = np.full(n, np.nan)
    out[t - t0] = c
    s = pd.Series(out).ffill().bfill().values
    return {"t0": np.int64(t0), "close": s.astype(np.float32)}


# {
#   "責務": {"main": "指定の期間・銘柄を日ごとに取り、保存する。保存済みの日は飛ばす"},
#   "副作用": {"保存": "data/mm/ 以下にnpzを書く", "標準出力": "進行を出す"}
# }
def main() -> None:
    src, start, end = (
        sys.argv[1],
        dt.date.fromisoformat(sys.argv[2]),
        dt.date.fromisoformat(sys.argv[3]),
    )
    work = Path(os.environ.get("MM_WORK", "/tmp/mm_work")) / src
    work.mkdir(parents=True, exist_ok=True)
    for sym in sys.argv[4:]:
        folder = ROOT / src / (sym if src == "gmo" else f"{sym}USDT")
        folder.mkdir(parents=True, exist_ok=True)
        d = start
        while d <= end:
            f = folder / f"{d}.npz"
            if not f.exists():
                p = work / f"{sym}_{d}.tmp"
                try:
                    if src == "gmo":
                        ok = fetch(
                            f"https://api.coin.z.com/data/trades/{sym}/{d:%Y/%m}/{d:%Y%m%d}_{sym}.csv.gz",
                            p,
                        )
                        res = parse_gmo(p.read_bytes()) if ok else None
                    else:
                        s = f"{sym}USDT"
                        ok = fetch(
                            f"https://data.binance.vision/data/spot/daily/klines/{s}/1s/{s}-1s-{d}.zip",
                            p,
                        )
                        res = parse_bn(p.read_bytes(), f"{s}-1s-{d}.csv") if ok else None
                    if res is not None:
                        np.savez_compressed(f, **res)
                        print(src, sym, d, flush=True)
                    else:
                        print(src, sym, d, "データなし", flush=True)
                except Exception as e:  # 1日の失敗で止めない
                    print(src, sym, d, "失敗", repr(e)[:120], flush=True)
                if p.exists():
                    p.unlink()
            d += dt.timedelta(days=1)


if __name__ == "__main__":
    main()
