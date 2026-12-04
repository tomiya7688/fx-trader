# ruff: noqa: E501
"""第2弾の新データ収集(小さい系列): Deribit(DVOL・資金調達・価格)、Binance先物(プレミアム指数・マーク価格・資金調達)、
Coinbase・Bitstamp(時間足)、DefiLlama(ステーブル価格・供給・TVL・DEX出来高)、米財務省・ECB(金利・為替)を data/newC/small/ に保存する。

使い方: nice -n 10 .venv/bin/python scripts/collect/newc_small.py [deribit binance coinbase bitstamp llama macro okx]
UAは fx-trader-research。取れない所は理由を表示して次へ進む。
"""

from __future__ import annotations

import io
import json
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "newC" / "small"
H = {"User-Agent": "fx-trader-research"}
MS = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)  # noqa: E731


def jget(url: str, tries: int = 4):
    for k in range(tries):
        try:
            r = requests.get(url, headers=H, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code in (403, 404, 451):
                print("  拒否/無し", r.status_code, url[:100], flush=True)
                return None
        except requests.RequestException as e:
            print("  ERR", str(e)[:80], flush=True)
        time.sleep(2 + 3 * k)
    return None


def save(df: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv.gz", index=False)
    print("保存", name, len(df), flush=True)


def deribit() -> None:
    for cur in ("BTC", "ETH"):
        rows, end = [], MS("2026-12-01")
        while True:
            r = jget(
                f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={cur}&start_timestamp={MS('2021-03-01')}&end_timestamp={end}&resolution=3600"
            )
            if r is None:
                break
            res = r.json()["result"]
            rows += res["data"]
            if not res.get("continuation") or len(res["data"]) == 0:
                break
            end = res["continuation"]
        if rows:
            df = (
                pd.DataFrame(rows, columns=["ts_ms", "o", "h", "l", "c"])
                .drop_duplicates("ts_ms")
                .sort_values("ts_ms")
            )
            save(df, f"deribit_dvol_{cur}_1h")
        # 永久先物の資金調達(1時間ごとの記録)
        rows, start = [], MS("2022-06-01")
        while start < MS("2026-12-01"):
            r = jget(
                f"https://www.deribit.com/api/v2/public/get_funding_rate_history?instrument_name={cur}-PERPETUAL&start_timestamp={start}&end_timestamp={start + 30 * 86400000}"
            )
            if r is None:
                break
            rows += r.json()["result"]
            start += 30 * 86400000
        if rows:
            df = pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp")
            save(df, f"deribit_funding_{cur}")
        # 永久先物の時間足(価格・出来高)
        rows, start = [], MS("2022-06-01")
        while start < MS("2026-12-01"):
            r = jget(
                f"https://www.deribit.com/api/v2/public/get_tradingview_chart_data?instrument_name={cur}-PERPETUAL&start_timestamp={start}&end_timestamp={start + 40 * 86400000}&resolution=60"
            )
            if r is None:
                break
            x = r.json()["result"]
            rows += list(zip(x["ticks"], x["open"], x["high"], x["low"], x["close"], x["volume"]))
            start += 40 * 86400000
        if rows:
            save(
                pd.DataFrame(rows, columns=["ts_ms", "o", "h", "l", "c", "vol"])
                .drop_duplicates("ts_ms")
                .sort_values("ts_ms"),
                f"deribit_perp_{cur}_1h",
            )


def binance() -> None:
    months = pd.period_range("2022-06", "2026-11", freq="M").strftime("%Y-%m")
    for sym in ("BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT", "DOGEUSDT"):
        for kind, path in (
            ("premium", "premiumIndexKlines/{s}/1h/{s}-1h-{m}"),
            ("mark", "markPriceKlines/{s}/1h/{s}-1h-{m}"),
            ("funding", "fundingRate/{s}/{s}-fundingRate-{m}"),
        ):
            parts = []
            for m in months:
                r = jget(
                    "https://data.binance.vision/data/futures/um/monthly/"
                    + path.format(s=sym, m=m)
                    + ".zip",
                    tries=2,
                )
                if r is None:
                    continue
                z = zipfile.ZipFile(io.BytesIO(r.content))
                df = pd.read_csv(z.open(z.namelist()[0]))
                if df.columns[0] not in ("open_time", "calc_time"):
                    df = pd.read_csv(z.open(z.namelist()[0]), header=None)
                parts.append(df)
            if parts:
                save(pd.concat(parts), f"binance_{kind}_{sym}")


def coinbase() -> None:
    for prod in ("BTC-USD", "ETH-USD"):
        rows, t = [], pd.Timestamp("2022-06-01", tz="UTC")
        while t < pd.Timestamp("2026-12-01", tz="UTC"):
            e = t + pd.Timedelta(hours=290)
            r = jget(
                f"https://api.exchange.coinbase.com/products/{prod}/candles?granularity=3600&start={t.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={e.strftime('%Y-%m-%dT%H:%M:%SZ')}"
            )
            if r is None:
                break
            rows += r.json()
            t = e
            time.sleep(0.2)
        if rows:
            save(
                pd.DataFrame(rows, columns=["ts", "low", "high", "open", "close", "vol"])
                .drop_duplicates("ts")
                .sort_values("ts"),
                f"coinbase_{prod}_1h",
            )


def bitstamp() -> None:
    for pair in ("btcusd", "ethusd", "xrpusd"):
        rows, t = [], int(MS("2022-06-01") / 1000)
        while t < MS("2026-12-01") / 1000:
            r = jget(f"https://www.bitstamp.net/api/v2/ohlc/{pair}/?step=3600&limit=1000&start={t}")
            if r is None:
                break
            o = r.json()["data"]["ohlc"]
            if not o:
                break
            rows += o
            t = int(o[-1]["timestamp"]) + 3600
            time.sleep(0.3)
        if rows:
            save(pd.DataFrame(rows).drop_duplicates("timestamp"), f"bitstamp_{pair}_1h")


def llama() -> None:
    for name, cg in (("USDT", "tether"), ("USDC", "usd-coin"), ("DAI", "dai")):
        rows, s = [], int(MS("2022-06-01") / 1000)
        while s < MS("2026-12-01") / 1000:
            r = jget(f"https://coins.llama.fi/chart/coingecko:{cg}?start={s}&span=500&period=1d")
            if r is None:
                break
            p = r.json()["coins"][f"coingecko:{cg}"]["prices"]
            rows += p
            s += 500 * 86400
        if rows:
            save(pd.DataFrame(rows).drop_duplicates("timestamp"), f"llama_price_{name}")
    for sid, name in ((1, "USDT"), (2, "USDC")):
        r = jget(f"https://stablecoins.llama.fi/stablecoincharts/all?stablecoin={sid}")
        if r is not None:
            df = pd.DataFrame(
                [
                    {"date": x["date"], "circ": x["totalCirculatingUSD"].get("peggedUSD")}
                    for x in r.json()
                ]
            )
            save(df, f"llama_supply_{name}")
    r = jget("https://api.llama.fi/v2/historicalChainTvl")
    if r is not None:
        save(pd.DataFrame(r.json()), "llama_tvl_all")
    r = jget(
        "https://api.llama.fi/overview/dexs?excludeTotalDataChart=false&excludeTotalDataChartBreakdown=true"
    )
    if r is not None:
        save(
            pd.DataFrame(r.json()["totalDataChart"], columns=["date", "dex_volume"]),
            "llama_dex_volume",
        )


def macro() -> None:
    parts = []
    for y in range(2022, 2027):
        r = jget(
            f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv"
        )
        if r is not None:
            parts.append(pd.read_csv(io.StringIO(r.text)))
    if parts:
        save(pd.concat(parts), "ust_yield_curve")
    for cur in ("USD", "JPY", "GBP"):
        r = jget(
            f"https://data-api.ecb.europa.eu/service/data/EXR/D.{cur}.EUR.SP00.A?startPeriod=2022-01-01&format=csvdata"
        )
        if r is not None:
            df = pd.read_csv(io.StringIO(r.text))[["TIME_PERIOD", "OBS_VALUE"]]
            save(df, f"ecb_eur{cur.lower()}")
    r = jget(
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance?page[size]=10000&sort=-record_date&filter=record_date:gte:2022-01-01"
    )
    if r is not None:
        save(pd.DataFrame(r.json()["data"]), "ust_tga_balance")


def okx() -> None:
    r = jget(
        "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy=BTC&period=1D"
    )
    if r is not None:
        save(pd.DataFrame(r.json()["data"], columns=["ts_ms", "oi", "vol"]), "okx_oi_vol_BTC_1d")
    for sym in ("BTC-USDT-SWAP", "ETH-USDT-SWAP"):
        rows, after = [], ""
        for _ in range(60):
            r = jget(
                f"https://www.okx.com/api/v5/public/funding-rate-history?instId={sym}&limit=100{after}"
            )
            if r is None or not r.json()["data"]:
                break
            d = r.json()["data"]
            rows += d
            after = f"&after={d[-1]['fundingTime']}"
        if rows:
            save(pd.DataFrame(rows), f"okx_funding_{sym}")


FN = {
    "deribit": deribit,
    "binance": binance,
    "coinbase": coinbase,
    "bitstamp": bitstamp,
    "llama": llama,
    "macro": macro,
    "okx": okx,
}

if __name__ == "__main__":
    for k in sys.argv[1:] or FN:
        print("==", k, flush=True)
        try:
            FN[k]()
        except Exception as e:  # noqa: BLE001
            print("失敗", k, repr(e)[:200], flush=True)
