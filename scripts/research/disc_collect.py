# 調査用の追加データの収集。1日(1か月)ずつ取って集計して捨てる。保存先: data/discovery/extra.sqlite3
# 取れたもの/取れなかったものは標準出力に残す(docs/features/discovery-log.md に転記)
import csv
import gzip
import io
import sqlite3
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import requests

DB = Path(__file__).resolve().parents[2] / "data" / "discovery" / "extra.sqlite3"
SYMS = ["BTCUSDT", "ETHUSDT", "XRPUSDT", "SOLUSDT"]
V = "https://data.binance.vision/data/futures/um"
sess = requests.Session()


def get(url, tries=3):
    for k in range(tries):
        try:
            r = sess.get(url, timeout=60)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            time.sleep(2 * (k + 1))
    return None


def init():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.executescript("""
    create table if not exists funding(sym text, ts_ms integer, rate real, primary key(sym,ts_ms));
    create table if not exists metrics_1h(sym text, ts_ms integer, oi real, oi_val real, top_cnt_ls real, top_pos_ls real, glob_ls real, taker_ls real, primary key(sym,ts_ms));
    create table if not exists premium_1h(sym text, ts_ms integer, o real, h real, l real, c real, primary key(sym,ts_ms));
    create table if not exists cm_daily(asset text, metric text, date text, v real, primary key(asset,metric,date));
    create table if not exists bc_daily(chart text, date text, v real, primary key(chart,date));
    create table if not exists bybit_1m(sym text, ts_ms integer, o real, h real, l real, c real, buy_q real, sell_q real, n integer, primary key(sym,ts_ms));
    create table if not exists done(k text primary key, status text);
    """)
    return c


def months(a, b):
    y, m = a
    while (y, m) <= b:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def csv_rows(blob, gz=False):
    if gz:
        txt = gzip.decompress(blob).decode()
    else:
        z = zipfile.ZipFile(io.BytesIO(blob))
        txt = z.read(z.namelist()[0]).decode()
    rd = csv.reader(io.StringIO(txt))
    rows = [r for r in rd if r]
    if rows and not rows[0][0].replace(".", "").isdigit():
        rows = rows[1:]
    return rows


def job_funding(c, s, y, m):
    k = f"funding:{s}:{y}-{m:02d}"
    b = get(f"{V}/monthly/fundingRate/{s}/{s}-fundingRate-{y}-{m:02d}.zip")
    if b is None:
        return k, "none", []
    rows = [(s[:-4], int(r[0]), float(r[2])) for r in csv_rows(b)]
    return k, "ok", rows


def job_premium(c, s, y, m):
    k = f"premium:{s}:{y}-{m:02d}"
    b = get(f"{V}/monthly/premiumIndexKlines/{s}/1h/{s}-1h-{y}-{m:02d}.zip")
    if b is None:
        return k, "none", []
    return k, "ok", [(s[:-4], int(r[0]), *map(float, r[1:5])) for r in csv_rows(b)]


def job_metrics(c, s, d):
    k = f"metrics:{s}:{d}"
    b = get(f"{V}/daily/metrics/{s}/{s}-metrics-{d}.zip")
    if b is None:
        return k, "none", []
    import datetime as dt

    agg = defaultdict(list)
    for r in csv_rows(b):
        t = dt.datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.UTC)
        h = int(t.timestamp() // 3600) * 3_600_000
        agg[h].append([float(x) if x not in ("", "nan") else np.nan for x in r[2:8]])
    out = [(s[:-4], h, *np.nanmean(np.array(v), axis=0).tolist()) for h, v in agg.items()]
    return k, "ok", out


def job_bybit(c, s, d):
    k = f"bybit:{s}:{d}"
    b = get(f"https://public.bybit.com/trading/{s}/{s}{d}.csv.gz")
    if b is None:
        return k, "none", []
    a = np.array(
        [
            (float(r[0]), 1.0 if r[2] == "Buy" else -1.0, float(r[3]), float(r[4]), float(r[9]))
            for r in csv_rows(b, gz=True)
        ]
    )
    mn = (a[:, 0] // 60).astype(np.int64)
    out = []
    for m in np.unique(mn):
        x = a[mn == m]
        buy = x[x[:, 1] > 0, 4].sum()
        out.append(
            (
                s[:-4],
                int(m) * 60_000,
                x[0, 3],
                x[:, 3].max(),
                x[:, 3].min(),
                x[-1, 3],
                buy,
                x[:, 4].sum() - buy,
                len(x),
            )
        )
    return k, "ok", out


INS = {
    "funding": "insert or ignore into funding values(?,?,?)",
    "premium": "insert or ignore into premium_1h values(?,?,?,?,?,?)",
    "metrics": "insert or ignore into metrics_1h values(?,?,?,?,?,?,?,?)",
    "bybit": "insert or ignore into bybit_1m values(?,?,?,?,?,?,?,?,?)",
}


def run(jobs, label):
    c = init()
    done = {r[0] for r in c.execute("select k from done")}
    todo = [j for j in jobs if j[0] not in done]
    n_ok = n_none = 0
    with ThreadPoolExecutor(3) as ex:
        futs = [ex.submit(f, None, *a) for (_, f, a) in todo]
        for fu in futs:
            k, st, rows = fu.result()
            if rows:
                c.executemany(INS[k.split(":")[0]], rows)
            c.execute("insert or replace into done values(?,?)", (k, st))
            c.commit()
            n_ok += st == "ok"
            n_none += st == "none"
    print(label, "ok", n_ok, "none", n_none, flush=True)


def daily_series():
    c = init()
    # CoinMetrics community: 取引所の流入出など
    mets = "FlowInExNtv,FlowOutExNtv,AdrActCnt,TxCnt"
    for a in ("btc", "eth"):
        r = sess.get(
            "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
            params={
                "assets": a,
                "metrics": mets,
                "frequency": "1d",
                "start_time": "2020-01-01",
                "page_size": 10000,
            },
            timeout=60,
        )
        print("coinmetrics", a, r.status_code, len(r.text))
        while r.status_code == 200:
            j = r.json()
            for row in j.get("data", []):
                for m in mets.split(","):
                    if row.get(m) not in (None, ""):
                        c.execute(
                            "insert or replace into cm_daily values(?,?,?,?)",
                            (a, m, row["time"][:10], float(row[m])),
                        )
            if not j.get("next_page_url"):
                break
            r = sess.get(j["next_page_url"], timeout=60)
    if "--cm-only" in sys.argv:
        c.commit()
        return
    for ch in (
        "n-transactions",
        "mempool-size",
        "hash-rate",
        "estimated-transaction-volume-usd",
        "avg-block-size",
        "transaction-fees-usd",
        "n-unique-addresses",
    ):
        r = sess.get(
            f"https://api.blockchain.info/charts/{ch}",
            params={"timespan": "all", "format": "json", "sampled": "false"},
            timeout=90,
        )
        print("blockchain.info", ch, r.status_code)
        if r.status_code == 200:
            for p in r.json()["values"]:
                c.execute(
                    "insert or replace into bc_daily values(?,?,?)",
                    (ch, time.strftime("%Y-%m-%d", time.gmtime(p["x"])), float(p["y"])),
                )
        time.sleep(1)
    c.commit()


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "monthly":
        jobs = []
        for s in SYMS:
            for y, m in months((2021, 4), (2026, 11)):
                jobs.append((f"funding:{s}:{y}-{m:02d}", job_funding, (s, y, m)))
                jobs.append((f"premium:{s}:{y}-{m:02d}", job_premium, (s, y, m)))
        run(jobs, "funding+premium")
    elif what == "metrics":
        jobs = []
        d = date(2021, 12, 1)
        while d <= date(2026, 11, 29):
            for s in SYMS:
                jobs.append((f"metrics:{s}:{d}", job_metrics, (s, str(d))))
            d += timedelta(days=1)
        run(jobs, "metrics")
    elif what == "bybit":
        jobs = []
        d = date(2026, 11, 1)
        while d <= date(2026, 11, 29):
            jobs.append((f"bybit:BTCUSDT:{d}", job_bybit, ("BTCUSDT", str(d))))
            d += timedelta(days=1)
        run(jobs, "bybit")
    elif what == "cm":
        sys.argv.append("--cm-only")
        daily_series()
    elif what == "daily":
        daily_series()
