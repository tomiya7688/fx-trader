"""このPCから取引所の公開APIまでの往復の時間を測る(読み取りだけ。注文は出さない)。

先行遅行の取引が仮定している遅れ(約500ミリ秒)の根拠を、実測で置き換えるための道具。
各ホストへ、接続を使い回して一定間隔で公開の価格を取り、往復の時間の分位を出す。
"""

import argparse
import http.client
import json
import ssl
import statistics
import time
from pathlib import Path

# 測る先: (名前, ホスト, パス)。どれも認証の要らない公開の読み取り
TARGETS = [
    ("GMO(暗号資産)", "api.coin.z.com", "/public/v1/ticker?symbol=BTC_JPY"),
    ("GMO(FX)", "forex-api.coin.z.com", "/public/v1/ticker"),
    ("Binance", "api.binance.com", "/api/v3/ticker/price?symbol=BTCUSDT"),
]


# {
#   "責務": {"probe": "1つのホストへ、接続を使い回して往復の時間(ミリ秒)を複数回測る"},
#   "処理": ["最初の接続(TLS込み)の時間を別に記録する", "同じ接続で間隔を空けて繰り返し取得し、往復の時間を記録する"],
#   "引数": {"host": "ホスト名", "path": "パス", "n": "回数", "gap_s": "間隔(秒)"},
#   "戻り値": ["接続の時間と、往復の時間の一覧を持つ辞書"],
#   "エラー": ["通信に失敗した回は記録せず、失敗数に数える"]
# }
def probe(host: str, path: str, n: int, gap_s: float) -> dict:
    ctx = ssl.create_default_context()
    t0 = time.perf_counter()
    conn = http.client.HTTPSConnection(host, timeout=10, context=ctx)
    conn.connect()
    connect_ms = (time.perf_counter() - t0) * 1000
    rtts: list[float] = []
    fails = 0
    for _ in range(n):
        t1 = time.perf_counter()
        try:
            conn.request("GET", path, headers={"User-Agent": "latency-probe"})
            resp = conn.getresponse()
            resp.read()
            if resp.status == 200:
                rtts.append((time.perf_counter() - t1) * 1000)
            else:
                fails += 1
        except OSError:
            fails += 1
            conn = http.client.HTTPSConnection(host, timeout=10, context=ctx)
        time.sleep(gap_s)
    return {"connect_ms": connect_ms, "rtt_ms": rtts, "fails": fails}


# {
#   "責務": {"main": "全ての先を測り、中央値・95%点・最大を表にして保存する"},
#   "処理": ["先ごとにprobeを呼ぶ", "分位を出して表示し、JSONへ保存する"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["公開APIへ読み取りの要求を送る(1先あたり既定40回、1秒間隔)", "結果のJSONを書く"]
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("results/flows/latency_probe.json"))
    args = ap.parse_args()
    out = {}
    for name, host, path in TARGETS:
        r = probe(host, path, args.n, args.gap)
        x = sorted(r["rtt_ms"])
        if not x:
            print(f"{name}: 全て失敗({r['fails']}回)")
            continue
        q = lambda p: x[min(len(x) - 1, int(p * len(x)))]  # noqa: E731
        out[name] = {
            "connect_ms": r["connect_ms"],
            "median_ms": statistics.median(x),
            "p95_ms": q(0.95),
            "max_ms": x[-1],
            "n": len(x),
            "fails": r["fails"],
        }
        print(
            f"{name}: 接続{r['connect_ms']:.0f}ms 往復 中央{out[name]['median_ms']:.0f} "
            f"95%点{out[name]['p95_ms']:.0f} 最大{x[-1]:.0f}ms (n={len(x)} 失敗{r['fails']})"
        )
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
