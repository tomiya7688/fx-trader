"""GMOコインの「約定しない指値の発注→取消」の往復時間を測る道具(費用0。実行は利用者)。

- 目的: 先行遅行などが仮定している実際の注文の遅れ(約500ミリ秒)を、実測で置き換える。
- 安全: 既定は計画の表示だけ(--executeを付けない限り、署名も通信もしない)。
  注文は、約定しない価格(現在の買い気配の半分)の買い指値を、板に載るだけの条件(SOK=ポストオンリー)で出し、すぐ取り消す。
  1回の注文は最小単位(XRP 10枚、約3千円相当)で、同時に1件だけ。取り消せなかった注文があれば、そこで止めて注文番号を表示する。
- 鍵: 環境変数 GMO_API_KEY と GMO_API_SECRET から読む。このスクリプトとClaudeは、鍵を保存・表示・送信しない。
  取引権限のある鍵が要る(最小の権限で作り、測定後は無効にする)。手順は docs/features/order-latency.md。
- 出力: results/ops/order_latency.json(各回の往復時間と分位。鍵・注文番号は含まない)。
  取消に失敗した時だけ、利用者が取引所の画面で取り消せるよう、注文番号を画面(標準エラー)に1度だけ表示する(ファイルには書かない)。
- 入力の検査: 回数は1〜50、数量は正、銘柄は許可リスト(XRP_JPY)だけ。発注の直前に気配を取り直し、価格が気配の9割を超えたら止める。
"""

import argparse
import http.client
import json
import os
import statistics
import time
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

from fx_trader.brokers import gmo_fx
from fx_trader.status.credentials import VenueSecret

# 暗号資産の私設API(XRP_JPYの注文はこのホスト)。接続部品 gmo_fx と同じホスト
HOST = gmo_fx.CRYPTO_HOST
ALLOWED_SYMBOLS = ("XRP_JPY",)  # 最小単位が小さく、手順書で確認済みの銘柄だけ
MAX_N = 50
GAP_S = 1.2  # 私設の注文は毎秒1回までなので、余裕を持たせる


# {
#   "責務": {"sign": "署名を接続部品 gmo_fx.sign に任せる(二重実装をしない)"},
#   "処理": ["秘密鍵を業者の値の包みに入れ、gmo_fx.sign を呼ぶ"],
#   "引数": {"secret": "秘密鍵", "timestamp": "ミリ秒のタイムスタンプ(文字列)", "method": "POST/GET", "path": "/v1/... (/private は含めない)", "body": "本文(JSON文字列)"},
#   "戻り値": ["16進の署名"]
# }
def sign(secret: str, timestamp: str, method: str, path: str, body: str) -> str:
    return gmo_fx.sign(VenueSecret(secret), timestamp, method, path, body)


# {
#   "責務": {"safe_price": "約定しない買い指値の価格(買い気配の割合)を、刻みに丸めて返す"},
#   "引数": {"bid": "現在の買い気配", "tick": "価格の刻み", "ratio": "気配に対する割合(既定0.5)"},
#   "戻り値": ["価格(文字列)。買い気配の半分以下で、約定しない"],
#   "エラー": ["気配か刻みが0以下ならValueError"]
# }
def safe_price(bid: str, tick: str, ratio: str = "0.5") -> str:
    b, t = Decimal(bid), Decimal(tick)
    if b <= 0 or t <= 0:
        raise ValueError("気配と刻みは正の値にしてください")
    price = (b * Decimal(ratio) / t).to_integral_value(rounding=ROUND_DOWN) * t
    return format(price.normalize(), "f")


# {
#   "責務": {"summarize": "往復時間(ミリ秒)の一覧から、件数・中央・90%・99%・最大を返す"},
#   "引数": {"ms": "往復時間の一覧"},
#   "戻り値": ["指標の辞書"]
# }
def summarize(ms: list[float]) -> dict:
    if not ms:
        return {"n": 0}
    s = sorted(ms)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]  # noqa: E731
    return {
        "n": len(s),
        "中央ms": statistics.median(s),
        "p90ms": q(0.9),
        "p99ms": q(0.99),
        "最大ms": s[-1],
    }


# {
#   "責務": {"call": "1回のHTTP呼び出しをして、(応答のJSON, 往復のミリ秒)を返す"},
#   "引数": {"conn": "接続", "method": "GET/POST", "path": "パス", "body": "本文(JSON文字列)", "headers": "ヘッダ"},
#   "戻り値": ["(応答の辞書, 往復のミリ秒)"]
# }
def call(conn, method: str, path: str, body: str, headers: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    conn.request(method, path, body=body or None, headers=headers)
    raw = conn.getresponse().read()
    ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw), ms


# {
#   "責務": {"private": "署名つきのPOSTを1回送る(送信先は /private + パス、署名は /v1 のパス)"},
#   "処理": ["パスが /v1 で始まるか確かめる", "本文を作り署名する", "/private のURLへPOSTする"],
#   "引数": {"conn": "接続", "key": "APIキー", "secret": "秘密鍵", "path": "/v1 からのパス(/private は付けない)", "payload": "本文の辞書"},
#   "戻り値": ["(応答の辞書, 往復のミリ秒)"],
#   "エラー": {"ValueError": "/v1 で始まらないパス。通信しない"}
# }
def private(conn, key: str, secret: str, path: str, payload: dict) -> tuple[dict, float]:
    if not path.startswith("/v1/") or "?" in path:
        raise ValueError("署名のパスは /v1/ から、クエリなしで指定してください")
    body = json.dumps(payload, separators=(",", ":"))
    ts = str(int(time.time() * 1000))
    headers = {
        "API-KEY": key,
        "API-TIMESTAMP": ts,
        "API-SIGN": sign(secret, ts, "POST", path, body),
        "Content-Type": "application/json",
    }
    return call(conn, "POST", f"/private{path}", body, headers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="XRP_JPY")
    ap.add_argument("--size", default="10", help="数量(その銘柄の最小単位を確認して指定)")
    ap.add_argument("--tick", default="0.001", help="価格の刻み(その銘柄の規則を確認して指定)")
    ap.add_argument("-n", type=int, default=20, help="回数")
    ap.add_argument("--execute", action="store_true", help="付けた時だけ実際に注文を出して取り消す")
    ap.add_argument("--out", type=Path, default=Path("results/ops/order_latency.json"))
    args = ap.parse_args()
    if not 1 <= args.n <= MAX_N or Decimal(args.size) <= 0 or args.symbol not in ALLOWED_SYMBOLS:
        raise SystemExit(f"回数は1〜{MAX_N}、数量は正、銘柄は{ALLOWED_SYMBOLS}だけです")
    conn = http.client.HTTPSConnection(HOST, timeout=10)
    ticker, ticker_ms = call(conn, "GET", f"/public/v1/ticker?symbol={args.symbol}", "", {})
    bid = ticker["data"][0]["bid"]
    price = safe_price(bid, args.tick)
    print(
        f"計画: {args.symbol} 買い指値 価格{price}(気配{bid}の半分以下) 数量{args.size} SOK、{args.n}回、1回ごとに取り消し"
    )
    if not args.execute:
        print("--execute が無いので、ここで終わります(注文も署名も送っていません)。")
        return
    key, secret = os.environ.get("GMO_API_KEY"), os.environ.get("GMO_API_SECRET")
    if not key or not secret:
        raise SystemExit(
            "環境変数 GMO_API_KEY と GMO_API_SECRET を設定してください(値は表示しません)"
        )
    place_ms, cancel_ms, both_ms = [], [], []
    for i in range(args.n):
        # 発注の直前に気配を取り直し、約定しない価格(気配の9割以下)を保つ
        tk, _ = call(conn, "GET", f"/public/v1/ticker?symbol={args.symbol}", "", {})
        price = safe_price(tk["data"][0]["bid"], args.tick)
        if Decimal(price) > Decimal(tk["data"][0]["bid"]) * Decimal("0.9"):
            raise SystemExit("価格が気配に近すぎます。止めます")
        t0 = time.perf_counter()
        order = {
            "symbol": args.symbol,
            "side": "BUY",
            "executionType": "LIMIT",
            "timeInForce": "SOK",
            "price": price,
            "size": args.size,
        }
        res, p_ms = private(conn, key, secret, "/v1/order", order)
        if res.get("status") != 0:
            raise SystemExit(
                f"発注が通りませんでした(状態{res.get('status')} {res.get('messages')})。止めます"
            )
        order_id = int(res["data"])
        try:
            res2, c_ms = private(conn, key, secret, "/v1/cancelOrder", {"orderId": order_id})
            cancelled = res2.get("status") == 0
        except Exception:  # 通信・解析の失敗でも、注文が残っていないか利用者に知らせる
            cancelled = False
        if not cancelled:
            raise SystemExit(
                f"取消を確認できませんでした。注文番号{order_id}を、取引所の画面で取り消してください"
            )
        place_ms.append(p_ms)
        cancel_ms.append(c_ms)
        both_ms.append((time.perf_counter() - t0) * 1000.0)
        time.sleep(GAP_S)
    out = {
        "symbol": args.symbol,
        "回数": args.n,
        "公開の気配の取得ms": ticker_ms,
        "発注": summarize(place_ms),
        "取消": summarize(cancel_ms),
        "発注から取消の完了まで": summarize(both_ms),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
