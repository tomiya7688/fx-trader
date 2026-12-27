# {
#   "責務": {"gmo_https": "GMOコインの私設APIへ、HTTPSのGETを1回だけ送る通信の関数"},
#   "補足": [
#     "宛先は固定した2つのホストだけで、メソッドはGETだけです",
#     "urllib は転送先へ独自ヘッダーを持ち越すため使いません。http.client は転送を追いません",
#     "再試行はしません。キー、署名、ヘッダーはログと例外の文に入れません"
#   ]
# }
from collections.abc import Mapping
from http.client import HTTPResponse, HTTPSConnection, IncompleteRead
from urllib.parse import urlsplit

from fx_trader.brokers.gmo_fx import ALLOWED_HOSTS

TIMEOUT_S = 10.0
# 応答の本文の上限。超えた分は読まず、切れた応答として結果不明にする
_MAX_BODY_BYTES = 2_000_000


# {
#   "責務": {"https_get": "固定した宛先へGETを1回送り、状態と本文を返す"},
#   "処理": [
#     "メソッドと宛先を調べる",
#     "接続して1回送り、本文を上限まで読み、閉じる",
#     "本文が切れていれば時間切れとして返さない"
#   ],
#   "引数": {"method": "GETだけ", "url": "呼び出し先", "headers": "ヘッダー"},
#   "戻り値": {"response": "(HTTPの状態, 本文)"},
#   "エラー": {
#     "ValueError": "GET以外か許さない宛先。通信しない",
#     "TimeoutError": "時間切れ、本文の途中切れ、上限超え。注文系では結果不明",
#     "OSError": "その他の通信の失敗"
#   }
# }
def https_get(method: str, url: str, headers: Mapping[str, str]) -> tuple[int, bytes]:
    parts = urlsplit(url)
    if method != "GET":
        raise ValueError("GET以外は送れません")
    if parts.scheme != "https" or parts.netloc not in ALLOWED_HOSTS:
        raise ValueError("許可していない宛先です")
    target = f"{parts.path}?{parts.query}" if parts.query else parts.path
    connection = HTTPSConnection(parts.netloc, timeout=TIMEOUT_S)
    try:
        connection.request("GET", target, headers=dict(headers))
        response = connection.getresponse()
        return response.status, _read_body(response)
    finally:
        connection.close()


# {
#   "責務": {"_read_body": "本文を上限まで読み、切れた本文を正しい応答として返さない"},
#   "処理": [
#     "上限+1バイトまで読む。上限を超えたら結果不明にする",
#     "Content-Lengthがあり、読んだ長さがそれより短ければ結果不明にする",
#     "読み取り中にIncompleteReadが起きたら結果不明にする"
#   ],
#   "引数": {"response": "応答"},
#   "戻り値": {"body": "途中で切れていない本文"},
#   "エラー": {"TimeoutError": "本文が切れた・上限を超えた。送った結果が分からない"},
#   "補足": [
#     "http.client の read(amt) は、Content-Lengthに届かなくても例外を起こさず短く返す",
#     "時間切れと同じ扱いにするのは、BrokerTimeout(結果不明)へ写されるため"
#   ]
# }
def _read_body(response: HTTPResponse) -> bytes:
    try:
        body = response.read(_MAX_BODY_BYTES + 1)
    except IncompleteRead:
        raise TimeoutError("応答の本文が途中で切れました") from None
    if len(body) > _MAX_BODY_BYTES:
        raise TimeoutError("応答の本文が上限を超えました")
    declared = response.getheader("Content-Length")
    if declared is not None and declared.isdigit() and len(body) < int(declared):
        raise TimeoutError("応答の本文が途中で切れました")
    return body
