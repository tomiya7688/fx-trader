# {
#   "責務": {"gmo_https": "GMOコインの私設APIへ、HTTPSのGETを1回だけ送る通信の関数"},
#   "補足": [
#     "宛先は固定した2つのホストだけで、メソッドはGETだけです",
#     "urllib は転送先へ独自ヘッダーを持ち越すため使いません。http.client は転送を追いません",
#     "再試行はしません。キー、署名、ヘッダーはログと例外の文に入れません"
#   ]
# }
from collections.abc import Mapping
from http.client import HTTPSConnection
from urllib.parse import urlsplit

from fx_trader.brokers.gmo_fx import ALLOWED_HOSTS

TIMEOUT_S = 10.0
# 応答の本文の上限。超えた分は読まず、壊れた応答として扱わせる
_MAX_BODY_BYTES = 2_000_000


# {
#   "責務": {"https_get": "固定した宛先へGETを1回送り、状態と本文を返す"},
#   "処理": ["メソッドと宛先を調べる", "接続して1回送り、本文を上限まで読み、閉じる"],
#   "引数": {"method": "GETだけ", "url": "呼び出し先", "headers": "ヘッダー"},
#   "戻り値": {"response": "(HTTPの状態, 本文)"},
#   "エラー": {
#     "ValueError": "GET以外か許さない宛先。通信しない",
#     "OSError": "通信の失敗(時間切れを含む)"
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
        return response.status, response.read(_MAX_BODY_BYTES)
    finally:
        connection.close()
