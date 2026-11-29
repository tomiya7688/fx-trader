# {
#   "責務": {"http": "公開APIを、呼び出し間隔と再試行を守って取得する"}
# }
import json
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from decimal import Decimal
from http.client import HTTPException
from urllib.error import HTTPError

# 個人を識別しない汎用の名前
USER_AGENT = "fx-trader"
_TIMEOUT_S = 10

# 取得関数。URLとqueryを受け、JSONを返す
type Getter = Callable[[str, dict[str, str]], object]


# {
#   "責務": {"HttpStatusError": "再試行しないHTTPの失敗応答を表す"},
#   "フィールド": {"status": "HTTPの状態コード"}
# }
class HttpStatusError(Exception):
    # {
    #   "責務": {"__init__": "状態コードとURLを保持する"},
    #   "処理": ["メッセージを作り、状態コードを保持する"],
    #   "引数": {"status": "状態コード", "url": "呼び出し先"},
    #   "戻り値": []
    # }
    def __init__(self, status: int, url: str) -> None:
        super().__init__(f"HTTP {status}: {url}")
        self.status = status


# {
#   "責務": {"FetchError": "再試行しても取得できないことや、壊れた応答を表す"},
#   "フィールド": {}
# }
class FetchError(Exception):
    pass


# {
#   "責務": {"RateLimitedError": "取得元が429(多すぎる)を返し続け、取得できないことを表す"},
#   "フィールド": {}
# }
class RateLimitedError(FetchError):
    pass


# {
#   "責務": {"RateLimiter": "呼び出しの間隔を最小値以上に保つ"},
#   "フィールド": {
#     "_min_interval_s": "最小の間隔(秒)", "_clock": "単調増加の時計",
#     "_sleep": "待つ関数", "_next": "次に呼び出せる時刻", "_lock": "複数スレッドの排他"
#   }
# }
class RateLimiter:
    # {
    #   "責務": {"__init__": "間隔と時計を設定する"},
    #   "処理": ["値を保持する"],
    #   "引数": {"min_interval_s": "最小の間隔(秒)", "clock": "時計", "sleep": "待つ関数"},
    #   "戻り値": []
    # }
    def __init__(
        self,
        min_interval_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._next = float("-inf")
        self._lock = threading.Lock()

    # {
    #   "責務": {"wait": "前の呼び出しから間隔が空くまで待つ"},
    #   "処理": ["残り時間があれば待つ", "次に呼び出せる時刻を更新する"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def wait(self) -> None:
        with self._lock:
            remaining = self._next - self._clock()
            if remaining > 0:
                self._sleep(remaining)
            self._next = self._clock() + self._min_interval_s


# {
#   "責務": {"get_bytes": "GETで本文を取得する。間隔と再試行を守る"},
#   "処理": [
#     "間隔を守って呼び出す",
#     "接続の失敗、429、500番台は2秒、4秒、8秒の順に待って再試行する"
#   ],
#   "引数": {
#     "url": "呼び出し先", "limiter": "呼び出し間隔", "opener": "urlopen互換の関数",
#     "retries": "再試行の回数", "sleep": "待つ関数", "timeout_s": "時間切れの秒数",
#     "user_agent": "名乗る名前。既定は個人を識別しない汎用の名前"
#   },
#   "戻り値": {"body": "本文のバイト列"},
#   "エラー": {
#     "HttpStatusError": "429以外の400番台",
#     "RateLimitedError": "最後の失敗が429だった。FetchErrorの一種",
#     "FetchError": "再試行を使い切った"
#   }
# }
def get_bytes(
    url: str,
    *,
    limiter: RateLimiter,
    opener: Callable = urllib.request.urlopen,
    retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    timeout_s: int = _TIMEOUT_S,
    user_agent: str = USER_AGENT,
) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    failure: Exception | None = None
    for attempt in range(retries + 1):
        limiter.wait()
        try:
            with opener(request, timeout=timeout_s) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise HttpStatusError(error.code, url) from error
            failure = error
        except (OSError, HTTPException) as error:
            # URLError、時間切れ、切断、途中で切れた応答
            failure = error
        if attempt < retries:
            sleep(2 ** (attempt + 1))
    if isinstance(failure, HTTPError) and failure.code == 429:
        raise RateLimitedError(f"取得できません(429): {url}") from failure
    raise FetchError(f"取得できません: {url}: {failure}") from failure


# {
#   "責務": {"get_json": "GETで取得し、小数をDecimalにしたJSONを返す"},
#   "処理": ["queryを付けて本文を取得する", "JSONとして読む"],
#   "引数": {
#     "url": "呼び出し先", "params": "query", "limiter": "呼び出し間隔",
#     "options": "get_bytesへ渡す追加の指定"
#   },
#   "戻り値": {"payload": "JSONの値"},
#   "エラー": {
#     "HttpStatusError": "429以外の400番台",
#     "FetchError": "再試行を使い切った、または壊れた応答"
#   }
# }
def get_json(
    url: str, params: dict[str, str], *, limiter: RateLimiter, **options: object
) -> object:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    body = get_bytes(full_url, limiter=limiter, **options)
    try:
        return json.loads(body, parse_float=Decimal)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise FetchError(f"応答がJSONではありません: {full_url}") from error


# {
#   "責務": {"limited_get": "呼び出し間隔を固定した取得関数を作る"},
#   "処理": ["limiterを束ねた関数を返す"],
#   "引数": {"limiter": "呼び出し間隔", "options": "get_jsonへ渡す追加の指定"},
#   "戻り値": {"get": "urlとparamsを受ける取得関数"}
# }
def limited_get(limiter: RateLimiter, **options: object) -> Getter:
    # {
    #   "責務": {"get": "束ねた間隔で取得する"},
    #   "処理": ["get_jsonを呼ぶ"],
    #   "引数": {"url": "呼び出し先", "params": "query"},
    #   "戻り値": {"payload": "JSONの値"}
    # }
    def get(url: str, params: dict[str, str]) -> object:
        return get_json(url, params, limiter=limiter, **options)

    return get
