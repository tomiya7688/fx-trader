import io
from decimal import Decimal
from urllib.error import HTTPError, URLError

import pytest

from fx_trader.http import (
    FetchError,
    HttpStatusError,
    RateLimiter,
    get_bytes,
    get_json,
    limited_get,
)


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def limiter():
    clock = FakeClock()
    return RateLimiter(1.5, clock=clock, sleep=clock.sleep)


def opener_of(*results, seen=None):
    queue = list(results)

    def opener(request, timeout):
        if seen is not None:
            seen.append((request.full_url, request.get_header("User-agent"), timeout))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return io.BytesIO(item)

    return opener


def status(code):
    return HTTPError("u", code, "msg", {}, io.BytesIO(b"{}"))


def test_limiter_waits():
    clock = FakeClock()
    limit = RateLimiter(1.5, clock=clock, sleep=clock.sleep)
    limit.wait()
    limit.wait()
    clock.now += 10
    limit.wait()
    assert clock.slept == [1.5]


def test_retries_then_succeeds():
    slept = []
    opener = opener_of(URLError("down"), status(429), b'{"a": 1}')
    result = get_json("https://x.test/p", {}, limiter=limiter(), opener=opener, sleep=slept.append)
    assert result == {"a": 1}
    assert slept == [2, 4]


def test_gives_up():
    slept = []
    opener = opener_of(*[status(500)] * 4)
    with pytest.raises(FetchError):
        get_json("https://x.test/p", {}, limiter=limiter(), opener=opener, sleep=slept.append)
    assert slept == [2, 4, 8]
    with pytest.raises(HttpStatusError) as caught:
        get_json(
            "https://x.test/p",
            {},
            limiter=limiter(),
            opener=opener_of(status(400)),
            sleep=slept.append,
        )
    assert caught.value.status == 400
    assert slept == [2, 4, 8]


def test_broken_json_and_decimal():
    with pytest.raises(FetchError):
        get_json("https://x.test/p", {}, limiter=limiter(), opener=opener_of(b"{broken"))
    seen = []
    result = get_json(
        "https://x.test/p",
        {"a": "1", "b": "x y"},
        limiter=limiter(),
        opener=opener_of(b'{"price": 31690.5}', seen=seen),
    )
    assert result["price"] == Decimal("31690.5")
    assert isinstance(result["price"], Decimal)
    assert seen == [("https://x.test/p?a=1&b=x+y", "fx-trader", 10)]


def test_truncated_response_is_retried():
    from http.client import IncompleteRead

    slept = []
    opener = opener_of(IncompleteRead(b"{"), b"[]")
    result = get_json("https://x.test/p", {}, limiter=limiter(), opener=opener, sleep=slept.append)
    assert result == []
    assert slept == [2]


def test_limited_get():
    get = limited_get(limiter(), opener=opener_of(b"[1]"))
    assert get("https://x.test/p", {}) == [1]


def test_get_bytes_returns_the_body_and_reports_404():
    seen = []
    body = get_bytes(
        "https://x.test/f.gz",
        limiter=limiter(),
        opener=opener_of(b"\x1f\x8b", seen=seen),
        timeout_s=60,
    )
    assert body == b"\x1f\x8b"
    assert seen == [("https://x.test/f.gz", "fx-trader", 60)]
    with pytest.raises(HttpStatusError) as caught:
        get_bytes("https://x.test/f.gz", limiter=limiter(), opener=opener_of(status(404)))
    assert caught.value.status == 404


def test_user_agent_can_be_named():
    seen = []
    opener = opener_of(b'{"a": 1}', seen=seen)
    get_json(
        "https://x.test/p",
        {},
        limiter=limiter(),
        opener=opener,
        user_agent="fx-trader/0.1 (personal research)",
    )
    assert seen[0][1] == "fx-trader/0.1 (personal research)"
    seen.clear()
    get_json("https://x.test/p", {}, limiter=limiter(), opener=opener_of(b"{}", seen=seen))
    assert seen[0][1] == "fx-trader"


def test_persistent_429_is_distinguished():
    from fx_trader.http import RateLimitedError

    with pytest.raises(RateLimitedError):
        get_bytes("https://x.test/p", limiter=limiter(), opener=opener_of(status(429)), retries=0)
    with pytest.raises(FetchError) as caught:
        get_bytes("https://x.test/p", limiter=limiter(), opener=opener_of(status(500)), retries=0)
    assert not isinstance(caught.value, RateLimitedError)
