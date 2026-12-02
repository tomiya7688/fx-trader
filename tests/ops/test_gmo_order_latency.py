"""注文の往復時間の道具(scripts/ops/gmo_order_latency.py)の、署名・価格・安全の確認。"""

import hashlib
import hmac
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ops" / "gmo_order_latency.py"
spec = importlib.util.spec_from_file_location("gol", SCRIPT)
gol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gol)


def test_sign_matches_documented_scheme():
    got = gol.sign("secret", "1700000000000", "POST", "/private/v1/order", '{"a":1}')
    want = hmac.new(
        b"secret", b'1700000000000POST/private/v1/order{"a":1}', hashlib.sha256
    ).hexdigest()
    assert got == want


def test_safe_price_is_half_the_bid_and_on_tick():
    assert gol.safe_price("100.123", "0.001") == "50.061"
    assert gol.safe_price("350", "1") == "175"


def test_safe_price_rejects_nonpositive():
    for bid, tick in (("0", "1"), ("10", "0")):
        try:
            gol.safe_price(bid, tick)
        except ValueError:
            continue
        raise AssertionError("例外が出るはず")


def test_summarize():
    s = gol.summarize([100.0, 200.0, 300.0, 400.0, 500.0])
    assert s["n"] == 5 and s["中央ms"] == 300.0 and s["最大ms"] == 500.0
    assert gol.summarize([]) == {"n": 0}


def test_script_has_no_network_call_without_execute_flag():
    # --execute が無い経路で、署名と注文の呼び出しに到達しないことをソースで確かめる
    src = SCRIPT.read_text(encoding="utf-8")
    assert src.index("if not args.execute:") < src.index('os.environ.get("GMO_API_KEY")')
    assert "print(" in src and "API_SECRET" not in src.split('print(f"計画')[0].split("def main")[1]
