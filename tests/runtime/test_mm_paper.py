# {
#   "責務": {"test_mm_paper": "板貼りのペーパー取引(runtime/mm_paper.py)を、合成の板・約定の再生で検査する: 反映の遅れ・待ち行列(queue)・3つの約定モデルの順序"},
#   "補足": ["data/とネットワークは使いません"]
# }
import pytest

pytest.importorskip("numba")

from fx_trader.runtime.mm_paper import MMPaper  # noqa: E402
from fx_trader.strategies.mm_engine import MMEngine  # noqa: E402
from fx_trader.strategies.mm_sim import MMParams  # noqa: E402

T0 = 1_700_000_000.0


def _paper(**kw):
    p = MMParams(delta_bp=3.0, skew_bp=0.0, inv_max=3.0, requote_bp=0.0, **kw)
    paper = MMPaper(MMEngine(p, tick=1.0, lot=1.0), latency_s=0.5)
    paper.on_trade(T0, 10010.0, 1.0, 1)
    paper.on_trade(T0 + 0.01, 9990.0, 1.0, -1)
    paper.on_book(T0, [(9990.0, 5.0)], [(10010.0, 5.0)])
    return paper


def test_order_becomes_live_after_latency_and_fill_models_order():
    paper = _paper()
    paper.step(T0 + 1.0)
    assert paper.orders == {}  # まだ反映されていない
    paper.step(T0 + 1.6)
    bid = paper.orders[1]
    assert bid.price > 9990.0  # 最良より内側=待ち0
    assert bid.queue == 0.0
    paper.on_trade(T0 + 1.7, bid.price - 5.0, 0.4, -1)  # 価格が抜けた
    s = paper.summary()
    assert s["fills"]["strict"] == 1 and s["fills"]["queue"] == 1 and s["fills"]["touch"] == 1
    assert abs(s["inv"] - 0.4) < 1e-9


def test_same_price_consumes_queue_before_fill():
    paper = _paper()
    paper.on_book(T0 + 0.5, [(9999.0, 5.0)], [(10010.0, 5.0)])  # 最良の買いが自分の価格に近い
    paper.step(T0 + 1.0)
    paper.step(T0 + 1.6)
    bid = paper.orders[1]
    paper.depth[1][bid.price] = 2.0  # 自分の価格に、前の待ち2
    bid.queue = 2.0
    paper.on_trade(T0 + 1.7, bid.price, 1.0, -1)
    assert paper.summary()["fills"] == {
        "strict": 0,
        "queue": 0,
        "touch": 1,
    }  # 待ちが残る間はtouchだけ
    paper.on_trade(T0 + 1.8, bid.price, 1.5, -1)
    assert paper.summary()["fills"]["queue"] == 1  # 待ちを消した残り0.5
    assert abs(paper.engine.inv - 0.5) < 1e-9


def test_parse_gmo_book():
    from fx_trader.runtime.mm_paper import parse_gmo_book

    msg = '{"channel":"orderbooks","symbol":"BTC","asks":[{"price":"10010","size":"0.5"}],"bids":[{"price":"9990","size":"0.2"}],"timestamp":"2025-01-01T00:00:00.000Z"}'
    assert parse_gmo_book(msg) == ([(9990.0, 0.2)], [(10010.0, 0.5)])
    assert parse_gmo_book('{"channel":"trades"}') is None
    assert parse_gmo_book("x") is None
