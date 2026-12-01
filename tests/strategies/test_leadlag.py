# {
#   "責務": {"test_leadlag": "Binance→GMOの先行遅行の評価用の戦略を、合成データで検査する"},
#   "補足": ["data/とネットワークは使いません。遅れがあれば検出し、無関係なら優位なしと出ます"]
# }
import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.series import Series
from fx_trader.sources.gmo_trades import Trades
from fx_trader.storage import Store
from fx_trader.strategies.leadlag import (
    LEADLAG_STRATEGIES,
    LeadLagSettings,
    evaluate_lead_lag,
    lead_lag_trades_1m,
    lead_lag_trades_ticks,
    prior_leadlag_keys,
    record_lead_lag,
)

BASE = 1_700_000_040_000


# {
#   "責務": {"_bars": "終値の列から、1分足を作る(始値は直前の終値)"},
#   "引数": {"close": "終値", "spread": "スプレッド"},
#   "戻り値": {"series": "1分足"}
# }
def _bars(close: np.ndarray, spread: float = 0.0) -> Series:
    ts = BASE + np.arange(len(close)) * MINUTE_MS
    return Series(ts, np.r_[close[0], close[:-1]], close, close, close, np.full(len(close), spread))


# {
#   "責務": {"_lead": "ランダムウォーク。1分の動きは標準偏差5bpで、時々大きく動く"},
#   "引数": {"seed": "乱数の種", "size": "本数"},
#   "戻り値": {"close": "終値"}
# }
def _lead(seed: int, size: int = 60_000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    move = rng.standard_normal(size) * 5.0
    big = rng.uniform(size=size) < 0.01
    move[big] += rng.choice([-1.0, 1.0], big.sum()) * 40.0
    return 100.0 * np.exp(np.cumsum(move) / 1e4)


# {"責務": {"test_1m_detect": "GMOが1分遅れる時、遅れなしの入りは勝ち、1分の遅れで消える"}}
def test_one_minute_lag_is_captured_only_without_delay():
    close = _lead(0)
    lead, follow = _bars(close), _bars(np.r_[close[0], close[:-1]], 0.0)
    fast = lead_lag_trades_1m(lead, follow, LeadLagSettings(delay_bars=0, fee_rate=0.0))
    slow = lead_lag_trades_1m(lead, follow, LeadLagSettings(delay_bars=1, fee_rate=0.0))
    assert len(fast["gross_bp"]) > 200 and fast["gross_bp"].mean() > 20.0
    assert abs(slow["gross_bp"].mean()) < 5.0
    result = evaluate_lead_lag("binance_lead_1m", "BTC", LeadLagSettings(delay_bars=1), slow)
    assert not result["edge"]


# {"責務": {"test_1m_noise": "無関係な価格では、どの種でも優位なしになる"}}
def test_unrelated_prices_have_no_edge():
    for seed in (3, 4):
        lead, follow = _bars(_lead(seed)), _bars(_lead(seed + 100))
        settings = LeadLagSettings(delay_bars=1)
        trades = lead_lag_trades_1m(lead, follow, settings)
        result = evaluate_lead_lag("binance_lead_1m", "BTC", settings, trades)
        assert not result["edge"]
        assert abs(trades["gross_bp"].mean()) < 5.0


# {"責務": {"test_1m_cost": "手数料が費用に加わる"}}
def test_cost_is_subtracted():
    close = _lead(5)
    lead, follow = _bars(close), _bars(np.r_[close[0], close[:-1]], 0.02)
    free = lead_lag_trades_1m(lead, follow, LeadLagSettings(delay_bars=0, fee_rate=0.0))
    paid = lead_lag_trades_1m(lead, follow, LeadLagSettings(delay_bars=0, fee_rate=0.0005))
    assert paid["cost_bp"].mean() > free["cost_bp"].mean() + 9.0


# {"責務": {"test_tick": "GMOの約定が2秒遅れる時、秒単位の入りは大きな動きの先を取れる"}}
def test_tick_lead_lag_is_captured():
    rng = np.random.default_rng(0)
    size = 6000
    move = rng.standard_normal(size) * 0.2
    move[::300] += rng.choice([-30.0, 30.0], len(move[::300]))
    move[0] = 0.0
    lead_price = 100.0 * np.exp(np.cumsum(move) / 1e4)
    seconds = 1_700_000_000.5 + np.arange(size)
    lead = Trades(seconds, lead_price, np.ones(size), np.ones(size, bool))
    lagged = np.r_[lead_price[:2], lead_price[:-2]]
    t_f = np.repeat(seconds, 2) + np.tile([0.1, 0.2], size)
    price = np.repeat(lagged, 2) * np.tile([1.0001, 0.9999], size)
    follow = Trades(t_f, price, np.ones(2 * size), np.tile([True, False], size))
    trades = lead_lag_trades_ticks(
        lead, follow, LeadLagSettings(window_bars=1, delay_bars=1, hold_bars=30, fee_rate=0.0)
    )
    assert len(trades["gross_bp"]) > 10 and trades["gross_bp"].mean() > 20.0


# {"責務": {"test_registry_and_record": "戦略は登録され、評価の鍵は試行に保存して数える"}}
def test_registered_and_recorded(tmp_path):
    assert set(LEADLAG_STRATEGIES) == {"binance_lead_1m", "binance_lead_ticks"}
    close = _lead(6)
    lead, follow = _bars(close), _bars(np.r_[close[0], close[:-1]])
    settings = LeadLagSettings(delay_bars=0)
    trades = lead_lag_trades_1m(lead, follow, settings)
    first = evaluate_lead_lag("binance_lead_1m", "BTC", settings, trades)
    with Store(tmp_path / "t.sqlite3") as store:
        record_lead_lag(store, first, 1)
        keys = prior_leadlag_keys(store.trials())
    other = LeadLagSettings(delay_bars=1)
    second = evaluate_lead_lag(
        "binance_lead_1m", "BTC", other, lead_lag_trades_1m(lead, follow, other), prior_keys=keys
    )
    assert first["trial_count"] == 1 and second["trial_count"] == 2
    assert second["z"] > first["z"]
