import hashlib
import json
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG

from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.models import MINUTE_MS, Bar, Quote, to_ms
from fx_trader.predict import metrics, portfolio
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.execution import Plan, execute
from fx_trader.predict.portfolio import (
    TIER_MIN_ROWS,
    TIERS,
    Candidate,
    Chosen,
    Options,
    candidates,
    choose_options,
    confirm_criteria,
    kelly_share,
    leverage_tiers,
    periods,
    price_key,
    select,
    select_tiers,
    simulate_account,
    tier_of,
)
from fx_trader.predict.registry import save_signals
from fx_trader.predict.series import Series
from fx_trader.storage import Store

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
# 2026-03-04(水)の日本時間7時。取引日の始まり
T0 = to_ms(datetime(2026, 3, 3, 22, tzinfo=UTC))
STEP_MS = 5 * MINUTE_MS
BUDGET = 100_000.0
FAR_MS = T0 + 1000 * DAY_MS
DEFAULT_TOML = REAL_CONFIG.parent / "default.toml"


def make_config(**changes):
    base = load_predict_config(REAL_CONFIG)
    return replace(base, portfolio=replace(base.portfolio, **changes))


CONFIG = make_config()


# {
#   "責務": {"at": "取引日の番号と日本時間の時刻から、UTCのミリ秒を求める"},
#   "処理": ["取引日の始まり(日本時間7時)からの差を足す"],
#   "引数": {"day": "T0からの日の番号", "hour": "日本時間の時", "minute": "分"},
#   "戻り値": {"ts_ms": "UTCのミリ秒"}
# }
def at(day, hour, minute=0):
    return T0 + day * DAY_MS + (hour - 7) * HOUR_MS + minute * MINUTE_MS


# {
#   "責務": {"moving_series": "平らな価格に、指定の時刻から段差を足した1分足を作る"},
#   "処理": ["分ごとの段差を累計して中値にする"],
#   "引数": {
#     "days": "日数", "price": "最初の中値", "moves": "足の開始の時刻と段差の対応",
#     "spread": "スプレッド"
#   },
#   "戻り値": {"series": "1分足。高値と安値は中値と同じ"}
# }
def moving_series(days, price=100.0, moves=None, spread=0.001):
    count = days * 1440
    ts = T0 + np.arange(count, dtype=np.int64) * MINUTE_MS
    steps = np.zeros(count)
    for ts_ms, delta in (moves or {}).items():
        steps[(ts_ms - T0) // MINUTE_MS] += delta
    mid = price + np.cumsum(steps)
    return Series(ts, mid.copy(), mid.copy(), mid.copy(), mid.copy(), np.full(count, spread))


# {
#   "責務": {"signal_arrays": "5分ごとの行を持ち、指定の時刻だけ向きがある合図を作る"},
#   "処理": ["全部の行を向き0で作る", "指定の時刻の行に向きと期待値、多数決の向きを入れる"],
#   "引数": {
#     "days": "日数", "trades": "予測の時刻と向き、または(向き, 期待値)の対応",
#     "stop": "損切りの幅", "cost": "費用", "votes": "予測の時刻と多数決の向きの対応"
#   },
#   "戻り値": {"arrays": "load_signalsと同じ項目の配列"}
# }
def signal_arrays(days, trades, stop=5.0, cost=0.01, votes=None):
    ts = T0 + np.arange(days * 288, dtype=np.int64) * STEP_MS
    direction = np.zeros(len(ts), dtype=np.int8)
    ev = np.zeros(len(ts))
    for ts_ms, value in trades.items():
        side, size = value if isinstance(value, tuple) else (value, 1.0)
        row = (ts_ms - T0) // STEP_MS
        assert ts[row] == ts_ms
        direction[row] = side
        ev[row] = side * size
    vote = np.zeros(len(ts), dtype=np.int8)
    for ts_ms, side in (votes or {}).items():
        row = (ts_ms - T0) // STEP_MS
        assert ts[row] == ts_ms
        vote[row] = side
    return {
        "ts_ms": ts,
        "direction": direction,
        "ev": ev,
        "cost": np.full(len(ts), cost),
        "stop_width": np.full(len(ts), stop),
        "atr": np.full(len(ts), stop / 2),
        "hour": ((ts // HOUR_MS + 9) % 24).astype(np.int8),
        "vote": vote,
    }


def make_candidate(version, symbol, arrays, *, venue="gmo_x", horizon=15, **extra):
    values = {
        "version": version,
        "trial_id": 1,
        "source": venue,
        "symbol": symbol,
        "horizon_min": horizon,
        "step_min": 5,
        "method": "lgbm",
        "decision": "direction",
        "venue": venue,
        "venue_symbol": symbol,
        "signals": arrays,
        "holdout_ms": FAR_MS,
        "spread_table": None,
    }
    return Candidate(**(values | extra))


def options(entry="market", take_profit_atr=0.0, risk_share=0.02, hours=()):
    return Options(entry, take_profit_atr, tuple(hours), risk_share)


def run(chosen, prices, days, config=None, position_mode="symbol"):
    config = config or make_config(lot_sizes={})
    fees = {"gmo_x": 0.0} | dict(config.fee_rates)
    config = replace(config, fee_rates=fees)
    return simulate_account(
        chosen, prices, T0, T0 + days * DAY_MS, config, position_mode=position_mode
    )


def test_kelly_share_shrinks_and_caps():
    config = make_config(kelly_shrink_trades=100)
    r = np.array([0.5, -0.25, 0.5, -0.25])
    mean, var = 0.125, 0.140625
    shrunk = mean * 4 / (4 + 100)
    result = kelly_share(r, config)
    assert result["n"] == 4
    assert result["mean"] == pytest.approx(mean)
    assert result["var"] == pytest.approx(var)
    assert result["risk_share"] == pytest.approx(0.25 * shrunk / var)
    # 縮めなければ上限の2%が先に効く
    assert kelly_share(r, make_config(kelly_shrink_trades=0))["risk_share"] == 0.02
    # 平均が0以下、分散が0、取引がない場合は0
    assert kelly_share(-r, config)["risk_share"] == 0.0
    assert kelly_share(np.array([0.1, 0.1]), config)["risk_share"] == 0.0
    assert kelly_share(np.array([]), config)["risk_share"] == 0.0


def test_daily_loss_stop():
    # 30分ごとに買い、そのたびに建値から10下がって損切りになる。3回で1万円を超えて負ける
    times = [at(0, 10, 30 * k) for k in range(5)] + [at(1, 10)]
    moves = {ts + 3 * MINUTE_MS: -10.0 for ts in times}
    series = moving_series(2, moves=moves)
    arrays = signal_arrays(2, dict.fromkeys(times, 1), stop=1.0)
    chosen = [Chosen(make_candidate("v", "DDD_JPY", arrays), options())]
    result = run(chosen, {price_key("gmo_x", "DDD_JPY"): series}, 2)
    days = [portfolio.trading_day(position["open_ms"]) for position in result.positions]
    assert days.count(portfolio.trading_day(at(0, 10))) == 3
    assert days.count(portfolio.trading_day(at(1, 10))) == 1
    assert result.skipped["daily_loss"] == 2
    first_day = result.daily["daily"][0][1]
    assert first_day <= -0.1 * BUDGET
    # 損失は決済の時刻に反映し、2回目までの損失では止めない
    assert sum(trade.pnl_rate for trade in result.trades[:2]) > -0.1 * BUDGET


def test_one_position_per_symbol_and_opposites_skipped():
    series = moving_series(1)
    key = price_key("gmo_x", "XXX_JPY")
    # 時間幅の違う版が同じ時刻に反対の向き: 両方建てない
    short = make_candidate("v60", "XXX_JPY", signal_arrays(1, {at(0, 10): -1}), horizon=60)
    long = make_candidate("v15", "XXX_JPY", signal_arrays(1, {at(0, 10): 1}))
    result = run([Chosen(long, options()), Chosen(short, options())], {key: series}, 1)
    assert result.positions == []
    assert result.skipped["opposite"] == 2

    # 同じ向きは、期待値÷費用が大きい1つだけ
    small = make_candidate("small", "XXX_JPY", signal_arrays(1, {at(0, 12): (1, 1.0)}))
    large = make_candidate("large", "XXX_JPY", signal_arrays(1, {at(0, 12): (1, 3.0)}), horizon=60)
    result = run([Chosen(small, options()), Chosen(large, options())], {key: series}, 1)
    assert [position["version"] for position in result.positions] == ["large"]

    # 取引先が違っても同じ通貨は建玉1つ
    btc = make_candidate(
        "btc", "BTC", signal_arrays(1, {at(0, 14): 1}), venue="gmo_crypto", horizon=60
    )
    fx_btc = make_candidate(
        "fxbtc", "FX_BTC_JPY", signal_arrays(1, {at(0, 14, 10): 1}), venue="bitflyer"
    )
    prices = {
        price_key("gmo_crypto", "BTC"): series,
        price_key("bitflyer", "FX_BTC_JPY"): series,
    }
    result = run([Chosen(btc, options()), Chosen(fx_btc, options())], prices, 1)
    assert [position["version"] for position in result.positions] == ["btc"]
    assert result.skipped["symbol_busy"] == 1

    # 約定しない指値も、期限(予測の時刻+1分+5分)まで枠を使う
    limit = make_candidate("limit", "YYY_JPY", signal_arrays(1, {at(0, 16): 1}))
    later = make_candidate(
        "market", "YYY_JPY", signal_arrays(1, {at(0, 16, 5): 1, at(0, 16, 10): 1})
    )
    prices = {price_key("gmo_x", "YYY_JPY"): series}
    result = run([Chosen(limit, options("limit")), Chosen(later, options())], prices, 1)
    opened = [(position["version"], position["open_ms"]) for position in result.positions]
    assert opened == [("limit", at(0, 16)), ("market", at(0, 16, 10))]
    assert result.placed_limits == 1
    assert result.filled_limits == 0


# {
#   "責務": {"check_limits": "全部の時刻で、証拠金と損失の見込みの合計が上限以内か調べる"},
#   "処理": ["建てた時刻ごとに、その時に枠を使う建玉を合計する"],
#   "引数": {"positions": "口座の建玉の記録", "groups": "銘柄とグループの対応"},
#   "戻り値": []
# }
def check_limits(positions, groups):
    for position in positions:
        now = position["open_ms"]
        active = [item for item in positions if item["open_ms"] <= now < item["release_ms"]]
        assert sum(item["margin"] for item in active) <= BUDGET * (1 + 1e-9)
        assert sum(item["risk"] for item in active) <= 0.06 * BUDGET * (1 + 1e-9)
        for group in set(groups.values()):
            used = sum(item["margin"] for item in active if groups[item["symbol"]] == group)
            assert used <= 0.6 * BUDGET * (1 + 1e-9)
        assert position["margin"] <= 0.4 * BUDGET * (1 + 1e-9)


def test_risk_and_margin_limits():
    series = moving_series(1)
    names = [f"S{number}_JPY" for number in range(5)]
    prices = {price_key("gmo_x", name): series for name in names}
    prices |= {price_key("gmo_x", name): series for name in ("USD_JPY", "EUR_JPY", "GBP_JPY")}

    # 損失の見込みで決まる取引: 2%ずつで、同時の6%に3件で届く
    chosen = [
        Chosen(make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=10.0)), options())
        for name in names
    ]
    result = run(chosen, prices, 1)
    assert len(result.positions) == 3
    assert result.skipped["open_risk"] == 2
    assert all(position["sized_by"] == "risk" for position in result.positions)
    check_limits(result.positions, {name: name for name in names})

    # 1銘柄の上限(40%)で決まる取引: 3件目は残りの証拠金(20%)まで
    chosen = [
        Chosen(make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=1.0)), options())
        for name in names[:3]
    ]
    result = run(chosen, prices, 1)
    assert [position["sized_by"] for position in result.positions] == ["symbol", "symbol", "budget"]
    assert result.positions[2]["margin"] == pytest.approx(0.2 * BUDGET)
    check_limits(result.positions, {name: name for name in names})

    # 同じグループは60%まで
    group = ("USD_JPY", "EUR_JPY", "GBP_JPY")
    chosen = [
        Chosen(make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=1.0)), options())
        for name in group
    ]
    result = run(chosen, prices, 1)
    assert [position["sized_by"] for position in result.positions] == ["symbol", "group"]
    assert result.skipped["group"] == 1
    check_limits(result.positions, dict.fromkeys(group, "yen"))


def test_every_crypto_asset_holds_one_position():
    series = moving_series(1)
    cases = [("gmo_crypto", "XRP"), ("gmo_crypto", "XRP_JPY"), ("bitflyer", "FX_XRP_JPY")]
    prices = {price_key(venue, symbol): series for venue, symbol in cases}
    # 期待値の大きい順に並ぶので、XRPが建ち、同じ通貨の他の2つは建てない
    chosen = [
        Chosen(
            make_candidate(
                symbol, symbol, signal_arrays(1, {at(0, 10): (1, 3.0 - number)}), venue=venue
            ),
            options(),
        )
        for number, (venue, symbol) in enumerate(cases)
    ]
    result = run(chosen, prices, 1)
    assert [position["version"] for position in result.positions] == ["XRP"]
    assert result.skipped["symbol_busy"] == 2


def test_every_crypto_symbol_shares_the_group_cap():
    series = moving_series(1)
    cases = [("gmo_crypto", "XRP_JPY"), ("bitflyer", "FX_SOL_JPY"), ("gmo_crypto", "DOGE")]
    prices = {price_key(venue, symbol): series for venue, symbol in cases}
    chosen = [
        Chosen(
            make_candidate(symbol, symbol, signal_arrays(1, {at(0, 10): 1}, stop=1.0), venue=venue),
            options(),
        )
        for venue, symbol in cases
    ]
    result = run(chosen, prices, 1)
    assert [position["sized_by"] for position in result.positions] == ["symbol", "group"]
    assert result.skipped["group"] == 1
    check_limits(result.positions, {symbol: "crypto" for _, symbol in cases})


def test_fx_pair_outside_the_money_groups_is_alone():
    series = moving_series(1)
    names = ("USD_JPY", "EUR_JPY", "CHF_JPY")
    prices = {price_key("gmo_x", name): series for name in names}
    chosen = [
        Chosen(make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=1.0)), options())
        for name in names
    ]
    result = run(chosen, prices, 1)
    # CHF_JPYは円の組にないので、組の上限(60%)に数えず、1銘柄の上限(40%)まで建てる
    assert [position["group"] for position in result.positions] == ["group0", "group0", "CHF_JPY"]
    assert result.positions[2]["sized_by"] == "symbol"


def test_lot_size_rounds_down_and_skips_small_orders():
    series = moving_series(1)
    prices = {price_key("gmo_fx", "USD_JPY"): series, price_key("gmo_fx", "ZZZ_JPY"): series}
    arrays = signal_arrays(1, {at(0, 10): 1}, stop=10.0)
    usd = make_candidate("usd", "USD_JPY", arrays, venue="gmo_fx")
    config = make_config(lot_sizes={"gmo_fx": {"USD_JPY": 100.0}})
    # 損失の見込み2000円、幅10.01で約199.8単位。100単位に切り下げる
    result = run([Chosen(usd, options())], prices, 1, config)
    assert result.positions[0]["units"] == 100.0
    # 最小数量に届かない取引は建てない
    result = run([Chosen(usd, options(risk_share=0.0005))], prices, 1, config)
    assert result.positions == []
    assert result.skipped["lot"] == 1
    # 設定にない銘柄は切り下げずに、印を付ける
    other = make_candidate("other", "ZZZ_JPY", arrays, venue="gmo_fx")
    result = run([Chosen(other, options())], prices, 1, config)
    assert result.positions[0]["units"] == pytest.approx(2000 / 10.01)
    assert result.positions[0]["lot"] is None
    assert result.unlotted == 1


def test_eur_usd_converted_with_past_rate():
    entry = at(0, 10)
    eur = moving_series(1, price=1.1, moves={entry + 5 * MINUTE_MS: 0.01}, spread=0.0001)
    arrays = signal_arrays(1, {entry: 1}, stop=0.02, cost=0.0002)
    candidate = make_candidate("eur", "EUR_USD", arrays, venue="gmo_fx")
    position = int(np.searchsorted(eur.ts_ms, entry - MINUTE_MS))
    config = make_config(lot_sizes={})
    trade = execute(
        eur,
        position,
        1,
        0.02,
        0.01,
        15,
        Plan("market", 0.0, 5),
        Costs(config.fee_rates["gmo_fx"], config.slippage_spreads),
    )
    # 決済の足の開始から、円の値が2倍になる。決済の時刻に終わった足までの値は150
    usd = moving_series(1, price=150.0, moves={trade.exit_ms: 150.0})
    prices = {price_key("gmo_fx", "EUR_USD"): eur, price_key("gmo_fx", "USD_JPY"): usd}
    result = run([Chosen(candidate, options())], prices, 1, config)
    amount = min(0.02 * BUDGET * 1.1 / 0.0202, 0.4 * BUDGET)
    units = amount / (1.1 * 150.0)
    assert result.positions[0]["units"] == pytest.approx(units)
    assert result.trades[0].pnl_rate == pytest.approx(
        units * trade.pnl_rate * trade.entry_price * 150.0
    )


# {
#   "責務": {"holding": "建てない行の期待値を大きくして、予想し直しても持ち続ける合図にする"},
#   "処理": ["向きがない行の期待値を100にする。合図は全部買いの版に使う"],
#   "引数": {"arrays": "合図"},
#   "戻り値": {"arrays": "置き換えた合図"}
# }
def holding(arrays):
    return arrays | {"ev": np.where(arrays["direction"] == 0, 100.0, arrays["ev"])}


# {
#   "責務": {"greedy_case": "足す順と止まる所が決まる3つの版と価格を作る"},
#   "処理": [
#     "Aは0から2日目、Bは3から5日目に勝つ",
#     "CはAと同じ銘柄の長い時間幅で、0から2日目はAの取引を止めて負け、6と7日目に勝つ"
#   ],
#   "引数": {"days": "日数", "confirm_moves": "確かめる期間に足す段差"},
#   "戻り値": ["候補の一覧", "価格"]
# }
def greedy_case(days=12, confirm_moves=None):
    a_moves, c_trades, a_trades = {}, {}, {}
    for day, rise in zip((0, 1, 2), (0.6, 0.5, 0.7), strict=True):
        a_trades[at(day, 10)] = (1, 1.0)
        c_trades[at(day, 9, 55)] = (1, 1.0)
        a_moves[at(day, 10, 6)] = rise
        a_moves[at(day, 10, 40)] = -0.8
    for day in (6, 7):
        c_trades[at(day, 9, 55)] = (1, 1.0)
        a_moves[at(day, 10, 10)] = 1.0
    b_moves, b_trades = {}, {}
    for day, rise in zip((3, 4, 5), (0.5, 0.4, 0.6), strict=True):
        b_trades[at(day, 10)] = (1, 1.0)
        b_moves[at(day, 10, 6)] = rise
    a_moves |= confirm_moves or {}
    prices = {
        price_key("gmo_x", "AAA_JPY"): moving_series(days, moves=a_moves),
        price_key("gmo_x", "BBB_JPY"): moving_series(days, moves=b_moves),
    }
    arrays = [holding(signal_arrays(days, item)) for item in (a_trades, b_trades, c_trades)]
    found = [
        make_candidate("A", "AAA_JPY", arrays[0]),
        make_candidate("B", "BBB_JPY", arrays[1]),
        make_candidate("C", "AAA_JPY", arrays[2], horizon=60),
    ]
    return found, prices


GREEDY_CONFIG = make_config(lot_sizes={})
GREEDY_CONFIG = replace(GREEDY_CONFIG, fee_rates=GREEDY_CONFIG.fee_rates | {"gmo_x": 0.0})


def test_greedy_adds_until_no_improvement():
    found, prices = greedy_case()
    result = select(found, prices, GREEDY_CONFIG)
    assert [item.candidate.version for item in result["chosen"]] == ["A", "B"]
    rows = {row["version"]: row for row in result["candidates"]}
    # Cも候補の条件を満たすが、足すと勝ちの日が減るので選ばない
    assert rows["C"]["eligible"] and rows["C"]["daily_mean"] > 0
    assert [rows[name]["chosen"] for name in "ABC"] == [True, True, False]
    assert result["select"]["win_day_ratio"] == pytest.approx(6 / 8)
    assert result["tried"] > 0
    for item in result["chosen"]:
        assert item.options.entry == "market"
        assert 0 < item.options.risk_share <= 0.02


def test_confirm_period_is_not_used_for_selection():
    found, prices = greedy_case()
    first = select(found, prices, GREEDY_CONFIG)
    split = first["split_ms"]
    assert at(7, 23) < split < at(8, 9)
    # 確かめる期間の価格と合図を大きく変える
    moves = {at(day, hour): (-1) ** hour * 3.0 for day in (8, 9, 10) for hour in (9, 11, 13)}
    changed, changed_prices = greedy_case(confirm_moves=moves)
    extra = {at(day, 10): (1, 5.0) for day in (8, 9, 10)}
    arrays = dict(changed[2].signals)
    arrays["direction"] = arrays["direction"].copy()
    arrays["ev"] = arrays["ev"].copy()
    for ts_ms, (side, size) in extra.items():
        row = (ts_ms - T0) // STEP_MS
        arrays["direction"][row], arrays["ev"][row] = side, size
    changed[2] = replace(changed[2], signals=arrays)
    second = select(changed, changed_prices, GREEDY_CONFIG)
    assert second["split_ms"] == split
    assert [(item.candidate.version, item.options) for item in second["chosen"]] == [
        (item.candidate.version, item.options) for item in first["chosen"]
    ]
    assert second["candidates"] == first["candidates"]
    assert second["select"] == first["select"]


def test_hours_excluded_only_with_enough_trades():
    trades, moves = {}, {}
    for day in range(9):
        for minute, rise in zip((0, 20, 40), (0.3, 0.2, 0.4), strict=True):
            trades[at(day, 10, minute)] = 1
            moves[at(day, 10, minute + 5)] = -0.1
            trades[at(day, 12, minute)] = 1
            moves[at(day, 12, minute + 5)] = rise
    series = moving_series(9, moves=moves)
    candidate = make_candidate("v", "HHH_JPY", signal_arrays(9, trades))
    mask = np.ones(len(candidate.signals["ts_ms"]), dtype=bool)
    chosen = choose_options(candidate, series, mask, GREEDY_CONFIG)
    assert chosen.entry == "market"
    assert chosen.excluded_hours == (10,)
    assert chosen.risk_share > 0
    config = replace(GREEDY_CONFIG, portfolio=replace(GREEDY_CONFIG.portfolio, hour_min_trades=28))
    assert choose_options(candidate, series, mask, config).excluded_hours == ()


def test_criteria_on_confirm_period():
    good = {
        "win_day_ratio": 0.85,
        "interval": (10.0, 50.0),
        "worst": -5000.0,
    }
    assert confirm_criteria(good, CONFIG) == {
        "win_days": True,
        "interval_low_positive": True,
        "worst_within_limit": True,
        "adopted": True,
    }
    for change in (
        {"win_day_ratio": 0.79},
        {"interval": (-1.0, 50.0)},
        {"interval": None},
        {"worst": -10_000.01},
        {"win_day_ratio": None},
    ):
        result = confirm_criteria(good | change, CONFIG)
        assert not result["adopted"]
    # 最悪の日がちょうど上限なら満たす
    assert confirm_criteria(good | {"worst": -10_000.0}, CONFIG)["adopted"]


# {
#   "責務": {"save_version": "合図だけを持つ版のフォルダを作る"},
#   "処理": ["情報のファイルを書く", "合図を保存する(指定があれば)"],
#   "引数": {
#     "root": "模型の保存先", "version": "版の名前", "arrays": "合図。Noneなら保存しない",
#     "symbol": "銘柄", "horizon": "時間幅", "venue": "入力の取得元",
#     "spread_tables": "入力の銘柄の仮定のスプレッドの表"
#   },
#   "戻り値": []
# }
def save_version(
    root, version, arrays, symbol="USD_JPY", horizon=15, venue="gmo_fx", spread_tables=None
):
    directory = root / version
    directory.mkdir(parents=True)
    meta = {
        "symbol": symbol,
        "horizon_min": horizon,
        "step_min": 5,
        "source": "fxcm",
        "others": [],
        "input": {
            "source": venue,
            "symbol": symbol,
            "others": {},
            "spread_tables": spread_tables or {},
        },
        "holdout_start": FAR_MS,
        "signals": True,
        "method": "lgbm",
        "decision": "direction",
    }
    (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if arrays is not None:
        save_signals(root, version, arrays)


# {
#   "責務": {"save_train_trial": "版を指す学習の試行を記録する"},
#   "処理": ["学習の試行の形で保存する"],
#   "引数": {"store": "保存先", "version": "版", "status": "試行の状態", "others": "上書きする値"},
#   "戻り値": []
# }
def save_train_trial(store, version, status="ok", **others):
    record = {
        "kind": "train",
        "status": status,
        "source": "fxcm",
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "method": "lgbm",
        "decision": "direction",
        "input": {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}},
        "results": {"criteria": {"beats_baseline": True}},
    }
    if status == "ok":
        record["version"] = version
    else:
        record["versions"] = [version]
    store.save_trial(record | others)


def test_candidates_use_latest_version_with_signals(tmp_path):
    root = tmp_path / "models"
    arrays = signal_arrays(2, {at(0, 10): 1})
    with Store(tmp_path / "db.sqlite3") as store:
        save_version(root, "old", arrays)
        save_train_trial(store, "old")
        # 情報にsignals: trueがあっても、合図のファイルがない版
        save_version(root, "new", None)
        save_train_trial(store, "new")
        rejected = []
        found = candidates(store, root, "gmo_fx", rejected=rejected)
    assert [item.version for item in found] == ["old"]
    assert found[0].venue == "gmo_fx" and found[0].venue_symbol == "USD_JPY"
    assert [item["version"] for item in rejected] == ["new"]
    assert "FileNotFoundError" in rejected[0]["reason"]


@pytest.mark.parametrize("content", [b"", b"not a zip file", b"PK\x03\x04broken"])
def test_candidates_skip_broken_signals(tmp_path, content):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        save_version(root, "broken", None)
        (root / "broken" / "signals.npz").write_bytes(content)
        save_train_trial(store, "broken")
        save_version(root, "fine", signal_arrays(2, {at(0, 10): 1}), horizon=60)
        save_train_trial(store, "fine", horizon_min=60)
        rejected = []
        found = candidates(store, root, "gmo_fx", rejected=rejected)
    assert [item.version for item in found] == ["fine"]
    assert [item["version"] for item in rejected] == ["broken"]
    assert rejected[0]["reason"]


def test_candidates_skip_wrong_signal_keys(tmp_path):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        save_version(root, "wrong", None)
        with (root / "wrong" / "signals.npz").open("wb") as file:
            np.savez(file, ts_ms=np.arange(3))
        save_train_trial(store, "wrong")
        rejected = []
        assert candidates(store, root, "gmo_fx", rejected=rejected) == []
    assert "ValueError" in rejected[0]["reason"]


def test_candidates_reject_signals_without_vote(tmp_path):
    root = tmp_path / "models"
    arrays = signal_arrays(2, {at(0, 10): 1})
    del arrays["vote"]
    with Store(tmp_path / "db.sqlite3") as store:
        save_version(root, "novote", None)
        with (root / "novote" / "signals.npz").open("wb") as file:
            np.savez(file, **arrays)
        save_train_trial(store, "novote")
        rejected = []
        assert candidates(store, root, "gmo_fx", rejected=rejected) == []
    assert [item["version"] for item in rejected] == ["novote"]
    assert "vote" in rejected[0]["reason"]


def test_candidates_only_from_successful_trials(tmp_path):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        save_version(root, "failed", signal_arrays(2, {at(0, 10): 1}))
        save_train_trial(store, "failed", status="failed")
        assert candidates(store, root, "gmo_fx") == []
        # 取得元が合わない版も使わない
        save_version(root, "crypto", signal_arrays(2, {at(0, 10): 1}), symbol="BTC")
        save_train_trial(
            store,
            "crypto",
            source="gmo_crypto",
            symbol="BTC",
            input={"source": "gmo_crypto", "symbol": "BTC", "others": {}},
        )
        assert candidates(store, root, "gmo_fx") == []
        assert [item.version for item in candidates(store, root, "gmo_fx,gmo_crypto")] == ["crypto"]


# {
#   "責務": {"store_quotes": "合成の中値から、買値と売値の足を保存する"},
#   "処理": ["分ごとに買値と売値の足を作って保存する"],
#   "引数": {"store": "保存先", "series": "中値の足", "source": "取得元", "symbol": "銘柄"},
#   "戻り値": []
# }
def store_quotes(store, series, source, symbol):
    bars = []
    for ts_ms, mid, spread in zip(
        series.ts_ms.tolist(), series.close.tolist(), series.spread.tolist(), strict=True
    ):
        for price_type, side in (("bid", -1), ("ask", 1)):
            price = Decimal(f"{mid + side * spread / 2:.5f}")
            bars.append(
                Bar(source, symbol, ts_ms, price_type, price, price, price, price, "broker")
            )
    store.upsert_bars(bars)


# {
#   "責務": {
#     "test_portfolio_cli_records_trial":
#       "組み合わせのコマンドが品質を調べて試行を記録することを確かめる"
#   },
#   "処理": ["必要な日数を満たす設定と満たさない設定で実行する"],
#   "引数": {
#     "tmp_path": "一時フォルダ",
#     "capsys": "出力の記録",
#     "required_days": "品質判定に必要な日数"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("required_days", [3, 730])
def test_portfolio_cli_records_trial(tmp_path, capsys, required_days):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "fx.sqlite3"
    config = tmp_path / "config.toml"
    text = DEFAULT_TOML.read_text(encoding="utf-8")
    assert "required_days = 730" in text
    text = text.replace("required_days = 730", f"required_days = {required_days}")
    config.write_text(
        text.replace('"data/fx_trader.sqlite3"', json.dumps(db.as_posix())), encoding="utf-8"
    )
    days = 4
    trades = {at(day, 10): 1 for day in range(days)}
    moves = {
        at(day, 10, 6): rise for day, rise in zip(range(days), (0.5, 0.4, 0.6, 0.5), strict=True)
    }
    with Store(db) as store:
        store_quotes(store, moving_series(days, moves=moves, spread=0.002), "gmo_fx", "USD_JPY")
        save_version(data / "models", "v1", signal_arrays(days, trades))
        save_train_trial(store, "v1")
    code = main(
        ["--config", str(config), "--predict-config", str(REAL_CONFIG), "portfolio"]
        + ["--source", "gmo_fx"],
        now_ms=T0 + days * DAY_MS,
    )
    with Store(db) as store:
        record = store.trials()[-1]
    # コマンドは、設定の品質の基準で候補を調べる
    assert record["quality_checked"] is True
    if required_days == 730:
        assert code == 1
        assert "品質の判定" in capsys.readouterr().err
        assert record["candidates"][0]["reason"].startswith("品質の判定で対象外")
        return
    assert code == 0
    assert record["kind"] == "portfolio"
    assert record["status"] == "ok"
    assert record["sources"] == ["gmo_fx"]
    assert "baseline_source" not in record
    assert [row["version"] for row in record["candidates"]] == ["v1"]
    periods = record["periods"]
    assert periods["start_ms"] < periods["split_ms"] < periods["end_ms"]
    for name in ("select", "confirm"):
        summary = record[name]
        for key in ("e", "s", "trades_per_day", "needed_trades_per_day", "limit_fill_ratio"):
            assert key in summary
    assert "criteria" in record["confirm"]
    assert record["tried_conditions"] >= 1
    if record["chosen"]:
        chosen = record["chosen"][0]
        for key in ("entry", "take_profit_atr", "excluded_hours", "risk_share", "r_mean"):
            assert key in chosen
    assert not math.isnan(record["elapsed_seconds"])


def test_research_account_scales_caps_with_leverage():
    series = moving_series(1)
    arrays = signal_arrays(1, {at(0, 10): 1}, stop=0.1)
    cases = [
        ("gmo_fx", "USD_JPY", 2.0),
        ("gmo_crypto", "BTC_JPY", 2.0),
        ("bitflyer", "FX_BTC_JPY", 2.0),
        ("gmo_crypto", "BTC", 1.0),
    ]
    config = make_config(lot_sizes={})
    for venue, symbol, leverage in cases:
        candidate = make_candidate("v", symbol, arrays, venue=venue)
        prices = {price_key(venue, symbol): series}
        chosen = [Chosen(candidate, options())]
        end = T0 + DAY_MS
        research = simulate_account(chosen, prices, T0, end, config, research=True)
        position = research.positions[0]
        assert position["amount"] == pytest.approx(1_000_000 * 0.4 * leverage)
        assert position["margin"] == pytest.approx(1_000_000 * 0.4)
        assert position["sized_by"] == "symbol"
        judged = simulate_account(chosen, prices, T0, end, config).positions[0]
        assert judged["amount"] == pytest.approx(BUDGET * 0.4)


def test_research_settings_do_not_change_selection():
    found, prices = greedy_case()
    first = select(found, prices, GREEDY_CONFIG)
    leverage = {"fx": 25.0, "crypto_margin": 2.0, "crypto_spot": 1.0}
    config = replace(
        GREEDY_CONFIG,
        portfolio=replace(
            GREEDY_CONFIG.portfolio, research_budget_yen=5e7, research_leverage=leverage
        ),
    )
    second = select(found, prices, config)
    assert [(item.candidate.version, item.options) for item in second["chosen"]] == [
        (item.candidate.version, item.options) for item in first["chosen"]
    ]
    assert second["candidates"] == first["candidates"]


# {
#   "責務": {"vote_case": "期間の前後で、模型と多数決の勝ち負けが逆になる版と価格を作る"},
#   "処理": [
#     "選ぶ期間(0から2日目)は、毎日10時の後と12時の後に価格が上がる",
#     "Xは模型が10時に買い、多数決は10時に売る。確かめる期間は多数決だけが大きく勝つ",
#     "Yは模型が10時に買い、多数決は10時と12時に買う。確かめる期間は模型だけが大きく勝つ",
#     "ZはXと同じ合図の円以外の通貨の版で、円に直す値の足も加える"
#   ],
#   "引数": {},
#   "戻り値": ["候補の一覧", "価格"]
# }
def vote_case(days=12):
    moves, x, y, x_vote, y_vote = {}, {}, {}, {}, {}
    for day in (0, 1, 2):
        moves[at(day, 10, 6)] = 0.5 + 0.1 * day
        moves[at(day, 12, 6)] = 0.7
        x[at(day, 10)] = y[at(day, 10)] = 1
        x_vote[at(day, 10)] = -1
        y_vote[at(day, 10)] = y_vote[at(day, 12)] = 1
    for day in (9, 10, 11):
        moves[at(day, 14, 6)] = 4.0
        x_vote[at(day, 14)] = 1
        y[at(day, 14)] = 1
        y_vote[at(day, 14)] = -1
    series = moving_series(days, moves=moves)
    small = {ts: delta / 100 for ts, delta in moves.items()}
    z = signal_arrays(days, x, stop=0.05, cost=0.0001, votes=x_vote)
    prices = {
        price_key("gmo_x", "XXX_JPY"): series,
        price_key("gmo_x", "YYY_JPY"): series,
        price_key("gmo_x", "EUR_USD"): moving_series(days, price=1.1, moves=small, spread=0.00001),
        price_key("gmo_fx", "USD_JPY"): moving_series(days, price=150.0),
    }
    found = [
        make_candidate("X", "XXX_JPY", signal_arrays(days, x, votes=x_vote)),
        make_candidate("Y", "YYY_JPY", signal_arrays(days, y, votes=y_vote)),
        make_candidate("Z", "EUR_USD", z),
    ]
    return found, prices


def test_baseline_is_the_vote_in_the_select_period():
    found, prices = vote_case()
    result = select(found, prices, GREEDY_CONFIG)
    assert at(2, 23) < result["split_ms"] < at(9, 7)
    rows = {row["version"]: row for row in result["candidates"]}
    # Xは選ぶ期間の多数決に勝つ。確かめる期間の多数決の勝ちは入らない
    assert rows["X"]["vote_trades"] == 3
    assert rows["X"]["total_yen"] > 0 > rows["X"]["vote_total_yen"]
    assert rows["X"]["beats_baseline"] and rows["X"]["eligible"]
    # Yは損益がプラスでも、選ぶ期間の多数決に負ける。確かめる期間の模型の勝ちは入らない
    assert rows["Y"]["vote_trades"] == 6
    assert rows["Y"]["vote_total_yen"] > rows["Y"]["total_yen"] > 0
    assert rows["Y"]["positive"]
    assert not rows["Y"]["beats_baseline"] and not rows["Y"]["eligible"]
    assert "Y" not in [item.candidate.version for item in result["chosen"]]
    # 同じ合図なら引き分けで、上回るとはみなさない
    same = dict(found[0].signals, vote=found[0].signals["direction"])
    tied = select([replace(found[0], signals=same), *found[1:]], prices, GREEDY_CONFIG)
    row = next(row for row in tied["candidates"] if row["version"] == "X")
    assert row["total_yen"] == row["vote_total_yen"]
    assert not row["beats_baseline"] and not row["eligible"]


# {
#   "責務": {"alter_after": "境目より後の価格と合図の値を、全部大きく書き換える"},
#   "処理": [
#     "終わりが境目より後の足は、円に直す値の足も含めて、価格とスプレッドを書き換える",
#     "境目以後の合図は、予測の時刻以外の全部の項目を書き換える"
#   ],
#   "引数": {"found": "候補", "prices": "価格", "split_ms": "境目", "factor": "価格に掛ける値"},
#   "戻り値": ["書き換えた候補", "書き換えた価格"]
# }
def alter_after(found, prices, split_ms, factor):
    altered_prices = {}
    for key, series in prices.items():
        later = series.ts_ms + MINUTE_MS > split_ms
        scale = np.where(later, factor, 1.0)
        altered_prices[key] = Series(
            series.ts_ms,
            series.open * scale,
            series.high * scale * np.where(later, 1.01, 1.0),
            series.low * scale * np.where(later, 0.99, 1.0),
            series.close * scale,
            np.where(later, series.spread * 100, series.spread),
        )
    side = 1 if factor > 1 else -1
    values = {
        "direction": side,
        "vote": -side,
        "ev": 50.0 * side,
        "cost": 0.5,
        "stop_width": 0.7,
        "atr": 0.35,
        "hour": 0,
    }
    altered = []
    for item in found:
        arrays = {name: array.copy() for name, array in item.signals.items()}
        later = arrays["ts_ms"] >= split_ms
        for name, value in values.items():
            arrays[name][later] = value
        altered.append(replace(item, signals=arrays))
    return altered, altered_prices


@pytest.mark.parametrize("factor", [0.5, 1.5])
def test_values_after_split_never_change_judgement(factor):
    found, prices = vote_case()
    first = select(found, prices, GREEDY_CONFIG)
    altered, altered_prices = alter_after(found, prices, first["split_ms"], factor)
    second = select(altered, altered_prices, GREEDY_CONFIG)
    assert second["split_ms"] == first["split_ms"]
    assert second["candidates"] == first["candidates"]
    assert [(item.candidate.version, item.options) for item in second["chosen"]] == [
        (item.candidate.version, item.options) for item in first["chosen"]
    ]
    assert second["select"] == first["select"]
    assert second["open_days"] == first["open_days"]


def test_bar_ending_after_split_is_not_used():
    days = 4
    trades = {at(0, 10): 1, at(1, 10): 1, at(2, 22, 30): 1}
    moves = {at(0, 10, 6): 0.5, at(1, 10, 6): 0.4}
    arrays = signal_arrays(days, trades, votes={at(2, 22, 30): 1})
    found = [make_candidate("v", "AAA_JPY", arrays, horizon=60)]
    split = periods(found, GREEDY_CONFIG.portfolio.select_share)[1]
    # 境目は分の途中で、その分の足は境目より後に終わる。最後の取引はまだ保有している
    straddle = split // MINUTE_MS * MINUTE_MS
    assert at(2, 22, 30) < straddle < split < at(2, 23, 30)
    results = []
    for jump in (0.0, 3.0):
        series = moving_series(days, moves=moves | {straddle: jump})
        results.append(select(found, {price_key("gmo_x", "AAA_JPY"): series}, GREEDY_CONFIG))
    first, second = results
    assert first["candidates"][0]["select_trades"] == 3
    assert second["candidates"] == first["candidates"]
    assert second["select"] == first["select"]


@pytest.mark.parametrize(
    ("venue", "symbol", "spot"),
    [
        ("gmo_crypto", "BTC", True),
        ("gmo_crypto", "XRP", True),
        ("bitflyer", "BTC_JPY", True),
        ("gmo_crypto", "BTC_JPY", False),
        ("gmo_crypto", "XRP_JPY", False),
        ("bitflyer", "FX_BTC_JPY", False),
        ("gmo_fx", "USD_JPY", False),
    ],
)
def test_spot_sells_are_not_opened(venue, symbol, spot):
    arrays = signal_arrays(1, {at(0, 10): -1, at(0, 12): 1})
    candidate = make_candidate("v", symbol, arrays, venue=venue)
    prices = {price_key(venue, symbol): moving_series(1)}
    config = make_config(lot_sizes={})
    end = T0 + DAY_MS
    for research in (False, True):
        chosen = [Chosen(candidate, options())]
        result = simulate_account(chosen, prices, T0, end, config, research=research)
        opened = [position["open_ms"] for position in result.positions]
        assert opened == ([at(0, 12)] if spot else [at(0, 10), at(0, 12)])
        assert len(result.trades) == len(opened)
        assert result.skipped["spot_sell"] == int(spot)
    # 指値でも、現物の売りの指値は置かない
    result = simulate_account([Chosen(candidate, options("limit"))], prices, T0, end, config)
    assert result.placed_limits == (1 if spot else 2)


def test_spot_sell_still_counts_as_opposite():
    sell = signal_arrays(1, {at(0, 10): -1})
    buy = signal_arrays(1, {at(0, 10): 1})
    spot = make_candidate("spot", "BTC", sell, venue="gmo_crypto")
    margin = make_candidate("margin", "BTC_JPY", buy, venue="gmo_crypto")
    series = moving_series(1)
    prices = {price_key("gmo_crypto", name): series for name in ("BTC", "BTC_JPY")}
    chosen = [Chosen(spot, options()), Chosen(margin, options())]
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, make_config(lot_sizes={}))
    # 向きが分かれた時は、両方建てない
    assert result.positions == []
    assert result.skipped["opposite"] == 2


def test_spot_sells_are_excluded_from_judgement_and_options():
    # 価格は10時の後に下がり、12時の後に上がる。模型は両方当て、多数決は10時の売りだけ
    moves, trades, votes = {}, {}, {}
    for day in range(6):
        moves[at(day, 10, 6)] = -(2.0 + 0.1 * day)
        moves[at(day, 12, 6)] = 4.0 + 0.1 * (day % 3)
        trades[at(day, 10)], trades[at(day, 12)] = -1, 1
        votes[at(day, 10)] = -1
    series = moving_series(6, price=1000.0, moves=moves)
    arrays = signal_arrays(6, trades, votes=votes)
    mask = np.ones(len(arrays["ts_ms"]), dtype=bool)
    rows = {}
    for symbol, count in (("BTC", 1), ("BTC_JPY", 2)):
        candidate = make_candidate("v", symbol, arrays, venue="gmo_crypto")
        result = select([candidate], {price_key("gmo_crypto", symbol): series}, CONFIG)
        rows[symbol] = result["candidates"][0]
        assert choose_options(candidate, series, mask, CONFIG).r_count == 6 * count
    # 現物は、模型も多数決も売りを建てない
    assert rows["BTC"]["vote_trades"] == 0
    assert rows["BTC"]["vote_total_yen"] == 0
    assert rows["BTC_JPY"]["vote_trades"] > 0
    assert rows["BTC_JPY"]["vote_total_yen"] > 0
    assert rows["BTC_JPY"]["select_trades"] == 2 * rows["BTC"]["select_trades"] > 0


# {
#   "責務": {"slice_signals": "合図を、指定の時刻より前の行だけにする"},
#   "処理": ["全部の項目を同じ行で切る"],
#   "引数": {"arrays": "合図", "end_ms": "この時刻以後の行を除く"},
#   "戻り値": {"arrays": "切った合図"}
# }
def slice_signals(arrays, end_ms):
    keep = arrays["ts_ms"] < end_ms
    return {name: array[keep] for name, array in arrays.items()}


# {
#   "責務": {"store_trades": "合成の中値を、約定の足として保存する"},
#   "処理": ["分ごとに約定の足を作って保存する"],
#   "引数": {"store": "保存先", "series": "中値の足", "source": "取得元", "symbol": "銘柄"},
#   "戻り値": []
# }
def store_trades(store, series, source, symbol):
    bars = []
    for ts_ms, mid in zip(series.ts_ms.tolist(), series.close.tolist(), strict=True):
        price = Decimal(f"{mid:.5f}")
        bars.append(Bar(source, symbol, ts_ms, "trade", price, price, price, price, "broker"))
    store.upsert_bars(bars)


# {
#   "責務": {"hourly_quotes": "指定の日の、時ごとの気配を作る"},
#   "処理": ["取引日の始まりから1時間ごとに1件作る"],
#   "引数": {"symbol": "銘柄", "day": "T0からの日の番号", "spread": "スプレッド", "hours": "件数"},
#   "戻り値": {"quotes": "gmo_cryptoの気配"}
# }
def hourly_quotes(symbol, day, spread, hours=24):
    low = Decimal("100")
    return [
        Quote(
            "gmo_crypto",
            symbol,
            T0 + day * DAY_MS + hour * HOUR_MS,
            low,
            low + Decimal(str(spread)),
        )
        for hour in range(hours)
    ]


def test_prices_cover_the_latest_holdout_of_each_symbol(tmp_path):
    old_holdout = at(2, 12)
    entry_old, entry_new = at(2, 11, 45), at(4, 10)
    # 古い版の境目より後に、価格を大きく上げる
    series = moving_series(6, moves={at(2, 12, 10): 3.0, at(4, 10, 6): 0.5}, spread=0.002)
    old_arrays = slice_signals(signal_arrays(3, {entry_old: 1}), old_holdout)
    old = make_candidate(
        "old", "USD_JPY", old_arrays, venue="gmo_fx", horizon=60, holdout_ms=old_holdout
    )
    new = make_candidate(
        "new",
        "USD_JPY",
        signal_arrays(6, {entry_new: 1}),
        venue="gmo_fx",
        holdout_ms=T0 + 6 * DAY_MS,
    )
    config = make_config(lot_sizes={})
    with Store(tmp_path / "db.sqlite3") as store:
        store_quotes(store, series, "gmo_fx", "USD_JPY")
        prices = portfolio.load_prices(store, [old, new], config)
    chosen = [Chosen(old, options()), Chosen(new, options())]
    result = simulate_account(chosen, prices, T0, T0 + 6 * DAY_MS, config)
    # 新しい版の、古い版の境目より後の合図も模擬する
    assert result.versions == ["old", "new"]
    # 古い版は、自分の境目より後の価格を使わない
    first = result.trades[0]
    assert first.exit_ms <= old_holdout
    assert first.exit_price < 101.0


def test_rate_prices_do_not_replace_candidate_prices(tmp_path):
    arrays = signal_arrays(2, {at(0, 10): 1})
    table = {str(hour): 0.5 for hour in range(24)}
    usd = make_candidate("usd", "USD_JPY", arrays, venue="gmo_fx", spread_table=table)
    eur = make_candidate("eur", "EUR_USD", arrays, venue="gmo_fx")
    with Store(tmp_path / "db.sqlite3") as store:
        store_trades(store, moving_series(2), "gmo_fx", "USD_JPY")
        store_quotes(store, moving_series(2, price=1.1), "gmo_fx", "EUR_USD")
        prices = portfolio.load_prices(store, [usd, eur], CONFIG)
    # 円に直す値にも使う銘柄でも、仮定のスプレッドを0にしない
    assert prices[price_key("gmo_fx", "USD_JPY")].spread == pytest.approx(0.5)


def test_assumed_spread_uses_quotes_before_split(tmp_path):
    arrays = signal_arrays(6, {at(day, 10): 1 for day in range(6)})
    version_table = {str(hour): 9.0 for hour in range(24)}
    candidate = make_candidate(
        "v", "BTC_JPY", arrays, venue="gmo_crypto", spread_table=version_table
    )
    split = periods([candidate], CONFIG.portfolio.select_share)[1]
    key = price_key("gmo_crypto", "BTC_JPY")
    seen = []
    for number, later in enumerate((0.7, 5.0)):
        with Store(tmp_path / f"db{number}.sqlite3") as store:
            store_trades(store, moving_series(6), "gmo_crypto", "BTC_JPY")
            store.insert_quotes(hourly_quotes("BTC_JPY", 0, 0.25))
            store.insert_quotes(hourly_quotes("BTC_JPY", 5, later))
            fallbacks = set()
            prices = portfolio.load_prices(store, [candidate], CONFIG, split, fallbacks=fallbacks)
        assert fallbacks == set()
        seen.append(prices[key].spread)
    # 境目より後の気配を変えても、費用は変わらない
    assert seen[0] == pytest.approx(0.25)
    assert np.array_equal(seen[0], seen[1])
    # 境目より前の気配が24時間分そろわなければ、版の表を使って印を付ける
    with Store(tmp_path / "short.sqlite3") as store:
        store_trades(store, moving_series(6), "gmo_crypto", "BTC_JPY")
        store.insert_quotes(hourly_quotes("BTC_JPY", 0, 0.25, hours=23))
        store.insert_quotes(hourly_quotes("BTC_JPY", 5, 0.25))
        fallbacks = set()
        prices = portfolio.load_prices(store, [candidate], CONFIG, split, fallbacks=fallbacks)
    assert fallbacks == {key}
    assert prices[key].spread == pytest.approx(9.0)


@pytest.mark.parametrize("complete", [True, False])
def test_trial_marks_spread_table_with_confirm_quotes(tmp_path, complete):
    root = tmp_path / "models"
    days = 6
    moves = {at(day, 10, 6): 0.5 + 0.01 * day for day in range(days)}
    table = {str(hour): 0.002 for hour in range(24)}
    with Store(tmp_path / "db.sqlite3") as store:
        store_trades(store, moving_series(days, moves=moves), "gmo_crypto", "BTC_JPY")
        if complete:
            store.insert_quotes(hourly_quotes("BTC_JPY", 0, 0.002))
        save_version(
            root,
            "v",
            signal_arrays(days, {at(day, 10): 1 for day in range(days)}),
            symbol="BTC_JPY",
            venue="gmo_crypto",
            spread_tables={"BTC_JPY": table},
        )
        save_train_trial(store, "v", symbol="BTC_JPY", source="gmo_crypto")
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_crypto", T0 + 10 * DAY_MS)
    assert record["status"] == "ok", record["reason"]
    assert record["spread_table_includes_confirm"] is not complete


# {
#   "責務": {"two_versions": "2つの銘柄の版と、勝つ価格を保存する"},
#   "処理": ["goodはUSD_JPY、badはEUR_JPYで、毎日10時の後に上がる価格と合図を作る"],
#   "引数": {"store": "保存先", "root": "模型の保存先", "gaps": "USD_JPYで足を除く時刻"},
#   "戻り値": []
# }
def two_versions(store, root, gaps=()):
    days = 6
    trades = {at(day, 10): 1 for day in range(days)}
    moves = {at(day, 10, 6): 0.5 + 0.01 * day for day in range(days)}
    for version, symbol in (("good", "USD_JPY"), ("bad", "EUR_JPY")):
        series = moving_series(days, moves=moves, spread=0.002)
        if symbol == "USD_JPY" and gaps:
            keep = ~np.isin(series.ts_ms, list(gaps))
            series = Series(*(getattr(series, name)[keep] for name in Series.__dataclass_fields__))
        store_quotes(store, series, "gmo_fx", symbol)
        save_version(root, version, signal_arrays(days, trades), symbol=symbol)
        inputs = {"source": "gmo_fx", "symbol": symbol, "others": {}}
        save_train_trial(store, version, symbol=symbol, input=inputs)


def test_trial_records_missing_price_signals_and_criteria(tmp_path):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        # 合図の足(予測の時刻の1分前)を、選ぶ期間と確かめる期間で1本ずつ除く
        two_versions(store, root, gaps=(at(1, 9, 59), at(5, 9, 59)))
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS)
    assert record["status"] == "ok", record["reason"]
    rows = {row["version"]: row for row in record["candidates"]}
    assert rows["good"]["missing_price_signals"] == 2
    assert rows["bad"]["missing_price_signals"] == 0
    assert record["criteria_values"] == {
        "adopt_win_day_ratio": 0.8,
        "daily_loss_limit_yen": pytest.approx(10_000.0),
    }
    assert record["spread_table_includes_confirm"] is False


def test_needed_trades_follow_the_win_day_target():
    found, prices = greedy_case()
    result = select(found, prices, GREEDY_CONFIG)["select_result"]
    usual = portfolio.summary(result, GREEDY_CONFIG)
    higher = portfolio.summary(result, replace(GREEDY_CONFIG, adopt_win_day_ratio=0.9))
    ratio = (usual["s"] / usual["e"]) ** 2
    assert usual["needed_trades_per_day"] == pytest.approx(0.84**2 * ratio)
    assert higher["needed_trades_per_day"] == pytest.approx(1.28**2 * ratio)
    # 全部の日の勝ちには、必要な数の目安がない
    every = portfolio.summary(result, replace(GREEDY_CONFIG, adopt_win_day_ratio=1.0))
    assert every["needed_trades_per_day"] is None


def test_only_best_candidates_join_the_combination():
    settings = replace(GREEDY_CONFIG.portfolio, max_candidates=2)
    config = replace(GREEDY_CONFIG, portfolio=settings)
    found, prices = greedy_case()
    result = select(found, prices, config)
    rows = {row["version"]: row for row in result["candidates"]}
    assert all(row["eligible"] for row in rows.values())
    worst = min(rows, key=lambda version: rows[version]["daily_mean"])
    over = [name for name, row in rows.items() if row.get("reason") == "over_max_candidates"]
    assert over == [worst]
    assert worst not in [item.candidate.version for item in result["chosen"]]
    # 確かめる期間の価格を変えても、順位は変わらない
    moves = {at(day, hour): (-1) ** hour * 3.0 for day in (8, 9, 10) for hour in (9, 11, 13)}
    second = select(*greedy_case(confirm_moves=moves), config)
    assert second["candidates"] == result["candidates"]


def test_number_of_selected_versions_is_limited():
    settings = replace(GREEDY_CONFIG.portfolio, max_selected=1)
    found, prices = greedy_case()
    result = select(found, prices, replace(GREEDY_CONFIG, portfolio=settings))
    assert len(result["chosen"]) == 1


def test_portfolio_shows_progress(tmp_path):
    root = tmp_path / "models"
    messages = []
    with Store(tmp_path / "db.sqlite3") as store:
        two_versions(store, root)
        portfolio.run_portfolio(
            store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS, progress=messages.append
        )
    for word in ("版の読み込み", "候補の判定", "組み合わせの追加"):
        assert any(word in message and "経過" in message for message in messages), word


# {
#   "責務": {"break_stage": "指定の段階で、badの版か銘柄の処理を失敗させる"},
#   "処理": [
#     "signalsは合図の読み込み、pricesは価格の読み込みを失敗させる",
#     "selectは取引の模擬、confirmは確かめる期間の行がある取引の模擬を失敗させる"
#   ],
#   "引数": {"monkeypatch": "差し替え", "stage": "段階", "error": "起こす例外の型"},
#   "戻り値": {"raised": "失敗させるたびに段階を足す一覧"}
# }
def break_stage(monkeypatch, stage, error=RuntimeError):
    raised = []
    name = {"signals": "load_signals", "prices": "load_series"}.get(stage, "_trade_table")
    original = getattr(portfolio, name)

    # {
    #   "責務": {"broken": "対象の呼び出しだけを失敗させる"},
    #   "処理": ["段階ごとの引数で対象を見分け、対象でなければ元の関数を呼ぶ"],
    #   "引数": {"args": "元の関数の引数", "kwargs": "元の関数の名前付きの引数"},
    #   "戻り値": {"value": "元の関数の結果"},
    #   "エラー": {"error": "対象の場合"}
    # }
    def broken(*args, **kwargs):
        if stage == "signals":
            hit = args[1] == "bad"
        elif stage == "prices":
            hit = args[2] == "EUR_JPY"
        else:
            hit = args[0].version == "bad"
            if hit and stage == "confirm":
                hit = bool((args[0].signals["ts_ms"][args[3]] >= at(5, 0)).any())
        if hit:
            raised.append(stage)
            raise error("壊れた")
        return original(*args, **kwargs)

    monkeypatch.setattr(portfolio, name, broken)
    return raised


@pytest.mark.parametrize("stage", ["signals", "prices", "select"])
def test_one_failure_does_not_lose_the_trial(tmp_path, monkeypatch, stage):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        two_versions(store, root)
        raised = break_stage(monkeypatch, stage)
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS)
    assert raised
    assert record["status"] == "ok", record["reason"]
    assert [row["version"] for row in record["chosen"]] == ["good"]
    rows = {row["version"]: row for row in record["candidates"]}
    assert len(record["candidates"]) == 2
    assert rows["bad"]["status"] == "rejected"
    assert "RuntimeError: 壊れた" in rows["bad"]["reason"]


# {
#   "責務": {"judged_run": "2つの版の組み合わせの試行を記録する"},
#   "処理": ["2つの版を保存し、指定がなければ短い期間でも判定する設定で実行する"],
#   "引数": {"folder": "保存先のフォルダ", "config": "設定"},
#   "戻り値": {"record": "記録した試行"}
# }
def judged_run(folder, config=None):
    folder.mkdir()
    root = folder / "models"
    config = config or make_config(confirm_min_days=1)
    with Store(folder / "db.sqlite3") as store:
        two_versions(store, root)
        record = portfolio.run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
        assert store.trials()[-1]["status"] == record["status"]
    return record


def test_confirm_failure_does_not_reselect(tmp_path, monkeypatch):
    normal = judged_run(tmp_path / "normal")
    assert normal["adopted"] is True
    assert "bad" in [row["version"] for row in normal["chosen"]]
    raised = break_stage(monkeypatch, "confirm")
    record = judged_run(tmp_path / "broken")
    # 失敗した模擬は1回だけで、選び直さない
    assert raised == ["confirm"]
    assert record["status"] == "failed"
    assert record["adopted"] is False
    assert "確かめる期間" in record["reason"]
    assert "RuntimeError: 壊れた" in record["reason"]
    assert [row["version"] for row in record["failed_versions"]] == ["bad"]
    assert "RuntimeError: 壊れた" in record["failed_versions"][0]["reason"]
    # 選ぶ期間の結果と選んだ版は、診断のために残す
    for key in ("chosen", "select", "periods", "tried_conditions", "candidates"):
        assert record[key] == normal[key], key
    assert "confirm" not in record and "research" not in record


def test_confirm_failure_without_a_version_keeps_the_selection(tmp_path, monkeypatch):
    normal = judged_run(tmp_path / "normal")
    original = portfolio.simulate_account

    def broken(*args, **kwargs):
        if not kwargs.get("research"):
            raise RuntimeError("壊れた")
        return original(*args, **kwargs)

    monkeypatch.setattr(portfolio, "simulate_account", broken)
    record = judged_run(tmp_path / "broken")
    assert record["status"] == "failed"
    assert record["adopted"] is False
    assert "RuntimeError: 壊れた" in record["reason"]
    assert record["chosen"] == normal["chosen"]
    assert record["select"] == normal["select"]


@pytest.mark.parametrize("by_version", [True, False])
def test_research_failure_does_not_change_judgement(tmp_path, monkeypatch, by_version):
    normal = judged_run(tmp_path / "normal")
    original = portfolio.simulate_account

    def broken(*args, **kwargs):
        if kwargs.get("research"):
            if not by_version:
                raise RuntimeError("壊れた")
            kwargs["failed"].append((args[0][0].candidate, "RuntimeError: 壊れた"))
        return original(*args, **kwargs)

    monkeypatch.setattr(portfolio, "simulate_account", broken)
    record = judged_run(tmp_path / "broken")
    assert record["status"] == "ok", record["reason"]
    for key in ("adopted", "chosen", "select", "confirm", "periods", "candidates"):
        assert record[key] == normal[key], key
    for name in ("select", "confirm"):
        assert set(record["research"][name]) == {"reason"}
        assert "RuntimeError: 壊れた" in record["research"][name]["reason"]


def test_short_confirm_period_is_not_adopted(tmp_path):
    judged = judged_run(tmp_path / "judged")
    days = judged["confirm"]["days"]
    assert 0 < days < 60
    assert judged["adopted"] is True and "unjudged" not in judged
    # ちょうど下限の日数は判定する
    exact = judged_run(tmp_path / "exact", make_config(confirm_min_days=days))
    assert exact["adopted"] is True and "unjudged" not in exact
    for minimum in (days + 1, 60):
        record = judged_run(tmp_path / f"short{minimum}", make_config(confirm_min_days=minimum))
        assert record["status"] == "ok", record["reason"]
        assert record["adopted"] is False
        assert record["confirm"]["criteria"]["adopted"] is False
        assert record["unjudged"] == {
            "reason": "確かめる期間が短い",
            "days": days,
            "min_days": minimum,
        }
        assert record["chosen"] == judged["chosen"]


def test_rate_price_failure_removes_only_that_currency(tmp_path, monkeypatch):
    root = tmp_path / "models"
    days = 6
    with Store(tmp_path / "db.sqlite3") as store:
        two_versions(store, root)
        arrays = signal_arrays(days, {at(0, 10): 1})
        save_version(root, "usd", arrays, symbol="EUR_USD", horizon=60)
        inputs = {"source": "gmo_fx", "symbol": "EUR_USD", "others": {}}
        save_train_trial(store, "usd", symbol="EUR_USD", horizon_min=60, input=inputs)
        store_quotes(store, moving_series(days, price=1.1), "gmo_fx", "EUR_USD")
        original = portfolio.load_series

        # USD_JPYは円に直す値にも版の入力にも使う
        def broken(*args, **kwargs):
            if args[2] == "USD_JPY":
                raise OSError("読めない")
            return original(*args, **kwargs)

        monkeypatch.setattr(portfolio, "load_series", broken)
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS)
    assert record["status"] == "ok", record["reason"]
    rows = {row["version"]: row for row in record["candidates"]}
    assert rows["usd"]["status"] == rows["good"]["status"] == "rejected"
    assert "OSError: 読めない" in rows["usd"]["reason"]
    assert rows["bad"]["status"] == "ok"


def test_trial_fails_only_without_any_candidate(tmp_path, monkeypatch):
    root = tmp_path / "models"

    def broken(*args, **kwargs):
        raise RuntimeError("壊れた")

    with Store(tmp_path / "db.sqlite3") as store:
        two_versions(store, root)
        monkeypatch.setattr(portfolio, "_trade_table", broken)
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS)
        assert store.trials()[-1]["status"] == "failed"
    assert record["status"] == "failed"
    assert [row["status"] for row in record["candidates"]] == ["rejected"] * 2


@pytest.mark.parametrize("stage", ["signals", "prices", "select"])
def test_interrupt_stops_the_portfolio(tmp_path, monkeypatch, stage):
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        two_versions(store, root)
        break_stage(monkeypatch, stage, KeyboardInterrupt)
        with pytest.raises(KeyboardInterrupt):
            portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 10 * DAY_MS)


# {
#   "責務": {"quality_config": "合成の6日の足を判定できる、品質の基準の設定を作る"},
#   "処理": ["必要な日数を5日にして、休日をなくす"],
#   "引数": {},
#   "戻り値": {"config": "データ収集の設定"}
# }
def quality_config():
    return replace(load_config(DEFAULT_TOML), required_days=5, fx_holidays=())


# {
#   "責務": {"quality_run": "指定の欠けを持つ2つの版で、品質を調べる組み合わせの試行を記録する"},
#   "処理": ["2つの版を保存して、足の最後の時刻を現在として実行する"],
#   "引数": {"folder": "保存先のフォルダ", "gaps": "USD_JPYで足を除く時刻", "config": "品質の設定"},
#   "戻り値": {"record": "記録した試行"}
# }
def quality_run(folder, gaps, config):
    root = folder / "models"
    with Store(folder / "db.sqlite3") as store:
        two_versions(store, root, gaps=gaps)
        return portfolio.run_portfolio(
            store, root, CONFIG, "gmo_fx", T0 + 6 * DAY_MS, data_config=config
        )


# {
#   "責務": {
#     "test_symbol_failing_quality_is_not_a_candidate":
#       "品質の判定で対象外の銘柄が候補にならないことを確かめる"
#   },
#   "処理": ["欠けの多い銘柄を含めて実行し、理由と判定の記録を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_symbol_failing_quality_is_not_a_candidate(tmp_path):
    gaps = tuple(at(2, 12) + number * MINUTE_MS for number in range(300))
    record = quality_run(tmp_path, gaps, quality_config())
    assert record["status"] == "ok", record["reason"]
    assert record["quality_checked"] is True
    rows = {row["version"]: row for row in record["candidates"]}
    assert rows["good"]["status"] == "rejected"
    assert rows["good"]["reason"].startswith("品質の判定で対象外: gmo_fx USD_JPY")
    assert "欠け" in rows["good"]["reason"]
    assert rows["bad"]["status"] == "ok"
    assert "good" not in [row["version"] for row in record["chosen"]]
    verdicts = {(item["source"], item["symbol"]): item["verdict"] for item in record["quality"]}
    assert verdicts == {("gmo_fx", "USD_JPY"): "no", ("gmo_fx", "EUR_JPY"): "yes"}


# {
#   "責務": {
#     "test_portfolio_without_quality_settings_is_marked":
#       "品質を調べない実行は、そのことを記録することを確かめる"
#   },
#   "処理": ["品質の設定なしで実行する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_portfolio_without_quality_settings_is_marked(tmp_path):
    record = quality_run(tmp_path, (), None)
    assert record["status"] == "ok", record["reason"]
    assert record["quality_checked"] is False
    assert "quality" not in record


# {
#   "責務": {
#     "test_portfolio_fails_when_every_symbol_fails_quality":
#       "全部の銘柄が対象外なら失敗の試行にすることを確かめる"
#   },
#   "処理": ["必要な日数を長くして実行する"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_portfolio_fails_when_every_symbol_fails_quality(tmp_path):
    config = replace(quality_config(), required_days=100)
    record = quality_run(tmp_path, (), config)
    assert record["status"] == "failed"
    assert "品質の判定を通る候補の版がありません" in record["reason"]
    assert [row["status"] for row in record["candidates"]] == ["rejected"] * 2
    assert all("期間が足りません" in row["reason"] for row in record["candidates"])


# {
#   "責務": {
#     "test_quality_error_removes_only_that_symbol":
#       "品質の判定の失敗はその銘柄だけを除くことを確かめる"
#   },
#   "処理": ["1つの銘柄の判定を失敗させて実行する"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_quality_error_removes_only_that_symbol(tmp_path, monkeypatch):
    original = portfolio.symbol_quality

    # {
    #   "責務": {"broken": "USD_JPYの品質の判定だけを失敗させる"},
    #   "処理": ["対象の銘柄なら失敗し、他は元の関数を呼ぶ"],
    #   "引数": {"args": "元の関数の引数"},
    #   "戻り値": {"quality": "元の関数の結果"},
    #   "エラー": {"OSError": "対象の銘柄"}
    # }
    def broken(*args):
        if args[3] == "USD_JPY":
            raise OSError("読めない")
        return original(*args)

    monkeypatch.setattr(portfolio, "symbol_quality", broken)
    record = quality_run(tmp_path, (), quality_config())
    assert record["status"] == "ok", record["reason"]
    rows = {row["version"]: row for row in record["candidates"]}
    assert "品質を判定できません" in rows["good"]["reason"]
    assert "OSError: 読めない" in rows["good"]["reason"]
    assert rows["bad"]["status"] == "ok"


# {
#   "責務": {"two_venues": "同じ時刻にBTCの買いの合図を持つ、2つの取引先の版を口座で模擬する"},
#   "処理": ["取引先ごとに費用と期待値の大きさを指定した版を作り、同じ価格で模擬する"],
#   "引数": {
#     "gmo": "gmo_cryptoの(費用, 期待値の大きさ)", "bitflyer": "bitFlyerの(費用, 期待値の大きさ)",
#     "lots": "最小数量の設定"
#   },
#   "戻り値": {"result": "口座の模擬の結果"}
# }
def two_venues(gmo, bitflyer, lots=None):
    entry = at(0, 10)
    chosen, prices = [], {}
    # 版の順に結果が左右されないことを確かめるため、bitFlyerを先に並べる
    for venue, (cost, size) in (("bitflyer", bitflyer), ("gmo_crypto", gmo)):
        arrays = signal_arrays(1, {entry: (1, size)}, cost=cost)
        candidate = make_candidate(venue, "BTC_JPY", arrays, venue=venue)
        chosen.append(Chosen(candidate, options()))
        prices[price_key(venue, "BTC_JPY")] = moving_series(1)
    return run(chosen, prices, 1, make_config(lot_sizes=lots or {}))


# {
#   "責務": {
#     "test_same_asset_prefers_the_cheaper_venue":
#       "同じ通貨は費用の小さい取引先を先にすることを確かめる"
#   },
#   "処理": ["2つの取引先の合図を模擬して、建った版を調べる"],
#   "引数": {
#     "gmo": "GMOコインの費用と期待値",
#     "bitflyer": "bitFlyerの費用と期待値",
#     "winner": "建つ版"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("gmo", "bitflyer", "winner"),
    [
        # 費用が同じなら、期待値÷費用が小さくてもGMOコイン
        ((0.01, 1.0), (0.01, 9.0), "gmo_crypto"),
        # 費用が小さい取引先は、期待値÷費用が小さくても先
        ((0.01, 1.0), (0.02, 9.0), "gmo_crypto"),
        ((0.02, 9.0), (0.01, 1.0), "bitflyer"),
        # 計算の誤差の差は、同じ費用とみなす
        ((0.01 + 1e-15, 1.0), (0.01, 9.0), "gmo_crypto"),
    ],
)
def test_same_asset_prefers_the_cheaper_venue(gmo, bitflyer, winner):
    result = two_venues(gmo, bitflyer)
    assert [position["version"] for position in result.positions] == [winner]
    assert result.skipped["symbol_busy"] == 1


# {
#   "責務": {
#     "test_other_venue_is_used_when_the_preferred_one_cannot_open":
#       "先の取引先で建てられない場合は、もう一方を使うことを確かめる"
#   },
#   "処理": ["先の取引先の最小数量を大きくして模擬する"],
#   "引数": {},
#   "戻り値": []
# }
def test_other_venue_is_used_when_the_preferred_one_cannot_open():
    result = two_venues((0.01, 1.0), (0.02, 1.0), lots={"gmo_crypto": {"BTC_JPY": 1e9}})
    assert [position["version"] for position in result.positions] == ["bitflyer"]
    assert result.skipped["lot"] == 1


# {
#   "責務": {
#     "test_venue_preference_keeps_the_rank_order_between_assets":
#       "違う通貨どうしは期待値÷費用の順であることを確かめる"
#   },
#   "処理": ["2つの通貨の合図を模擬して、建った順を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_venue_preference_keeps_the_rank_order_between_assets():
    entry = at(0, 10)
    chosen, prices = [], {}
    # 予算の上限で全部は建たないので、順位の高い通貨から建つ
    for version, venue, symbol, size in (
        ("low", "gmo_crypto", "ETH_JPY", 1.0),
        ("high", "bitflyer", "XRP_JPY", 5.0),
    ):
        arrays = signal_arrays(1, {entry: (1, size)})
        chosen.append(Chosen(make_candidate(version, symbol, arrays, venue=venue), options()))
        prices[price_key(venue, symbol)] = moving_series(1)
    result = run(chosen, prices, 1)
    assert [position["version"] for position in result.positions] == ["high", "low"]


# {
#   "責務": {
#     "test_venue_preference_orders_assets_by_their_best_signal":
#       "通貨の順は、その通貨の一番順位の高い合図で決まることを確かめる"
#   },
#   "処理": [
#     "BTCは、費用の小さい取引先の順位が低く、もう一方の順位が一番高い版にする",
#     "XRPはその間の順位にして、建った順を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_venue_preference_orders_assets_by_their_best_signal():
    entry = at(0, 10)
    chosen, prices = [], {}
    # 順位(期待値÷費用)は、bitFlyerのBTCが450、XRPが300、GMOコインのBTCが100
    for version, venue, symbol, cost, size in (
        ("btc_cheap", "gmo_crypto", "BTC_JPY", 0.01, 1.0),
        ("btc_best", "bitflyer", "BTC_JPY", 0.02, 9.0),
        ("xrp", "gmo_crypto", "XRP_JPY", 0.01, 3.0),
    ):
        arrays = signal_arrays(1, {entry: (1, size)}, cost=cost)
        chosen.append(Chosen(make_candidate(version, symbol, arrays, venue=venue), options()))
        prices[price_key(venue, symbol)] = moving_series(1)
    result = run(chosen, prices, 1)
    assert [position["version"] for position in result.positions] == ["btc_cheap", "xrp"]


# {
#   "責務": {
#     "test_btc_quoted_symbol_is_converted_with_the_same_venue":
#       "BTC建ての銘柄を同じ取引先のBTC_JPYで円にすることを確かめる"
#   },
#   "処理": ["取引額と損益を手計算と比べ、値がない場合は建てないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_btc_quoted_symbol_is_converted_with_the_same_venue():
    entry = at(0, 10)
    pair = moving_series(1, price=0.05, moves={entry + 5 * MINUTE_MS: 0.001}, spread=0.00001)
    arrays = signal_arrays(1, {entry: 1}, stop=0.002, cost=0.0001)
    candidate = make_candidate("ethbtc", "ETH_BTC", arrays, venue="bitflyer")
    config = make_config(lot_sizes={})
    trade = execute(
        pair,
        int(np.searchsorted(pair.ts_ms, entry - MINUTE_MS)),
        1,
        0.002,
        0.001,
        15,
        Plan("market", 0.0, 5),
        Costs(config.fee_rates["bitflyer"], config.slippage_spreads),
    )
    # 決済の足の開始から円の値が2倍になる。決済の時刻に終わった足までの値は1000万円
    btc = moving_series(1, price=10_000_000.0, moves={trade.exit_ms: 10_000_000.0})
    prices = {price_key("bitflyer", "ETH_BTC"): pair, price_key("bitflyer", "BTC_JPY"): btc}
    result = run([Chosen(candidate, options())], prices, 1, config)
    amount = min(0.02 * BUDGET * 0.05 / 0.0021, 0.4 * BUDGET)
    units = amount / (0.05 * 10_000_000.0)
    assert result.positions[0]["units"] == pytest.approx(units)
    assert result.positions[0]["amount"] == pytest.approx(amount)
    assert result.trades[0].pnl_rate == pytest.approx(
        units * trade.pnl_rate * trade.entry_price * 10_000_000.0
    )
    # 同じ取引先のBTC_JPYがなければ建てない。gmo_fxの値は使わない
    other = {price_key("bitflyer", "ETH_BTC"): pair, price_key("gmo_fx", "BTC_JPY"): btc}
    result = run([Chosen(candidate, options())], other, 1, config)
    assert result.positions == []
    assert result.skipped["no_rate"] == 1


# {
#   "責務": {
#     "test_btc_rate_prices_are_loaded_from_the_same_venue":
#       "円に直す値の足を同じ取引先から読むことを確かめる"
#   },
#   "処理": ["読み込む価格のキーと、読めない場合の理由を調べる"],
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_btc_rate_prices_are_loaded_from_the_same_venue(tmp_path, monkeypatch):
    arrays = signal_arrays(2, {at(0, 10): 1})
    table = {str(hour): 0.001 for hour in range(24)}
    candidate = make_candidate("v", "ETH_BTC", arrays, venue="bitflyer", spread_table=table)
    with Store(tmp_path / "db.sqlite3") as store:
        store_trades(store, moving_series(2, price=0.05), "bitflyer", "ETH_BTC")
        store_trades(store, moving_series(2, price=10_000_000.0), "bitflyer", "BTC_JPY")
        prices = portfolio.load_prices(store, [candidate], CONFIG)
        assert set(prices) == {
            price_key("bitflyer", "ETH_BTC"),
            price_key("bitflyer", "BTC_JPY"),
        }
        assert prices[price_key("bitflyer", "BTC_JPY")].close[0] == pytest.approx(10_000_000.0)
        original = portfolio.load_series

        # {
        #   "責務": {"broken": "BTC_JPYの読み込みだけを失敗させる"},
        #   "処理": ["対象の銘柄なら失敗し、他は元の関数を呼ぶ"],
        #   "引数": {"args": "元の関数の引数", "kwargs": "元の関数の名前付きの引数"},
        #   "戻り値": {"series": "元の関数の結果"},
        #   "エラー": {"OSError": "対象の銘柄"}
        # }
        def broken(*args, **kwargs):
            if args[2] == "BTC_JPY":
                raise OSError("読めない")
            return original(*args, **kwargs)

        monkeypatch.setattr(portfolio, "load_series", broken)
        failures = {}
        prices = portfolio.load_prices(store, [candidate], CONFIG, failures=failures)
    reason = portfolio._price_problem(candidate, prices, failures)
    assert reason.startswith("円に直す値の価格を読めません: bitflyer:BTC_JPY")


# {
#   "責務": {
#     "test_candidate_rows_record_the_spread_of_trades":
#       "候補の行に1件の損益のぶれを記録することを確かめる"
#   },
#   "処理": ["取引が複数の版と1件の版を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_candidate_rows_record_the_spread_of_trades():
    found, prices = greedy_case()
    result = select(found, prices, GREEDY_CONFIG)
    rows = {row["version"]: row for row in result["candidates"]}
    assert all(row["std_trade_yen"] > 0 for row in rows.values())
    single = make_candidate("one", "AAA_JPY", signal_arrays(12, {at(0, 10): 1}))
    rows = select([single], prices, GREEDY_CONFIG)["candidates"]
    assert rows[0]["std_trade_yen"] is None


# 1日後の版の合図は、取引先の市場の時刻の決まりで、24時間後に決済する
def test_day_horizon_candidate_holds_overnight():
    entry = at(0, 9)
    series = moving_series(2)
    candidate = make_candidate(
        "day", "DDD_JPY", signal_arrays(2, {entry: 1}), venue="gmo_fx", horizon=11440
    )
    config = make_config(lot_sizes={})
    result = run(
        [Chosen(candidate, options())], {price_key("gmo_fx", "DDD_JPY"): series}, 2, config
    )
    (trade,) = result.trades
    assert (trade.entry_ms, trade.exit_ms) == (entry + MINUTE_MS, at(1, 9))
    assert trade.reason == "horizon"


# {
#   "責務": {"symbol_scenario": "今の数え方の全部の分岐を通る、版と価格と設定を作る"},
#   "処理": [
#     "乱数の値動きの3銘柄と円に直す値の足を作る",
#     "成行と指値、利益確定、時間幅の違う版に、乱数の合図を置く",
#     "日の損失で止まるように、上限を小さくする"
#   ],
#   "引数": {},
#   "戻り値": ["版と条件の一覧", "価格", "日数", "設定"]
# }
def symbol_scenario():
    days = 5
    rng = np.random.default_rng(5)

    # {
    #   "責務": {"walk": "乱数で上下する1分足を作る"},
    #   "処理": ["分ごとの乱数を累計して中値にし、高値と安値を前後に広げる"],
    #   "引数": {"price": "最初の中値", "size": "1分の値動きの大きさ", "spread": "スプレッド"},
    #   "戻り値": {"series": "1分足"}
    # }
    def walk(price, size, spread):
        base = moving_series(days, price=price, spread=spread)
        mid = price + np.cumsum(rng.normal(0.0, size, len(base.ts_ms)))
        return replace(base, open=mid, high=mid + size, low=mid - size, close=mid.copy())

    prices = {
        price_key("gmo_x", "AAA_JPY"): walk(100.0, 0.02, 0.001),
        price_key("gmo_x", "BBB_JPY"): walk(100.0, 0.02, 0.001),
        price_key("gmo_x", "EUR_USD"): walk(1.1, 0.0002, 0.00001),
        price_key("gmo_fx", "USD_JPY"): walk(150.0, 0.03, 0.001),
    }
    chosen = []
    for version, symbol, horizon, entry, width, stop in (
        ("a", "AAA_JPY", 15, "market", 0.0, 0.3),
        ("b", "AAA_JPY", 60, "limit", 1.5, 0.5),
        ("c", "BBB_JPY", 240, "market", 3.0, 0.8),
        ("d", "BBB_JPY", 1440, "limit", 0.0, 1.0),
        ("e", "EUR_USD", 60, "market", 0.0, 0.004),
    ):
        trades = {}
        for day in range(days):
            for step in range(24):
                if rng.random() < 0.6:
                    side = 1 if rng.random() < 0.5 else -1
                    trades[at(day, 8, 30 * step)] = (side, float(rng.random() + 0.5))
        arrays = signal_arrays(days, trades, stop=stop, cost=stop / 100)
        candidate = make_candidate(version, symbol, arrays, horizon=horizon)
        chosen.append(Chosen(candidate, options(entry, width, hours=(14,))))
    config = make_config(lot_sizes={}, daily_loss_share=0.001)
    return chosen, prices, days, config


# 期待する値は、建玉の数え方を足す前のコードで同じ条件を実行して求めた
SYMBOL_DIGEST = "2b70b6d2dea7a09ce53119afd9fc947a10e929df0975ac5bec243652fe93e21e"


# {
#   "責務": {"account_digest": "口座の結果の全部を、比べられる1つの値にする"},
#   "処理": ["建玉、取引、日ごとの損益、建てなかった理由を文字にして、要約の値を求める"],
#   "引数": {"result": "口座の結果"},
#   "戻り値": {"digest": "SHA-256の値"}
# }
def account_digest(result):
    lines = [
        f"{item['version']},{item['symbol']},{item['open_ms']},{item['release_ms']},"
        f"{item['units']:.6f},{item['margin']:.4f},{item['risk']:.4f},{item['sized_by']},"
        f"{item['filled']},{item.get('pnl', 0.0):.4f}"
        for item in result.positions
    ]
    lines += [
        f"{item.entry_ms},{item.exit_ms},{item.direction},{item.entry_price:.9f},"
        f"{item.exit_price:.9f},{item.pnl_rate:.6f},{item.reason}"
        for item in result.trades
    ]
    lines += [f"{day},{value:.6f}" for day, value in result.daily["daily"]]
    lines += [f"{name},{count}" for name, count in sorted(result.skipped.items())]
    lines.append(f"{result.placed_limits},{result.filled_limits},{','.join(result.versions)}")
    return hashlib.sha256(";".join(lines).encode()).hexdigest()


def test_symbol_mode_unchanged():
    chosen, prices, days, config = symbol_scenario()
    result = run(chosen, prices, days, config)
    assert {"symbol_busy", "daily_loss", "opposite"} <= set(result.skipped)
    assert len(result.trades) > 30 and result.filled_limits > 0
    assert account_digest(result) == SYMBOL_DIGEST


# {
#   "責務": {"test_symbol_mode_is_the_default": "今の数え方を指定しても同じ結果になる"},
#   "処理": ["指定して模擬し、変更前の値と比べる。知らない数え方は誤りにする"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbol_mode_is_the_default():
    chosen, prices, days, config = symbol_scenario()
    result = run(chosen, prices, days, config, position_mode="symbol")
    assert account_digest(result) == SYMBOL_DIGEST
    assert result.opposite == 0
    with pytest.raises(ValueError):
        run(chosen, prices, days, config, position_mode="version")


# {
#   "責務": {"day_version": "1日後の版を作る"},
#   "処理": ["指定の時刻に合図を置いて、時間幅を11440にする"],
#   "引数": {
#     "version": "版", "trades": "予測の時刻と向き", "symbol": "銘柄", "days": "日数",
#     "venue": "取引先", "stop": "損切りの幅"
#   },
#   "戻り値": {"candidate": "版"}
# }
def day_version(version, trades, symbol="XXX_JPY", days=2, venue="gmo_x", stop=5.0):
    arrays = signal_arrays(days, trades, stop=stop)
    return make_candidate(version, symbol, arrays, venue=venue, horizon=11440)


def test_horizon_mode_two_positions():
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(2)}
    day = day_version("day", {at(0, 9): 1})
    other_day = day_version("day2", {at(0, 9): (1, 0.5)})
    short = make_candidate("short", "XXX_JPY", signal_arrays(2, {at(0, 9, 30): -1}))
    chosen = [
        Chosen(day, options(risk_share=0.005)),
        Chosen(other_day, options(risk_share=0.02)),
        Chosen(short, options()),
    ]
    single = run(chosen, prices, 2)
    assert [item["version"] for item in single.positions] == ["day"]
    assert single.skipped["symbol_busy"] == 2

    both = run(chosen, prices, 2, position_mode="horizon")
    # 同じ時間幅は1つまで。違う時間幅は、反対の向きでも持つ
    assert [item["version"] for item in both.positions] == ["day", "short"]
    assert both.skipped["symbol_busy"] == 1
    assert sorted(trade.direction for trade in both.trades) == [-1, 1]
    first, second = both.positions
    assert first["open_ms"] <= second["open_ms"] < first["release_ms"]
    assert both.opposite == 1

    # 同じ時刻の反対の向きは、同じ時間幅の中だけで建てない
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(1)}
    long = make_candidate("long", "XXX_JPY", signal_arrays(1, {at(0, 10): 1}), horizon=60)
    short = make_candidate("short", "XXX_JPY", signal_arrays(1, {at(0, 10): -1}))
    pair = [Chosen(long, options(risk_share=0.005)), Chosen(short, options())]
    assert run(pair, prices, 1).skipped["opposite"] == 2
    result = run(pair, prices, 1, position_mode="horizon")
    assert len(result.positions) == 2 and result.skipped["opposite"] == 0
    assert result.opposite == 1
    same = make_candidate("same", "XXX_JPY", signal_arrays(1, {at(0, 10): -1}), horizon=60)
    result = run(
        [Chosen(long, options()), Chosen(same, options())], prices, 1, position_mode="horizon"
    )
    assert result.positions == [] and result.skipped["opposite"] == 2


@pytest.mark.parametrize(
    ("stop", "shares", "sized", "skipped"),
    [
        # 損失の見込み: 1.2%の後は残りの0.8%まで、その後は残りがない
        (10.0, (0.012, 0.02, 0.02), ["risk", "risk"], "risk"),
        # 証拠金: 約29,850円の後は40%の枠の残りまで、その後は残りがない
        (2.0, (0.006, 0.02, 0.02), ["risk", "symbol"], "symbol"),
    ],
)
def test_horizon_mode_limits_sum(stop, shares, sized, skipped):
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(1)}
    chosen = []
    for number, (share, horizon) in enumerate(zip(shares, (240, 60, 15), strict=True)):
        arrays = signal_arrays(1, {at(0, 10, 5 * number): 1}, stop=stop)
        candidate = make_candidate(f"v{horizon}", "XXX_JPY", arrays, horizon=horizon)
        chosen.append(Chosen(candidate, options(risk_share=share)))
    result = run(chosen, prices, 1, position_mode="horizon")
    assert [item["sized_by"] for item in result.positions] == sized
    assert result.skipped[skipped] == 1
    assert sum(item["margin"] for item in result.positions) <= 0.4 * BUDGET * (1 + 1e-9)
    assert sum(item["risk"] for item in result.positions) <= 0.02 * BUDGET * (1 + 1e-9)
    # 決済して枠が戻れば、次の建玉は上限の全部を使える
    again = signal_arrays(1, {at(0, 10): 1, at(0, 16): 1}, stop=stop)
    candidate = make_candidate("again", "XXX_JPY", again)
    result = run([Chosen(candidate, options())], prices, 1, position_mode="horizon")
    first, second = result.positions
    assert second["margin"] == pytest.approx(first["margin"])


# {
#   "責務": {"stop_case": "1日後の建玉の値下がりで、日の損失の上限に当たる例を作る"},
#   "処理": [
#     "XXXの1日後の買いを9時に建てる版と、指定の時刻にYYYを買う版を作る",
#     "日の損失の上限を100円にする"
#   ],
#   "引数": {"moves": "XXXの段差", "later": "YYYの合図の予測の時刻"},
#   "戻り値": ["版と条件", "価格", "設定"]
# }
def stop_case(moves, later):
    prices = {
        price_key("gmo_x", "XXX_JPY"): moving_series(3, moves=moves),
        price_key("gmo_x", "YYY_JPY"): moving_series(3),
    }
    day = day_version("day", {at(0, 9): 1}, days=3, stop=50.0)
    arrays = signal_arrays(3, dict.fromkeys(later, 1), stop=50.0)
    other = make_candidate("other", "YYY_JPY", arrays)
    chosen = [Chosen(day, options()), Chosen(other, options())]
    return chosen, prices, make_config(lot_sizes={}, daily_loss_share=0.001)


# {
#   "責務": {"opened": "指定の版が建てた時刻を返す"},
#   "処理": ["建玉の記録を版で選ぶ"],
#   "引数": {"result": "口座の結果", "version": "版"},
#   "戻り値": {"times": "建てた時刻"}
# }
def opened(result, version="other"):
    return [item["open_ms"] for item in result.positions if item["version"] == version]


def test_day_loss_includes_unrealized():
    later = [at(0, 11)]
    # 建玉は約4000円で、5の値下がりは約200円の含み損
    chosen, prices, config = stop_case({at(0, 10): -5.0}, later)
    result = run(chosen, prices, 3, config)
    assert opened(result) == []
    assert result.skipped["daily_loss"] == 1
    # 値上がりの含み益では止めない
    chosen, prices, config = stop_case({at(0, 10): 5.0}, later)
    assert opened(run(chosen, prices, 3, config)) == later

    # 前の取引日の値下がりは、区切り(7時)の後の取引日の損失に数えない
    later = [at(1, 8), at(1, 9, 30)]
    chosen, prices, config = stop_case({at(0, 10): -5.0}, later)
    result = run(chosen, prices, 3, config)
    assert opened(result) == later
    # 損益の合計は大きな損でも、決済した日には区切りの後の分だけが入る
    assert sum(trade.pnl_rate for trade in result.trades) < -100
    # 区切りの後の値下がりは、持ち越した建玉の含み損で止める
    chosen, prices, config = stop_case({at(1, 7, 30): -5.0}, [at(1, 8)])
    result = run(chosen, prices, 3, config)
    assert opened(result) == [] and result.skipped["daily_loss"] == 1


def test_unrealized_uses_past_bar():
    later = [at(0, 11)]
    # 判定の時刻に始まる足の終値は、まだ分からない
    chosen, prices, config = stop_case({at(0, 11): -5.0}, later)
    assert opened(run(chosen, prices, 3, config)) == later
    chosen, prices, config = stop_case({at(0, 10, 59): -5.0}, later)
    assert opened(run(chosen, prices, 3, config)) == []
    # 区切りの時刻の判定は、区切りに始まる足を使わない
    chosen, prices, config = stop_case({at(1, 7): -5.0}, [at(1, 7)])
    assert opened(run(chosen, prices, 3, config)) == [at(1, 7)]


def test_day_trade_charges_carry_and_splits_days():
    series = moving_series(3, moves={at(0, 10): -1.0, at(1, 8): 2.0})
    prices = {price_key("gmo_x", "XXX_JPY"): series}
    day = day_version("day", {at(0, 9): 1}, days=3)
    config = replace(make_config(lot_sizes={}), fee_rates={"gmo_x": 0.001})
    result = simulate_account([Chosen(day, options())], prices, T0, T0 + 3 * DAY_MS, config)
    (trade,) = result.trades
    position = int(np.searchsorted(series.ts_ms, at(0, 9) - MINUTE_MS))
    expected = execute(
        series,
        position,
        1,
        5.0,
        2.5,
        11440,
        Plan("market", 0.0, 5),
        Costs(0.001, config.slippage_spreads),
        market="fx",
        carry=config.portfolio.carry.instrument("gmo_x", "XXX_JPY"),
    )
    yen = result.positions[0]["units"] * expected.entry_price
    assert trade.pnl_rate == pytest.approx(yen * expected.pnl_rate)
    assert [number for number, _ in trade.day_parts] == [number for number, _ in expected.day_parts]
    assert [value for _, value in trade.day_parts] == pytest.approx(
        [yen * value for _, value in expected.day_parts]
    )
    assert sum(value for _, value in trade.day_parts) == pytest.approx(trade.pnl_rate)
    first, second = (value for _, value in result.daily["daily"][:2])
    assert first < 0 < second


def test_day_entry_start_only():
    names = ("XXX_JPY", "YYY_JPY", "ZZZ_JPY")
    prices = {price_key("gmo_x", name): moving_series(3) for name in names}
    prices[price_key("gmo_crypto", "BTC_JPY")] = moving_series(3)
    noon = day_version("noon", {at(0, 12): 1}, days=3)
    morning = day_version("morning", {at(0, 9): 1}, symbol="YYY_JPY", days=3)
    short = make_candidate("short", "ZZZ_JPY", signal_arrays(3, {at(0, 12): 1}))
    # 暗号資産の日の初めは7時
    crypto = day_version(
        "crypto", {at(0, 9): 1, at(1, 7): 1}, symbol="BTC_JPY", days=3, venue="gmo_crypto"
    )
    versions = [noon, morning, short, crypto]
    result = run([Chosen(item, options(risk_share=0.01)) for item in versions], prices, 3)
    assert [(item["version"], item["open_ms"]) for item in result.positions] == [
        ("morning", at(0, 9)),
        ("short", at(0, 12)),
        ("crypto", at(1, 7)),
    ]
    anytime = replace(options(risk_share=0.01), day_entry="any")
    result = run([Chosen(item, anytime) for item in versions], prices, 3)
    assert {item["version"] for item in result.positions} == {
        "noon",
        "morning",
        "short",
        "crypto",
    }
    assert opened(result, "crypto") == [at(0, 9)]
    with pytest.raises(ValueError):
        replace(options(), day_entry="evening")
    with pytest.raises(ValueError):
        replace(options(), exit_rule="peak")


def test_trade_cache_separates_versions_and_carry():
    series = moving_series(1, moves={at(0, 10, 5): 5.0})
    prices = {price_key("gmo_x", "XXX_JPY"): series}
    made = []
    for version, ev in (("leaves", -900.0), ("stays", 900.0)):
        arrays = signal_arrays(1, {at(0, 10): 1}, stop=20.0)
        # 建てる行は同じで、向きのない行の期待値だけが違う
        arrays["ev"] = np.where(arrays["direction"] == 0, ev, arrays["ev"])
        made.append(make_candidate(version, "XXX_JPY", arrays, horizon=60))
    plan = replace(options(), exit_rule="repredict")
    config = replace(make_config(lot_sizes={}), fee_rates={"gmo_x": 0.0})
    cache = {}
    reasons = []
    for candidate in made:
        result = simulate_account(
            [Chosen(candidate, plan)], prices, T0, T0 + DAY_MS, config, cache=cache
        )
        reasons.append(result.trades[0].reason)
    # 同じ合図の値で建てても、予想し直す合図は版ごとに違う
    assert reasons == ["repredict", "horizon"]

    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(2)}
    day = day_version("day", {at(0, 9): 1})
    cache = {}
    values = []
    for rate in (0.0, 0.01):
        carry = replace(config.portfolio.carry, pay_rate={"*": {"buy": rate, "sell": rate}})
        changed = replace(config, portfolio=replace(config.portfolio, carry=carry))
        result = simulate_account(
            [Chosen(day, options())], prices, T0, T0 + 2 * DAY_MS, changed, cache=cache
        )
        values.append(result.trades[0].pnl_rate)
    assert values[1] < values[0]


# {
#   "責務": {"exit_case": "建てた後に上がってから下がる値動きの、版と価格を作る"},
#   "処理": [
#     "毎日10時に買い、3分後に0.7上がり、8分後に0.3、12分後に0.9下がる",
#     "建てない行の期待値を指定の値にする"
#   ],
#   "引数": {"ev": "建てない行の期待値"},
#   "戻り値": ["版", "価格", "行の指定"]
# }
def exit_case(ev):
    days = 4
    trades, moves = {}, {}
    for day in range(days):
        trades[at(day, 10)] = 1
        moves |= {at(day, 10, 3): 0.7, at(day, 10, 8): -0.3, at(day, 10, 12): -0.9}
        # 次の日も同じ値から始める
        moves[at(day, 12)] = 0.5
    series = moving_series(days, moves=moves)
    arrays = signal_arrays(days, trades, stop=1.0)
    arrays["ev"] = np.where(arrays["direction"] == 0, ev, arrays["ev"])
    candidate = make_candidate("v", "XXX_JPY", arrays)
    return candidate, series, np.ones(len(arrays["ts_ms"]), dtype=bool)


@pytest.mark.parametrize(
    ("ev", "rule", "widths"), [(100.0, "trail", (1.0, 0.5)), (0.0, "repredict", (0.0, 0.0))]
)
def test_choose_options_picks_a_better_exit(ev, rule, widths):
    candidate, series, mask = exit_case(ev)
    chosen = choose_options(candidate, series, mask, GREEDY_CONFIG)
    assert (chosen.entry, chosen.exit_rule, chosen.take_profit_atr) == ("market", rule, 0.0)
    assert (chosen.trail_start_atr, chosen.trail_gap_atr) == widths
    assert chosen.r_count == 4 and chosen.r_mean > 0


def test_choose_options_keeps_hold_on_a_tie_and_names_take_profit():
    arrays = signal_arrays(2, {at(0, 10): 1})
    mask = np.ones(len(arrays["ts_ms"]), dtype=bool)
    candidate = make_candidate("v", "XXX_JPY", arrays)
    chosen = choose_options(candidate, moving_series(2), mask, GREEDY_CONFIG)
    # 平らな価格は指値が約定せず、どの決済も同じなので、先の持ち切りになる
    assert (chosen.entry, chosen.exit_rule, chosen.day_entry) == ("limit", "hold", "start")
    # 利益確定の指値だけが利益を残す値動き
    series = moving_series(2, moves={at(0, 10, 3): 4.0, at(0, 10, 4): -6.0})
    arrays = signal_arrays(2, {at(0, 10): 1})
    arrays["ev"] = np.where(arrays["direction"] == 0, 100.0, arrays["ev"])
    candidate = make_candidate("v", "XXX_JPY", arrays)
    config = replace(
        GREEDY_CONFIG, portfolio=replace(GREEDY_CONFIG.portfolio, trail_start_atr=(5.0,))
    )
    chosen = choose_options(candidate, series, mask, config)
    assert (chosen.exit_rule, chosen.take_profit_atr) == ("take_profit", 1.5)


@pytest.mark.parametrize(("hour", "day_entry"), [(9, "start"), (12, "any")])
def test_choose_options_day_entry(hour, day_entry):
    days = 4
    trades = {at(day, hour): 1 for day in range(days)}
    moves = {at(day, hour, 30): 1.0 for day in range(days)}
    candidate = day_version("day", trades, days=days)
    mask = np.ones(len(candidate.signals["ts_ms"]), dtype=bool)
    series = moving_series(days, moves=moves)
    chosen = choose_options(candidate, series, mask, GREEDY_CONFIG)
    assert chosen.day_entry == day_entry


# 約定2通り×(利益確定なし、利益確定2幅、追いかける4通り、予想し直し)。1日後は建てる時刻2通り
@pytest.mark.parametrize(("horizon", "variants"), [(15, 16), (11440, 32)])
def test_select_counts_every_variant(horizon, variants):
    days = 8
    trades = {at(day, 9): 1 for day in range(days)}
    moves = {at(day, 9, 5): 0.5 + 0.01 * day for day in range(days)}
    arrays = signal_arrays(days, trades)
    candidate = make_candidate("v", "XXX_JPY", arrays, horizon=horizon)
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(days, moves=moves)}
    result = select([candidate], prices, GREEDY_CONFIG)
    assert result["candidates"][0]["eligible"]
    # 判定の1回、版の条件の全部、組み合わせに足す1回
    assert result["tried"] == 1 + variants + 1


def test_select_uses_the_position_mode(monkeypatch):
    found, prices = greedy_case()
    seen = []
    original = portfolio._run_account

    # {
    #   "責務": {"spy": "数え方を記録して、本物の模擬を呼ぶ"},
    #   "処理": ["指定がなければsymbolとする"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"result": "元の結果"}
    # }
    def spy(*args, **kwargs):
        seen.append(kwargs.get("position_mode", "symbol"))
        return original(*args, **kwargs)

    monkeypatch.setattr(portfolio, "_run_account", spy)
    settings = replace(GREEDY_CONFIG.portfolio, position_mode="horizon")
    config = replace(GREEDY_CONFIG, portfolio=settings)
    result = select(found, prices, config)
    assert seen[-1] == "horizon"
    seen.clear()
    portfolio._confirm(found, prices, config, result, [])
    portfolio._research(prices, config, result, set())
    assert seen == ["horizon"] * 3


def test_portfolio_records_unverified_carry(tmp_path):
    root = tmp_path / "models"
    days = 12
    trades = {at(day, 9): 1 for day in range(days)}
    moves = {at(day, 9, 30): 0.5 + 0.01 * day for day in range(days)}
    with Store(tmp_path / "db.sqlite3") as store:
        series = moving_series(days, moves=moves, spread=0.002)
        store_quotes(store, series, "gmo_fx", "USD_JPY")
        save_version(root, "day", signal_arrays(days, trades), horizon=11440)
        save_train_trial(store, "day", horizon_min=11440)
        record = portfolio.run_portfolio(store, root, CONFIG, "gmo_fx", T0 + 20 * DAY_MS)
    assert record["status"] == "ok", record["reason"]
    assert [item["version"] for item in record["chosen"]] == ["day"]
    assert record["chosen"][0]["day_entry"] == "start"
    assert record["carry_verified"] is False
    assert record["config"]["position_mode"] == "symbol"


# {
#   "責務": {"test_horizon_mode_risk_is_capped_by_the_trade_share": "損失の見込みの上限を確かめる"},
#   "処理": ["版の割合は同じ銘柄の分を引かずに使い、同じ銘柄の合計は1回の上限までにする"],
#   "引数": {},
#   "戻り値": []
# }
def test_horizon_mode_risk_is_capped_by_the_trade_share():
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(1)}
    chosen = []
    shares = (0.012, 0.005, 0.02)
    for number, (share, horizon) in enumerate(zip(shares, (240, 60, 15), strict=True)):
        arrays = signal_arrays(1, {at(0, 10, 5 * number): 1}, stop=10.0)
        candidate = make_candidate(f"v{horizon}", "XXX_JPY", arrays, horizon=horizon)
        chosen.append(Chosen(candidate, options(risk_share=share)))
    result = run(chosen, prices, 1, position_mode="horizon")
    # 2つ目は版の割合(500円)、3つ目は1回の上限(2000円)の残りの300円まで
    assert [item["sized_by"] for item in result.positions] == ["risk", "risk", "risk"]
    assert [item["risk"] for item in result.positions] == pytest.approx([1200.0, 500.0, 300.0])


# {
#   "責務": {
#     "test_usable_budget_ignores_unrealized_gains": "含み益で使える予算が増えないことを確認する"
#   },
#   "処理": ["確定した損の後に含み益の建玉を持ち、予算が先に効く取引の証拠金を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_usable_budget_ignores_unrealized_gains():
    prices = {
        price_key("gmo_x", "AAA_JPY"): moving_series(2, moves={at(0, 8, 3): -20.0}),
        price_key("gmo_x", "BBB_JPY"): moving_series(2, moves={at(0, 10): 30.0}),
        price_key("gmo_x", "CCC_JPY"): moving_series(2),
    }
    loser = make_candidate("loser", "AAA_JPY", signal_arrays(2, {at(0, 8): 1}, stop=10.0))
    holder = day_version("holder", {at(0, 9): 1}, symbol="BBB_JPY", stop=50.0)
    arrays = signal_arrays(2, {at(0, 11): 1}, stop=1.0)
    last = make_candidate("last", "CCC_JPY", arrays)
    config = make_config(
        lot_sizes={}, symbol_share=5.0, group_share=50.0, open_risk_share=5.0, daily_loss_share=0.9
    )
    chosen = [
        Chosen(loser, options(risk_share=0.02)),
        Chosen(holder, options(risk_share=0.2)),
        Chosen(last, options(risk_share=0.9)),
    ]
    result = run(chosen, prices, 2, config)
    lost, held, third = result.positions
    assert lost["pnl"] < -1000
    assert third["sized_by"] == "budget"
    assert third["margin"] == pytest.approx(BUDGET + lost["pnl"] - held["margin"])


# {
#   "責務": {
#     "test_unrealized_subtracts_the_entry_fee": "評価損益が建てた手数料を引くことを確認する"
#   },
#   "処理": ["値動きのない建玉で、手数料の有無による停止を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_unrealized_subtracts_the_entry_fee():
    later = [at(0, 11)]
    chosen, prices, config = stop_case({}, later)
    assert opened(run(chosen, prices, 3, config)) == later
    # 値動きがなくても、建てた手数料(約4000円の5%)で上限の100円を超える
    config = replace(config, fee_rates=dict(config.fee_rates) | {"gmo_x": 0.05})
    result = run(chosen, prices, 3, config)
    assert opened(result) == [] and result.skipped["daily_loss"] == 1


# {
#   "責務": {"test_unrealized_converts_to_yen": "円以外の評価損益を円に直すことを確認する"},
#   "処理": ["EUR_USDの値下がりで日の損失の停止を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_unrealized_converts_to_yen():
    prices = {
        price_key("gmo_x", "EUR_USD"): moving_series(
            2, price=1.1, moves={at(0, 10): -0.01}, spread=0.00001
        ),
        price_key("gmo_fx", "USD_JPY"): moving_series(2, price=150.0),
        price_key("gmo_x", "YYY_JPY"): moving_series(2),
    }
    day = day_version("day", {at(0, 9): 1}, symbol="EUR_USD", stop=0.05)
    other = make_candidate("other", "YYY_JPY", signal_arrays(2, {at(0, 11): 1}, stop=50.0))
    config = make_config(lot_sizes={}, daily_loss_share=0.001)
    result = run([Chosen(day, options()), Chosen(other, options())], prices, 2, config)
    # 0.01の値下がりはドルでは100未満で、円では上限の100円を超える
    assert 100 / 150 < result.positions[0]["units"] * 0.01 < 100
    assert opened(result) == [] and result.skipped["daily_loss"] == 1


# {
#   "責務": {"test_unrealized_nets_gains_and_losses": "含み益と含み損を足し合わせることを確認する"},
#   "処理": ["益と損の建玉を持つ場合と、損だけの場合を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_unrealized_nets_gains_and_losses():
    later = at(0, 11)
    prices = {
        price_key("gmo_x", "XXX_JPY"): moving_series(2, moves={at(0, 10): -5.0}),
        price_key("gmo_x", "ZZZ_JPY"): moving_series(2, moves={at(0, 10): 4.0}),
        price_key("gmo_x", "YYY_JPY"): moving_series(2),
    }
    down = day_version("down", {at(0, 9): 1}, stop=50.0)
    up = day_version("up", {at(0, 9): 1}, symbol="ZZZ_JPY", stop=50.0)
    other = make_candidate("other", "YYY_JPY", signal_arrays(2, {later: 1}, stop=50.0))
    chosen = [Chosen(item, options()) for item in (down, up, other)]
    config = make_config(lot_sizes={}, daily_loss_share=0.001)
    # 約200円の含み損と約160円の含み益で、合計は上限の100円より小さい
    assert opened(run(chosen, prices, 2, config)) == [later]
    assert opened(run([chosen[0], chosen[2]], prices, 2, config)) == []


# {
#   "責務": {
#     "test_unrealized_ignores_a_limit_not_yet_filled":
#       "約定していない指値を評価しないことを確認する"
#   },
#   "処理": ["判定の時刻より後に約定する指値で停止しないことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_unrealized_ignores_a_limit_not_yet_filled():
    decided, filled = at(0, 9), at(0, 9, 5)
    prices = {
        price_key("gmo_x", "XXX_JPY"): moving_series(2, moves={filled: -0.5}),
        price_key("gmo_x", "YYY_JPY"): moving_series(2),
    }
    day = day_version("day", {decided: 1}, stop=50.0)
    other = make_candidate("other", "YYY_JPY", signal_arrays(2, {filled: 1}, stop=50.0))
    config = make_config(lot_sizes={}, daily_loss_share=0.0001)
    config = replace(config, fee_rates=dict(config.fee_rates) | {"gmo_x": 0.01})
    chosen = [Chosen(day, options(entry="limit")), Chosen(other, options())]
    result = run(chosen, prices, 2, config)
    # 約定の足は判定の時刻(9時5分)に始まるので、手数料の分もまだ数えない
    assert result.trades[result.versions.index("day")].entry_ms == filled
    assert opened(result) == [filled]


# {
#   "責務": {
#     "test_select_drops_reprediction_memos_after_each_version":
#       "版ごとの使い回しを判定の後に捨てることを確認する"
#   },
#   "処理": ["判定の前後の使い回しの表を記録して調べる"],
#   "引数": {"monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_select_drops_reprediction_memos_after_each_version(monkeypatch):
    days = 8
    trades = {at(day, 9): 1 for day in range(days)}
    moves = {at(day, 9, 5): 0.5 + 0.01 * day for day in range(days)}
    arrays = signal_arrays(days, trades)
    found = [make_candidate(f"v{number}", "XXX_JPY", arrays) for number in range(3)]
    prices = {price_key("gmo_x", "XXX_JPY"): moving_series(days, moves=moves)}
    seen, shared, used = [], [], []
    original = portfolio._assess

    # {
    #   "責務": {"spy": "判定の前後の使い回しの表を記録して、本物の判定を呼ぶ"},
    #   "処理": ["前は版の名前を持つキー、後は版のキーがあるかと共有の数を残す"],
    #   "引数": {"args": "元の引数。最後が使い回しの表"},
    #   "戻り値": {"result": "元の結果"}
    # }
    def spy(*args):
        cache = args[-1]
        seen.append([key for key in cache if key[-1] is not None])
        shared.append(sum(key[-1] is None for key in cache))
        result = original(*args)
        used.append(any(key[-1] == args[0].version for key in cache))
        return result

    monkeypatch.setattr(portfolio, "_assess", spy)
    select(found, prices, GREEDY_CONFIG)
    assert used == [True, True, True]
    assert seen == [[], [], []]
    # 版をまたいで使える結果は残す
    assert shared[0] == 0 and shared[1] > 0


# 倍率の段階を入れる前の口座の模擬の結果の要約。値は変更前のportfolio.pyで作った
UNTIERED_DIGESTS = {
    (False, "symbol"): "0281e90429c37ebed1227cd77598e63bda42d534f97312d60cb76c3b78a735ce",
    (False, "horizon"): "ef4f391654fbda04b982a144d598297417f7b83c956bb8e23a67116fe6ca4a95",
    (True, "symbol"): "cc5bb99c4af8fd68b825485723a94da2aacbd96fb99eda1c9d997e4d3d83ceaa",
    (True, "horizon"): "05b75ac503d7f48cebe8ac023e934884e46a120fc2008a118883c23e18ad6ed0",
}


# {
#   "責務": {"mixed_case": "区分、時間幅、建て方の違う版を混ぜた、口座の模擬の入力を作る"},
#   "処理": [
#     "銘柄ごとに、7分ごとに乱数の段差がある1分足を作る",
#     "版ごとに、乱数の時刻、向き、期待値の合図を作る"
#   ],
#   "引数": {},
#   "戻り値": ["版と条件の一覧", "価格", "日数", "設定"]
# }
def mixed_case():
    days = 6
    rng = np.random.default_rng(21)
    specs = [
        ("usd60", "gmo_fx", "USD_JPY", 60, 150.0, options()),
        ("usd1d", "gmo_fx", "USD_JPY", 1440, 150.0, replace(options(), day_entry="any")),
        ("eur15", "gmo_fx", "EUR_USD", 15, 100.0, options("limit", risk_share=0.012)),
        ("btc60", "gmo_crypto", "BTC_JPY", 60, 100.0, options(hours=(11, 12))),
        ("fxbtc", "bitflyer", "FX_BTC_JPY", 15, 100.0, options(take_profit_atr=1.5)),
        ("spot", "bitflyer", "ETH_JPY", 240, 100.0, options(risk_share=0.008)),
    ]
    chosen, prices = [], {}
    for version, venue, symbol, horizon, price, chosen_options in specs:
        key = price_key(venue, symbol)
        if key not in prices:
            moves = {
                T0 + minute * MINUTE_MS: float(rng.normal(0.0, 0.6))
                for minute in range(0, days * 1440, 7)
            }
            prices[key] = moving_series(days, price=price, moves=moves)
        rows = rng.choice(days * 288, size=260, replace=False)
        trades = {
            T0 + int(row) * STEP_MS: (int(rng.choice((-1, 1))), float(rng.uniform(0.02, 0.5)))
            for row in np.sort(rows)
        }
        stop = float(rng.uniform(0.4, 8.0))
        arrays = signal_arrays(days, trades, stop=stop)
        candidate = make_candidate(version, symbol, arrays, venue=venue, horizon=horizon)
        chosen.append(Chosen(candidate, chosen_options))
    leverage = {"fx": 3.0, "crypto_margin": 2.0, "crypto_spot": 1.0}
    lots = {"gmo_fx": {"*": 1}, "gmo_crypto": {"BTC_JPY": 0.001}}
    config = make_config(research_leverage=leverage, lot_sizes=lots)
    return chosen, prices, days, config


# {
#   "責務": {"rounded": "結果の値を、小数を有効12桁の文にした値にする"},
#   "処理": ["表と一覧は中の値も同じようにする"],
#   "引数": {"value": "結果の値"},
#   "戻り値": {"plain": "JSONにできる値"}
# }
def rounded(value):
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(item) for item in value]
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | np.integer):
        return int(value)
    return f"{float(value):.12g}"


# {
#   "責務": {"result_digest": "口座の模擬の結果の全部を、1つの要約の値にする"},
#   "処理": ["全部の項目を丸めて、キーの順のJSONのSHA256にする"],
#   "引数": {"result": "口座の模擬の結果"},
#   "戻り値": {"digest": "SHA256の16進の文"}
# }
# {
#   "責務": {"_without_traded_win": "日ごとの成績から、後で足した取引した日の勝ちの割合を除く"},
#   "処理": ["辞書なら鍵を除き、一覧なら中の辞書ごとに除く"],
#   "引数": {"value": "日ごとの成績"},
#   "戻り値": {"value": "除いた値"}
# }
def _without_traded_win(value):
    if isinstance(value, dict):
        return {k: _without_traded_win(v) for k, v in value.items() if k != "traded_win_day_ratio"}
    if isinstance(value, list):
        return [_without_traded_win(item) for item in value]
    return value


def result_digest(result):
    values = {
        # 重み付けなし(重み1)の結果は、重みの項目が増える前と同じ内容にする
        "trades": [
            {k: v for k, v in asdict(trade).items() if k != "weight" or v != 1.0}
            for trade in result.trades
        ],
        "versions": result.versions,
        "positions": [
            {k: v for k, v in position.items() if k != "weight" or v != 1.0}
            for position in result.positions
        ],
        # 取引した日の勝ちの割合(2026-12-01に追加)は、増える前と同じ内容にするため除く
        "daily": _without_traded_win(result.daily),
        "placed": result.placed_limits,
        "filled": result.filled_limits,
        "skipped": dict(result.skipped),
        "unlotted": result.unlotted,
        "opposite": result.opposite,
    }
    text = json.dumps(rounded(values), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


# {
#   "責務": {"fixed_tiers": "全部の行が同じ段階になる、段階の表を作る"},
#   "処理": ["境目のない1つの区分にする"],
#   "引数": {"tier": "段階"},
#   "戻り値": {"table": "tier_ofが読める表"}
# }
def fixed_tiers(tier):
    return {"edges": [], "bins": [{"tier": tier}]}


@pytest.mark.parametrize("position_mode", ["symbol", "horizon"])
@pytest.mark.parametrize("research", [False, True])
def test_untiered_unchanged(research, position_mode):
    chosen, prices, days, config = mixed_case()
    end = T0 + days * DAY_MS
    kwargs = {"research": research, "position_mode": position_mode}
    found = simulate_account(chosen, prices, T0, end, config, **kwargs)
    # 版が混ざった模擬で、指値と、建てない理由の分岐も通ることを確かめる
    assert len(found.trades) > 30 and found.skipped["spot_sell"] and found.placed_limits
    assert result_digest(found) == UNTIERED_DIGESTS[research, position_mode]
    # 段階の表があっても、使わない指定なら、値は1ビットも変わらない
    tiered = [replace(item, tiers=fixed_tiers(4)) for item in chosen]
    other = simulate_account(tiered, prices, T0, end, config, tiered=False, **kwargs)
    for name in ("trades", "versions", "positions", "daily", "skipped", "unlotted", "opposite"):
        assert getattr(other, name) == getattr(found, name)


# {
#   "責務": {"tier_data": "区分ごとに、件数と平均を指定した、期待値÷費用とRを作る"},
#   "処理": ["Rは平均の上下に同じ幅で交互に置き、件数が奇数なら最後を平均にする"],
#   "引数": {"bins": "(期待値÷費用, 件数, 平均, 幅)の一覧"},
#   "戻り値": ["期待値÷費用", "R"]
# }
def tier_data(*bins):
    rank, r = [], []
    for value, count, mean, spread in bins:
        steps = np.resize([spread, -spread], count)
        if count % 2:
            steps[-1] = 0.0
        rank.append(np.full(count, value))
        r.append(mean + steps)
    return np.concatenate(rank), np.concatenate(r)


# {
#   "責務": {"tier_table": "指定の区分の成績から、段階の表を作る"},
#   "処理": ["tier_dataの値を、leverage_tiersに渡す"],
#   "引数": {"bins": "tier_dataの区分", "market_class": "銘柄の区分", "kwargs": "確認の指定"},
#   "戻り値": {"table": "段階の表"}
# }
def tier_table(*bins, market_class="fx", **kwargs):
    rank, r = tier_data(*bins)
    config = CONFIG.orchestration
    return leverage_tiers(rank, r, market_class, config, shrink_trades=100, **kwargs)


def tiers_of_bins(table):
    return [row["tier"] for row in table["bins"]]


def test_tiers_table():
    assert TIERS == {"fx": (1, 2, 4, 8), "crypto_margin": (1, 2), "crypto_spot": (1,)}
    assert TIER_MIN_ROWS == {1: 50, 2: 100, 4: 200, 8: 300}
    table = tier_table(
        (1.2, 49, 0.5, 0.1), (1.7, 50, 0.5, 0.1), (2.5, 100, 0.5, 0.1), (3.5, 200, 0.6, 0.1)
    )
    assert table["edges"] == [1.0, 1.5, 2.0, 3.0]
    # 区分は、1未満、1から1.5、1.5から2、2から3、3以上
    assert tiers_of_bins(table) == [0, 0, 1, 2, 4]
    assert [row["n"] for row in table["bins"]] == [0, 49, 50, 100, 200]
    row = table["bins"][3]
    assert row["mean"] == pytest.approx(0.5)
    assert row["shrunk_mean"] == pytest.approx(0.5 * 100 / 200)
    std = 0.1 * math.sqrt(100 / 99)
    assert row["lower"] == pytest.approx(0.5 - 1.645 * std / 10)
    assert table["bins"][0]["mean"] is None and table["bins"][0]["lower"] is None
    # 試行の記録に残せる値だけにする
    assert json.loads(json.dumps(table)) == table


@pytest.mark.parametrize(
    ("count", "mean", "spread", "tier"),
    [
        (50, 0.0, 0.1, 0),
        (300, -0.1, 0.01, 0),
        (50, 0.01, 1.0, 1),
        (99, 0.5, 0.1, 1),
        # 下限が0以下なら、件数が多くても1倍
        (100, 0.05, 1.0, 1),
        # 標準偏差は件数-1で割る(下限が0になる平均は0.165329)。母分散なら0.165でも2倍になる
        (100, 0.165, 1.0, 1),
        (100, 0.1657, 1.0, 2),
        # 下の区分がなければ、4倍の条件を確かめられないので2倍まで
        (300, 0.5, 0.1, 2),
    ],
)
def test_tiers_single_bin(count, mean, spread, tier):
    table = tier_table((1.7, count, mean, spread))
    assert tiers_of_bins(table) == [0, 0, tier, 0, 0]


@pytest.mark.parametrize(
    ("lower", "upper", "tier"),
    [
        ([(1.7, 100, 0.5, 0.1)], (2.5, 199, 0.6, 0.1), 2),
        ([(1.7, 100, 0.5, 0.1)], (2.5, 200, 0.6, 0.1), 4),
        # 同じ平均は「悪くない」。丸めの差が出ないように、同じ作り方にする
        ([(1.7, 200, 0.5, 0.1)], (2.5, 200, 0.5, 0.1), 4),
        ([(1.7, 100, 0.5, 0.1)], (2.5, 200, 0.4, 0.1), 2),
        # すぐ下の区分の件数が50未満なら、比べられない
        ([(1.7, 49, 0.1, 0.1)], (2.5, 200, 0.5, 0.1), 2),
        # 下の区分の全部と比べる
        ([(1.2, 60, 0.9, 0.1), (1.7, 60, 0.1, 0.1)], (2.5, 200, 0.5, 0.1), 2),
        # 件数が50未満の、離れた下の区分は比べない
        ([(1.2, 10, 0.9, 0.1), (1.7, 60, 0.1, 0.1)], (2.5, 200, 0.5, 0.1), 4),
        # 離れた下の区分の件数が足りても、すぐ下の区分が50未満なら比べられない
        ([(1.2, 60, 0.1, 0.1), (1.7, 10, 0.1, 0.1)], (2.5, 200, 0.5, 0.1), 2),
        # 4倍には2倍の条件も必要
        ([(1.7, 100, 0.01, 0.1)], (2.5, 200, 0.05, 1.0), 1),
    ],
)
def test_tiers_four_times_needs_the_lower_bin(lower, upper, tier):
    table = tier_table(*lower, upper)
    assert table["bins"][3]["tier"] == tier


def test_tiers_ignore_unsettled_and_bad_inputs():
    rank, r = tier_data((1.7, 50, 0.5, 0.1))
    rank = np.concatenate((rank, [1.7, np.nan]))
    r = np.concatenate((r, [np.nan, -100.0]))
    config = CONFIG.orchestration
    table = leverage_tiers(rank, r, "fx", config, shrink_trades=100)
    assert table["bins"][2]["n"] == 50 and table["bins"][2]["tier"] == 1
    empty = leverage_tiers(rank[:0], r[:0], "fx", config, shrink_trades=100)
    assert tiers_of_bins(empty) == [0] * 5
    with pytest.raises(ValueError, match="長さ"):
        leverage_tiers(rank, r[1:], "fx", config, shrink_trades=100)
    with pytest.raises(ValueError, match="区分"):
        leverage_tiers(rank, r, "stocks", config, shrink_trades=100)


def test_tier_of_uses_the_same_bins():
    table = {"edges": [1.0, 1.5, 2.0, 3.0], "bins": [{"tier": t} for t in (0, 1, 2, 4, 8)]}
    rank = np.array([0.0, 0.999, 1.0, 1.499, 1.5, 2.0, 3.0, 50.0, np.nan, np.inf])
    found = tier_of(rank, table)
    assert found.tolist() == [0, 0, 1, 1, 2, 4, 8, 8, 0, 0]
    assert found.dtype == np.int8


def test_tier_never_8_without_paper():
    bins = ((1.7, 300, 0.5, 0.1), (2.5, 300, 0.6, 0.1))
    table = tier_table(*bins)
    assert tiers_of_bins(table) == [0, 0, 2, 4, 0]
    assert table["paper_confirmed"] is False
    # 件数と成績の条件を満たす区分は、表示のために印を付ける
    assert [row["paper_pending"] for row in table["bins"]] == [False] * 3 + [True, False]
    confirmed = tier_table(*bins, paper_confirmed=True)
    assert tiers_of_bins(confirmed) == [0, 0, 2, 8, 0]
    assert not any(row["paper_pending"] for row in confirmed["bins"])
    short = tier_table((1.7, 300, 0.5, 0.1), (2.5, 299, 0.6, 0.1), paper_confirmed=True)
    assert short["bins"][3]["tier"] == 4 and not short["bins"][3]["paper_pending"]


def test_tier_market_caps():
    bins = ((1.2, 60, 0.1, 0.01), (1.7, 300, 0.5, 0.1), (2.5, 300, 0.6, 0.1))
    for market_class, expected in (("crypto_margin", [1, 2, 2]), ("crypto_spot", [1, 1, 1])):
        for confirmed in (False, True):
            table = tier_table(*bins, market_class=market_class, paper_confirmed=confirmed)
            assert tiers_of_bins(table) == [0, *expected, 0]
            assert not any(row["paper_pending"] for row in table["bins"])


@pytest.mark.parametrize(
    ("venue", "symbol", "tier", "limit", "lever"),
    [
        ("gmo_fx", "USD_JPY", 1, 4, 1),
        ("gmo_fx", "USD_JPY", 2, 4, 2),
        ("gmo_fx", "USD_JPY", 4, 4, 4),
        ("gmo_fx", "USD_JPY", 8, 4, 4),
        # 模擬の上限が8でも、仮想の口座の確認がない口座は4倍まで
        ("gmo_fx", "USD_JPY", 8, 8, 4),
        ("gmo_fx", "USD_JPY", 4, 2, 2),
        ("gmo_fx", "USD_JPY", 4, 1, 1),
        # 段階にない値は、下の段階にする
        ("gmo_fx", "USD_JPY", 3, 4, 2),
        # 表の値が区分の上限より大きくても、区分の上限にする
        ("gmo_crypto", "BTC_JPY", 4, 4, 2),
        ("bitflyer", "FX_BTC_JPY", 8, 8, 2),
        ("gmo_crypto", "BTC", 4, 4, 1),
    ],
)
def test_tiered_account_leverage(venue, symbol, tier, limit, lever):
    series = moving_series(1)
    arrays = signal_arrays(1, {at(0, 10): 1}, stop=0.1)
    candidate = make_candidate("v", symbol, arrays, venue=venue)
    config = make_config(lot_sizes={})
    config = replace(config, orchestration=replace(config.orchestration, max_tier_backtest=limit))
    chosen = [Chosen(candidate, options(), fixed_tiers(tier))]
    prices = {price_key(venue, symbol): series}
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, config, tiered=True)
    # 判定の口座の予算のままで、研究の口座の倍率は使わない
    position = result.positions[0]
    assert position["amount"] == pytest.approx(BUDGET * 0.4 * lever)
    assert position["margin"] == pytest.approx(BUDGET * 0.4)


# {
#   "責務": {"flat_config": "手数料0の取引先gmo_xを持つ、最小数量のない設定を作る"},
#   "処理": ["組み合わせの設定を置き換えて、手数料を足す"],
#   "引数": {"changes": "組み合わせの設定の置き換え"},
#   "戻り値": {"config": "予測の設定"}
# }
def flat_config(**changes):
    config = make_config(**({"lot_sizes": {}} | changes))
    return replace(config, fee_rates=config.fee_rates | {"gmo_x": 0.0})


def test_tier_zero_is_not_opened():
    series = moving_series(1)
    arrays = signal_arrays(1, {at(0, 10): (1, 1.2), at(0, 12): (1, 3.5)})
    candidate = make_candidate("v", "S_JPY", arrays)
    prices = {price_key("gmo_x", "S_JPY"): series}
    # 期待値÷費用は120と350。200未満の区分は建てない
    table = {"edges": [200.0], "bins": [{"tier": 0}, {"tier": 2}]}
    chosen = [Chosen(candidate, options(), table)]
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, flat_config(), tiered=True)
    assert [position["open_ms"] for position in result.positions] == [at(0, 12)]
    assert result.skipped == {"tier": 1}
    # 段階を使わない口座は、両方建てる
    assert len(simulate_account(chosen, prices, T0, T0 + DAY_MS, flat_config()).positions) == 2


def test_tiered_account_rejects_missing_table_and_research():
    series = moving_series(1)
    candidate = make_candidate("v", "S_JPY", signal_arrays(1, {at(0, 10): 1}))
    prices = {price_key("gmo_x", "S_JPY"): series}
    end = T0 + DAY_MS
    failed = []
    with pytest.raises(ValueError, match="段階の表"):
        simulate_account(
            [Chosen(candidate, options())],
            prices,
            T0,
            end,
            flat_config(),
            tiered=True,
            failed=failed,
        )
    chosen = [Chosen(candidate, options(), fixed_tiers(2))]
    with pytest.raises(ValueError, match="研究"):
        simulate_account(chosen, prices, T0, end, flat_config(), tiered=True, research=True)


# {
#   "責務": {"test_tiered_risk_cap_unchanged": "倍率で損失の上限が変わらないことを確認する"},
#   "処理": [
#     "5銘柄の同じ時刻の合図を、1回1.8%の割合にして、1倍と4倍の段階で模擬する",
#     "1回の損失の見込み(2%)、合計(6%)、証拠金の合計が上限以内か調べる"
#   ],
#   "引数": {"stop": "損切りの幅。大きいほど損失の上限が先に効く"},
#   "戻り値": []
# }
@pytest.mark.parametrize("stop", [10.0, 1.2, 0.2])
def test_tiered_risk_cap_unchanged(stop):
    series = moving_series(1)
    names = [f"S{number}_JPY" for number in range(5)]
    prices = {price_key("gmo_x", name): series for name in names}
    config = flat_config(money_groups=())
    end = T0 + DAY_MS
    chosen = [
        Chosen(
            make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=stop)),
            options(risk_share=0.018),
            fixed_tiers(4),
        )
        for name in names
    ]
    single = simulate_account(chosen, prices, T0, end, config)
    tiered = simulate_account(chosen, prices, T0, end, config, tiered=True)
    for result in (single, tiered):
        risks = [position["risk"] for position in result.positions]
        assert max(risks) <= 0.02 * BUDGET * (1 + 1e-9)
        assert sum(risks) <= 0.06 * BUDGET * (1 + 1e-9)
        assert sum(position["margin"] for position in result.positions) <= BUDGET * (1 + 1e-9)
    if stop == 10.0:
        # 損失の上限で決まる取引は、倍率を掛けても同じ金額で、証拠金だけが1/4になる
        amounts = [position["amount"] for position in tiered.positions]
        assert amounts == pytest.approx([position["amount"] for position in single.positions])
        # 4件目は、同時の上限の残り(600円)だけを建てる
        assert len(amounts) == 4 and tiered.skipped["open_risk"] == 1
        assert tiered.positions[3]["risk"] == pytest.approx(0.006 * BUDGET)
        assert tiered.positions[0]["margin"] == pytest.approx(amounts[0] / 4)
    else:
        assert tiered.positions[0]["amount"] > single.positions[0]["amount"]


def test_tiered_daily_loss_cap_unchanged():
    times = [at(0, 10, 30 * k) for k in range(5)]
    moves = {ts + 3 * MINUTE_MS: -10.0 for ts in times}
    series = moving_series(1, moves=moves)
    arrays = signal_arrays(1, dict.fromkeys(times, 1), stop=1.0)
    candidate = make_candidate("v", "DDD_JPY", arrays)
    chosen = [Chosen(candidate, options(), fixed_tiers(4))]
    prices = {price_key("gmo_x", "DDD_JPY"): series}
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, flat_config(), tiered=True)
    # 4倍では1回で日の損失の上限(1万円)を超える。上限は4倍にしないので、残りは建てない
    assert len(result.positions) == 1 and result.skipped["daily_loss"] == 4
    assert result.trades[0].pnl_rate < -0.1 * BUDGET


# {
#   "責務": {
#     "test_tiered_account_eight_needs_confirmation": "8倍は確認のある口座だけと確認する"
#   },
#   "処理": ["同じ8倍の結果を、確認のない口座と確認のある口座で模擬して、金額を比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_tiered_account_eight_needs_confirmation():
    series = moving_series(1)
    arrays = signal_arrays(1, {at(0, 10): 1}, stop=0.1)
    candidate = make_candidate("v", "USD_JPY", arrays, venue="gmo_fx")
    config = make_config(lot_sizes={})
    config = replace(config, orchestration=replace(config.orchestration, max_tier_backtest=8))
    rows = np.ones(len(arrays["ts_ms"]), dtype=bool)
    table = portfolio._table_for(candidate, options(), series, rows, config, None)
    table = replace(table, tier=np.full(len(table.pred_ms), 8, dtype=np.int8))
    items = [(candidate, options(), table)]
    for confirmed, lever in ((False, 4), (True, 8)):
        account = portfolio._Account(BUDGET, tiered=True, paper_confirmed=confirmed)
        result = portfolio._run_account(items, portfolio._Rates({}), config, account, ())
        assert result.positions[0]["amount"] == pytest.approx(BUDGET * 0.4 * lever)


# {
#   "責務": {"test_tiered_group_cap_binds": "段階の口座でもグループの上限が効くことを確認する"},
#   "処理": ["同じグループの2銘柄を4倍で模擬して、2件目の金額と証拠金を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_tiered_group_cap_binds():
    series = moving_series(1)
    names = ("S0_JPY", "S1_JPY")
    prices = {price_key("gmo_x", name): series for name in names}
    config = flat_config(money_groups=(names,))
    chosen = [
        Chosen(
            make_candidate(name, name, signal_arrays(1, {at(0, 10): 1}, stop=0.1)),
            options(),
            fixed_tiers(4),
        )
        for name in names
    ]
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, config, tiered=True)
    first, second = result.positions
    assert first["amount"] == pytest.approx(BUDGET * 0.4 * 4)
    # 2件目は、グループの証拠金の残り(60%−40%)の4倍まで
    assert second["sized_by"] == "group"
    assert second["amount"] == pytest.approx(BUDGET * 0.2 * 4)
    assert first["margin"] + second["margin"] == pytest.approx(BUDGET * 0.6)


# {
#   "責務": {
#     "test_tiered_budget_cap_subtracts_realized_loss": "確定した損と使える予算"
#   },
#   "処理": ["損の後の同じ時刻の合図を4倍で模擬して、最後の金額を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_tiered_budget_cap_subtracts_realized_loss():
    series = moving_series(1)
    lost = moving_series(1, moves={at(0, 10, 3): -3.0})
    names = ("L_JPY", "A_JPY", "B_JPY", "C_JPY")
    prices = {price_key("gmo_x", name): lost if name == "L_JPY" else series for name in names}
    config = flat_config(money_groups=())
    chosen = []
    for name in names:
        when = at(0, 10) if name == "L_JPY" else at(0, 12)
        arrays = signal_arrays(1, {when: 1}, stop=0.1)
        chosen.append(Chosen(make_candidate(name, name, arrays), options(), fixed_tiers(4)))
    result = simulate_account(chosen, prices, T0, T0 + DAY_MS, config, tiered=True)
    loss = next(trade.pnl_rate for trade in result.trades if trade.pnl_rate < -1000)
    assert -0.1 * BUDGET < loss
    last = result.positions[-1]
    # 4件目は、使える予算(予算−確定した損−使用中の証拠金)の4倍まで
    assert last["sized_by"] == "budget"
    assert last["amount"] == pytest.approx((BUDGET + loss - 0.8 * BUDGET) * 4)


# {
#   "責務": {"select_case": "選ぶ期間と確かめる期間に合図がある、段階の表の入力を作る"},
#   "処理": [
#     "毎日10時から5分ごとに12回の合図を置き、10時の合図の建値の後に価格を上げる",
#     "確かめる期間の合図の向き、期待値、価格の段差は、指定で変えられるようにする"
#   ],
#   "引数": {
#     "later": "確かめる期間の向きと期待値", "jump": "確かめる期間の1日の段差",
#     "extra": "足す価格の段差", "take_profit_atr": "利益確定の幅のATRの倍率"
#   },
#   "戻り値": ["版と条件", "価格", "境目"]
# }
def select_case(later=(1, 1.2), jump=0.5, extra=None, take_profit_atr=0.0):
    days, split_day = 80, 60
    trades, moves = {}, {}
    for day in range(days):
        value = (1, 1.2) if day < split_day else later
        for number in range(12):
            trades[at(day, 10, 5 * number)] = value
        moves[at(day, 10, 6)] = 0.5 + 0.01 * (day % 3) if day < split_day else jump
    series = moving_series(days, moves=moves | (extra or {}))
    arrays = signal_arrays(days, trades, stop=5.0, cost=1.0)
    candidate = make_candidate("v", "S_JPY", arrays, horizon=60)
    chosen_options = options(take_profit_atr=take_profit_atr)
    return Chosen(candidate, chosen_options), series, at(split_day, 7)


def selected(item, series, split_ms):
    return select_tiers(item, series, T0, split_ms, flat_config())


def test_tiers_from_select_only():
    item, series, split_ms = select_case()
    table = selected(item, series, split_ms)
    # 建玉は1つずつなので、1時間に12の合図があっても、1日に1件
    assert [row["n"] for row in table["bins"]] == [0, 60, 0, 0, 0]
    assert table["bins"][1]["mean"] > 0 and table["bins"][1]["tier"] == 1
    assert table["market_class"] == "fx" and table["paper_confirmed"] is False
    for later, jump in (((-1, 1.2), -3.0), ((1, 3.5), 4.0), ((-1, 2.5), 0.0)):
        other, other_series, _ = select_case(later, jump)
        assert selected(other, other_series, split_ms) == table
    # 版の最終確認の境目が選ぶ期間の中なら、境目より後の取引は使わない
    early = replace(item.candidate, holdout_ms=at(55, 7))
    found = selected(replace(item, candidate=early), series, split_ms)
    assert found["bins"][1]["n"] == 55


def test_tiers_use_only_settled_trades():
    item, series, _ = select_case()
    # 境目の時点で、59日目の10時の取引は決済していない
    assert selected(item, series, at(59, 10, 30))["bins"][1]["n"] == 59
    # 決済の足が終わる時刻(11時2分)が境目なら使い、1分前なら使わない
    assert selected(item, series, at(59, 11, 2))["bins"][1]["n"] == 60
    assert selected(item, series, at(59, 11, 1))["bins"][1]["n"] == 59
    # 利益確定の指値の決済の時刻は足の終わりで、確定はその1分後
    item, series, _ = select_case(extra={at(59, 10, 20): 10.0}, take_profit_atr=1.5)
    assert selected(item, series, at(59, 10, 21))["bins"][1]["n"] == 59
    assert selected(item, series, at(59, 10, 22))["bins"][1]["n"] == 60


# {
#   "責務": {
#     "test_tiers_leave_out_trades_cut_by_missing_prices": "途切れた取引の除外"
#   },
#   "処理": ["途中で終わる価格で段階の表を作り、件数を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_tiers_leave_out_trades_cut_by_missing_prices():
    item, series, split_ms = select_case()
    # 価格が55日目の10時20分で途切れる。その時の建玉は決済していない
    stop = (at(55, 10, 20) - T0) // MINUTE_MS
    short = Series(*(getattr(series, name)[:stop] for name in Series.__dataclass_fields__))
    assert selected(item, short, split_ms)["bins"][1]["n"] == 55


# {
#   "責務": {
#     "test_tiers_never_read_bars_after_selection": "後の足の不使用"
#   },
#   "処理": ["取引の結果を作る呼び出しの足の終わりを調べる"],
#   "引数": {"monkeypatch": "テストの入力"},
#   "戻り値": []
# }
def test_tiers_never_read_bars_after_selection(monkeypatch):
    item, series, split_ms = select_case()
    ends = []
    original = portfolio._table_for

    # {
    #   "責務": {"spy": "足の終わりを記録して、本物を呼ぶ"},
    #   "処理": ["終わりの時刻を足して呼ぶ"],
    #   "引数": {
    #     "candidate": "テストの入力",
    #     "chosen_options": "テストの入力",
    #     "prices": "テストの入力",
    #     "args": "元の引数"
    #   },
    #   "戻り値": {"table": "元の結果"}
    # }
    def spy(candidate, chosen_options, prices, *args):
        ends.append(int(prices.ts_ms[-1]) + MINUTE_MS)
        return original(candidate, chosen_options, prices, *args)

    monkeypatch.setattr(portfolio, "_table_for", spy)
    selected(item, series, split_ms)
    early = replace(item.candidate, holdout_ms=at(55, 7))
    selected(replace(item, candidate=early), series, split_ms)
    assert ends == [split_ms, at(55, 7)]


def test_tiers_leave_out_spot_sells():
    # 5分の指値の売りの枠は10時6分まで。買いは10時5分の合図で、後の下げで約定する
    series = moving_series(1, moves={at(0, 10, 7): -1.0})
    trades = {at(0, 10): -1, at(0, 10, 5): 1}
    arrays = signal_arrays(1, trades, cost=1.0)
    candidate = make_candidate("v", "BTC", arrays, venue="gmo_crypto", horizon=60)
    item = Chosen(candidate, options("limit"))
    table = select_tiers(item, series, T0, T0 + DAY_MS, CONFIG)
    # 建てない売りは件数に入れず、後の買いの枠も使わない
    assert sum(row["n"] for row in table["bins"]) == 1
    assert table["market_class"] == "crypto_spot"


# {
#   "責務": {"test_choose_options_skips_the_interval": "区間の省略の確認"},
#   "処理": [
#     "再抽出の呼び出しを数えて条件を決め、区間を求める場合と同じ条件になることを調べる"
#   ],
#   "引数": {"monkeypatch": "テストの入力", "ev": "建てない行の期待値"},
#   "戻り値": []
# }
@pytest.mark.parametrize("ev", [100.0, 0.0])
def test_choose_options_skips_the_interval(monkeypatch, ev):
    candidate, series, mask = exit_case(ev)
    calls = []
    sampled = metrics.bootstrap_interval

    # {
    #   "責務": {"counted": "再抽出の呼び出しを数えて、本物を呼ぶ"},
    #   "処理": ["呼び出しを残す"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"interval": "元の結果"}
    # }
    def counted(*args, **kwargs):
        calls.append(args)
        return sampled(*args, **kwargs)

    monkeypatch.setattr(metrics, "bootstrap_interval", counted)
    chosen = choose_options(candidate, series, mask, GREEDY_CONFIG)
    assert calls == []
    original = portfolio.daily_performance

    # {
    #   "責務": {"full": "区間を省略しない成績を返す"},
    #   "処理": ["区間の指定を捨てて、本物を呼ぶ"],
    #   "引数": {"args": "元の引数", "kwargs": "元の名前付きの引数"},
    #   "戻り値": {"performance": "区間を持つ成績"}
    # }
    def full(*args, **kwargs):
        return original(*args)

    monkeypatch.setattr(portfolio, "daily_performance", full)
    assert choose_options(candidate, series, mask, GREEDY_CONFIG) == chosen
    assert calls


# {
#   "責務": {"test_daily_performance_without_the_interval": "区間以外が同じことを確認する"},
#   "処理": [
#     "区間を省略した成績を、省略しない成績と比べる",
#     "口座の模擬が区間を持つことを調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_daily_performance_without_the_interval():
    candidate, series, _ = exit_case(0.0)
    prices = {price_key("gmo_x", "XXX_JPY"): series}
    account = run([Chosen(candidate, options())], prices, 4)
    assert account.trades and account.daily["interval"] is not None
    open_days = [day for day, _ in account.daily["daily"]]
    arguments = (account.trades, portfolio.trading_day, open_days)
    full = metrics.daily_performance(*arguments)
    short = metrics.daily_performance(*arguments, interval=False)
    assert short == full | {"interval": None}
    assert full == account.daily


# {
#   "責務": {"test_venue_order_returns_one_row_directly": "1件の並べ替えの省略の確認"},
#   "処理": ["版の表を渡さずに、1件と0件の合図を、同じ内容の新しい一覧で返すことを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_venue_order_returns_one_row_directly():
    batch = [(T0, -2.0, 0, 3)]
    ordered = portfolio._venue_order(batch, [], [])
    assert ordered == batch and ordered is not batch
    assert portfolio._venue_order([], [], []) == []


def test_the_same_combination_cannot_reuse_its_confirm_period(tmp_path):
    folder = tmp_path / "work"
    folder.mkdir()
    root = folder / "models"
    config = make_config(confirm_min_days=1)
    with Store(folder / "db.sqlite3") as store:
        two_versions(store, root)
        first = portfolio.run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
        second = portfolio.run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
    assert first["status"] == "ok"
    assert "confirm" in first
    # 2回目は確かめる期間を使えないので、成績を計算せず失敗にする
    assert second["status"] == "failed"
    assert "使用済み" in second["reason"]
    assert "confirm" not in second and "research" not in second
    assert second["chosen"] == first["chosen"]


def test_a_failed_confirm_still_uses_the_period(tmp_path, monkeypatch):
    folder = tmp_path / "work"
    folder.mkdir()
    root = folder / "models"
    config = make_config(confirm_min_days=1)
    with Store(folder / "db.sqlite3") as store:
        two_versions(store, root)
        break_stage(monkeypatch, "confirm")
        failed = portfolio.run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
        monkeypatch.undo()
        # 成績を表示・保存する前に記録するので、失敗した模擬でも期間は使用済み
        again = portfolio.run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
    assert failed["status"] == "failed"
    assert again["status"] == "failed"
    assert "使用済み" in again["reason"]
