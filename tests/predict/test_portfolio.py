import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal

import numpy as np
import pytest
from pipeline_data import REAL_CONFIG

from fx_trader.cli import main
from fx_trader.models import MINUTE_MS, Bar, Quote, to_ms
from fx_trader.predict import portfolio
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.execution import Plan, execute
from fx_trader.predict.portfolio import (
    Candidate,
    Chosen,
    Options,
    candidates,
    choose_options,
    confirm_criteria,
    kelly_share,
    periods,
    price_key,
    select,
    simulate_account,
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


def run(chosen, prices, days, config=None):
    config = config or make_config(lot_sizes={})
    fees = {"gmo_x": 0.0} | dict(config.fee_rates)
    config = replace(config, fee_rates=fees)
    return simulate_account(chosen, prices, T0, T0 + days * DAY_MS, config)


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
    found = [
        make_candidate("A", "AAA_JPY", signal_arrays(days, a_trades)),
        make_candidate("B", "BBB_JPY", signal_arrays(days, b_trades)),
        make_candidate("C", "AAA_JPY", signal_arrays(days, c_trades), horizon=60),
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


def test_portfolio_cli_records_trial(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    db = data / "fx.sqlite3"
    config = tmp_path / "config.toml"
    text = DEFAULT_TOML.read_text(encoding="utf-8")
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
        now_ms=T0 + 10 * DAY_MS,
    )
    assert code == 0
    with Store(db) as store:
        record = store.trials()[-1]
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
        ("gmo_fx", "USD_JPY", 3.0),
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
