import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from fx_trader import live_check, reconcile
from fx_trader.cli import main
from fx_trader.config import load_config
from fx_trader.live_bars import LiveBarStore, LiveMinute
from fx_trader.live_check import (
    LIVE_CHECK_FILE,
    LIVE_CHECK_LAG_MS,
    LIVE_MIN_BAR_MINUTES,
    LIVE_MIN_COVERED,
    LIVE_VALID_MS,
    LiveCheck,
    VerifiedSymbols,
    check_live_bars,
    read_live_check,
    write_live_check,
)
from fx_trader.models import MINUTE_MS, Bar
from fx_trader.storage import Store

ROOT = Path(__file__).parent.parent
DEFAULT = ROOT / "config" / "default.toml"
BF = ("bitflyer", "BTC_JPY")
DAY_MS = 86_400_000
# 分の境目の現在の時刻
NOW = 1_800_000_000_000 - 1_800_000_000_000 % MINUTE_MS
# 照合で確定した最後の約定の足
LAST = NOW - 2 * 3_600_000
# 比べる期間の最後の分(最後の確定した足のちょうど60分前)
CUT = LAST - LIVE_CHECK_LAG_MS


# {
#   "責務": {"market_bar": "照合で確定した約定の足を作る"},
#   "処理": ["四本値を同じ価格にする"],
#   "引数": {"start_ms": "開始", "price": "価格"},
#   "戻り値": {"bar": "足"}
# }
def market_bar(start_ms, price):
    value = Decimal(str(price))
    return Bar(*BF, start_ms, "trade", value, value, value, value, "execution", Decimal(1))


# {
#   "責務": {"live_minute": "記録中の約定の分の行を作る"},
#   "処理": ["約定があれば四本値を同じ価格にする"],
#   "引数": {"start_ms": "開始", "price": "価格。Noneは約定0件", "complete": "そろったか"},
#   "戻り値": {"row": "行"}
# }
def live_minute(start_ms, price, complete=True):
    if price is None:
        return LiveMinute(*BF, start_ms, complete, 0, None, None, None, None, 0.0)
    return LiveMinute(*BF, start_ms, complete, 1, price, price, price, price, 1.0)


# {
#   "責務": {"run_check": "合成の足と記録中の分で照合の確認をする"},
#   "処理": [
#     "比べる期間の最後から、そろった分を古い方へ並べる",
#     "先頭のbar_minutes分に両方の足を作り、matched分だけ価格を一致させる",
#     "比べる期間の外にも、数えない分を置く"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ", "covered": "そろった分", "bar_minutes": "足がある分",
#     "matched": "一致する分", "ratio": "一致しない分の相対の差"
#   },
#   "戻り値": {"check": "確認の結果"}
# }
def run_check(tmp_path, covered, bar_minutes, matched, ratio=2e-4):
    minutes = [CUT - k * MINUTE_MS for k in range(covered)]
    bars = [market_bar(LAST, 100.0)]
    rows = []
    for position, start in enumerate(minutes):
        if position < bar_minutes:
            price = 10_000.0 if position < matched else 10_000.0 * (1 + ratio)
            bars.append(market_bar(start, 10_000.0))
            rows.append(live_minute(start, price))
        else:
            rows.append(live_minute(start, None))
    # 最後の確定した足の60分前より後と、7日より前の分は数えない
    rows += [live_minute(CUT + MINUTE_MS, None), live_minute(NOW - 7 * DAY_MS - MINUTE_MS, None)]
    # そろっていない分は数えない
    rows.append(live_minute(LAST + MINUTE_MS, 1.0, complete=False))
    with Store(tmp_path / "fx.sqlite3") as market, LiveBarStore(tmp_path / "live.sqlite3") as live:
        market.upsert_bars(bars)
        live.upsert(rows)
        [check] = check_live_bars(market, live, [BF], NOW)
    return check


# {
#   "責務": {"test_live_check_thresholds": "件数と一致の割合の境目で、合否が決まることを確かめる"},
#   "処理": ["そろった分、足がある分、一致の割合を、境目とその1つ下で調べる"],
#   "引数": {
#     "tmp_path": "一時フォルダ", "covered": "そろった分", "bar_minutes": "足がある分",
#     "matched": "一致する分", "passed": "合格のはずか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("covered", "bar_minutes", "matched", "passed"),
    [
        (LIVE_MIN_COVERED, 1000, 995, True),
        (LIVE_MIN_COVERED - 1, 1000, 1000, False),
        (LIVE_MIN_COVERED, LIVE_MIN_BAR_MINUTES, LIVE_MIN_BAR_MINUTES, True),
        (LIVE_MIN_COVERED, LIVE_MIN_BAR_MINUTES - 1, LIVE_MIN_BAR_MINUTES - 1, False),
        (LIVE_MIN_COVERED, 1000, 994, False),
    ],
)
def test_live_check_thresholds(tmp_path, covered, bar_minutes, matched, passed):
    check = run_check(tmp_path, covered, bar_minutes, matched)
    assert check == LiveCheck(*BF, covered, bar_minutes, matched, matched / bar_minutes, passed)


# {
#   "責務": {
#     "test_live_check_price_tolerance_and_presence":
#       "相対の差の上限と、足の有無の違いを一致にしないことを確かめる"
#   },
#   "処理": [
#     "相対の差がちょうど0.0001の分は一致、それを超える分は一致しないか調べる",
#     "片方だけに足がある分を、足がある分に数えて一致にしないか調べる"
#   ],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_check_price_tolerance_and_presence(tmp_path):
    assert run_check(tmp_path / "a", 10, 2, 0, ratio=1e-4).matched == 2
    assert run_check(tmp_path / "b", 10, 2, 0, ratio=1.0001e-4).matched == 0
    with Store(tmp_path / "fx.sqlite3") as market, LiveBarStore(tmp_path / "live.sqlite3") as live:
        market.upsert_bars([market_bar(LAST, 1.0), market_bar(CUT, 1.0)])
        live.upsert([live_minute(CUT, None), live_minute(CUT - MINUTE_MS, 1.0)])
        [check] = check_live_bars(market, live, [BF], NOW)
        assert (check.covered_minutes, check.bar_minutes, check.matched) == (2, 2, 0)
        # 照合で確定した足がない銘柄は、比べる分がない
        [empty] = check_live_bars(market, live, [("bitflyer", "ETH_JPY")], NOW)
        assert empty == LiveCheck("bitflyer", "ETH_JPY", 0, 0, 0, 0.0, False)


# {
#   "責務": {
#     "test_live_check_file_expires":
#       "確認の結果が48時間より古いか読めなければ、合格を空にすることを確かめる"
#   },
#   "処理": ["書いた結果を、48時間ちょうど、その後、前、壊れたファイルで読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_check_file_expires(tmp_path):
    path = tmp_path / LIVE_CHECK_FILE
    checks = [
        LiveCheck(*BF, 5000, 400, 400, 1.0, True),
        LiveCheck("gmo_crypto", "BTC", 5000, 400, 300, 0.75, False),
    ]
    assert read_live_check(path, NOW) == frozenset()
    write_live_check(path, checks, NOW)
    assert read_live_check(path, NOW) == frozenset({BF})
    assert read_live_check(path, NOW + LIVE_VALID_MS) == frozenset({BF})
    assert read_live_check(path, NOW + LIVE_VALID_MS + 1) == frozenset()
    assert read_live_check(path, NOW - 1) == frozenset()
    assert [item.name for item in tmp_path.iterdir()] == [LIVE_CHECK_FILE]
    path.write_text("{broken", encoding="utf-8")
    assert read_live_check(path, NOW) == frozenset()
    path.write_text(json.dumps({"checked_ms": True, "checks": []}), encoding="utf-8")
    assert read_live_check(path, NOW) == frozenset()


# {
#   "責務": {
#     "test_verified_symbols_reads_once_a_minute": "合格の一覧を1分に1回だけ読み直すことを確かめる"
#   },
#   "処理": ["読んだ後にファイルを変え、1分の前と後で調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_verified_symbols_reads_once_a_minute(tmp_path):
    path = tmp_path / LIVE_CHECK_FILE
    now = [NOW]
    verified = VerifiedSymbols(path, lambda: now[0])
    assert verified() == frozenset()
    write_live_check(path, [LiveCheck(*BF, 5000, 400, 400, 1.0, True)], NOW)
    now[0] = NOW + MINUTE_MS - 1
    assert verified() == frozenset()
    now[0] = NOW + MINUTE_MS
    assert verified() == frozenset({BF})


# {
#   "責務": {"config_file": "保存先を一時フォルダにした設定ファイルを書く"},
#   "処理": ["4つの保存先の場所を置き換えて保存する"],
#   "引数": {"folder": "一時フォルダ"},
#   "戻り値": {"path": "設定ファイル"}
# }
def config_file(folder):
    text = DEFAULT.read_text(encoding="utf-8")
    for name in ("fx_trader.sqlite3", "book.sqlite3", "paper.sqlite", "live_bars.sqlite3"):
        text = text.replace(f'"data/{name}"', json.dumps((folder / "data" / name).as_posix()))
    path = folder / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


# {
#   "責務": {
#     "test_reconcile_checks_live_bars_before_the_marker":
#       "照合が印を書く前に確認の結果を書き、確認の失敗でも照合を続けることを確かめる"
#   },
#   "処理": [
#     "足と約定の取り直しとレポートを差し替える",
#     "確認と印の順を記録し、確認を失敗させた場合も印を書くか調べる"
#   ],
#   "引数": {
#     "tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具", "fail": "確認を失敗させるか"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize("fail", [False, True])
def test_reconcile_checks_live_bars_before_the_marker(tmp_path, monkeypatch, fail):
    config = load_config(config_file(tmp_path))
    order = []
    for name in ("_klines", "_executions"):
        monkeypatch.setattr(reconcile, name, lambda *args: [])
    for name in ("write_quality", "write_stats"):
        monkeypatch.setattr(reconcile, name, lambda *args: [])
    real_check = live_check.check_live_bars

    # {
    #   "責務": {"fake_check": "確認の順を記録し、指定なら失敗する"},
    #   "処理": ["順を記録する", "失敗させるか、本物の確認を呼ぶ"],
    #   "引数": {
    #     "market": "保存先", "live": "記録中の約定の足", "symbols": "銘柄", "now_ms": "時刻"
    #   },
    #   "戻り値": {"checks": "確認の結果"}
    # }
    def fake_check(market, live, symbols, now_ms):
        order.append("check")
        if fail:
            raise RuntimeError("確認の失敗")
        assert ("bitflyer", "BTC_JPY") in symbols and ("gmo_crypto", "BTC") in symbols
        assert ("gmo_fx", "USD_JPY") not in symbols
        return real_check(market, live, symbols, now_ms)

    real_mark = reconcile._mark_reconciled
    monkeypatch.setattr(live_check, "check_live_bars", fake_check)
    monkeypatch.setattr(
        reconcile, "_mark_reconciled", lambda *args: (order.append("mark"), real_mark(*args))
    )
    # 前の照合の合格が残っている
    write_live_check(
        config.db_path.parent / LIVE_CHECK_FILE, [LiveCheck(*BF, 1, 1, 1, 1.0, True)], NOW
    )
    with Store(config.db_path) as store:
        assert reconcile.reconcile(config, store, None, NOW) == []
    assert order == ["check", "mark"]
    data = config.db_path.parent
    assert (data / reconcile.RECONCILE_MARKER).exists()
    # 確認が失敗した場合は、古い合格を残さず、空の合格で書き直す
    assert (data / LIVE_CHECK_FILE).exists()
    if fail:
        assert read_live_check(data / LIVE_CHECK_FILE, NOW) == frozenset()
    # 記録中の約定の足の保存先は、確認で作らない
    assert not config.live_bar_db_path.exists()


# {
#   "責務": {"test_check_live_bars_command": "確認のコマンドが結果を表示して書くことを確かめる"},
#   "処理": ["保存先を作ってコマンドを実行する"],
#   "引数": {"tmp_path": "一時フォルダ", "capsys": "出力の記録"},
#   "戻り値": []
# }
def test_check_live_bars_command(tmp_path, capsys):
    path = config_file(tmp_path)
    config = load_config(path)
    with Store(config.db_path) as market:
        market.upsert_bars([market_bar(LAST, 1.0)])
    assert main(["--config", str(path), "check-live-bars"], now_ms=NOW) == 0
    output = capsys.readouterr().out
    assert "bitflyer BTC_JPY" in output and "不合格" in output
    saved = json.loads((config.db_path.parent / LIVE_CHECK_FILE).read_text(encoding="utf-8"))
    assert saved["checked_ms"] == NOW
    assert not config.live_bar_db_path.exists()


# {
#   "責務": {
#     "test_live_bar_path_may_be_omitted": "記録中の約定の足の場所を省いた設定を読めるか確かめる"
#   },
#   "処理": ["項目を消した設定を読む"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_live_bar_path_may_be_omitted(tmp_path):
    text = DEFAULT.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if not line.startswith("live_bar_db_path")]
    path = tmp_path / "config.toml"
    path.write_text("\n".join(lines), encoding="utf-8")
    assert load_config(path).live_bar_db_path == Path("data/live_bars.sqlite3")
    assert load_config(DEFAULT) == replace(
        load_config(path), live_bar_db_path=Path("data/live_bars.sqlite3")
    )
