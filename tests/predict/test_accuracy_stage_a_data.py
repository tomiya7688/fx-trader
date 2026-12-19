"""予想の精度の段階A: データの読み込み・12足・特徴・銘柄ループのテスト。合成データと一時sqliteだけを使う。"""

import datetime as dt
import json
from decimal import Decimal

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS, Bar
from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict import accuracy_stage_a_data as da
from fx_trader.predict.features import FEATURE_GROUPS
from fx_trader.predict.series import Series
from fx_trader.storage import Store


def _ms(text: str) -> int:
    return int(dt.datetime.fromisoformat(text).replace(tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"_minutes": "1分ごとの合成の中値系列(休みなし、ランダムウォーク)を作る"},
#   "処理": ["開始から連続の分の時刻を作る", "終値は対数の変化を積み上げ、高値と安値は終値の上下に少し離す"],
#   "引数": {"start": "開始の日時(UTC)", "n": "本数", "seed": "乱数の種"},
#   "戻り値": {"series": "Series(スプレッドは0)"}
# }
def _minutes(start="2023-01-02T00:00:00", n=60 * 24 * 45, seed=0) -> Series:
    rng = np.random.default_rng(seed)
    ts = _ms(start) + MINUTE_MS * np.arange(n, dtype=np.int64)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * 1.0002
    low = np.minimum(open_, close) * 0.9998
    return Series(ts, open_, high, low, close, np.zeros(n))


# {
#   "責務": {"_trades": "合成の約定の足(1分)の並びを一時sqliteへ入れる"},
#   "処理": ["指定の時刻の並びごとにBarを作って書く"],
#   "引数": {"store": "書き込み可能なStore", "ts": "開始時刻(ms)の並び", "symbol": "銘柄"},
#   "戻り値": []
# }
def _trades(store: Store, ts, symbol="BTC_JPY") -> None:
    bars = [
        Bar(
            "gmo_crypto", symbol, int(t), "trade", Decimal("100"), Decimal("101"),
            Decimal("99"), Decimal("100.5"), "file",
        )
        for t in ts
    ]  # fmt: skip
    store.upsert_bars(bars)


def test_load_series_never_reads_holdout_or_before_period(tmp_path):
    path = tmp_path / "x.sqlite3"
    ts = np.array(
        [
            _ms("2021-04-14T23:58:00"), _ms("2021-04-14T23:59:00"), _ms("2021-04-15T00:00:00"),
            _ms("2026-08-28T23:59:00"), _ms("2026-08-29T00:00:00"), _ms("2026-09-01T00:00:00"),
        ]
    )  # fmt: skip
    with Store(path) as store:
        _trades(store, ts)
    with Store.read_only(path) as store:
        s = da.load_series_for_stage_a(store, "gmo_crypto", "BTC_JPY", "crypto")
    assert s is not None
    assert list(s.ts_ms) == [_ms("2021-04-15T00:00:00"), _ms("2026-08-28T23:59:00")]
    assert int(s.ts_ms.max()) < sa.HOLDOUT_MS


def test_load_series_returns_none_without_data(tmp_path):
    path = tmp_path / "x.sqlite3"
    with Store(path) as store:
        _trades(store, [_ms("2026-09-01T00:00:00")])  # 保留の行だけ
    with Store.read_only(path) as store:
        assert da.load_series_for_stage_a(store, "gmo_crypto", "BTC_JPY", "crypto") is None
        assert da.load_series_for_stage_a(store, "gmo_crypto", "NONE", "crypto") is None


def test_asset_config_reads_scoreboard_toml():
    fx = da.asset_config("fx")
    assert fx["source"] == "fxcm" and "USD_JPY" in fx["symbols"]
    crypto = da.asset_config("crypto")
    assert crypto["source"] == "gmo_crypto" and "BTC_JPY" in crypto["symbols"]
    with pytest.raises(KeyError):
        da.asset_config("equity")


def test_frame_bars_minute_frames_are_complete_and_end_after_start():
    s = _minutes(n=60 * 24 * 3)
    for frame, minutes in (("5m", 5), ("1h", 60), ("4h", 240), ("12h", 720)):
        b = da.frame_bars(s, frame)
        assert len(b["t_end"]) > 0
        assert np.all(b["t_end"] - b["t_start"] == minutes * MINUTE_MS)
        assert np.all(np.diff(b["t_end"]) > 0)
        # 終値は足の最後の分、始値は最初の分
        assert np.all(b["c"] == s.close[b["last"]])
        assert np.all(s.ts_ms[b["last"]] < b["t_end"])
    day = da.frame_bars(s, "1d")
    # 日足は日本時間の日付で区切る(UTC15時が境)
    assert np.all((day["t_end"] // MINUTE_MS) % 1440 == 15 * 60)


def test_frame_bars_calendar_frames_drop_partial_first_and_last():
    s = _minutes(start="2023-01-02T00:00:00", n=60 * 24 * 400)
    w = da.frame_bars(s, "1w")
    # 月曜0時(UTC)始まり。最初の週は月曜0時から始まるので完全だが、最後の週は欠けるので捨てる
    assert np.all(((w["t_start"] // 86_400_000) + 3) % 7 == 0)
    assert np.all(w["t_end"] - w["t_start"] == 7 * 86_400_000)
    m = da.frame_bars(s, "1M")
    assert m["t_start"][0] == _ms(
        "2023-02-01T00:00:00"
    )  # 1月は始めの足が欠けていなくても先頭は捨てる
    assert m["t_end"][-1] < s.ts_ms[-1] + MINUTE_MS
    q = da.frame_bars(s, "1Q")
    assert q["t_start"][0] == _ms("2023-04-01T00:00:00")
    assert set(np.diff(q["t_end"]) // 86_400_000) <= {90, 91, 92}
    y = da.frame_bars(s, "1Y")
    assert len(y["t_end"]) == 0  # 完全な年が無い
    with pytest.raises(KeyError):
        da.frame_bars(s, "3h")


def test_frame_bars_drop_bars_ending_at_or_after_holdout():
    start = sa.HOLDOUT_MS - 3 * 86_400_000
    s = _minutes(start=dt.datetime.fromtimestamp(start / 1000, dt.UTC).isoformat(), n=60 * 24 * 2)
    for frame in ("1h", "1d", "1w", "1M"):
        b = da.frame_bars(s, frame)
        if len(b["t_end"]):
            assert int(b["t_end"].max()) < sa.HOLDOUT_MS
            sa.guard_period(b["t_end"], "fx")
    # 保留を含む系列を直接渡しても、保留を過ぎる足は作らない
    s2 = _minutes(start=dt.datetime.fromtimestamp(start / 1000, dt.UTC).isoformat(), n=60 * 24 * 6)
    b = da.frame_bars(s2, "1h")
    assert int(b["t_end"].max()) < sa.HOLDOUT_MS


def test_frame_bars_do_not_use_later_minutes():
    s = _minutes(n=60 * 24 * 10)
    base = da.frame_bars(s, "1h")
    k = 60 * 24 * 6
    close2 = s.close.copy()
    close2[k:] = close2[k:] * 1.5
    s2 = Series(s.ts_ms, s.open, s.high, s.low, close2, s.spread)
    alt = da.frame_bars(s2, "1h")
    keep = base["t_end"] <= s.ts_ms[k]
    assert keep.sum() > 100
    for key in ("t_start", "t_end", "o", "h", "l", "c"):
        assert np.array_equal(base[key][keep], alt[key][: keep.sum()])


def test_frame_features_shape_names_and_group_widths():
    s = _minutes()
    b = da.frame_bars(s, "1h")
    base, base_names = da.base_features(b)
    assert base.shape == (len(b["t_end"]), len(base_names))
    for g, cols in FEATURE_GROUPS.items():
        if g == "macro":
            continue
        m = da.group_features(s, b, g)
        assert m.shape == (len(b["t_end"]), len(cols)), g
    with pytest.raises(ValueError):
        da.group_features(s, b, "macro")
    with pytest.raises(ValueError):
        da.group_features(s, b, "nonexistent")


def test_features_do_not_use_future_minutes():
    s = _minutes()
    b = da.frame_bars(s, "1h")
    base, _ = da.base_features(b)
    groups = {g: da.group_features(s, b, g) for g in FEATURE_GROUPS if g != "macro"}
    k = 60 * 24 * 30
    rng = np.random.default_rng(5)
    c2 = s.close.copy()
    c2[k:] = c2[k:] * np.exp(rng.normal(0, 0.05, len(c2) - k))
    s2 = Series(s.ts_ms, s.open.copy(), s.high.copy(), s.low.copy(), c2, s.spread)
    s2.open[k:] = c2[k:]
    s2.high[k:] = c2[k:] * 1.001
    s2.low[k:] = c2[k:] * 0.999
    b2 = da.frame_bars(s2, "1h")
    base2, _ = da.base_features(b2)
    # 判断の時刻(足の終わり)が変えた分(k番目の分)より前の行は、全部同じ
    before = b["t_end"] <= s.ts_ms[k]
    assert before.sum() > 500
    assert np.array_equal(base[before], base2[: len(base)][before], equal_nan=True)
    for g, m in groups.items():
        m2 = da.group_features(s2, b2, g)
        assert np.array_equal(m[before], m2[: len(m)][before], equal_nan=True), g


def test_run_cell_statuses_distinguish_missing_causes():
    s = _minutes()
    b = da.frame_bars(s, "1h")
    base, _ = da.base_features(b)
    # 本数不足(足の本数が300未満)
    short = da.run_cell("bin3", b, base, "fx", n_bars=100)
    assert short["status"] == "本数不足"
    # 特徴が全部NaN
    nan_x = np.full((len(b["t_end"]), 3), np.nan)
    cell = da.run_cell("bin3", b, nan_x, "fx", n_bars=len(b["t_end"]))
    assert cell["status"] == "特徴なし"


def test_run_cell_rejects_holdout_bars():
    s = _minutes()
    b = da.frame_bars(s, "1h")
    base, _ = da.base_features(b)
    b_bad = dict(b, t_end=b["t_end"] + (sa.HOLDOUT_MS - int(b["t_end"][0])))
    with pytest.raises(sa.HoldoutError):
        da.run_cell("bin3", b_bad, base, "fx", n_bars=len(b["t_end"]))


def test_run_symbol_records_every_cell_and_family_per_symbol():
    s = _minutes(n=60 * 24 * 45)
    res = da.run_symbol(
        s, "crypto", "BTC_JPY",
        frames=("1h", "1M", "1d"), reps=("bin2", "level"), groups=("trend", "macro"),
        min_bars=300, min_train=100, min_half=10,
    )  # fmt: skip
    cells = res["family"]["cells"]
    assert len(cells) == 3 * 2 * 2
    by = {(c["frame"], c["rep"], c["group"]): c for c in cells}
    assert by[("1M", "bin2", "trend")]["status"] == "本数不足"
    assert by[("1d", "bin2", "trend")]["status"] == "本数不足"  # 45日 < 300本
    assert by[("1h", "bin2", "macro")]["status"] == "データなし"
    assert by[("1h", "level", "trend")]["status"] in ("検定", "評価行なし", "特徴なし", "本数不足")
    assert by[("1h", "bin2", "trend")]["n_bars"] > 300
    assert res["family"]["n_family"] == sa.N_FAMILY
    assert res["n_cells"] == 12 and res["symbol"] == "BTC_JPY"
    json.dumps(res)  # JSONにできる


def test_run_stage_a_skips_missing_data_and_writes_json(tmp_path):
    path = tmp_path / "x.sqlite3"
    with Store(path) as store:
        _trades(store, _ms("2022-01-01T00:00:00") + MINUTE_MS * np.arange(3000), "BTC_JPY")
    out = tmp_path / "out" / "r.json"
    res = da.run_stage_a(
        path, "crypto", symbols=("BTC_JPY", "ETH_JPY"), frames=("1h",), reps=("bin2",),
        groups=("trend",), min_bars=10, min_train=5, min_half=2, out_path=out,
    )  # fmt: skip
    assert res["symbols"]["ETH_JPY"]["status"] == "データなし"
    assert "family" in res["symbols"]["BTC_JPY"]
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["asset"] == "crypto" and set(loaded["symbols"]) == {"BTC_JPY", "ETH_JPY"}


def test_run_symbol_reaches_tested_status_on_multi_year_series():
    s = _minutes(start="2021-06-01T00:00:00", n=60 * 24 * 760, seed=3)
    res = da.run_symbol(
        s, "crypto", "BTC_JPY", frames=("4h",), reps=("bin2", "logret", "level"),
        groups=("session",), min_bars=300, min_train=100, min_half=20, boot=200,
    )  # fmt: skip
    cells = {c["rep"]: c for c in res["family"]["cells"]}
    assert all(c["status"] == "検定" for c in cells.values()), cells
    assert all(c["n_eval"] > 100 for c in cells.values())
    assert "mae_value" in cells["level"] and "logloss" in cells["bin2"]
    assert res["family"]["n_tested"] == 3


def test_run_stage_a_corrects_once_over_all_symbols(tmp_path, monkeypatch):
    path = tmp_path / "x.sqlite3"
    with Store(path) as store:
        for sym in ("BTC_JPY", "ETH_JPY"):
            _trades(store, _ms("2022-01-01T00:00:00") + MINUTE_MS * np.arange(3000), sym)
    calls = []
    real = sa.family_decision

    def spy(cells, *args, **kwargs):
        calls.append((len(cells), args, kwargs))
        return real(cells, *args, **kwargs)

    monkeypatch.setattr(sa, "family_decision", spy)
    res = da.run_stage_a(
        path, "crypto", symbols=("BTC_JPY", "ETH_JPY"), frames=("1h",), reps=("bin2",),
        groups=("trend",), min_bars=10, min_train=5, min_half=2,
    )  # fmt: skip
    # 補正は全銘柄まとめて1回だけ。分母は登録の3,720
    assert len(calls) == 1
    n_cells, args, kwargs = calls[0]
    assert n_cells == 2
    assert kwargs.get("n_family", args[0] if args else sa.N_FAMILY) == sa.N_FAMILY == 3720
    assert res["family"]["n_family"] == 3720
    assert res["symbols"]["BTC_JPY"]["family"]["n_family"] == 3720
    assert len(res["symbols"]["ETH_JPY"]["family"]["cells"]) == 1


def test_run_stage_a_corrects_once_over_fx_and_crypto(tmp_path, monkeypatch):
    path = tmp_path / "x.sqlite3"
    with Store(path) as store:
        _trades(store, _ms("2022-01-01T00:00:00") + MINUTE_MS * np.arange(3000), "BTC_JPY")
    cfg_fx = da.asset_config("fx")
    calls = []
    real = sa.family_decision

    def spy(cells, *args, **kwargs):
        calls.append((len(cells), args, kwargs))
        return real(cells, *args, **kwargs)

    monkeypatch.setattr(sa, "family_decision", spy)
    out = tmp_path / "one.json"
    res = da.run_stage_a(
        path, ["fx", "crypto"], symbols={"crypto": ("BTC_JPY",), "fx": cfg_fx["symbols"][:1]},
        frames=("1h",), reps=("bin2",), groups=("trend",), min_bars=10, min_train=5,
        min_half=2, out_path=out,
    )  # fmt: skip
    # FXと暗号資産を合わせて、補正は1回だけ。分母は登録の3,720
    assert len(calls) == 1
    assert calls[0][2].get("n_family", sa.N_FAMILY) == sa.N_FAMILY == 3720
    assert res["family"]["n_family"] == 3720
    assert set(res["assets"]) == {"fx", "crypto"}
    assert res["assets"]["crypto"]["symbols"]["BTC_JPY"]["family"]["n_family"] == 3720
    assert json.loads(out.read_text(encoding="utf-8"))["family"]["n_family"] == 3720


def test_run_stage_a_materializes_iterators_and_dedupes_symbols(tmp_path):
    path = tmp_path / "x.sqlite3"
    with Store(path) as store:
        for sym in ("BTC_JPY", "ETH_JPY"):
            _trades(store, _ms("2022-01-01T00:00:00") + MINUTE_MS * np.arange(3000), sym)
    res = da.run_stage_a(
        path, "crypto", symbols=("BTC_JPY", "BTC_JPY", "ETH_JPY"), frames=iter(("1h",)),
        reps=iter(("bin2",)), groups=iter(("trend",)), min_bars=10, min_train=5, min_half=2,
    )  # fmt: skip
    # イテレータでも評価が0組にならず、重複銘柄で補正済みセルの対応がずれない
    assert res["params"]["frames"] == ["1h"]
    assert len(res["symbols"]["BTC_JPY"]["cells"]) == 1
    assert len(res["symbols"]["ETH_JPY"]["cells"]) == 1
    assert res["symbols"]["ETH_JPY"]["cells"][0]["symbol"] == "ETH_JPY"


def test_daily_group_with_no_completed_day_is_all_nan():
    # 1取引日に300本だけ(完了日なし): IndexError にならず全列が欠損
    series = _minutes(n=300)
    bars = da.frame_bars(series, "1h")
    x = da.group_features(series, bars, "daily")
    assert x.shape[0] == len(bars["t_end"]) and np.isnan(x).all()
