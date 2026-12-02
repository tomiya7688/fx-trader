# エンジンのテスト: 未来を使わないこと、統計の正しさ、保存と目録の読み込み、植え込んだ関連の検出
import sqlite3

import numpy as np
import pytest

pd = pytest.importorskip("pandas")

from fx_trader.engine import features as F  # noqa: E402
from fx_trader.engine import interact as I  # noqa: E402
from fx_trader.engine import methods as M  # noqa: E402
from fx_trader.engine import screen as S  # noqa: E402
from fx_trader.engine import validate as V  # noqa: E402
from fx_trader.engine.catalog import (  # noqa: E402
    Paths,
    SeriesSpec,
    build_catalog,
    date_to_day,
    load_daily,
    load_stream_table,
)
from fx_trader.engine.store import EngineStore  # noqa: E402


# {"責務": {"_walk": "乱数の価格系列(日足)を作る"}, "引数": {"n": "日数", "seed": "種"}, "戻り値": {"df": "日足"}}
def _walk(n=600, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    day = np.arange(16000, 16000 + n)
    return pd.DataFrame(
        {
            "open": c,
            "high": c * 1.005,
            "low": c * 0.995,
            "close": c,
            "volume": rng.uniform(1, 2, n),
            "rv": 0.01 * rng.uniform(0.5, 1.5, n),
        },
        index=pd.Index(day, name="day"),
    )


# 特徴は、その日より後のデータを変えても変わらない(行tはt-1日までを使う)
def test_features_do_not_use_future():
    spec = SeriesSpec("fx:T", "fx", "日", "price", "x")
    df = _walk()
    cal = np.arange(16000, 16600)
    a = F.to_calendar(F.series_features(spec, df), cal, 0)
    T = 16400
    df2 = df.copy()
    df2.loc[df2.index >= T, ["open", "high", "low", "close", "volume", "rv"]] *= 3.0
    b = F.to_calendar(F.series_features(spec, df2), cal, 0)
    upto = T - cal[0]
    assert np.allclose(a[: upto + 1], b[: upto + 1], equal_nan=True)
    assert not np.allclose(a[upto + 3 :], b[upto + 3 :], equal_nan=True)


# 確定の遅れ(extra_lag)の分だけ、さらに遅らせて使う
def test_extra_lag_delays_values():
    feat = pd.DataFrame({"x": np.arange(100.0)}, index=np.arange(50, 150))
    cal = np.arange(60, 140)
    a, b = F.to_calendar(feat, cal, 0), F.to_calendar(feat, cal, 3)
    assert b[0, 0] == a[0, 0] - 3


# 週末などの欠けは、直前の観測を延ばして使う
def test_calendar_forward_fill_limited():
    feat = pd.DataFrame({"x": [1.0, 2.0]}, index=[100, 101])
    cal = np.arange(100, 130)
    out = F.to_calendar(feat, cal, 0)[:, 0]
    assert out[2] == 2.0 and out[3] == 2.0 and np.isnan(out[-1])


# 季節性とイベント距離の値
def test_seasonal_and_events():
    cal = np.arange(19000, 19040)
    s = F.seasonal_features(cal)
    assert s["season|dow0"].sum() + s["season|dow1"].sum() > 0
    ev = F.event_features(cal, {"nfp": np.array([19005, 19030])})
    assert (
        ev["event|nfp_to_next"][0] == 5
        and ev["event|nfp_today"][5] == 1
        and ev["event|nfp_since_last"][6] == 1
    )


# 五十日は flows.calendar と同じ(祝日・年末年始・土日は直前の営業日へ繰り上げ)
def test_seasonal_gotobi_matches_flows_calendar():
    from fx_trader.flows.calendar import gotobi_days

    start, end = np.datetime64("2025-04-20"), np.datetime64("2026-01-31")
    cal = np.arange(start, end + np.timedelta64(1, "D")).astype("int64")
    flags = F.seasonal_features(cal)["season|gotobi"]
    found = gotobi_days(start.astype(object), end.astype(object))
    expected = np.isin(cal.astype("datetime64[D]"), np.array(sorted(found), "datetime64[D]"))
    assert (flags == expected).all()

    def flag(text):
        return flags[int(np.datetime64(text).astype("int64") - cal[0])]

    # 2025-05-05(こどもの日)は休みで、直前の営業日の5月2日(金)に繰り上げる
    assert flag("2025-05-02") == 1 and flag("2025-05-05") == 0
    # 2025-05-25は日曜日で、5月23日(金)に繰り上げる
    assert flag("2025-05-23") == 1 and flag("2025-05-25") == 0
    # 12月30日は営業日、12月31日は年末の休み。1月5日は月曜日の営業日
    assert flag("2025-12-30") == 1 and flag("2025-12-31") == 0 and flag("2026-01-05") == 1
    # 土日は五十日にならない
    dow = (cal + 3) % 7
    assert flags[dow >= 5].sum() == 0


# BHのq値は単調で、全部有意ならすべて小さい
def test_bh_q():
    q = S.bh_q(np.array([0.001, 0.02, 0.5, np.nan]))
    assert q[0] <= q[1] <= q[2] and np.isnan(q[3])


# 重みつき相関は、欠損のある場合もnumpyの相関と一致する
def test_wcorr_matches_numpy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    y = 0.4 * x + rng.normal(size=500)
    x[::7] = np.nan
    Mk = np.isfinite(x)[:, None].astype(float)
    V0 = np.where(np.isfinite(x), x, 0)[:, None]
    r, p, _ = S._wcorr(Mk, V0, V0**2, np.ones((500, 1)), y, np.zeros(1), 0.0)
    ok = np.isfinite(x)
    assert abs(r[0, 0] - np.corrcoef(x[ok], y[ok])[0, 1]) < 1e-9 and p[0, 0] < 1e-6


# 植え込んだ関連(特徴0→目的)を1段目が最上位にし、雑音は上位に出ない
def test_stage1_finds_planted_signal():
    rng = np.random.default_rng(2)
    n, p = 800, 60
    X = rng.normal(size=(n, p)).astype(np.float32)
    y = 0.25 * X[:, 3] + rng.normal(size=n)
    s1 = S.stage1(np.arange(n), X, y[:, None].astype(np.float32), log=lambda *_: None)
    assert np.argmin(s1.arrays["sp"][0]) == 3 and s1.arrays["sp"][0, 3] < 1e-8
    assert (s1.arrays["sp"][0] < 1e-4).sum() == 1
    assert np.sign(s1.arrays["sh1"][0, 3]) == np.sign(s1.arrays["sh2"][0, 3]) == 1


# 転送エントロピー・グレンジャー・距離相関は、植え込んだ関連で小さいp値を出す(雑音の特徴では出ない)
def test_methods_detect_dependency():
    rng = np.random.default_rng(3)
    n = 900
    x = rng.normal(size=(n, 2))
    y = np.where(x[:, 0] > 0, 0.6, -0.6) + rng.normal(size=n)
    _, pte = M.te_scan(x, y, rng, nulls=60)
    _, pg = M.granger_scan(x, y)
    _, pd_ = M.dcor_scan(x, y, rng, max_rows=400, nulls=30)
    assert pte[0] < 0.05 < pte[1] and pg[0] < 1e-6 and pd_[0] < 0.05


# 相互作用: 積だけで効く関連を、親が効かなくても見つける
def test_interaction_finds_product():
    rng = np.random.default_rng(4)
    n = 1500
    X = rng.normal(size=(n, 6)).astype(np.float32)
    y = (X[:, 0] * X[:, 1] + rng.normal(size=n) * 0.7).astype(np.float32)
    rows, tests = I.interaction_scan(
        X,
        y[:, None],
        [np.arange(6)],
        [f"s{i}|f" for i in range(6)],
        ["T:a"],
        n_top=6,
        max_targets=1,
    )
    best = min((r for r in rows if r["kind"] == "product"), key=lambda r: r["p"])
    assert {best["a"], best["b"]} == {"s0|f", "s1|f"} and best["q"] < 0.01 and tests > 0


# 保存: 日足と特徴の往復
def test_store_roundtrip(tmp_path):
    st = EngineStore(tmp_path / "e.sqlite3")
    df = _walk(50)
    st.upsert_daily("a", df)
    assert np.allclose(st.read_daily("a").close.to_numpy(), df.close.to_numpy())
    cal = np.arange(16010, 16040)
    st.put_blob("feature_blob", "f", 16000, np.arange(50, dtype=np.float32))
    names, mat = st.read_blobs("feature_blob", cal)
    assert names == ["f"] and mat[0, 0] == 10 and mat[-1, 0] == 39
    st.close()


# 目録: 外部DBの系列と損益の流れのCSVを、日の格子で読める(取引日=日本時間7:00境、COTは3日遅れの指定)
def test_catalog_loads_ext_and_streams(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    con = sqlite3.connect(data / "external.sqlite3")
    con.executescript(
        "create table series(source text, series_id text, date text, value real, primary key(source,series_id,date));"
        "create table events(kind text, ts_ms integer, label text, source text, forecast real, actual real, previous real);"
        "create table cot(code text, name text, date text, oi real, dealer_long real, dealer_short real, dealer_spread real, asset_long real, asset_short real, asset_spread real, lev_long real, lev_short real);"
    )
    con.executemany(
        "insert into series values('ecb','EURUSD',?,?)",
        [(f"2024-01-{d:02d}", 1.1 + d / 100) for d in range(1, 11)],
    )
    con.execute("insert into cot values('097741','JPY','2024-01-02',100,0,0,0,10,5,0,20,30)")
    con.commit()
    con.close()
    sc = tmp_path / "scratch"
    (sc / "out").mkdir(parents=True)
    pd.DataFrame(
        {
            "stream": ["s1"] * 70,
            "group": "g",
            "day": np.arange(19000, 19070),
            "pnl_bp": 1.0,
            "trades": 1,
        }
    ).to_csv(sc / "out" / "streams_x.csv", index=False)
    paths = Paths(data, sc)
    specs = build_catalog(paths)
    names = {s.name: s for s in specs}
    assert (
        "ext:ecb:EURUSD" in names and names["cot:JPY:net_lev"].extra_lag == 3 and "pnl:s1" in names
    )
    d = load_daily(names["ext:ecb:EURUSD"], paths)
    assert d.index[0] == date_to_day(["2024-01-01"])[0] and len(d) == 10
    assert load_stream_table(paths)["pnl:s1"].sum() == 70
    c = load_daily(names["cot:JPY:net_lev"], paths)
    assert abs(c.close.iloc[0] - (-10 / 100)) < 1e-12


# 検証の部品: 向きの指標は、完璧な予測で正解率1・費用後の日勝率1になり、前半/後半/直近を持つ
def test_direction_metrics_perfect_prediction():
    rng = np.random.default_rng(5)
    ret = rng.normal(0, 0.01, 400)
    prob = np.where(ret > 0, 0.9, 0.1)
    m = V.direction_metrics(prob, ret, 0.0)
    assert (
        m["acc"] == 1.0
        and m["acc_top10"] == 1.0
        and m["worst_day_bp"] >= 0
        and m["recent"]["n"] == V.RECENT
    )


# 検証の部品: 時間減衰の重みは新しい日ほど大きく、選択は学習の行だけで植え込んだ特徴を選ぶ
def test_select_top_picks_planted_feature():
    rng = np.random.default_rng(6)
    n = 600
    X = rng.normal(size=(n, 30))
    y = X[:, 7] + rng.normal(size=n)
    w = V.decay_weights(np.arange(n), n)
    assert w[-1] > w[0]
    idx, r = V.select_top(X, y, w, 3)
    assert idx[0] == 7


# 日の損益の指標: 見送りの日は集計に入らず、取引した日の割合を持つ
def test_gate_metrics_coverage():
    pnl = np.array([1.0, -1.0, 2.0, 3.0] * 100)
    traded = np.array([True, False, True, True] * 100)
    m = V.gate_metrics(pnl, traded)
    assert m["coverage"] == 0.75 and m["win_day"] == 1.0 and m["worst_day_bp"] == 1.0
