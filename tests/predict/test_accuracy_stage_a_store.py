"""段階Aの予想の保存と精度の表のテスト。小さな合成データだけを使う。"""

import datetime as dt

import numpy as np

from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict.accuracy_stage_a_store import (
    TRADER_FIELDS,
    accuracy_table,
    compact_report,
    join_compact_with_bars,
    load_compact,
    read_prediction_rows,
    save_compact_predictions,
    save_prediction_rows,
)

DAY_MS = 86_400_000
KEY = {"asset": "fx", "symbol": "USD_JPY", "frame": "1d", "rep": "bin3", "group": "trend"}


# {
#   "責務": {"_data": "日足の合成データ(前の変化が次の変化に効く)と足の辞書を作る"},
#   "引数": {"n": "本数"},
#   "戻り値": {"close,t,x,bars": "終値、時刻、特徴、足の辞書"}
# }
def _data(n=900):
    rng = np.random.default_rng(1)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.5 * r[i - 1] + rng.normal(0, 0.01)
    close = 100.0 * np.exp(np.cumsum(r))
    start = int(dt.datetime(2012, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
    t = start + DAY_MS * np.arange(1, n + 1)
    x = np.c_[r, np.r_[0.0, r[:-1]]]
    one = np.ones(len(t), np.int64)
    o = np.concatenate([close[:1], close[:-1]])  # 始値は前の足の終値(窓あき無し)
    bars = {
        "t_end": t,
        "c": close,
        "h": close * 1.001,
        "l": close * 0.999,
        "o": o,
        "n": one,
        "exp": one,
    }
    return close, t, x, bars


# {
#   "責務": {"test_saved_rows_have_exit_after_decision_and_trader_fields": "保存した行の項目と、決済が判断より後であること"},
#   "処理": ["項目の欠けと確率の範囲、価格と対数の変化の整合"],
#   "引数": [],
#   "戻り値": []
# }
def test_saved_rows_have_exit_after_decision_and_trader_fields(tmp_path):
    close, t, x, bars = _data()
    res = sa.evaluate_class("bin3", close, t, x, min_train=150)
    n = save_prediction_rows(tmp_path, KEY, res, bars)
    rows = read_prediction_rows(tmp_path / "fx_USD_JPY_1d_bin3_trend.jsonl")
    assert n == len(rows) == len(res["rows"]) > 0
    for r in rows:
        assert r["t_exit"] > r["t_decide"]
        assert set(TRADER_FIELDS) <= set(r)
        assert 0.0 <= r["p_pred"] <= 1.0
        assert r["pred_dir"] in (-1, 0, 1)
    # 判断の足の終値と、実際の変化が整合する(先の足の値を使っている)
    r0 = rows[0]
    assert abs(np.log(r0["c1"] / r0["c0"]) - r0["ret"]) < 1e-9


# {
#   "責務": {"test_p_pred_is_not_probability_of_the_true_class": "p_predが答えの区分の確率でないこと"},
#   "処理": ["p_predは常にp_true以上で、一部は大きい"],
#   "引数": [],
#   "戻り値": []
# }
def test_p_pred_is_not_probability_of_the_true_class(tmp_path):
    close, t, x, bars = _data()
    res = sa.evaluate_class("bin3", close, t, x, min_train=150)
    # 予想した区分の確率は、答えの区分の確率以上(最大の確率だから)
    assert (res["p_pred"] + 1e-12 >= res["p_true"]).all()
    assert (res["p_pred"] > res["p_true"]).any()


# {
#   "責務": {"test_accuracy_table_has_no_money_columns": "精度の表が円の項目を持たないこと"},
#   "処理": ["項目の集合と当たり割合の一致"],
#   "引数": [],
#   "戻り値": []
# }
def test_accuracy_table_has_no_money_columns(tmp_path):
    close, t, x, bars = _data()
    res = sa.evaluate_class("bin3", close, t, x, min_train=150)
    save_prediction_rows(tmp_path, KEY, res, bars)
    rows = read_prediction_rows(tmp_path / "fx_USD_JPY_1d_bin3_trend.jsonl")
    table = accuracy_table(rows)
    assert len(table) == 1
    assert set(table[0]) == {
        "asset", "symbol", "frame", "rep", "group", "n", "hit_rate", "logloss",
    }  # fmt: skip
    assert abs(table[0]["hit_rate"] - float(res["hit"].mean())) < 1e-12


# {
#   "責務": {"test_level_rows_have_direction_without_probability": "値の予想の行が向きを持ち確率を持たないこと"},
#   "処理": ["p_predがNone"],
#   "引数": [],
#   "戻り値": []
# }
def test_level_rows_have_direction_without_probability(tmp_path):
    close, t, x, bars = _data()
    res = sa.evaluate_level(close, t, x, min_train=150)
    key = {**KEY, "rep": "level"}
    save_prediction_rows(tmp_path, key, res, bars)
    rows = read_prediction_rows(tmp_path / "fx_USD_JPY_1d_level_trend.jsonl")
    assert rows and all(r["p_pred"] is None and r["pred_dir"] in (-1, 0, 1) for r in rows)


# {
#   "責務": {"test_class_direction_per_rep": "持ち方ごとの区分の向きの対応"},
#   "処理": ["bin2・bin7・logretの向き"],
#   "引数": [],
#   "戻り値": []
# }
def test_class_direction_per_rep():
    assert list(sa.class_direction("bin2", [], 2)) == [-1, 1]
    assert list(sa.class_direction("bin7", [], 7)) == [-1, -1, -1, 0, 1, 1, 1]
    # 相対の変化: 区間が0をまたぐ区分は0
    d = sa.class_direction("logret", np.array([-0.02, -0.01, 0.01, 0.02]), 5)
    assert list(d) == [-1, -1, 0, 1, 1]


# {
#   "責務": {"test_run_cell_saves_via_sink_without_changing_cell": "保存しても測定の値が変わらないこと"},
#   "処理": ["保存あり・なしのrun_cellの結果が同じで、ファイルができる"],
#   "引数": [],
#   "戻り値": []
# }
def test_run_cell_saves_via_sink_without_changing_cell(tmp_path):
    from fx_trader.predict.accuracy_stage_a_data import _make_sink, run_cell

    close, t, x, bars = _data()
    kw = {"min_bars": 100, "min_train": 150, "min_half": 30}
    plain = run_cell("bin3", bars, x, "fx", len(t), **kw)
    saved = run_cell("bin3", bars, x, "fx", len(t), pred_sink=_make_sink(tmp_path, KEY), **kw)
    assert plain == saved  # 保存しても測定の値は変わらない
    assert (tmp_path / "fx_USD_JPY_1d_bin3_trend.jsonl").exists()
    assert _make_sink(None, KEY) is None


# {
#   "責務": {"test_compact_save_dtypes_and_report": "コンパクト保存の型・1組1ファイル・サイズ報告を確かめる"},
#   "処理": ["時刻int64・確率float32・向きint8・変化float32で1組1ファイル", "報告の行数と総バイト数がファイルと一致"],
#   "引数": [],
#   "戻り値": []
# }
def test_compact_save_dtypes_and_report(tmp_path):
    close, t, x, bars = _data()
    res = sa.evaluate_class("bin3", close, t, x, min_train=150)
    n = save_compact_predictions(tmp_path, KEY, res, bars)
    f = tmp_path / "fx_USD_JPY_1d_bin3_trend.npz"
    assert n == len(res["rows"]) > 0 and f.exists()
    with np.load(f) as z:
        assert z["t"].dtype == np.int64 and z["p"].dtype == np.float32
        assert z["d"].dtype == np.int8 and z["r"].dtype == np.float32
        assert len(z["t"]) == n
    rep = compact_report(tmp_path)
    assert rep["rows"] == {"fx_USD_JPY_1d_bin3_trend": n}
    assert rep["total_bytes"] == f.stat().st_size


# {
#   "責務": {"test_join_uses_only_entry_and_hold_bars": "結合が判断時の足と保有中の足だけを使い、決済より後の足を使わないこと"},
#   "処理": ["小さな合成の足5本と予想3行を結合して行数を確かめる", "足i+2(決済より後)の高値・安値を極端に変えても、hi1・lo1・c1が変わらない", "足が無い行は捨てる"],
#   "引数": [],
#   "戻り値": []
# }
def test_join_uses_only_entry_and_hold_bars(tmp_path):
    t = 1_000_000 + DAY_MS * np.arange(1, 6)
    bars = {"t_end": t, "c": np.array([10.0, 11.0, 12.0, 13.0, 14.0]),
            "h": np.array([10.5, 11.5, 12.5, 13.5, 14.5]), "l": np.array([9.5, 10.5, 11.5, 12.5, 13.5]),
            "o": np.array([10.0, 10.0, 11.0, 12.0, 13.0]), "n": np.ones(5, np.int64), "exp": np.ones(5, np.int64)}  # fmt: skip
    arrays = {"t": np.array([t[0], t[3], t[4], t[1] + 1]), "p": np.array([0.6, np.nan, 0.7, 0.6], np.float32),
              "d": np.array([1, -1, 1, 1], np.int8), "r": np.array([0.1, 0.2, 0.3, 0.4], np.float32)}  # fmt: skip
    rows, dropped, gap = join_compact_with_bars(arrays, bars, KEY)
    # t[4]は次の足が無く、t[1]+1は足の終わりと一致しないため2行捨てる
    assert len(rows) == 2 and dropped == 2 and gap == 0
    assert rows[0]["c0"] == 10.0 and rows[0]["c1"] == 11.0
    assert rows[0]["hi1"] == 11.5 and rows[0]["lo1"] == 10.5 and rows[0]["t_exit"] == int(t[1])
    assert rows[1]["p_pred"] is None
    bad = {k: v.copy() for k, v in bars.items()}
    bad["h"][2:], bad["l"][2:], bad["c"][2:] = 999.0, -999.0, 999.0  # 決済(足1)より後の足を壊す
    rows2, _, _ = join_compact_with_bars({k: v[:1] for k, v in arrays.items()}, bad, KEY)
    assert (rows2[0]["c1"], rows2[0]["hi1"], rows2[0]["lo1"]) == (11.0, 11.5, 10.5)
    # 保存→読み込みの往復
    f = tmp_path / "a.npz"
    np.savez(f, **arrays)
    assert len(load_compact(f)["t"]) == 4


# {
#   "責務": {"_join_bars": "結合のテスト用に、1日足の合成の足を作る(時刻の列を指定できる)"},
#   "処理": ["終値を一定の値にし、高値・安値・始値を終値の近くに置く", "本数と期待本数は1にする"],
#   "引数": {"t": "足の終わりの時刻(ms)の列"},
#   "戻り値": {"bars": "frame_barsと同じ形の足の辞書"}
# }
def _join_bars(t):
    c = 100.0 + np.arange(len(t), dtype=float)
    one = np.ones(len(t), np.int64)
    return {"t_end": np.asarray(t, np.int64), "c": c, "h": c + 0.5, "l": c - 0.5,
            "o": c - 0.1, "n": one, "exp": one}  # fmt: skip


# {
#   "責務": {"_join_arrays": "結合のテスト用に、判断の時刻1行だけの予想の配列を作る"},
#   "処理": ["時刻・確率・向き・対数の変化を1行ずつ入れる"],
#   "引数": {"t": "判断の時刻(ms)"},
#   "戻り値": {"arrays": "load_compactと同じ形の配列の辞書"}
# }
def _join_arrays(t):
    return {"t": np.array([t], np.int64), "p": np.array([0.6], np.float32),
            "d": np.array([1], np.int8), "r": np.array([0.1], np.float32)}  # fmt: skip


# {
#   "責務": {"test_join_adjacent_bar_is_used": "判断の足の次の足が時刻で直後(足の長さ分後)なら、結合して取引の行を作ること"},
#   "処理": ["連続した5本の日足で、足1の判断を結合する", "行ができ、決済の時刻が足2の終わりであること、直後判定の件数が0であること"],
#   "引数": [],
#   "戻り値": []
# }
def test_join_adjacent_bar_is_used():
    t = 1_000_000 + DAY_MS * np.arange(1, 6)
    rows, dropped, gap = join_compact_with_bars(_join_arrays(t[1]), _join_bars(t), KEY)
    assert len(rows) == 1 and dropped == 0 and gap == 0
    assert rows[0]["t_exit"] == int(t[2]) and rows[0]["c1"] == 102.0


# {
#   "責務": {"test_join_skips_row_when_bar_between_is_missing": "判断の足と次の足の間の足が欠けていると、取引を作らず件数を数えること"},
#   "処理": ["連続した5本の日足から足2を除き、足1の判断を結合する", "行が無く、直後でない件数が1であること(欠けた足の値は使わない)"],
#   "引数": [],
#   "戻り値": []
# }
def test_join_skips_row_when_bar_between_is_missing():
    t = 1_000_000 + DAY_MS * np.arange(1, 6)
    keep = np.array([True, True, False, True, True])
    bars = {k: v[keep] for k, v in _join_bars(t).items()}
    rows, dropped, gap = join_compact_with_bars(_join_arrays(t[1]), bars, KEY)
    assert rows == [] and dropped == 0 and gap == 1


# {
#   "責務": {"test_join_skips_row_across_weekend": "金曜の判断の次の足が月曜(3日後)のとき、週末をまたぐ行を結合せず件数を数えること"},
#   "処理": ["金曜の足の終わりを判断時刻にし、次の足を月曜の足にする", "行が無く、直後でない件数が1であること"],
#   "引数": [],
#   "戻り値": []
# }
def test_join_skips_row_across_weekend():
    fri = int(dt.datetime(2026, 12, 18, 21, 0, tzinfo=dt.UTC).timestamp() * 1000)
    mon = fri + 3 * DAY_MS
    t = np.array([fri - DAY_MS, fri, mon], np.int64)
    rows, dropped, gap = join_compact_with_bars(_join_arrays(fri), _join_bars(t), KEY)
    assert rows == [] and dropped == 0 and gap == 1
