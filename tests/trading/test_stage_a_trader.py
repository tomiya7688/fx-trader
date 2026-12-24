"""段階Aの取引器のテスト。小さな合成の予想だけを使い、実データ・測定は使わない。"""

import copy
import datetime as dt
import math

import pytest

from fx_trader.costs import Cost
from fx_trader.predict.accuracy_stage_a import HoldoutError
from fx_trader.predict.accuracy_stage_a_store import accuracy_table
from fx_trader.trading import stage_a_trader as sat
from fx_trader.trading.stage_a_trader import (
    Limits,
    TradeRule,
    default_cost,
    run_trader,
)

DAY_MS = 86_400_000
T0 = int(dt.datetime(2020, 1, 1, tzinfo=dt.UTC).timestamp() * 1000)
LIMITS = Limits(capital_jpy=100000.0, leverage_limit=20.0)
_RealTradeRule = TradeRule


# {
#   "責務": {"TradeRule": "既存の試験用に、費用の関門を切ったTradeRuleを作る(関門の試験は sat.TradeRule を直接使う)"},
#   "処理": ["cost_gateが無ければFalseにして本物のTradeRuleを作る"],
#   "引数": {"*a,**kw": "TradeRuleと同じ"},
#   "戻り値": {"rule": "TradeRule"}
# }
def TradeRule(*a, **kw):  # noqa: N802
    kw.setdefault("cost_gate", False)
    return _RealTradeRule(*a, **kw)


# テスト専用のルール値。事前登録の値ではない
RULE = TradeRule(min_prob=0.5, stop_log=0.02, share=1.0, min_units=None)


# {
#   "責務": {"_cost": "テスト用の固定の費用(往復10bp: 手数料2・価格差3・滑り5)を返す"},
#   "引数": {"asset,symbol,ts,notional,hold": "取引器が渡す値"},
#   "戻り値": {"cost": "Cost"}
# }
def _cost(asset, symbol, ts, notional, hold):
    return Cost(2.0, 3.0, 5.0, 0.0, 0.0, 10.0, False, True, True, False)


# {
#   "責務": {"_row": "予想の1行を作る(1日ごとに判断し、翌日に決済)。既定は窓あき無し(o1=c0)、1日の足が揃っている(n1=exp1=1440)"},
#   "引数": {"i": "番号", "d": "予想の向き", "p": "確率", "c0,c1": "判断時・決済時の終値", "hi,lo": "翌日の高値・安値", "o1": "翌日の始値(Noneならc0)", "n1,exp1": "翌日の観測した1分の本数と期待の本数"},
#   "戻り値": {"row": "辞書"}
# }
def _row(i, d=1, p=0.9, c0=100.0, c1=101.0, hi=None, lo=None, o1=None, n1=1440, exp1=1440):
    return {
        "asset": "fx", "symbol": "USD_JPY", "frame": "1d", "rep": "bin2", "group": "trend",
        "t_decide": T0 + i * DAY_MS, "t_exit": T0 + (i + 1) * DAY_MS,
        "c0": c0, "c1": c1, "hi1": hi if hi is not None else max(c0, c1),
        "lo1": lo if lo is not None else min(c0, c1),
        "o1": c0 if o1 is None else o1, "n1": n1, "exp1": exp1,
        "ret": math.log(c1 / c0), "pred_dir": d, "p_pred": p,
        # 取引器が読んではいけない項目(答え)
        "y": 1, "hit": 1.0, "p_true": 0.9, "pred": 1,
    }  # fmt: skip


# {
#   "責務": {"_run": "テスト用の固定の費用で取引器を回す"},
#   "処理": ["run_traderを費用の固定関数つきで呼ぶ"],
#   "引数": {"rows": "予想の行", "rule": "ルール", "limits": "元手と倍率の上限"},
#   "戻り値": {"result": "run_traderの結果"}
# }
def _run(rows, rule=RULE, limits=LIMITS):
    return run_trader(rows, rule, "fx", limits, _cost)


# {
#   "責務": {"test_cost_is_subtracted_from_gross": "往復の費用が損益から引かれること"},
#   "処理": ["10万円の買いで費用10bp(100円)を引き、内訳も確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_cost_is_subtracted_from_gross():
    res = _run([_row(0)])
    t = res["trades"][0]
    assert t["notional_jpy"] == pytest.approx(100000.0)
    assert t["gross_jpy"] == pytest.approx(1000.0)
    assert t["cost_jpy"] == pytest.approx(100.0)  # 10bp x 10万円
    assert t["pnl_jpy"] == pytest.approx(900.0)
    assert t["cost_breakdown_jpy"]["fee"] == pytest.approx(20.0)
    assert res["summary"]["cost_breakdown_jpy"]["spread"] == pytest.approx(30.0)
    assert res["summary"]["final_equity_jpy"] == pytest.approx(100900.0)


# {
#   "責務": {"test_entry_conditions_skip_flat_and_low_probability": "向き0と確率不足の行を建てないこと"},
#   "処理": ["3行のうち1件だけ建て、見送りの理由別の件数を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_entry_conditions_skip_flat_and_low_probability():
    res = _run([_row(0, d=0), _row(1, p=0.4), _row(2)])
    assert res["summary"]["n_trades"] == 1
    assert res["summary"]["skipped"]["direction"] == 1
    assert res["summary"]["skipped"]["prob"] == 1


# {
#   "責務": {"test_short_wins_when_price_falls": "売りが下落で利益になること"},
#   "処理": ["価格が下がる1行で総損益が正"],
#   "引数": [],
#   "戻り値": []
# }
def test_short_wins_when_price_falls():
    res = _run([_row(0, d=-1, c1=99.0)])
    assert res["trades"][0]["gross_jpy"] == pytest.approx(1000.0, rel=1e-6)


# {
#   "責務": {"test_long_stop_exits_at_stop_price_not_close": "買いの損切りが終値でなく損切りの価格で決済されること"},
#   "処理": ["安値が損切りに届く行で損益と理由を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_long_stop_exits_at_stop_price_not_close():
    stop_px = 100.0 * math.exp(-0.02)
    res = _run([_row(0, c1=100.5, lo=stop_px - 0.5)])  # 安値が損切りに届く
    t = res["trades"][0]
    assert t["exit_reason"] == "stop"
    assert t["gross_jpy"] == pytest.approx(100000.0 * (stop_px / 100.0 - 1.0))
    assert res["summary"]["n_stops"] == 1


# {
#   "責務": {"test_short_stop_uses_high": "売りの損切りが高値で判定されること"},
#   "処理": ["高値が損切りに届く行で損失になる"],
#   "引数": [],
#   "戻り値": []
# }
def test_short_stop_uses_high():
    stop_px = 100.0 * math.exp(0.02)
    res = _run([_row(0, d=-1, c1=99.5, hi=stop_px + 0.5)])
    assert res["trades"][0]["exit_reason"] == "stop"
    assert res["trades"][0]["gross_jpy"] < 0


# {
#   "責務": {"test_no_stop_when_low_does_not_reach": "安値が損切りに届かなければ足の終わりで決済されること"},
#   "処理": ["理由がbar_endになる"],
#   "引数": [],
#   "戻り値": []
# }
def test_no_stop_when_low_does_not_reach():
    res = _run([_row(0, c1=100.5, lo=99.0)])
    assert res["trades"][0]["exit_reason"] == "bar_end"


# {
#   "責務": {"test_leverage_limit_caps_notional": "建玉が倍率の上限で切り詰められること"},
#   "処理": ["割合50でも建玉は上限20倍の資本"],
#   "引数": [],
#   "戻り値": []
# }
def test_leverage_limit_caps_notional():
    rule = TradeRule(min_prob=None, stop_log=0.02, share=50.0, min_units=None, max_leverage=None)
    res = _run([_row(0)], rule)
    assert res["trades"][0]["notional_jpy"] == pytest.approx(20.0 * 100000.0)
    assert res["summary"]["max_leverage"] == pytest.approx(20.0)


# {
#   "責務": {"test_min_order_rounds_down_or_skips": "最小注文の単位へ切り下げ、届かなければ建てないこと"},
#   "処理": ["8万円へ切り下げ、20万円の最小注文では見送り"],
#   "引数": [],
#   "戻り値": []
# }
def test_min_order_rounds_down_or_skips():
    # 最小注文 = 400株 x 100円 = 4万円。建玉10万円は8万円に切り下げ
    rule = TradeRule(min_prob=None, stop_log=0.02, share=1.0, min_units=400.0)
    res = _run([_row(0)], rule)
    assert res["trades"][0]["notional_jpy"] == pytest.approx(80000.0)
    big = TradeRule(min_prob=None, stop_log=0.02, share=1.0, min_units=2000.0)
    res2 = _run([_row(0)], big)  # 最小注文20万円に届かない
    assert res2["summary"]["n_trades"] == 0 and res2["summary"]["skipped"]["min_order"] == 1


# {
#   "責務": {"test_equity_compounds_across_trades": "損益で資本が複利になること"},
#   "処理": ["2件目の建玉が1件目の損益後の資本になる"],
#   "引数": [],
#   "戻り値": []
# }
def test_equity_compounds_across_trades():
    res = _run([_row(0), _row(1)])
    second = res["trades"][1]
    assert second["notional_jpy"] == pytest.approx(100900.0)


# {
#   "責務": {"test_later_rows_do_not_change_earlier_trades": "後の行の値を変えても前の取引が変わらないこと(未来を使わない)"},
#   "処理": ["後半の行の価格を極端に変えて、前半の取引の一致を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_later_rows_do_not_change_earlier_trades():
    rows = [_row(i, c1=100.0 + (i % 3)) for i in range(6)]
    base = _run(rows)
    changed = copy.deepcopy(rows)
    for r in changed[3:]:
        r["c1"], r["hi1"], r["lo1"], r["ret"] = 250.0, 260.0, 10.0, 0.9
    alt = _run(changed)
    assert base["trades"][:3] == alt["trades"][:3]


# {
#   "責務": {"test_decision_does_not_depend_on_own_outcome": "建てる判断が自分の行の結果に影響されないこと"},
#   "処理": ["終値・高安を変えても向きと建玉が同じ"],
#   "引数": [],
#   "戻り値": []
# }
def test_decision_does_not_depend_on_own_outcome():
    # 自分の行の結果(終値・高安)を変えても、建てるかどうかは変わらない
    a = _run([_row(0, c1=101.0)])
    b = _run([_row(0, c1=90.0, hi=101.0, lo=50.0)])
    assert a["trades"][0]["side"] == b["trades"][0]["side"] == 1
    assert a["trades"][0]["notional_jpy"] == b["trades"][0]["notional_jpy"]


# {
#   "責務": {"test_answer_fields_are_not_read": "答えの項目(y・hit・p_true・pred)を取引器が読まないこと"},
#   "処理": ["項目を壊しても結果が完全に一致する"],
#   "引数": [],
#   "戻り値": []
# }
def test_answer_fields_are_not_read():
    rows = [_row(i, c1=100.0 + i % 2) for i in range(4)]
    base = _run(rows)
    scrambled = copy.deepcopy(rows)
    for r in scrambled:
        r["y"], r["hit"], r["p_true"], r["pred"] = 0, 0.0, 0.0001, 99
    assert _run(scrambled) == base


# {
#   "責務": {"test_holdout_rows_are_rejected": "保留期間の行でHoldoutErrorになること"},
#   "処理": ["決済の時刻が保留の始めの行を渡す"],
#   "引数": [],
#   "戻り値": []
# }
def test_holdout_rows_are_rejected():
    hold = int(dt.datetime(2026, 8, 29, tzinfo=dt.UTC).timestamp() * 1000)
    row = _row(0)
    row["t_decide"], row["t_exit"] = hold - DAY_MS, hold
    with pytest.raises(HoldoutError):
        _run([row])


# {
#   "責務": {"test_overlapping_or_mixed_rows_are_rejected": "建玉の重なりと複数の組の混在を拒否すること"},
#   "処理": ["ValueErrorを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_overlapping_or_mixed_rows_are_rejected():
    with pytest.raises(ValueError):
        _run([_row(0), {**_row(1), "t_decide": T0 + DAY_MS // 2}])
    with pytest.raises(ValueError):
        _run([_row(0), {**_row(1), "symbol": "EUR_JPY"}])


# {
#   "責務": {"test_invalid_rule_is_rejected": "不正なルールの値を拒否すること"},
#   "処理": ["0・NaN・範囲外の確率でValueError"],
#   "引数": [],
#   "戻り値": []
# }
def test_invalid_rule_is_rejected():
    for bad in (
        TradeRule(0.5, 0.0, 1.0, None),
        TradeRule(0.5, 0.02, math.nan, None),
        TradeRule(1.5, 0.02, 1.0, None),
    ):
        with pytest.raises(ValueError):
            _run([_row(0)], bad)


# {
#   "責務": {"test_invalid_edge_margin_is_rejected": "edge_marginがNaN・無限大・1未満なら拒否すること"},
#   "処理": ["NaN・inf・-1・0.5でValueError"],
#   "引数": [],
#   "戻り値": []
# }
def test_invalid_edge_margin_is_rejected():
    for bad in (math.nan, math.inf, -math.inf, -1.0, 0.5):
        with pytest.raises(ValueError):
            _run([_row(0)], TradeRule(0.5, 0.02, 1.0, None, edge_margin=bad))


# {
#   "責務": {"test_summary_has_no_accuracy_and_accuracy_table_has_no_money": "精度の表と円の表が別々であること"},
#   "処理": ["円の出力に当たり割合が無く、精度の表に円の項目が無い"],
#   "引数": [],
#   "戻り値": []
# }
def test_summary_has_no_accuracy_and_accuracy_table_has_no_money():
    rows = [_row(i) for i in range(5)]
    res = _run(rows)
    flat = set(res["summary"]) | set(res["trades"][0]) | set(res["daily"][0])
    assert not flat & {"hit_rate", "logloss", "hit", "p_true"}
    table = accuracy_table(rows)
    assert not set(table[0]) & {"pnl_jpy", "net_pnl_jpy", "cost_jpy", "final_equity_jpy"}


# {
#   "責務": {"test_worst_day_and_daily_table": "日ごとの表と最悪の日が出ること"},
#   "処理": ["2日分の損益と最悪の日の一致"],
#   "引数": [],
#   "戻り値": []
# }
def test_worst_day_and_daily_table():
    res = _run([_row(0, c1=101.0), _row(1, c0=100.0, c1=99.0, lo=99.0)])
    assert len(res["daily"]) == 2
    assert res["summary"]["worst_day_jpy"] == min(d["pnl_jpy"] for d in res["daily"])
    assert res["summary"]["worst_day_jpy"] < 0


# {
#   "責務": {"test_default_cost_uses_canonical_fx_and_crypto": "費用の正本を為替と暗号資産で使えること"},
#   "処理": ["為替の手数料0.4bpと、暗号資産の費用が正"],
#   "引数": [],
#   "戻り値": []
# }
def test_default_cost_uses_canonical_fx_and_crypto():
    fx = default_cost("fx", "USD_JPY", T0, 100000.0, DAY_MS)
    assert fx.total_bp > 0 and fx.fee_bp == pytest.approx(0.4)
    crypto = default_cost("crypto", "BTC_JPY", T0, 100000.0, DAY_MS)
    assert crypto.total_bp > 0
    assert crypto.carry_bp >= 0


# {
#   "責務": {"test_fixed_rule_defaults": "固定した取引ルールの既定値がそのまま入っていること"},
#   "処理": ["定数ブロックの値と、TradeRule()の各既定値を1つずつ確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_fixed_rule_defaults():
    assert sat.EDGE_MARGIN == 1.0
    assert sat.STOP_STD_MULT == 1.0 and sat.STOP_STD_WINDOW == 20
    assert sat.POSITION_SHARE == 1.0 and sat.MAX_LEVERAGE == 1.0
    assert sat.FX_MIN_UNITS == 100.0
    assert sat.DAY_BOUNDARY_JST_HOUR == 7 and sat.DELAY_BARS == 0
    r = sat.TradeRule()
    assert r.min_prob is None and r.cost_gate is True and r.edge_margin == 1.0
    assert r.stop_log is None and r.stop_k == 1.0 and r.stop_window == 20
    assert r.share == 1.0 and r.max_leverage == 1.0 and r.min_units == 100.0


# {
#   "責務": {"test_default_min_order_skips_below_minimum": "既定の最小注文で、届かない建玉を見送り「最小未満」と数えること"},
#   "処理": ["価格3000円なら100単位が30万円で建玉10万円に届かず見送り", "価格500円なら5万円の単位で10万円を建てる"],
#   "引数": [],
#   "戻り値": []
# }
def test_default_min_order_skips_below_minimum():
    rule = TradeRule(stop_log=0.5)
    small = _run([_row(0, c0=3000.0, c1=3010.0)], rule)
    assert small["summary"]["n_trades"] == 0 and small["summary"]["skipped"]["min_order"] == 1
    assert small["summary"]["skipped_labels"]["min_order"] == "最小未満"
    ok = _run([_row(0, c0=500.0, c1=510.0)], rule)
    assert ok["trades"][0]["notional_jpy"] == pytest.approx(100000.0)


# {
#   "責務": {"test_default_leverage_is_capped_at_one": "既定では倍率が1.0を超えないこと"},
#   "処理": ["割合5でも建玉は資本の1.0倍"],
#   "引数": [],
#   "戻り値": []
# }
def test_default_leverage_is_capped_at_one():
    rule = TradeRule(stop_log=0.5, share=5.0, min_units=None)
    assert _run([_row(0)], rule)["trades"][0]["notional_jpy"] == pytest.approx(100000.0)


# {
#   "責務": {"_vol_rows": "損切り幅のテスト用に、変化が±1%で交互に並ぶ行を作る"},
#   "引数": {"n": "行数"},
#   "戻り値": {"rows": "行の並び"}
# }
def _vol_rows(n):
    return [_row(i, c1=100.0 * math.exp(0.01 if i % 2 == 0 else -0.01)) for i in range(n)]


# {
#   "責務": {"test_stop_uses_only_past_bars": "損切り幅が建てる足より前の20本だけで決まること"},
#   "処理": ["20本未満は見送り(ウォームアップ)", "21本目の損切り幅は直前20本の標準偏差の1.0倍", "後の行や自分の変化を変えても幅は同じ"],
#   "引数": [],
#   "戻り値": []
# }
def test_stop_uses_only_past_bars():
    import statistics

    rule = TradeRule(min_units=None)
    rows = _vol_rows(25)
    res = _run(rows, rule)
    assert res["summary"]["skipped"]["warmup"] == 20
    expect = statistics.stdev([r["ret"] for r in rows[:20]])
    assert res["trades"][0]["stop_log"] == pytest.approx(expect)
    assert res["trades"][0]["t_decide"] == rows[20]["t_decide"]
    changed = copy.deepcopy(rows)
    for r in changed[20:]:
        r["ret"], r["c1"], r["hi1"], r["lo1"] = 0.5, 150.0, 150.0, 100.0
    res2 = _run(changed, rule)
    assert res2["trades"][0]["stop_log"] == pytest.approx(expect)


# {
#   "責務": {"test_day_boundary_is_jst_0700": "最悪の日の区切りが日本時間の7時であること"},
#   "処理": ["日本時間6:30に決済した分は前の日、7:00に決済した分は次の日になる"],
#   "引数": [],
#   "戻り値": []
# }
def test_day_boundary_is_jst_0700():
    minute = 60_000
    jst = int(
        dt.datetime(2020, 1, 2, 6, 30, tzinfo=dt.timezone(dt.timedelta(hours=9))).timestamp() * 1000
    )
    a, b = _row(0), _row(1)
    a["t_decide"], a["t_exit"] = jst - minute, jst
    b["t_decide"], b["t_exit"] = jst, jst + 30 * minute
    res = _run([a, b], TradeRule(stop_log=0.5, min_units=None))
    assert [d["date"] for d in res["daily"]] == ["2020-01-01", "2020-01-02"]


# {
#   "責務": {"test_crypto_min_units_from_symbol_table": "暗号資産の最小注文が銘柄ごとの設定から入ること"},
#   "処理": ["BTCは0.001、ETHは0.01、為替は100", "BTCのルールで価格1000万円なら1万円の単位で10万円を建てる"],
#   "引数": [],
#   "戻り値": []
# }
def test_crypto_min_units_from_symbol_table():
    assert sat.min_units_for("crypto", "BTC_JPY") == 0.001
    assert sat.min_units_for("crypto", "ETH_JPY") == 0.01
    assert sat.min_units_for("fx", "USD_JPY") == 100.0
    rule = sat.rule_for("crypto", "BTC_JPY")
    assert rule.min_units == 0.001
    res = run_trader(
        [_row(0, c0=10_000_000.0, c1=10_100_000.0)],
        TradeRule(stop_log=0.5, min_units=0.001),
        "crypto",
        LIMITS,
        _cost,
    )
    assert res["trades"][0]["notional_jpy"] == pytest.approx(100000.0)
    res2 = run_trader(
        [_row(0, c0=10_000_000.0)], TradeRule(stop_log=0.5, min_units=0.02), "crypto", LIMITS, _cost
    )
    assert res2["summary"]["skipped"]["min_order"] == 1


# {
#   "責務": {"_scaled_rows": "変化が±scaleで交互に並ぶ行を作る(費用の関門の試験用)"},
#   "引数": {"n": "行数", "scale": "1本の変化の大きさ(対数)", "p_last": "最後の行の確率"},
#   "戻り値": {"rows": "行の並び。先頭20行は履歴で、確率0.9"}
# }
def _scaled_rows(n, scale, p_last):
    rows = [_row(i, c1=100.0 * math.exp(scale if i % 2 == 0 else -scale)) for i in range(n)]
    rows[-1]["p_pred"] = p_last
    return rows


# {
#   "責務": {"test_edge_below_cost_skips_even_with_high_probability": "確率0.60でも、揺れが費用より小さければ建てず edge_below_cost に数えること"},
#   "処理": ["変化±4bpなら標準偏差は約4.1bp、(2x0.6-1)x4.1-10 は負"],
#   "引数": [],
#   "戻り値": []
# }
def test_edge_below_cost_skips_even_with_high_probability():
    rows = _scaled_rows(21, 0.0004, 0.60)
    res = _run(rows, sat.TradeRule(min_units=None))
    assert res["summary"]["n_trades"] == 0
    assert res["summary"]["skipped"]["edge_below_cost"] == 1
    assert res["summary"]["skipped"]["warmup"] == 20
    assert res["summary"]["skipped_labels"]["edge_below_cost"] == "費用に届かない"


# {
#   "責務": {"test_edge_clears_cost_and_pnl_by_hand": "利幅が費用を超える時に建て、損益が手計算と一致すること"},
#   "処理": [
#     "変化±1%: 標準偏差=1%x√(20/19)=102.60bp。p=0.60なら 0.2x102.60-10=10.52bp>0",
#     "建玉は1倍の10万円。買いで +1%の対数変化 → 総損益 100000x(e^0.01-1)=1005.02円、費用10bpで100円、損益905.02円"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_edge_clears_cost_and_pnl_by_hand():
    import statistics

    rows = _scaled_rows(21, 0.01, 0.60)
    res = _run(rows, sat.TradeRule(min_units=None))
    t = res["trades"][0]
    sigma_bp = statistics.stdev([r["ret"] for r in rows[:20]]) * 1e4
    assert sigma_bp == pytest.approx(102.60, abs=0.01)
    assert t["edge_bp"] == pytest.approx(0.2 * sigma_bp - 10.0)
    assert t["notional_jpy"] == pytest.approx(100000.0)
    assert t["gross_jpy"] == pytest.approx(100000.0 * (math.exp(0.01) - 1.0))
    assert t["cost_jpy"] == pytest.approx(100.0)
    assert t["pnl_jpy"] == pytest.approx(905.02, abs=0.01)
    assert res["summary"]["skipped"]["edge_below_cost"] == 0


# {
#   "責務": {"test_notional_is_one_times_capital": "建玉が1倍×10万円で、2倍の研究用の上限を使わないこと"},
#   "処理": ["既定ルールで建玉10万円", "割合2でも上限1.0で10万円"],
#   "引数": [],
#   "戻り値": []
# }
def test_notional_is_one_times_capital():
    res = _run([_row(0)], sat.TradeRule(stop_log=0.5, min_units=None, cost_gate=False))
    assert res["trades"][0]["notional_jpy"] == pytest.approx(100000.0)
    big = _run([_row(0)], sat.TradeRule(stop_log=0.5, min_units=None, cost_gate=False, share=2.0))
    assert big["trades"][0]["notional_jpy"] == pytest.approx(100000.0)
    assert sat.rule_for("crypto", "BTC_JPY").share == 1.0


# {
#   "責務": {"test_entry_is_next_bar_open": "建値が次の足の始値(o1)になり、粗利が建値と決済の差で出ること"},
#   "処理": ["判断の終値100、次の足の始値100.5(窓あき無し)、決済の終値101で、建値100.5・粗利を手計算と比べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_entry_is_next_bar_open():
    res = _run([_row(0, c0=100.0, o1=100.5, c1=101.0, hi=101.2, lo=100.4)])
    t = res["trades"][0]
    assert t["entry_px"] == pytest.approx(100.5)
    assert t["gross_jpy"] == pytest.approx(100000.0 * (101.0 / 100.5 - 1.0))
    assert t["exit_reason"] == "bar_end"


# {
#   "責務": {"test_decision_ignores_next_bar_values": "次の足(o1・hi1・lo1・c1)を変えても、建てる判断・建玉・損切りの幅・期待値が変わらないこと(未来を使わない)"},
#   "処理": ["同じ判断の行で次の足の値だけを変え、判断に関する項目の一致を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_decision_ignores_next_bar_values():
    rule = sat.TradeRule(min_units=None, cost_gate=True)
    rows = _scaled_rows(21, 0.01, 0.60)
    base = _run(rows, rule)["trades"][0]
    changed = copy.deepcopy(rows)
    changed[20].update(o1=90.0, c1=150.0, hi1=160.0, lo1=80.0)
    alt = _run(changed, rule)["trades"][0]
    for k in ("t_decide", "side", "stop_log", "edge_bp", "notional_jpy"):
        assert base[k] == alt[k]


# {
#   "責務": {"test_gap_open_beyond_stop_exits_at_open": "始値が既に損切りを越えていれば、始値で決済し、理由を窓あきにすること"},
#   "処理": ["損切りの価格(c0基準)より不利な始値で、建値と決済が同じ始値になり理由がgapになる"],
#   "引数": [],
#   "戻り値": []
# }
def test_gap_open_beyond_stop_exits_at_open():
    stop_px = 100.0 * math.exp(-0.02)
    res = _run([_row(0, c0=100.0, o1=stop_px - 1.0, c1=100.0, hi=100.0, lo=stop_px - 1.0)])
    t = res["trades"][0]
    assert t["exit_reason"] == "gap"
    assert t["exit_px"] == pytest.approx(stop_px - 1.0)
    assert t["entry_px"] == pytest.approx(stop_px - 1.0)
    assert res["summary"]["n_gaps"] == 1


# {
#   "責務": {"test_stop_is_from_decision_close_not_fill": "損切りの価格は判断の終値(c0)基準で、建値(o1)基準ではないこと"},
#   "処理": ["始値が高い時、損切りの価格は終値100基準のまま(建値基準なら変わる)"],
#   "引数": [],
#   "戻り値": []
# }
def test_stop_is_from_decision_close_not_fill():
    stop_px = 100.0 * math.exp(-0.02)
    res = _run([_row(0, c0=100.0, o1=101.0, c1=100.5, hi=101.0, lo=stop_px - 0.1)])
    t = res["trades"][0]
    assert t["exit_reason"] == "stop"
    assert t["exit_px"] == pytest.approx(stop_px)


# {
#   "責務": {"test_unknown_order_gives_range": "欠けた1分足の足は、有利・不利の2本の経路で範囲が出て、順序不明として数えられること"},
#   "処理": ["1分足が欠けた足(n1<exp1)で損切りに届かない行を、有利(c1決済)と不利(損切り)で回し、不利の方が資本が少ない"],
#   "引数": [],
#   "戻り値": []
# }
def test_unknown_order_gives_range():
    stop_px = 100.0 * math.exp(-0.02)
    rows = [_row(0, c0=100.0, c1=101.0, lo=stop_px + 0.5, n1=900, exp1=1440)]
    r = sat.run_trader_range(rows, RULE, "fx", LIMITS, _cost)
    fav, unf = r["favourable"], r["unfavourable"]
    assert fav["trades"][0]["exit_reason"] == "bar_end"
    assert unf["trades"][0]["exit_reason"] == "stop_unknown"
    assert unf["trades"][0]["exit_px"] == pytest.approx(stop_px)
    assert fav["summary"]["final_equity_jpy"] > unf["summary"]["final_equity_jpy"]
    assert r["n_order_unknown"] == 1
    assert r["n_partial_bars"] == 1


# {
#   "責務": {"test_observed_stop_is_certain_in_partial_bar": "欠けた足でも、観測した1分足が損切りに届いていれば確定の損切りで、範囲にしないこと"},
#   "処理": ["安値が損切りを越える欠けた足は、有利・不利とも損切り"],
#   "引数": [],
#   "戻り値": []
# }
def test_observed_stop_is_certain_in_partial_bar():
    stop_px = 100.0 * math.exp(-0.02)
    rows = [_row(0, c0=100.0, c1=100.5, lo=stop_px - 0.5, n1=900, exp1=1440)]
    r = sat.run_trader_range(rows, RULE, "fx", LIMITS, _cost)
    assert r["favourable"]["trades"][0]["exit_reason"] == "stop"
    assert r["unfavourable"]["trades"][0]["exit_reason"] == "stop"
    assert r["n_order_unknown"] == 0


# {
#   "責務": {"test_missing_open_is_rejected": "次の足の始値が無い行は止めること(c0で代用しない)"},
#   "処理": ["o1がNoneの行でValueError"],
#   "引数": [],
#   "戻り値": []
# }
def test_missing_open_is_rejected():
    row = _row(0)
    row["o1"] = None
    with pytest.raises(ValueError):
        _run([row])


# {
#   "責務": {"test_calendar_frame_is_unsupported": "暦の足(期待の本数が無い)は未対応としてValueErrorにすること"},
#   "処理": ["exp1が-1の行でValueError"],
#   "引数": [],
#   "戻り値": []
# }
def test_calendar_frame_is_unsupported():
    with pytest.raises(ValueError):
        _run([_row(0, exp1=-1, n1=1)])


# {
#   "責務": {"test_eur_usd_min_unit_is_converted_to_yen": "円建てでない銘柄(EUR_USD)の最小注文を、判断時のUSD_JPYの値で円に換算すること"},
#   "処理": ["c0=1.10USD、USD_JPY=150円の行で最小注文100単位は16,500円", "建玉10万円は6単位分=99,000円に切り下げる(USDを円として扱うと99,990円になる)"],
#   "引数": [],
#   "戻り値": []
# }
def test_eur_usd_min_unit_is_converted_to_yen():
    r = _row(0, c0=1.10, c1=1.11)
    r["symbol"], r["quote_jpy"] = "EUR_USD", 150.0
    rule = TradeRule(min_prob=None, stop_log=0.02, share=1.0, min_units=100.0)
    res = _run([r], rule)
    assert res["trades"][0]["notional_jpy"] == pytest.approx(99000.0)


# {
#   "責務": {"test_missing_quote_rate_skips_with_reason": "換算の値が無い非円建ての行は建てず、理由「換算の値が無い」を数えること"},
#   "処理": ["quote_jpy=None の EUR_USD 行を渡し、建玉0・no_rate=1 を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_missing_quote_rate_skips_with_reason():
    r = _row(0, c0=1.10, c1=1.11)
    r["symbol"], r["quote_jpy"] = "EUR_USD", None
    rule = TradeRule(min_prob=None, stop_log=0.02, share=1.0, min_units=100.0)
    res = _run([r], rule)
    assert res["summary"]["n_trades"] == 0
    assert res["summary"]["skipped"]["no_rate"] == 1


# {
#   "責務": {"test_attach_quote_jpy_uses_close_at_or_before_decision": "換算の値は判断時刻以前の最後の終値で、後の値を使わず、古すぎれば無しにすること"},
#   "処理": ["判断時刻の足の終値(150)を使い、その後の足(999)は使わない", "1足分より古い換算の値は使わず None にする", "円建ての行は 1.0 を入れる"],
#   "引数": [],
#   "戻り値": []
# }
def test_attach_quote_jpy_uses_close_at_or_before_decision():
    step = 60_000
    rate = {"t_end": [T0, T0 + step, T0 + 2 * step], "c": [149.0, 150.0, 999.0]}
    eur = {"asset": "fx", "symbol": "EUR_USD", "t_decide": T0 + step}
    old = {"asset": "fx", "symbol": "EUR_USD", "t_decide": T0 + 10 * step}
    jpy = {"asset": "fx", "symbol": "USD_JPY", "t_decide": T0 + step}
    out = sat.attach_quote_jpy([eur, old, jpy], rate, step)
    assert out[0]["quote_jpy"] == pytest.approx(150.0)
    assert out[1]["quote_jpy"] is None
    assert out[2]["quote_jpy"] == 1.0
