"""段階Aの取引の実行路のテスト。小さな合成の足と予想だけを使い、実データは使わない。"""

import json

import numpy as np
import pytest

from fx_trader.costs import Cost
from fx_trader.trading.stage_a_run import parse_cell_name, run_compact_path
from fx_trader.trading.stage_a_trader import Limits, TradeRule

DAY_MS = 86_400_000
T0 = 1_577_836_800_000  # 2020-01-01 00:00 UTC


# {
#   "責務": {"_cost": "テスト用の固定の費用(往復10bp)"},
#   "引数": {"asset,symbol,ts,notional,hold": "取引器が渡す値"},
#   "戻り値": {"cost": "Cost"}
# }
def _cost(asset, symbol, ts, notional, hold):
    return Cost(2.0, 3.0, 5.0, 0.0, 0.0, 10.0, False, True, True, False)


# {
#   "責務": {"test_parse_cell_name": "銘柄に_を含む組の名前が読めること"},
#   "引数": [],
#   "戻り値": []
# }
def test_parse_cell_name():
    k = parse_cell_name("fx_USD_JPY_1d_bin2_trend")
    assert (k["asset"], k["symbol"], k["frame"], k["rep"], k["group"]) == (
        "fx",
        "USD_JPY",
        "1d",
        "bin2",
        "trend",
    )


# {
#   "責務": {"test_run_path_matches_hand_computed_yen": "実行路の円の結果が手計算と一致し、精度と円が別のキーであること"},
#   "処理": [
#     "終値100,102,101,101の日足。予想は買い0.6・売り0.6・買い0.5(確率不足で見送り)",
#     "1件目: 10万円×2% - 費用100 = 1900。資本101900",
#     "2件目: 最小注文100単位×102円=10200円の単位で9単位=91800円。売りで 91800×(1/102)=900 から費用91.8を引いて808.2",
#     "合計 2708.2、費用191.8、最悪の日は808.2(決済が別の日)、確率不足の見送り1",
#     "精度: 向きありの3行のうち当たり2(3件目の変化は0)"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_run_path_matches_hand_computed_yen(tmp_path):
    t = T0 + DAY_MS * np.arange(1, 5)
    c = np.array([100.0, 102.0, 101.0, 101.0])
    # 始値は前の足の終値(窓あき無し)。1日の足が揃っている(n=exp=1440)
    o = np.concatenate([c[:1], c[:-1]])
    full = np.full(len(t), 1440, np.int64)
    bars = {"t_end": t, "c": c, "h": c + 0.5, "l": c - 0.5, "o": o, "n": full, "exp": full}
    r = np.log(np.array([102 / 100, 101 / 102, 101 / 101]))
    np.savez(
        tmp_path / "fx_USD_JPY_1d_bin2_trend.npz",
        t=t[:3], p=np.array([0.6, 0.6, 0.5], np.float32),
        d=np.array([1, -1, 1], np.int8), r=r.astype(np.float32),
    )  # fmt: skip
    out = tmp_path / "out.json"
    res = run_compact_path(
        tmp_path,
        lambda key: bars,
        Limits(100000.0, 20.0),
        TradeRule(min_prob=0.55, stop_log=0.05, share=1.0, max_leverage=1.0, cost_gate=False),
        _cost,
        out,
    )
    y = res["yen"]["total"]
    assert y["n_trades"] == 2
    assert y["net_pnl_jpy"] == pytest.approx(2708.2)
    assert y["cost_jpy"] == pytest.approx(191.8)
    assert y["worst_day_jpy"] == pytest.approx(808.2)
    assert (
        y["skipped"]["prob"] == 1 and y["skipped"]["min_order"] == 0 and y["skipped"]["warmup"] == 0
    )
    assert y["day_boundary"] == "JST 07:00"
    acc = res["prediction_accuracy"]["cells"][0]
    assert acc["n"] == 3 and acc["n_directional"] == 3 and acc["hit_rate"] == pytest.approx(2 / 3)
    # 精度の表に円の項目が無く、円の表に当たり割合が無い(別々のキー)
    assert "net_pnl_jpy" not in acc
    assert "hit_rate" not in res["yen"]["cells"][0]
    assert json.loads(out.read_text(encoding="utf-8"))["yen"]["total"]["n_trades"] == 2


# {
#   "責務": {"test_calendar_cell_is_unsupported_and_run_continues": "暦の足のセルは未対応として記録し、同じ実行の分足のセルは最後まで測ること"},
#   "処理": ["1dと1wの組を置き、1wは期待の本数が無い足で、1dの損益が測れ、1wのstatusが未対応(暦の足)になること"],
#   "引数": [],
#   "戻り値": []
# }
def test_calendar_cell_is_unsupported_and_run_continues(tmp_path):
    t = T0 + DAY_MS * np.arange(1, 5)
    c = np.array([100.0, 102.0, 101.0, 101.0])
    o = np.concatenate([c[:1], c[:-1]])  # 始値は前の足の終値(窓あき無し)
    r = np.log(np.array([102 / 100, 101 / 102, 101 / 101]))
    for name in ("fx_USD_JPY_1d_bin2_trend", "fx_USD_JPY_1w_bin2_trend"):
        np.savez(
            tmp_path / f"{name}.npz",
            t=t[:3], p=np.array([0.6, 0.6, 0.5], np.float32),
            d=np.array([1, -1, 1], np.int8), r=r.astype(np.float32),
        )  # fmt: skip

    def get_bars(key):
        exp = 1440 if key["frame"] == "1d" else -1  # 暦の足は期待の本数が無い
        return {"t_end": t, "c": c, "h": c + 0.5, "l": c - 0.5, "o": o,
                "n": np.full(4, 1440, np.int64), "exp": np.full(4, exp, np.int64)}  # fmt: skip

    res = run_compact_path(
        tmp_path, get_bars, Limits(100000.0, 20.0),
        TradeRule(min_prob=0.55, stop_log=0.05, share=1.0, max_leverage=1.0, cost_gate=False),
        _cost,
    )  # fmt: skip
    status = {c["frame"]: c.get("status") for c in res["yen"]["cells"]}
    assert status["1w"] == "未対応(暦の足)"
    assert status["1d"] is None
    assert res["yen"]["total"]["unsupported_cells"] == 1
    assert res["yen"]["total"]["n_trades"] == 2


# {
#   "責務": {"test_non_yen_quote_uses_rate_bars_and_skips_without_them": "EUR_USDの組は、USD_JPYの円レートの足で最小注文を円に直して建て、円レートが無ければ建てず no_rate と数えること"},
#   "処理": [
#     "EUR_USDの日足(終値1.00・1.02・1.01・1.01)と予想3行を置く",
#     "円レート(USD_JPY)を150円の足で渡すと、建玉は 100単位 x 1.02 x 150円 = 15,300円の整数倍になる",
#     "円レートを渡さない実行は建玉0、skipped の no_rate が1以上になる(建玉の金額の検算は test_eur_usd_min_unit_is_converted_to_yen)"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_non_yen_quote_uses_rate_bars_and_skips_without_them(tmp_path):
    t = T0 + DAY_MS * np.arange(1, 5)
    c = np.array([1.00, 1.02, 1.01, 1.01])
    o = np.concatenate([c[:1], c[:-1]])
    full = np.full(len(t), 1440, np.int64)
    bars = {"t_end": t, "c": c, "h": c + 0.005, "l": c - 0.005, "o": o, "n": full, "exp": full}
    rate = {"t_end": t, "c": np.full(len(t), 150.0)}
    r = np.log(np.array([1.02 / 1.00, 1.01 / 1.02, 1.01 / 1.01]))
    np.savez(
        tmp_path / "fx_EUR_USD_1d_bin2_trend.npz",
        t=t[:3], p=np.array([0.6, 0.6, 0.6], np.float32),
        d=np.array([1, -1, 1], np.int8), r=r.astype(np.float32),
    )  # fmt: skip
    rule = TradeRule(
        min_prob=0.55, stop_log=0.05, share=1.0, max_leverage=1.0, cost_gate=False, min_units=100.0
    )
    asked = []

    def rate_getter(key):
        asked.append(key["symbol"])
        return rate

    with_rate = run_compact_path(
        tmp_path, lambda key: bars, Limits(100000.0, 20.0), rule, _cost, get_rate_bars=rate_getter
    )
    assert asked == ["USD_JPY"]  # 円レートは見積通貨の銘柄で1回だけ読む
    assert with_rate["yen"]["total"]["n_trades"] >= 1  # 最小注文は円に直して届く
    no_rate = run_compact_path(tmp_path, lambda key: bars, Limits(100000.0, 20.0), rule, _cost)
    assert no_rate["yen"]["total"]["n_trades"] == 0
    assert no_rate["yen"]["total"]["skipped"]["no_rate"] >= 1


# {
#   "責務": {"test_non_yen_quote_without_min_units_is_built_without_rate": "最小注文が無効(min_units=None)の時は、円レートが無くても非円建ての組を建て、no_rate と数えないこと"},
#   "処理": [
#     "EUR_USDの日足と予想3行を置き、min_units を None にする",
#     "円レートを渡さずに実行しても、建玉が1件以上になり、no_rate は0になる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_non_yen_quote_without_min_units_is_built_without_rate(tmp_path):
    t = T0 + DAY_MS * np.arange(1, 5)
    c = np.array([1.00, 1.02, 1.01, 1.01])
    o = np.concatenate([c[:1], c[:-1]])
    full = np.full(len(t), 1440, np.int64)
    bars = {"t_end": t, "c": c, "h": c + 0.005, "l": c - 0.005, "o": o, "n": full, "exp": full}
    r = np.log(np.array([1.02 / 1.00, 1.01 / 1.02, 1.01 / 1.01]))
    np.savez(
        tmp_path / "fx_EUR_USD_1d_bin2_trend.npz",
        t=t[:3], p=np.array([0.6, 0.6, 0.6], np.float32),
        d=np.array([1, -1, 1], np.int8), r=r.astype(np.float32),
    )  # fmt: skip
    rule = TradeRule(
        min_prob=0.55, stop_log=0.05, share=1.0, max_leverage=1.0, cost_gate=False, min_units=None
    )
    res = run_compact_path(tmp_path, lambda key: bars, Limits(100000.0, 20.0), rule, _cost)
    assert res["yen"]["total"]["n_trades"] >= 1
    assert res["yen"]["total"]["skipped"]["no_rate"] == 0
