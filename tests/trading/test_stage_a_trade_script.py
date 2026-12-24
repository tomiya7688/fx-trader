"""段階Aの取引の実行口(scripts/research/accuracy_stage_a_trade.py)の円レート取得のテスト。実データは使わない。"""
# ruff: noqa: E501

import importlib.util
from pathlib import Path

import numpy as np

from fx_trader.costs import Cost
from fx_trader.trading.stage_a_run import run_compact_path
from fx_trader.trading.stage_a_trader import Limits, TradeRule

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "research" / "accuracy_stage_a_trade.py"
spec = importlib.util.spec_from_file_location("accuracy_stage_a_trade", SCRIPT)
trade_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trade_script)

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
#   "責務": {"test_missing_rate_series_returns_none_without_building_bars": "系列が無い時、None を返すこと"},
#   "補足": "frame_bars を呼ばないこと",
#   "処理": ["系列のキャッシュに None を入れる", "frame_bars は呼ばれたら失敗するよう差し替える", "None が返ることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_missing_rate_series_returns_none_without_building_bars(monkeypatch):
    def boom(series, frame):
        raise AssertionError("系列が無いのに frame_bars が呼ばれた")

    monkeypatch.setattr(trade_script.da, "frame_bars", boom)
    cache = {("fx", "USD_JPY"): None}  # 読み取り済みで系列が無い状態(DBには触らない)
    key = {"asset": "fx", "symbol": "USD_JPY", "frame": "1d"}
    assert trade_script.get_rate_bars_for(None, cache, key) is None


# {
#   "責務": {"test_missing_rate_series_skips_non_yen_rows_as_no_rate": "系列が無い時、非円建ての行は建たず no_rate と数えること"},
#   "補足": "本番の取得関数が返す None で落ちないこと",
#   "処理": [
#     "EUR_USDの日足と予想3行を置く",
#     "円レートの取得に本番の get_rate_bars_for を使い、系列が無い状態にする",
#     "建玉0・no_rate 1以上になり、例外で止まらないことを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_missing_rate_series_skips_non_yen_rows_as_no_rate(tmp_path):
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
        min_prob=0.55, stop_log=0.05, share=1.0, max_leverage=1.0, cost_gate=False, min_units=100.0
    )
    cache = {("fx", "USD_JPY"): None}  # USD_JPY の系列が無い
    res = run_compact_path(
        tmp_path,
        lambda key: bars,
        Limits(100000.0, 20.0),
        rule,
        _cost,
        get_rate_bars=lambda key: trade_script.get_rate_bars_for(None, cache, key),
    )
    assert res["yen"]["total"]["n_trades"] == 0
    assert res["yen"]["total"]["skipped"]["no_rate"] >= 1
