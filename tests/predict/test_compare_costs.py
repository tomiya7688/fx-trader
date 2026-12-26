"""前と後の版の比較で、模擬の売買の費用が最終確認と同じ式になることを確かめる。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fx_trader.models import MINUTE_MS
from fx_trader.predict import compare
from fx_trader.predict.config import rate_of

T0 = 1_700_000_000_000 // MINUTE_MS * MINUTE_MS


# {
#   "責務": {"_version": "比較用の版の、最小限の情報と合図を作る"},
#   "処理": [
#     "1行の合図(向き1、損切り幅1)を持つ版を作る",
#     "取得元と銘柄と時間幅を指定どおりに入れる"
#   ],
#   "引数": {"name": "版の名前", "source": "取得元", "symbol": "銘柄"},
#   "戻り値": {"version": "比較に渡せる版"}
# }
def _version(name, source, symbol):
    meta = {
        "symbol": symbol,
        "horizon_min": 60,
        "source": source,
        "method": "trend",
        "decision": "fixed",
        "holdout_start": T0,
        "step_min": 60,
        "input": {"source": source, "symbol": symbol},
        "config": {"atr_multiple": 1.0},
    }
    signals = {
        "ts_ms": np.array([T0], dtype=np.int64),
        "direction": np.array([1], dtype=np.int8),
        "stop_width": np.array([1.0]),
    }
    return compare._Version(name=name, meta=meta, signals=signals, groups=())


# {
#   "責務": {
#     "test_pair_costs_match_final_check": "比較の費用がrate_ofの値と一致するかを確かめる"
#   },
#   "処理": [
#     "為替費用のある取引先の設定を作る",
#     "模擬売買の関数を置き換えて、渡された費用を記録する",
#     "前後の版で比較し、記録された片道の費用を、rate_ofの値と比べる"
#   ],
#   "引数": {"monkeypatch": "関数の置き換え"},
#   "戻り値": []
# }
def test_pair_costs_match_final_check(monkeypatch):
    config = SimpleNamespace(
        fee_rates={"gmo": 0.0001},
        fx_conversion_rates={"gmo": 0.0002},
        slippage_spreads=0.5,
    )
    series = SimpleNamespace(ts_ms=np.array([T0 - MINUTE_MS, T0], dtype=np.int64))
    seen = []

    # {
    #   "責務": {"fake_simulate": "模擬売買に渡された費用を記録し、取引は作らない"},
    #   "処理": ["費用を記録して空の取引を返す"],
    #   "引数": {"costs": "費用の条件"},
    #   "戻り値": {"trades": "空の取引の一覧"}
    # }
    def fake_simulate(*_args, **kwargs):
        seen.append(kwargs["costs"])
        return []

    monkeypatch.setattr(compare, "simulate", fake_simulate)
    old = _version("old", "gmo", "USD_JPY")
    new = _version("new", "gmo", "USD_JPY")
    compare._compare_pair(series, config, old, new, (T0, T0))

    expected = rate_of(config.fee_rates, config.fx_conversion_rates, "gmo")
    assert seen, "模擬売買が呼ばれていません"
    for costs in seen:
        assert costs.fee_rate == pytest.approx(expected)
