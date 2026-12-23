"""運用モードの版と、昇格の登録台帳の版IDが同じ模型から同じになることを確かめます。

合成データと一時フォルダだけを使い、価格データは読みません。
"""

import pytest

from fx_trader.ledger.records import ModeChange
from fx_trader.modes.criteria import version_id
from fx_trader.modes.promotion_ledger import (
    PromotionLedger,
    build_mode_data,
    design_of,
    ledger_version_of,
)
from fx_trader.modes.state import make_reason, restore

SYMBOL = "USDJPY"
RUNNING = "ma_h60_20261201"  # 運用モードが固定している、模型の保存先の版の名前
PERIOD = "h1"
TS = 1_800_000_000_000  # 合成の時刻(エポックミリ秒)
FIRST_DAY = 20_300
LAST_DAY = 20_320


# {
#   "責務": {"_meta": "模型の情報(meta.json)の合成の例を作る。設計の項目と結果の項目を両方含む"},
#   "引数": {"changes": "上書きする項目"},
#   "戻り値": {"meta": "情報の辞書"}
# }
def _meta(**changes):
    meta = {
        "symbol": SYMBOL,
        "source": "gmo",
        "horizon_min": 60,
        "step_min": 5,
        "method": "ma",
        "decision": "threshold",
        "feature_groups": ["price"],
        "features": ["ret1"],
        "macro": [],
        "config": {"threshold": 0.55, "fee_rates": {"gmo": 0.0}},
        "others": [],
        "trading_venue": "gmo",
        # 以下は学習と評価の結果。版IDに入れてはいけない
        "train_period": {"start_ms": 1, "end_ms": 2},
        "test_period": {"start_ms": 3, "end_ms": 4},
        "holdout_start": 5,
        "scores": {"acc": 0.5},
        "adopted": True,
        "versions": {"numpy": "1.0"},
        "input": {"source": "gmo", "symbol": SYMBOL, "others": {}, "spread_tables": {}},
    }
    meta.update(changes)
    return meta


# {
#   "責務": {"_state": "運用モードの状態を、指定した版を固定した状態にする"},
#   "引数": {"version": "固定する版の名前"},
#   "戻り値": {"state": "モードの状態"}
# }
def _state(version):
    change = ModeChange(TS, "all", "evaluation", make_reason("model", [f"{version}|same"]))
    return restore([change])


# {
#   "責務": {"_data": "台帳と固定した版から、判定に渡す成績の元を作る"},
#   "引数": {"ledger": "登録台帳", "model_ids": "版の名前から台帳の版IDへの対応"},
#   "戻り値": {"data": "成績の元"}
# }
def _data(ledger, model_ids):
    return build_mode_data(
        ledger,
        trades=[],
        pairs=[],
        open_days=lambda symbol, first, last: range(first, last + 1),
        state=_state(RUNNING),
        symbols=(SYMBOL,),
        model_ids=model_ids,
    )


def test_ledger_version_ignores_training_results_and_follows_design():
    base = _meta()
    # 学習の期間・結果・ライブラリの版・入力の表が変わっても、設計が同じなら版IDは同じ
    later = _meta(
        train_period={"start_ms": 9, "end_ms": 99},
        scores={"acc": 0.9},
        adopted=False,
        versions={"numpy": "2.0"},
        input={"source": "gmo", "symbol": SYMBOL, "others": {}, "spread_tables": {"x": [1]}},
    )
    assert ledger_version_of(base) == ledger_version_of(later)
    assert len(ledger_version_of(base)) == 16
    # 設計の項目(手法・時間幅・費用の設定)が変われば、版IDも変わる
    assert ledger_version_of(_meta(config={"threshold": 0.6, "fee_rates": {"gmo": 0.0}})) != (
        ledger_version_of(base)
    )
    assert ledger_version_of(_meta(horizon_min=120)) != ledger_version_of(base)


def test_ledger_version_is_the_content_hash_used_by_registration():
    # 登録側が内容として使う辞書と、判定側の版IDは同じ関数で作る
    assert ledger_version_of(_meta()) == version_id(design_of(_meta()))


def test_ledger_version_needs_every_design_key():
    meta = _meta()
    del meta["method"]
    with pytest.raises(ValueError):
        ledger_version_of(meta)


def test_holdout_is_found_through_the_running_models_ledger_id(tmp_path):
    ledger = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl")
    version = ledger_version_of(_meta())
    ledger.register_version(SYMBOL, design_of(_meta()))
    ledger.register_holdout(SYMBOL, version, PERIOD, FIRST_DAY, LAST_DAY)

    data = _data(ledger, {RUNNING: version})
    found = data.holdouts[SYMBOL]
    assert found.version == RUNNING
    assert found.ledger_id == version
    assert found.period == PERIOD
    assert (found.first_day, found.last_day) == (FIRST_DAY, LAST_DAY)


def test_holdout_is_not_found_without_the_model_mapping(tmp_path):
    # 版の名前を台帳の版IDとして直接使うと、登録が見つからず確認期間は無い扱いになる
    ledger = PromotionLedger(tmp_path / "promotion" / "ledger.jsonl")
    version = ledger_version_of(_meta())
    ledger.register_version(SYMBOL, design_of(_meta()))
    ledger.register_holdout(SYMBOL, version, PERIOD, FIRST_DAY, LAST_DAY)

    assert SYMBOL not in _data(ledger, {}).holdouts
    assert SYMBOL not in _data(ledger, {RUNNING: RUNNING}).holdouts
