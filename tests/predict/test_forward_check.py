import pytest
from pipeline_data import DAY_MS, END_MS, HOLDOUT_MS

from fx_trader.predict import forward
from fx_trader.predict.forward import ForwardCheckRejected, forward_check, freeze_version
from fx_trader.storage import Store

pytestmark = pytest.mark.usefixtures("light_training")

# 固定する時刻。確かめる期間の前の日にする
FROZEN_MS = HOLDOUT_MS - DAY_MS


# {
#   "責務": {"freeze": "学習した版を、確かめる期間の開始から固定する"},
#   "引数": {"trained": "学習の結果", "changes": "引数の差し替え"},
#   "戻り値": {"record": "記録した内容"}
# }
def freeze(trained, **changes):
    arguments = {
        "version": trained.record["version"],
        "since_ms": HOLDOUT_MS,
        "min_trades": 1,
        "now_ms": FROZEN_MS,
    } | changes
    with Store(trained.db) as store:
        return freeze_version(store, trained.models, **arguments)


# {
#   "責務": {"check": "固定した版の確かめを実行する"},
#   "引数": {"trained": "学習の結果", "now_ms": "現在の時刻"},
#   "戻り値": {"record": "結果"}
# }
def check(trained, now_ms=END_MS):
    with Store(trained.db) as store:
        return forward_check(
            store, trained.models, trained.record["version"], now_ms=now_ms, fx_holidays=()
        )


# {
#   "責務": {"kinds": "記録した試行の種類を並べる"},
#   "引数": {"trained": "学習の結果", "kind": "数える種類"},
#   "戻り値": {"records": "その種類の記録"}
# }
def saved(trained, kind):
    with Store(trained.db) as store:
        return [item for item in store.trials() if item["kind"] == kind]


def test_freeze_records_the_conditions_once(trained):
    record = freeze(trained, min_trades=250)
    assert record["since_ms"] == HOLDOUT_MS and record["min_trades"] == 250
    with pytest.raises(ForwardCheckRejected, match="固定済み"):
        freeze(trained, min_trades=1)
    assert [item["min_trades"] for item in saved(trained, "freeze")] == [250]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # 固定する日より前の価格は、見てから選べるので使えない
        ({"now_ms": END_MS}, "固定する時刻より後"),
        # 同じ日でも、固定する前の時間の価格は見えているので使えない
        ({"now_ms": HOLDOUT_MS + 1}, "固定する時刻より後"),
        # 版の学習と検証に使った期間は使えない
        ({"since_ms": HOLDOUT_MS - DAY_MS, "now_ms": HOLDOUT_MS - 2 * DAY_MS}, "最終確認の境目"),
        ({"min_trades": 0}, "取引の数"),
    ],
)
def test_freeze_rejects_conditions_that_allow_peeking(trained, changes, message):
    with pytest.raises(ForwardCheckRejected, match=message):
        freeze(trained, **changes)
    assert saved(trained, "freeze") == []


def test_freeze_rejects_unknown_version(trained):
    with pytest.raises(ForwardCheckRejected):
        freeze(trained, version="missing")
    assert saved(trained, "freeze") == []


def test_check_needs_a_frozen_version(trained):
    with pytest.raises(ForwardCheckRejected, match="固定していません"):
        check(trained)
    assert saved(trained, "forward_check") == []


def test_check_waits_until_enough_trades(trained):
    freeze(trained, min_trades=1_000_000)
    record = check(trained)
    assert record["status"] == "pending"
    assert record["trades"] < record["min_trades"]
    assert "passed" not in record
    assert saved(trained, "forward_check") == []


def test_check_judges_once_and_keeps_the_first_result(trained, monkeypatch):
    freeze(trained)
    first = check(trained)
    assert first["status"] == "ok", first
    assert first["trades"] >= 1
    assert first["passed"] == (first["total_pnl_rate"] > 0 and first["daily_t"] >= 2)
    assert first["periods"]["start_ms"] >= HOLDOUT_MS

    def fail(*args, **kwargs):
        raise AssertionError("判定の後は計算し直さない")

    monkeypatch.setattr(forward, "score_period", fail)
    second = check(trained)
    assert second["passed"] == first["passed"]
    assert len(saved(trained, "forward_check")) == 1
    # 最終確認の期間は使ったことにしない
    with Store(trained.db) as store:
        assert not [item for item in store.trials() if item["kind"] == "final_check"]


def test_check_with_short_data_records_nothing(trained):
    freeze(trained)
    with pytest.raises(ForwardCheckRejected):
        check(trained, now_ms=HOLDOUT_MS + DAY_MS // 4)
    assert saved(trained, "forward_check") == []


@pytest.mark.parametrize(
    ("values", "expected"),
    [([], 0.0), ([0.01], 0.0), ([0.01, 0.01], 0.0), ([0.01, 0.03], 2.0)],
)
def test_daily_t(values, expected):
    daily = [[number, value] for number, value in enumerate(values)]
    assert forward.daily_t(daily) == pytest.approx(expected)
