import json

import pytest
from pipeline_data import DAY_MS, END_MS, HOLDOUT_MS

from fx_trader.predict.backtest import Trade
from fx_trader.predict.features import FEATURE_VERSION
from fx_trader.predict.frozen_check import (
    FROZEN_START_MS,
    JUDGE_TRADES,
    STATUS_FAIL,
    STATUS_INTERIM,
    STATUS_PASS,
    FrozenCheckError,
    check_feature_version,
    first_trades,
    run_frozen_check,
    summarize_frozen,
)
from fx_trader.predict.frozen_command import _start_ms
from fx_trader.predict.registry import _META_FILE
from fx_trader.storage import Store


# {
#   "責務": {"day_of": "テスト用に、UTCの1日を取引日にする"},
#   "引数": {"ts_ms": "時刻"},
#   "戻り値": {"day": "日の番号"}
# }
def day_of(ts_ms):
    return int(ts_ms // DAY_MS)


# {
#   "責務": {"make_trades": "1日1件の取引を、損益の列から作る"},
#   "処理": ["日ごとに、建てた時刻をその日の1時、決済を2時にする"],
#   "引数": {"pnls": "取引の損益の割合の列", "first_day": "最初の日"},
#   "戻り値": {"trades": "取引の一覧"}
# }
def make_trades(pnls, first_day=100, days=None):
    days = days if days is not None else [first_day + i for i in range(len(pnls))]
    return [
        Trade(
            day * DAY_MS + 3_600_000,
            day * DAY_MS + 7_200_000,
            1,
            100.0,
            100.0,
            pnl,
            "horizon",
        )
        for day, pnl in zip(days, pnls, strict=True)
    ]


# {
#   "責務": {"test_interim_below_judge_count": "250件未満は途中の表示で、判定しないことを確かめる"},
#   "処理": ["249件の取引をまとめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_interim_below_judge_count():
    pnls = [0.001 if i % 3 else -0.0005 for i in range(JUDGE_TRADES - 1)]
    result = summarize_frozen(make_trades(pnls), day_of, range(100, 100 + len(pnls)))
    assert result["status"] == STATUS_INTERIM == "途中（判定に使わない）"
    assert result["passed"] is None
    assert not result["judged"]
    assert result["trades"] == result["all_trades"] == JUDGE_TRADES - 1


# {
#   "責務": {
#     "test_judgment_uses_first_250_only":
#       "判定が最初の250件だけで決まり、後で変わらないことを確かめる"
#   },
#   "処理": ["最初の250件が勝つ列に、後で大きく負ける列を足し、同じ結果か調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_judgment_uses_first_250_only():
    good = [0.001 + 0.0002 * (i % 5) for i in range(JUDGE_TRADES)]
    trades = make_trades(good + [-0.5] * 20)
    days = range(100, 100 + len(trades))
    result = summarize_frozen(trades, day_of, days)
    assert result["status"] == STATUS_PASS
    assert result["trades"] == JUDGE_TRADES
    assert result["all_trades"] == JUDGE_TRADES + 20
    # 後の取引がなくても同じ値。入力の並びが逆でも同じ
    alone = summarize_frozen(make_trades(good), day_of, days)
    assert alone == result | {"all_trades": JUDGE_TRADES}
    shuffled = summarize_frozen(list(reversed(trades)), day_of, days)
    assert shuffled == result
    # 最初の250件が負ける列は、後で大きく勝っても不通過のまま
    bad = summarize_frozen(make_trades([-0.001] * JUDGE_TRADES + [0.5] * 5), day_of, days)
    assert bad["status"] == STATUS_FAIL
    assert bad["passed"] is False


# {
#   "責務": {
#     "test_t_value_over_open_days_with_zero_days":
#       "日のt値が、取引のない日を0にした損益で求まることを確かめる"
#   },
#   "処理": ["3日の損益1、-1(bp換算)、2と、取引のない1日で手計算と比べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_t_value_over_open_days_with_zero_days():
    trades = make_trades([0.0001, -0.0001, 0.0002], days=[100, 101, 103])
    # 日102は開いたが取引なし(損益0)
    result = summarize_frozen(trades, day_of, [100, 101, 102, 103], judge_trades=3)
    values = [1.0, -1.0, 0.0, 2.0]
    mean = sum(values) / 4
    sd = (sum((v - mean) ** 2 for v in values) / 3) ** 0.5
    assert result["daily_t"] == pytest.approx(mean / (sd / 4**0.5))
    assert result["days"] == 4
    assert result["total_bp"] == pytest.approx(2.0)
    assert result["daily_mean_bp"] == pytest.approx(mean)
    assert result["win_day_ratio"] == pytest.approx(0.5)
    assert result["worst_day_bp"] == pytest.approx(-1.0)
    assert result["max_drawdown_bp"] == pytest.approx(1.0)
    # 合計がプラスでも、tが2未満なら不通過
    assert result["status"] == STATUS_FAIL


# {
#   "責務": {
#     "test_first_trades_sorted_by_entry":
#       "先頭の件数が、建てた時刻の順で決まることを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_first_trades_sorted_by_entry():
    trades = make_trades([0.1, 0.2, 0.3])
    assert [t.pnl_rate for t in first_trades(reversed(trades), 2)] == [0.1, 0.2]


# {
#   "責務": {
#     "test_feature_version_mismatch_is_refused":
#       "特徴の版番号が違う版を断ることを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_feature_version_mismatch_is_refused():
    check_feature_version({"feature_version": FEATURE_VERSION}, "v")
    with pytest.raises(FrozenCheckError, match="版番号が違う.*固定したコミット"):
        check_feature_version({"feature_version": FEATURE_VERSION - 1}, "v")


# {
#   "責務": {
#     "test_start_ms_is_jst_midnight":
#       "開始の日付が日本時間の0時で、固定した開始と一致することを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_start_ms_is_jst_midnight():
    assert _start_ms("2026-12-02") == FROZEN_START_MS


# {
#   "責務": {
#     "test_run_refuses_changed_feature_version":
#       "保存した版の特徴の版番号が違うと断ることを確かめる"
#   },
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_run_refuses_changed_feature_version(trained):
    version = trained.record["version"]
    path = trained.models / version / _META_FILE
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["feature_version"] = FEATURE_VERSION - 1
    path.write_text(json.dumps(meta), encoding="utf-8")
    with Store(trained.db) as store, pytest.raises(FrozenCheckError, match="版番号"):
        run_frozen_check(
            store, trained.models, version, HOLDOUT_MS, END_MS, min_start_ms=HOLDOUT_MS
        )


# {
#   "責務": {
#     "test_run_refuses_start_before_frozen_start":
#       "固定した開始より前の開始を断ることを確かめる"
#   },
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_run_refuses_start_before_frozen_start(trained):
    with Store(trained.db) as store, pytest.raises(FrozenCheckError, match="開始"):
        run_frozen_check(
            store, trained.models, trained.record["version"], FROZEN_START_MS - 1, END_MS
        )


# {
#   "責務": {
#     "test_run_uses_only_bars_from_start":
#       "開始以降の予測の行だけで取引を作ることを確かめる"
#   },
#   "処理": ["同じ版で、開始を1日遅らせると、取引の最初の時刻が開始以降で、行と取引が減る"],
#   "引数": {"trained": "学習の結果の写し"},
#   "戻り値": []
# }
def test_run_uses_only_bars_from_start(trained):
    version = trained.record["version"]
    with Store(trained.db) as store:
        early = run_frozen_check(
            store, trained.models, version, HOLDOUT_MS, END_MS, min_start_ms=HOLDOUT_MS
        )
        late_start = HOLDOUT_MS + DAY_MS
        late = run_frozen_check(
            store, trained.models, version, late_start, END_MS, min_start_ms=HOLDOUT_MS
        )
    assert early["rows"] > late["rows"] > 0
    assert early["all_trades"] > 0
    assert early["status"] == STATUS_INTERIM
    assert early["first_entry_ms"] >= HOLDOUT_MS
    assert late["first_entry_ms"] >= late_start
    assert late["all_trades"] <= early["all_trades"]
