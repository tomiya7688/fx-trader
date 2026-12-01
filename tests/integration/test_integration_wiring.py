# 統合器の結線のテスト: 試した数の合算と補正、判定の正本、adaptive方式
import numpy as np

from fx_trader.integration.combiner import Policy, run_combiner
from fx_trader.integration.command import FAMILY_KINDS, trial_correction
from fx_trader.integration.streams import Stream, build_book
from fx_trader.predict.guard import required_z, win_day_summary
from fx_trader.storage import Store


def test_trial_correction_sums_other_families_and_saves_policy(tmp_path):
    db = tmp_path / "t.sqlite3"
    store = Store(db)
    store.save_trial({"kind": "diagnose", "status": "ok", "trial_keys": ["a", "b", "c"]})
    store.save_trial({"kind": "leadlag", "status": "ok", "trial_keys": ["d", "e"]})
    store.save_trial({"kind": "adaptive", "status": "ok", "trial_keys": ["f"]})
    store.close()
    count, z = trial_correction(db, "integrate:x=1")
    # 6件 + 今回の方針1件
    assert count == 7
    assert z == required_z(7, 0.05, "bonferroni")
    # 同じ方針は2回数えず、記録は1件だけ増える
    again, _ = trial_correction(db, "integrate:x=1")
    assert again == 7
    store = Store(db)
    kept = [t for t in store.trials() if t["kind"] == "integrate"]
    store.close()
    assert len(kept) == 1
    assert "integrate" in FAMILY_KINDS
    # 試した数が多いほど、補正したzは大きい
    assert trial_correction(db, "integrate:x=2")[1] > z


def test_guard_denominator_counts_abstain_days():
    # 取引のない日(0)は、分母に入れる。日勝率は勝ち÷全日
    daily = [5.0, 0.0, 0.0, -1.0, 3.0]
    summary = win_day_summary(daily, 0.8, 1.645)
    assert summary["ratio"] == 2 / 5


def _book(n=120, seed=0):
    rng = np.random.default_rng(seed)
    days = np.arange(100, 100 + n)
    good = Stream("good", "g", days, rng.normal(3.0, 5.0, n), np.ones(n, dtype=int))
    bad = Stream("bad", "g", days, rng.normal(-3.0, 5.0, n), np.ones(n, dtype=int))
    return build_book([good, bad])


def test_adaptive_method_prefers_the_good_stream_and_uses_no_future():
    book = _book()
    result = run_combiner(book, Policy(method="adaptive", min_sharpe=0.0))
    late = result.weights[60:]
    assert late[:, 0].mean() > late[:, 1].mean()
    # 未来を使わない: 最後の日の損益を変えても、その日の重みは変わらない
    altered = _book()
    altered.pnl[-1] = [-1000.0, 1000.0]
    again = run_combiner(altered, Policy(method="adaptive", min_sharpe=0.0))
    assert np.allclose(again.weights[-1], result.weights[-1])
