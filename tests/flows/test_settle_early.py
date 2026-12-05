import datetime as dt

import numpy as np
import pytest

from fx_trader.flows import settle_early as se

CFG = {
    "early": "e",
    "base": "b",
    "late": "l",
    "latency_ms": 0,
    "pairs": ["A", "B"],
    "first_day": "2026-12-10",
    "days": 5,
    "t_pass": 2.0,
}


# {
#   "責務": {"records": "日ごとの3版の値から、前向きの記録の形の行を作る"},
#   "引数": {"values": "(早い, 元, 遅い)の列", "start": "初日"},
#   "戻り値": {"rows": "記録の行"}
# }
def records(values, start=dt.date(2026, 12, 10)) -> list[dict]:
    rows = []
    for i, triple in enumerate(values):
        day = (start + dt.timedelta(days=i)).isoformat()
        for name, value in zip("ebl", triple, strict=True):
            for pair, shift in (("A", 1.0), ("B", -1.0)):
                rows.append(
                    {
                        "name": name,
                        "day": day,
                        "pair": pair,
                        "latency_ms": 0,
                        "net_bp": value + shift,
                    }
                )
    return rows


def test_paired_days_averages_pairs_and_drops_incomplete_days() -> None:
    rows = records([(3.0, 2.0, 1.0), (6.0, 5.0, 4.0)])
    rows.pop()  # 2日目の遅い版の1組を欠けさせる
    days, matrix = se.paired_days(rows, CFG)
    assert days == ["2026-12-10"]
    assert matrix.tolist() == [[3.0, 2.0, 1.0]]


def test_paired_days_ignores_early_dates_and_other_latency() -> None:
    rows = records([(1.0, 1.0, 1.0)], start=dt.date(2026, 12, 5))
    rows += [{**r, "latency_ms": 500} for r in records([(1.0, 1.0, 1.0)])]
    days, matrix = se.paired_days(rows, CFG)
    assert days == []
    assert matrix.shape == (0, 3)


def test_judge_hides_means_before_the_fixed_look() -> None:
    found = se.judge(records([(3.0, 2.0, 1.0)] * 4), CFG)
    assert found == {"state": "未判定", "days": 4, "need": 5}


def test_judge_reports_early_minus_base_and_break_even_without_gating() -> None:
    values = [(1.5, 2.0, 0.0), (1.6, 2.0, 0.1), (1.4, 2.0, -0.1), (1.5, 2.0, 0.0), (1.5, 2.0, 0.0)]
    found = se.judge(records(values), CFG)
    assert found["state"] == "通過"
    assert found["early_minus_base_bp"] == pytest.approx(-0.5)
    assert found["break_even_late_share"] == pytest.approx(0.25)
    assert "action" not in found


def test_judge_uses_only_the_first_n_days() -> None:
    good = [(3.0, 2.0, 1.0), (3.2, 2.0, 1.0), (2.9, 2.0, 1.1), (3.1, 2.0, 0.9), (3.0, 2.0, 1.0)]
    first = se.judge(records(good), CFG)
    later = se.judge(records(good + [(-500.0, 0.0, 500.0)] * 3), CFG)
    assert first["state"] == "通過"
    assert later == first


@pytest.mark.parametrize(
    ("values", "state"),
    [
        (
            [(1.0, 2.0, 3.0), (1.1, 2.0, 3.0), (0.9, 2.0, 3.0), (1.0, 2.0, 3.0), (1.0, 2.0, 3.0)],
            "棄却",
        ),
        (
            [
                (-1.0, 0.0, -3.0),
                (-1.1, 0.0, -3.0),
                (-1.0, 0.0, -3.0),
                (-0.9, 0.0, -3.0),
                (-1.0, 0.0, -3.0),
            ],
            "棄却",
        ),
        (
            [(9.0, 2.0, 1.0), (1.0, 2.0, 6.0), (8.0, 2.0, 2.0), (1.0, 2.0, 5.0), (3.0, 2.0, 1.0)],
            "確かめられない",
        ),
    ],
)
def test_judge_states(values, state) -> None:
    assert se.judge(records(values), CFG)["state"] == state


def test_operating_has_nominal_size_without_a_difference() -> None:
    rng = np.random.default_rng(1)
    base = rng.normal(2.0, 8.0, 400)
    matrix = np.column_stack([base + rng.normal(0, 3, 400), base, base + rng.normal(0, 3, 400)])
    found = se.operating(matrix, {**CFG, "days": 40, "t_pass": 1.685}, [1.0], 4000, 7)
    assert abs(found["no_difference"]["通過"] - 0.05) < 0.02
    assert sum(found["no_difference"].values()) == pytest.approx(1.0)


def test_operating_detects_a_large_difference() -> None:
    rng = np.random.default_rng(2)
    base = rng.normal(5.0, 1.0, 300)
    matrix = np.column_stack([base + 3 + rng.normal(0, 1, 300), base, base - 3])
    found = se.operating(matrix, {**CFG, "days": 40, "t_pass": 1.685}, [1.0], 500, 7)
    assert found["scale_1.0"]["通過"] > 0.99


def test_break_even_late_share() -> None:
    assert se.break_even_late_share(early=8.0, base=10.0, late=0.0) == pytest.approx(0.2)
    assert se.break_even_late_share(early=11.0, base=10.0, late=0.0) == 0.0
    assert se.break_even_late_share(early=8.0, base=10.0, late=12.0) is None


def test_first_final_judgement_is_kept(tmp_path) -> None:
    path = tmp_path / "judge.json"
    waiting = {"state": "未判定", "days": 3, "need": 40}
    assert se.keep_first(path, waiting) == waiting
    first = {"state": "通過", "days": 40, "need": 40, "gap_t": 2.0}
    assert se.keep_first(path, first) == first
    # 気配の記録が後で変わって作り直しても、最初の確定した判定を返します
    assert se.keep_first(path, {"state": "棄却", "days": 40, "need": 40}) == first
    assert se.keep_first(path, waiting) == first


# {
#   "責務": {"test_unknown_saved_state_is_not_overwritten": "知らない状態の保存は上書きしないことを確かめる"},
#   "処理": ["知らない状態を保存し、例外と中身の保持を確かめます"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_unknown_saved_state_is_not_overwritten(tmp_path) -> None:
    path = tmp_path / "judge.json"
    path.write_text('{"state": "?"}', encoding="utf-8")
    with pytest.raises(ValueError):
        se.keep_first(path, {"state": "未判定"})
    assert path.read_text(encoding="utf-8") == '{"state": "?"}'
