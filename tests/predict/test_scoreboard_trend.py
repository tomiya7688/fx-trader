"""版9の流れの列(trend)の検査。未来の価格と未来の行を使わないことを確かめる。"""

import sys
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict import scoreboard as sb
from fx_trader.predict.trend_duration import TREND_COLUMNS, TrendConfig, trend_columns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import scoreboard_run as runner  # noqa: E402

HOUR_MS = 3_600_000
# 検査用の小さい固定値(実データの値ではない)。step は判断時点の間隔(本数)
SMALL = {
    "lag": 4, "scale_window": 8, "horizon": 3, "rho": 0.5, "band": 0.25,
    "min_ref": 1, "cap": 50, "step": 12,
}  # fmt: skip
CFG_OBJ = TrendConfig(**{k: v for k, v in SMALL.items() if k != "step"})


# {
#   "責務": "検査用の時刻×銘柄の価格(対数の乱歩)を、種を固定して作る。",
#   "処理": ["対数の変化を正規乱数で作り、累積して価格にする"],
#   "引数": {"n": "本数", "s": "銘柄の数", "seed": "乱数の種"},
#   "戻り値": {"close": "時刻×銘柄の価格(正)"}
# }
def _walk(n: int, s: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(n, s)), axis=0)) * 100.0


# {
#   "責務": "判定しやすいように、NaNを含めて等しいかを比べる。",
#   "処理": ["両方のNaNの位置が同じで、残りの値が等しいならTrue"],
#   "引数": {"a": "配列", "b": "配列"},
#   "戻り値": {"same": "等しいか"}
# }
def _same(a: np.ndarray, b: np.ndarray) -> bool:
    # 行の列は学習の道具へ渡すため float32 で持つので、比べる時も float32 にそろえる
    return bool(
        np.array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32), equal_nan=True)
    )


def test_trend_columns_have_one_row_per_decision_and_named_columns():
    close = _walk(200, 3, seed=1)
    values = trend_columns(close, CFG_OBJ, step=SMALL["step"])

    assert values.shape == (int(np.ceil(200 / SMALL["step"])), 3, len(TREND_COLUMNS))
    assert TREND_COLUMNS == ("dir_speed", "age", "rem_median", "p_hold")


def test_future_rewrite_does_not_change_decisions_at_or_before_the_cut():
    close = _walk(240, 3, seed=2)
    cut = 120
    changed = close.copy()
    changed[cut + 1 :] = _walk(240, 3, seed=99)[cut + 1 :]

    base = trend_columns(close, CFG_OBJ, step=SMALL["step"])
    after = trend_columns(changed, CFG_OBJ, step=SMALL["step"])
    kept = [d for d in range(base.shape[0]) if d * SMALL["step"] <= cut]

    assert kept
    assert _same(base[kept], after[kept])


def test_stale_gap_uses_only_past_prices_and_leading_gap_is_nan():
    close = _walk(120, 2, seed=3)
    close[:10, 1] = np.nan  # 先頭の欠け: 全銘柄がそろうまでは列を作らない
    close[60, 0] = np.nan  # 途中の欠け: 判断時点の値が欠けなら、その銘柄の列は欠け
    values = trend_columns(close, CFG_OBJ, step=SMALL["step"])

    assert np.isnan(values[0]).all()  # 判断時点0は先頭の欠けの中
    assert np.isnan(values[60 // SMALL["step"], 0]).all()
    # 先頭の欠けが解けた後は、欠けの前の値で埋めた系列から向きと速さが出る
    assert np.isfinite(values[1:, 1, 0]).any()


def test_attach_uses_latest_decision_at_or_before_each_row():
    close = _walk(200, 2, seed=4)
    values = trend_columns(close, CFG_OBJ, step=SMALL["step"])
    grid = np.arange(200, dtype=np.int64) * HOUR_MS
    config = {"trend": SMALL}
    ts = np.array([grid[30], grid[47] + 1, grid[48]], dtype=np.int64)

    def part(symbol):
        zero = np.zeros(3)
        return sb.Rows(ts, ts[:, None].astype(float), ts[:, None].astype(float),
                       zero, zero, zero, zero, np.full(3, symbol), 240, 60)  # fmt: skip

    # 行の位置は銘柄の番号と同じ(parts[i] は銘柄 i)
    out = runner.attach_trend(config, grid, close, [part(0), part(1)])[1].trend

    assert out.shape == (3, len(TREND_COLUMNS))
    # 行の時刻以前の最後の判断時点(時刻 = 本数 // step × step)の値を使う
    assert _same(out[0], values[30 // SMALL["step"], 1])
    assert _same(out[1], values[47 // SMALL["step"], 1])
    assert _same(out[2], values[48 // SMALL["step"], 1])


def test_future_rows_do_not_change_earlier_rows():
    close = _walk(200, 2, seed=5)
    grid = np.arange(200, dtype=np.int64) * HOUR_MS
    config = {"trend": SMALL}

    def rows(prices):
        ts = grid[:150]
        part = sb.Rows(ts, ts[:, None].astype(float), ts[:, None].astype(float),
                       np.zeros(150), np.zeros(150), np.zeros(150), np.zeros(150),
                       np.full(150, 0), 240, 60)  # fmt: skip
        return runner.attach_trend(config, grid, prices, [part])[0].trend

    later = close.copy()
    later[100:] = _walk(200, 2, seed=77)[100:]
    base, after = rows(close), rows(later)

    assert _same(base[:100], after[:100])


def test_trend_variant_requires_the_column():
    ts = np.arange(runner._ms("2020-01-01"), runner._ms("2020-03-01"), 3_600_000)
    part = sb.Rows(ts, np.zeros((len(ts), 1)), np.zeros((len(ts), 1)), np.zeros(len(ts)),
                   np.zeros(len(ts)), np.zeros(len(ts)), np.zeros(len(ts)),
                   np.zeros(len(ts), dtype=int), 240, 60)  # fmt: skip
    with pytest.raises(ValueError, match="trend"):
        sb.run_market(
            [part], sb.Variant("v12", trend=True), sb.FoldConfig(10, 5, 5),
            int(ts[-1]), sb.CostConfig(0.0, 0.25, 0.0), sb.Learner(device="cpu", trees=5),
        )  # fmt: skip


def test_registered_version_9_variants():
    import tomllib

    config = tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variants = [sb.variant_from_spec(spec) for spec in config["variants"]]

    assert config["version"] == 9
    assert config["end"] == "2026-08-29"
    assert [(v.name, v.trend) for v in variants] == [("v3_pooled", False), ("v12_trend", True)]
    assert config["variants"][1]["targets"] == ["size_err", "pinball", "brier"]
    assert config["trend"]["step"] == 48
    assert config["trend"]["lag"] == 60
