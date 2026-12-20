"""PR #84 のCodeRabbit指摘の修正テスト。合成データだけを使い、実データ・保留は読まない。"""
# ruff: noqa: E501

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict.accuracy_stage_a import HOLDOUT_MS, HoldoutError
from fx_trader.trading.stage_a_run import parse_cell_name, run_compact_path
from fx_trader.trading.stage_a_split import discovery_end_ms

_dir = Path(__file__).resolve().parents[2] / "scripts" / "research"
sys.path.insert(0, str(_dir))
_spec = importlib.util.spec_from_file_location(
    "accuracy_stage_a_discovery_trade", _dir / "accuracy_stage_a_discovery_trade.py"
)
dt_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dt_mod)

STEP = 3_600_000


def test_parse_cell_name_with_underscore_group():
    k = parse_cell_name("fx_USD_JPY_1d_bin2_event_clock")
    assert (k["symbol"], k["frame"], k["rep"], k["group"]) == (
        "USD_JPY",
        "1d",
        "bin2",
        "event_clock",
    )
    k = parse_cell_name("crypto_BTC_JPY_1h_logret_trend")
    assert (k["symbol"], k["frame"], k["rep"], k["group"]) == ("BTC_JPY", "1h", "logret", "trend")


def _bars(t0, n):
    t = np.array([t0 + i * STEP for i in range(n)], dtype=np.int64)
    c = np.full(n, 100.0)
    # 始値は前の足の終値(窓あき無し)。1分が揃った足(n=exp=1)
    o = np.concatenate([c[:1], c[:-1]])
    one = np.ones(n, np.int64)
    return {"t_end": t, "c": c, "h": c, "l": c, "o": o, "n": one, "exp": one}


def _save(path, t, n, r=0.0):
    rr = np.array([r if i % 2 == 0 else -r for i in range(n)], np.float32)
    np.savez(
        path,
        t=np.asarray(t, dtype=np.int64),
        p=np.full(n, 0.9, np.float32),
        d=np.ones(n, np.int8),
        r=rr,
    )


def test_run_compact_path_rejects_holdout_before_join(tmp_path):
    _save(tmp_path / "fx_USD_JPY_1h_bin2_trend.npz", [HOLDOUT_MS + STEP], 1)
    with pytest.raises(HoldoutError):
        run_compact_path(tmp_path, lambda k: _bars(HOLDOUT_MS - 10 * STEP, 5))


def test_discovery_trade_fails_without_files():
    with pytest.raises(dt_mod.InputError):
        dt_mod.run_discovery_trade([], lambda k: {}, lambda r: 0.0)


def test_discovery_trade_main_does_not_overwrite_when_no_files(tmp_path, monkeypatch):
    out = tmp_path / "out.json"
    out.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["x", "--pred-dir", str(tmp_path / "none"), "--out", str(out), "--db", "x"]
    )
    assert dt_mod.main() != 0
    assert out.read_text(encoding="utf-8") == "{}"


def test_discovery_trade_rejects_holdout_rows_and_records_count(tmp_path):
    f = tmp_path / "fx_USD_JPY_1h_bin2_trend.npz"
    _save(f, [HOLDOUT_MS - STEP, HOLDOUT_MS + STEP, HOLDOUT_MS + 2 * STEP], 3)
    with pytest.raises(dt_mod.InputError, match="2件"):
        dt_mod.run_discovery_trade([f], lambda k: _bars(HOLDOUT_MS - 10 * STEP, 5), lambda r: 0.0)


def test_discovery_trade_holdout_reads_only_timestamp_column(tmp_path, monkeypatch):
    # 保留の行があるファイルは、時刻列 t だけを読んで数え、値の配列(p,d,r)は読まない
    f = tmp_path / "fx_USD_JPY_1h_bin2_trend.npz"
    _save(f, [HOLDOUT_MS - STEP, HOLDOUT_MS + STEP], 2)
    accessed: list[str] = []
    real_load = np.load

    class _RecordingNpz:
        """キーの読み出しを記録するNpzFileの薄いラッパー。"""

        def __init__(self, z):
            self._z = z

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._z.close()
            return False

        def __getitem__(self, key):
            accessed.append(key)
            return self._z[key]

        def __getattr__(self, name):
            return getattr(self._z, name)

    def recording_load(path, *args, **kwargs):
        return _RecordingNpz(real_load(path, *args, **kwargs))

    monkeypatch.setattr(np, "load", recording_load)
    with pytest.raises(dt_mod.InputError, match="1件"):
        dt_mod.run_discovery_trade([f], lambda k: _bars(HOLDOUT_MS - 10 * STEP, 5), lambda r: 0.0)
    assert set(accessed) == {"t"}


def test_discovery_trade_min_trades_is_per_frame(tmp_path):
    # 1h と 4h それぞれ約55件(合算110件)。足ごとの下限100に届かないので、どちらも選べない
    end = discovery_end_ms("fx")
    n = 75
    t0 = end - 200 * STEP
    for fr in ("1h", "4h"):
        t = [t0 + i * STEP for i in range(n)]
        _save(tmp_path / f"fx_USD_JPY_{fr}_bin2_trend.npz", t, n, r=0.001)
    res = dt_mod.run_discovery_trade(
        sorted(tmp_path.glob("*.npz")), lambda k: _bars(t0, n + 5), lambda r: 0.0
    )
    assert sorted(s["frame"] for s in res["symbols"]) == ["1h", "4h"]
    assert all(s["chosen"] is None for s in res["symbols"])


def test_discovery_trade_selects_when_one_frame_has_enough(tmp_path):
    end = discovery_end_ms("fx")
    n = 160
    t0 = end - 300 * STEP
    _save(tmp_path / "fx_USD_JPY_1h_bin2_trend.npz", [t0 + i * STEP for i in range(n)], n, r=0.001)
    res = dt_mod.run_discovery_trade(
        sorted(tmp_path.glob("*.npz")), lambda k: _bars(t0, n + 5), lambda r: 0.0
    )
    assert res["symbols"][0]["chosen"] is not None
