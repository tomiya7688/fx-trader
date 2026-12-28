"""1秒足の欠損の数え方と、台帳の合計を、一時フォルダの合成データで確かめます。"""

import datetime as dt
import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "research" / "xlag_coverage.py"
SYMBOLS = [{"name": "BTC", "lead": "BTCUSDT", "follow": "BTC_JPY"}]


# {
#   "責務": {"load_script": "取得後の欠損を数えるスクリプトを、モジュールとして読み込む"},
#   "引数": {},
#   "戻り値": ["読み込んだモジュール"]
# }
def load_script():
    spec = importlib.util.spec_from_file_location("xlag_coverage", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"write_bn": "xlag_ticks.py と同じ形(t0と終値の列)のbnのnpzを書く"},
#   "引数": {"path": "保存先", "length": "終値の列の長さ"},
#   "戻り値": []
# }
def write_bn(path, length=3):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, t0=np.int64(1700000000), close=np.ones(length, dtype=np.float32))


# {
#   "責務": {"write_gmo": "xlag_ticks.py と同じ形(約定の4つの列)のgmoのnpzを書く"},
#   "引数": {"path": "保存先", "times": "約定のミリ秒の列"},
#   "戻り値": []
# }
def write_gmo(path, times=(1000, 5000)):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(times)
    np.savez_compressed(
        path,
        t_ms=np.asarray(times, dtype=np.int64),
        price=np.ones(n, dtype=float),
        size=np.ones(n, dtype=float),
        side=np.ones(n, dtype=np.int8),
    )


# {
#   "責務": {"test_missing_files_lists_each_absent_day": "欠けた日だけ、元と銘柄つきで列挙"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_missing_files_lists_each_absent_day(tmp_path):
    mod = load_script()
    write_bn(tmp_path / "bn" / "BTCUSDT" / "2026-12-02.npz")
    write_gmo(tmp_path / "gmo" / "BTC_JPY" / "2026-12-02.npz")
    write_bn(tmp_path / "bn" / "BTCUSDT" / "2026-12-03.npz")
    missing = mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 3))
    assert missing == ["gmo/BTC_JPY/2026-12-03"]


# {
#   "責務": {"test_missing_files_is_empty_when_complete": "全部の日が正しいnpzで揃えば欠損は0件"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_missing_files_is_empty_when_complete(tmp_path):
    mod = load_script()
    for day in ("2026-12-02", "2026-12-03"):
        write_bn(tmp_path / "bn" / "BTCUSDT" / f"{day}.npz")
        write_gmo(tmp_path / "gmo" / "BTC_JPY" / f"{day}.npz")
    assert mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 3)) == []


# {
#   "責務": {"test_unusable_files_count_as_missing": "空・壊れた・配列不足は欠損として数える"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_unusable_files_count_as_missing(tmp_path):
    mod = load_script()
    day = "2026-12-02"
    # 空のファイル(0バイト)
    (tmp_path / "bn" / "BTCUSDT").mkdir(parents=True)
    (tmp_path / "bn" / "BTCUSDT" / f"{day}.npz").write_bytes(b"")
    # 壊れたファイル(npzではない)
    (tmp_path / "gmo" / "BTC_JPY").mkdir(parents=True)
    (tmp_path / "gmo" / "BTC_JPY" / f"{day}.npz").write_bytes(b"not a zip file at all")
    missing = mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 2))
    assert missing == ["bn/BTCUSDT/2026-12-02", "gmo/BTC_JPY/2026-12-02"]

    # 必要な配列が無いnpz(bnはclose、gmoはt_ms等が必要)
    np.savez_compressed(tmp_path / "bn" / "BTCUSDT" / f"{day}.npz", t0=np.int64(1))
    write_gmo(tmp_path / "gmo" / "BTC_JPY" / f"{day}.npz")
    assert mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 2)) == [
        "bn/BTCUSDT/2026-12-02"
    ]

    # 配列の長さが0のnpz、gmoの配列の長さが揃わないnpz
    np.savez_compressed(
        tmp_path / "bn" / "BTCUSDT" / f"{day}.npz",
        t0=np.int64(1),
        close=np.zeros(0, dtype=np.float32),
    )
    np.savez_compressed(
        tmp_path / "gmo" / "BTC_JPY" / f"{day}.npz",
        t_ms=np.asarray([1, 2], dtype=np.int64),
        price=np.ones(1, dtype=float),
        size=np.ones(2, dtype=float),
        side=np.ones(2, dtype=np.int8),
    )
    assert mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 2)) == [
        "bn/BTCUSDT/2026-12-02",
        "gmo/BTC_JPY/2026-12-02",
    ]


# {
#   "責務": {"test_gaps_in_seconds_are_not_missing": "約定の無い秒(時刻が飛ぶ)は欠損にしない"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_gaps_in_seconds_are_not_missing(tmp_path):
    mod = load_script()
    # 約定は1時間おき(取引の無い秒が多い)でも、ファイルとして読めれば揃っている扱い
    write_gmo(tmp_path / "gmo" / "BTC_JPY" / "2026-12-02.npz", times=(0, 3_600_000))
    write_bn(tmp_path / "bn" / "BTCUSDT" / "2026-12-02.npz")
    assert mod.missing_files(tmp_path, SYMBOLS, dt.date(2026, 12, 2), dt.date(2026, 12, 2)) == []


# {
#   "責務": {"test_ledger_bytes_sums_all_lines": "台帳の bytes を全行足し、台帳が無ければ0を返す"},
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_ledger_bytes_sums_all_lines(tmp_path):
    mod = load_script()
    assert mod.ledger_bytes(tmp_path) == 0
    rows = [{"day": "2026-12-02", "bytes": 1500}, {"day": "2026-12-03", "bytes": 2500}]
    (tmp_path / "ledger.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    assert mod.ledger_bytes(tmp_path) == 4000
