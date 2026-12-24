"""版8の建玉の列(cot)の検査。未来の行を使わないことを確かめる。"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

from fx_trader.predict import cot
from fx_trader.predict import scoreboard as sb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import scoreboard_run as runner  # noqa: E402

PAIRS = ("USD_JPY", "EUR_USD")
FIRST = dt.date(2020, 1, 7)


# {
#   "責務": "検査用の週ごとの建玉の行を作る。",
#   "処理": ["4通貨に、固定の種の乱数の買いと売りを週の順に入れる"],
#   "引数": {"weeks": "週の数", "after": "この日以後の行の値を差し替える日(Noneは差し替えない)"},
#   "戻り値": {"rows": "CotRowの一覧"}
# }
def _rows(weeks: int, after: dt.date | None = None) -> list[cot.CotRow]:
    rng = np.random.default_rng(1)
    rows = []
    for week in range(weeks):
        day = FIRST + dt.timedelta(weeks=week)
        for name in cot.CURRENCIES:
            long, short = (int(v) for v in rng.integers(100, 900, 2))
            if after is not None and day >= after:
                long, short = 950, 50
            rows.append(cot.CotRow(day, name, long, short, 1000))
    return rows


# {
#   "責務": "検査用の為替の行(予測の時刻だけが意味を持つ)を作る。",
#   "処理": ["予測の時刻のほかの列は0にする"],
#   "引数": {"symbol": "銘柄の番号", "ts_ms": "予測の時刻"},
#   "戻り値": {"rows": "Rows"}
# }
def _part(symbol: int, ts_ms: np.ndarray) -> sb.Rows:
    n = len(ts_ms)
    zero = np.zeros(n)
    return sb.Rows(
        ts_ms, zero[:, None], zero[:, None], zero, zero, zero, zero,
        np.full(n, symbol), 240, 60,
    )  # fmt: skip


# {
#   "責務": "建玉のCSVを書き、2銘柄の行にcotの列を付ける。",
#   "処理": ["日ごとの予測の時刻を作り、runner.add_cotを呼ぶ"],
#   "引数": {"tmp_path": "作業フォルダ", "rows": "建玉の行"},
#   "戻り値": {"parts": "cotを持つ行"}
# }
def _attach(tmp_path: Path, rows: list[cot.CotRow]) -> list[sb.Rows]:
    path = tmp_path / "cot.csv"
    cot.save_cot(path, rows, 0)
    config = {
        "end": "2021-07-01",
        "markets": {"fx": {"symbols": list(PAIRS)}},
        "cot": {"delays": [], "max_age_days": 21},
    }
    ts = np.arange(runner._ms("2020-09-01"), runner._ms("2021-06-01"), 86_400_000)
    return runner.add_cot(config, path, [_part(i, ts) for i in range(len(PAIRS))])


def test_cot_column_ignores_later_reports(tmp_path):
    cut = dt.date(2021, 2, 2)
    base = _attach(tmp_path, _rows(90))
    changed = _attach(tmp_path, _rows(90, after=cut))

    # 差し替えた最初の報告が使えるのは報告日の7日後なので、それより前の行は変わらない
    usable = runner._ms((cut + dt.timedelta(days=7)).isoformat())
    for a, b in zip(base, changed, strict=True):
        before = a.ts_ms < usable
        assert a.cot.shape == (len(a.ts_ms), 1)
        assert np.isfinite(a.cot[before]).any()
        np.testing.assert_array_equal(a.cot[before], b.cot[before])
        assert not np.array_equal(a.cot[~before], b.cot[~before])


def test_load_cot_does_not_parse_rows_from_the_end(tmp_path):
    path = tmp_path / "cot.csv"
    cot.save_cot(path, _rows(10), 0)
    with path.open("a", encoding="utf-8", newline="") as file:
        # 終わり以後の行は値を解釈しないので、壊れていても読み込みは通る
        file.write("2020-03-31,JPY,x,x,x,x,x\r\n")

    rows = cot.load_cot(path, before=dt.date(2020, 2, 4))

    assert max(row.report_date for row in rows) == dt.date(2020, 1, 28)
    with pytest.raises(ValueError):
        cot.load_cot(path)


def test_cot_variant_requires_the_column():
    ts = np.arange(runner._ms("2020-01-01"), runner._ms("2020-03-01"), 3_600_000)
    with pytest.raises(ValueError, match="cot"):
        sb.run_market(
            [_part(0, ts)], sb.Variant("v11", cot=True), sb.FoldConfig(10, 5, 5),
            int(ts[-1]), sb.CostConfig(0.0, 0.25, 0.0), sb.Learner(device="cpu", trees=5),
        )  # fmt: skip


def test_registered_version_8_variants():
    config = runner.tomllib.loads(runner.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    variants = [sb.variant_from_spec(spec) for spec in config["variants"]]

    assert config["version"] == 8
    assert config["end"] == "2026-08-29"
    assert [(v.name, v.cot) for v in variants] == [("v3_pooled", False), ("v11_cot", True)]
    assert config["cot"]["max_age_days"] == 21
