"""商品の調査の1分足の読み込みが、買値と売値を混ぜず中値にすることを確かめます。"""

import importlib.util
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _lib():
    sys.path.insert(0, str(ROOT / "scripts" / "research"))
    try:
        spec = importlib.util.spec_from_file_location(
            "commodity_lib", ROOT / "scripts" / "research" / "commodity_lib.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


# {
#   "責務": {"test_db_1m_uses_mid_and_trade": "気配は中値(片側だけの分は除く)、暗号資産は約定"},
#   "引数": {"tmp_path": "一時の置き場", "monkeypatch": "差し替え"},
#   "戻り値": []
# }
def test_db_1m_uses_mid_and_trade(tmp_path, monkeypatch):
    db = tmp_path / "t.sqlite3"
    c = sqlite3.connect(db)
    c.execute("create table bars(source,symbol,timeframe,start_ms,price_type,close)")
    rows = [
        ("fxcm", "X", 0, "bid", "10"),
        ("fxcm", "X", 0, "ask", "12"),
        ("fxcm", "X", 60_000, "bid", "99"),
        ("gmo_crypto", "B", 0, "trade", "5"),
        ("gmo_crypto", "B", 0, "ask", "999"),
    ]
    for s, sym, ms, kind, close in rows:
        c.execute("insert into bars values(?,?,'1m',?,?,?)", (s, sym, ms, kind, close))
    c.commit()
    c.close()
    lib = _lib()
    monkeypatch.setattr(lib, "DB", db.as_posix())
    monkeypatch.setattr(lib, "_cached", lambda _key, make: make())
    minutes, value = lib.db_1m("fxcm", "X")
    assert list(minutes) == [0] and list(value) == [11.0]
    _, value = lib.db_1m("gmo_crypto", "B")
    assert list(value) == [5.0]
