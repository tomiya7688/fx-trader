# {
#   "責務": {"panel": "作業用SQLite(sources/yahoo_daily)の日足を、記号ごとの(日の番号, 終値)に読み、取れた記号と期間を記録する"},
#   "補足": ["data/ は読まない・書かない。作業用の場所のDBを引数で受ける"]
# }
import sqlite3
from pathlib import Path

import numpy as np

from fx_trader.macro_context.timing import date_to_day
from fx_trader.macro_context.universe import LABEL_SHIFT_DAYS


# {
#   "責務": {"load_panel": "SQLiteから、記号→(日の番号, 終値)を読む"},
#   "引数": {"db": "SQLiteのパス", "symbols": "記号の一覧(Noneなら全部)", "shift_labels": "日付が早く付く記号(universe.LABEL_SHIFT_DAYS)を+1日して、米国の株とそろえる"},
#   "戻り値": {"panel": "記号→(days, close)。1行も無い記号は入らない"}
# }
def load_panel(db: Path, symbols=None, shift_labels: bool = True):
    con = sqlite3.connect(db)
    q = "select symbol, date, close from daily where close is not null order by symbol, date"
    out: dict[str, list] = {}
    for s, d, c in con.execute(q):
        if symbols is None or s in symbols:
            out.setdefault(s, []).append((d, c))
    con.close()
    shift = LABEL_SHIFT_DAYS if shift_labels else {}
    return {
        s: (
            date_to_day([d for d, _ in v]) + shift.get(s, 0),
            np.array([c for _, c in v], dtype=float),
        )
        for s, v in out.items()
    }


# {
#   "責務": {"coverage": "取れた記号の件数と期間を表にする(取れなかった記号は載せない)"},
#   "引数": {"panel": "load_panelの結果"},
#   "戻り値": {"rows": "(記号, 件数, 最初の日の番号, 最後の日の番号)のリスト"}
# }
def coverage(panel):
    return [(s, len(d), int(d[0]), int(d[-1])) for s, (d, _) in sorted(panel.items())]
