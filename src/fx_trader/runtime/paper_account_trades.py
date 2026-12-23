# {
#   "責務": {"runtime.paper_account_trades": "paperの仮想取引の記録を、昇格の判定に使う取引にする"},
#   "補足": [
#     "昇格の基準C7の2つ目の仮想口座です。読むだけで、書き込みも作成もしません",
#     "使う口座は判定の口座(judge)だけです",
#     "研究、候補、銘柄ごとの台帳の口座は同じ予測の取引を重ねて持つので合算しません"
#   ]
# }
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path

from fx_trader.ledger import records as led
from fx_trader.paper.account import JUDGE
from fx_trader.paper.store import PaperStore, SchemaError
from fx_trader.runtime.convert import asset_of_source

# 判定の中で取引を見分けるための口座の識別子
PAPER_ACCOUNT_ID = "paper"
# 常駐が書いている間に待つ秒。運転を長く止めないため短くする
_BUSY_TIMEOUT_S = 1.0


# {
#   "責務": {"PaperTradesError": "paperの記録が無いか壊れていて読めないことを表す"},
#   "フィールド": {}
# }
class PaperTradesError(Exception):
    pass


# {
#   "責務": {"load_paper_trades": "判定の口座の取引のうち、扱う銘柄のものを仮想の取引の一覧にする"},
#   "処理": [
#     "読み取り専用で開く。ファイルが無い時は作らない",
#     "予測の鍵は「時刻|銘柄|時間幅|版」で作る",
#     "時間幅か版が分からない取引は鍵を付けない(昇格の判定で数えない)"
#   ],
#   "引数": {"path": "paperの記録の場所", "source": "取得元", "symbols": "扱う銘柄"},
#   "戻り値": {"trades": "取引の一覧"},
#   "エラー": {"PaperTradesError": "ファイルが無い、壊れている、形が古い、値が不正"}
# }
def load_paper_trades(path: Path, source: str, symbols: Sequence[str]) -> list[led.Trade]:
    try:
        with closing(PaperStore.read_only(path, busy_timeout_s=_BUSY_TIMEOUT_S)) as store:
            return [
                _trade(row)
                for row in store.trades_with_horizon(JUDGE)
                if row["source"] == source and row["symbol"] in symbols
            ]
    # ArithmeticErrorは、数に直せない金額の文字列(decimal.InvalidOperation)
    except (sqlite3.Error, SchemaError, OSError, ValueError, TypeError, ArithmeticError) as error:
        raise PaperTradesError(f"{type(error).__name__}: {error}") from error


# {
#   "責務": {"_trade": "paperの取引の行1件を、仮想の取引にする"},
#   "引数": {"row": "取引の行(horizon_minつき)"},
#   "戻り値": {"trade": "取引"},
#   "エラー": {"ValueError": "値が不正"}
# }
def _trade(row: dict) -> led.Trade:
    version, horizon = row["version"], row["horizon_min"]
    key = None
    if horizon is not None and version and "|" not in version:
        key = f"{row['pred_ms']}|{row['symbol']}|{horizon}|{version}"
    return led.Trade(
        f"paper|{row['account']}|{version}|{row['pred_ms']}",
        "virtual",
        asset_of_source(row["source"]),
        row["symbol"],
        "buy" if row["direction"] > 0 else "sell",
        float(row["quantity"]),
        1.0,
        row["entry_ms"],
        row["exit_ms"],
        float(row["entry_price"]),
        float(row["exit_price"]),
        float(row["fee_yen"]),
        float(row["pnl_yen"]),
        row["reason"],
        key,
        None,
        PAPER_ACCOUNT_ID,
    )
