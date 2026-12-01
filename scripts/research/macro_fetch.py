# 指数・変動・金利・商品・暗号株・構成銘柄の日足を、1銘柄ずつ作業用SQLiteへ取る(取れた/取れなかったを記録)
# 使い方: PYTHONPATH=src nice -n 10 python macro_fetch.py 出力DB 記録JSON
import json
import sys
import time
from pathlib import Path

from fx_trader.sources.yahoo_daily import GAP_S, fetch_daily, have_symbols, save_daily
from fx_trader.macro_context.universe import ALL_SYMBOLS

db, log = Path(sys.argv[1]), Path(sys.argv[2])
have = have_symbols(db)
status = json.loads(log.read_text()) if log.exists() else {}
for sym in ALL_SYMBOLS:
    if have.get(sym, 0) > 200:
        status[sym] = {"ok": True, "n": have[sym]}
        continue
    rows = fetch_daily(sym)
    if rows:
        save_daily(db, sym, rows)
        status[sym] = {"ok": True, "n": len(rows), "first": rows[0][0], "last": rows[-1][0]}
    else:
        status[sym] = {"ok": False}
    print(sym, status[sym], flush=True)
    log.write_text(json.dumps(status, ensure_ascii=False, indent=1))
    time.sleep(GAP_S)
print("done", flush=True)
