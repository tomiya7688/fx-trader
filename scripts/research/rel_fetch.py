# ruff: noqa: E501
# {
#   "責務": {"rel_fetch": "関係の洗い出しの測定に使う、公開の1時間足(Binance現物、Hyperliquidのxyz商品)を data/relcat/ へ取る。既存の銘柄はとばす"},
#   "補足": ["使い方: PYTHONPATH=src python3 scripts/research/rel_fetch.py", "UAは fx-trader-research。1銘柄ずつ順に取る"]
# }
from pathlib import Path

from fx_trader.sources.public_candles import (
    fetch_binance,
    fetch_hyperliquid,
    load_candles,
    save_candles,
)

OUT = Path("data/relcat")
START = 1_577_836_800_000  # 2020-01-01
END = 1_795_900_000_000
BINANCE = [
    "PAXGUSDT",
    "XAUTUSDT",
    "USDCUSDT",
    "FDUSDUSDT",
    "DAIUSDT",
    "WBTCBTC",
    "BTCUSDT",
    "ETHUSDT",
    "BTCJPY",
    "ETHBTC",
    "BNBETH",
    "BTCFDUSD",
    "EURUSDT",
]
HL = [
    "xyz:GOLD",
    "xyz:SILVER",
    "xyz:JP225",
    "xyz:CL",
    "xyz:SP500",
    "xyz:XYZ100",
    "xyz:NVDA",
    "xyz:TSM",
    "xyz:SOFTBANK",
    "xyz:JPY",
]


# {
#   "責務": {"main": "対象を順に取り、CSVへ保存する"},
#   "戻り値": {"code": "0"}, "副作用": ["通信", "CSVを書く"]
# }
def main() -> int:
    for s in BINANCE:
        p = OUT / f"bn_{s}_1h.csv"
        if load_candles(p):
            continue
        c = fetch_binance(s, "1h", START, END)
        save_candles(c, p)
        print("binance", s, len(c), flush=True)
    for s in HL:
        p = OUT / f"hl_{s.replace(':', '_')}_1h.csv"
        if load_candles(p):
            continue
        c = fetch_hyperliquid(s, "1h", START, END)
        save_candles(c, p)
        print("hl", s, len(c), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
