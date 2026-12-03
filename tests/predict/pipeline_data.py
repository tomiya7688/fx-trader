# {
#   "責務": {"pipeline_data": "学習から最終確認までのテストに使う、合成の価格と小さな設定を作る"}
# }
import sqlite3
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS, Bar, Quote, to_ms
from fx_trader.predict.config import load_predict_config
from fx_trader.storage import Store

REAL_CONFIG = Path(__file__).resolve().parents[2] / "config" / "predict.toml"
DAY_MS = 86_400_000
# 水曜日の0時(UTC)。最終確認の期間は、FXの市場が開いている火曜から木曜になる
START_MS = to_ms(datetime(2026, 3, 4, tzinfo=UTC))
DAYS = 8
HOLDOUT_DAYS = 2
MINUTES = DAYS * 1440
END_MS = START_MS + MINUTES * MINUTE_MS
# 最後の足の開始から最終確認の日数を引いた境目
HOLDOUT_MS = END_MS - MINUTE_MS - HOLDOUT_DAYS * DAY_MS
# FXの合成の足の、買値と売値の差
FX_SPREAD = 0.02
# 取得元の違う価格の差
SOURCE_SHIFT = 0.003


# {
#   "責務": {"delete_rows": "条件に合う行を消して、欠けを作る"},
#   "処理": ["指定の表の行を消し、消えたことを確かめる"],
#   "引数": {
#     "db": "保存先のファイル", "table": "表の名前", "where": "条件のSQL",
#     "values": "条件の値"
#   },
#   "戻り値": [],
#   "副作用": {"データベース": "行を消す"}
# }
def delete_rows(db, table, where, values=()):
    connection = sqlite3.connect(db)
    try:
        with connection:
            deleted = connection.execute(f"DELETE FROM {table} WHERE {where}", values).rowcount
        assert deleted > 0
    finally:
        connection.close()


# {
#   "責務": {"small_config": "短い期間で分割できる予測の設定を作る"},
#   "処理": ["実際の設定を読み、日数を小さくする", "8日の足では作れないので、特徴の群を空にする"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"config": "テスト用の設定"}
# }
def small_config(**changes):
    values = {
        "train_days": 2,
        "calibrate_days": 1,
        "test_days": 1,
        "holdout_days": HOLDOUT_DAYS,
        # 合成の価格は6日分で、長い期間の特徴に足りない。群は個別のテストで指定する
        "feature_groups": (),
        # 既存のテストは銘柄ごとの学習を前提にする。まとめて学ぶ経路は個別のテストで指定する
        "pool_symbols": False,
    }
    return replace(load_predict_config(REAL_CONFIG), **(values | changes))


# {
#   "責務": {"mid_prices": "周期のある予測しやすい中値の列を作る"},
#   "処理": ["4時間の周期の波に、種から作る小さな揺れを足す"],
#   "引数": {"seed": "乱数の種", "base": "中心の価格", "flat": "Trueなら値を動かさない"},
#   "戻り値": {"mid": "分ごとの中値"}
# }
def mid_prices(seed, base=150.0, flat=False):
    if flat:
        return np.full(MINUTES, base)
    minutes = np.arange(MINUTES)
    wave = 0.5 * np.sin(2 * np.pi * minutes / 240 + seed)
    noise = np.random.default_rng(seed).normal(0.0, 0.01, MINUTES)
    return base + wave + noise


# {
#   "責務": {"price_bars": "中値の列から、指定の種類の足を作る"},
#   "処理": [
#     "分と価格の種類ごとに、4つの価格が同じBarを作る",
#     "指定の時刻以後の足は、価格と買値と売値の差を大きく変える"
#   ],
#   "引数": {
#     "source": "取得元", "symbol": "銘柄", "mid": "分ごとの中値",
#     "shifts": "価格の種類と、中値からの差の対応",
#     "alter_from_ms": "この時刻以後に始まる足を書き換える。Noneは書き換えない"
#   },
#   "戻り値": {"bars": "足の一覧"}
# }
def price_bars(source, symbol, mid, shifts, alter_from_ms=None):
    bars = []
    for minute, value in enumerate(mid.tolist()):
        start = START_MS + minute * MINUTE_MS
        altered = alter_from_ms is not None and start >= alter_from_ms
        for price_type, shift in shifts.items():
            moved = value * (1.3 + 0.01 * (minute % 7)) + 5 * shift if altered else value + shift
            price = Decimal(f"{moved:.5f}")
            bars.append(
                Bar(source, symbol, start, price_type, price, price, price, price, "broker")
            )
    return bars


# {
#   "責務": {"make_fx_db": "学習用のfxcmと、入力用のgmo_fxのFXの足を持つ保存先を作る"},
#   "処理": ["2銘柄の買値と売値の足を、2つの取得元に保存する"],
#   "引数": {
#     "path": "SQLiteの場所", "alter_from_ms": "この時刻以後の価格を書き換える。Noneはそのまま",
#     "flat": "Trueなら学習の対象の値を動かさない", "spread": "買値と売値の差"
#   },
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先を作る"}
# }
def make_fx_db(path, alter_from_ms=None, flat=False, spread=FX_SPREAD):
    half = spread / 2
    with Store(path) as store:
        for seed, symbol in ((1, "USD_JPY"), (2, "EUR_JPY")):
            mid = mid_prices(seed, flat=flat and symbol == "USD_JPY")
            for source, shift in (("fxcm", 0.0), ("gmo_fx", SOURCE_SHIFT)):
                shifts = {"bid": shift - half, "ask": shift + half}
                store.upsert_bars(price_bars(source, symbol, mid, shifts, alter_from_ms))


# {
#   "責務": {"make_crypto_db": "gmo_cryptoの約定と気配の足と気配、bitFlyerの約定の足と気配を作る"},
#   "処理": [
#     "2銘柄の約定の足を2つの取得元に保存する",
#     "gmo_cryptoのBTCには、買値と売値の足も保存する",
#     "全部の時間帯の気配を、取得元ごとの差で保存する"
#   ],
#   "引数": {"path": "SQLiteの場所"},
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先を作る"}
# }
def make_crypto_db(path):
    with Store(path) as store:
        for seed, symbol, product in ((3, "BTC", "BTC_JPY"), (4, "ETH", "ETH_JPY")):
            mid = mid_prices(seed)
            store.upsert_bars(price_bars("gmo_crypto", symbol, mid, {"trade": 0.0}))
            store.upsert_bars(price_bars("bitflyer", product, mid, {"trade": 0.0}))
            if symbol == "BTC":
                shifts = {"bid": -0.03, "ask": 0.03}
                store.upsert_bars(price_bars("gmo_crypto", symbol, mid, shifts))
            for source, name, spread in (
                ("gmo_crypto", symbol, "0.02"),
                ("bitflyer", product, "0.04"),
            ):
                bid = Decimal("150")
                store.insert_quotes(
                    [
                        Quote(source, name, START_MS + hour * 3_600_000, bid, bid + Decimal(spread))
                        for hour in range(24)
                    ]
                )
