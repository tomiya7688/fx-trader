# {
#   "責務": {"diagnose_data": "診断(diagnose)のテスト用に、年をまたぐ合成の行(Frame)と1分足を作る"},
#   "補足": ["data/とネットワークは使いません。乱数の種を固定します"]
# }
import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict.diagnose import DiagnoseOptions
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.series import Series

DAY_MS = 86_400_000
# 2016-01-01 00:00 UTC
FIRST_YEAR = 2016
FIRST_MS = 1_451_606_400_000
NAMES = (
    "ret_5", "ret_15", "ret_60", "stoch", "rsi", "donchian", "day_low", "day_open",
    "round_gap", "atr_rate", "adx", "vol_ratio",
)  # fmt: skip

# 行が少ない合成データ用に、行数の下限を下げた設定
FAST = DiagnoseOptions(
    min_train_rows=3000,
    min_test_rows=300,
    min_ic_rows=100,
    min_trades=40,
    warmup_days=90,
    train_years=4,
)


# {
#   "責務": {"year_start_ms": "UTCの年の始まりのミリ秒を返す"},
#   "引数": {"year": "年"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def year_start_ms(year):
    return int(np.datetime64(f"{year}-01-01", "ms").astype("int64"))


# {
#   "責務": {"synthetic_frame": "年をまたぐ合成の行を作る。信号は引数で埋め込む"},
#   "処理": [
#     "特徴は標準正規(atr_rateは対数正規、adxは一様)。結果は標準偏差10bpの乱数",
#     "reversalで、反転の手法が当たる信号を足す。tokyo_onlyなら日本時間7時から15時だけ",
#     "hour_effectで、日本時間10時の結果に平均を足す"
#   ],
#   "引数": {
#     "seed": "乱数の種", "years": "年数", "per_year": "1年の行数", "horizon_min": "時間幅",
#     "reversal": "反転の強さ(bp)。0なら埋め込まない", "tokyo_only": "反転を東京の帯だけにする",
#     "hour_effect": "日本時間10時に足す平均(bp)", "cost": "費用(bp)"
#   },
#   "戻り値": {"frame": "Frame。結果の確定は予測の時刻+時間幅"}
# }
def synthetic_frame(
    seed=0, years=8, per_year=2400, horizon_min=240, reversal=0.0, tokyo_only=False,
    hour_effect=0.0, cost=0.8,
):  # fmt: skip
    rng = np.random.default_rng(seed)
    parts = []
    for number in range(years):
        start = year_start_ms(FIRST_YEAR + number)
        end = year_start_ms(FIRST_YEAR + number + 1)
        parts.append(start + (np.arange(per_year) * ((end - start) // per_year)).astype(np.int64))
    ts = np.concatenate(parts)
    size = len(ts)
    matrix = rng.standard_normal((size, len(NAMES)))
    matrix[:, NAMES.index("atr_rate")] = np.exp(rng.standard_normal(size) * 0.3)
    matrix[:, NAMES.index("adx")] = rng.uniform(10, 50, size)
    ret = rng.standard_normal(size) * 10.0
    hour = ((ts // 3_600_000 + 9) % 24).astype(int)
    if reversal:
        avg = (matrix[:, 1] + matrix[:, 2] + matrix[:, 3]) / 3
        gate = (hour >= 7) & (hour < 15) if tokyo_only else np.ones(size, dtype=bool)
        ret = ret - reversal * avg * gate
    if hour_effect:
        ret = ret + hour_effect * (hour == 10)
    avail = ts + horizon_min * MINUTE_MS
    return Frame.make(
        ts, NAMES, matrix, ret, np.full(size, cost), avail,
        horizon_min=horizon_min, step_min=60, spread_bp=np.full(size, 0.5),
    )  # fmt: skip


# {
#   "責務": {"walk": "欠けのない1分足の、合成のランダムウォークを作る"},
#   "引数": {"days": "日数", "seed": "乱数の種", "start": "開始のミリ秒", "step": "1分の動き"},
#   "戻り値": {"series": "中値の足。スプレッドは0.01"}
# }
def walk(days=12, seed=1, start=FIRST_MS, step=0.02):
    rng = np.random.default_rng(seed)
    size = days * 1440
    ts = start + np.arange(size, dtype=np.int64) * MINUTE_MS
    close = 100.0 + np.cumsum(rng.normal(0, step, size))
    open_ = np.concatenate([[100.0], close[:-1]])
    wiggle = np.abs(rng.normal(0, step / 2, size))
    high = np.maximum(open_, close) + wiggle
    low = np.minimum(open_, close) - wiggle
    return Series(ts, open_, high, low, close, np.full(size, 0.01))
