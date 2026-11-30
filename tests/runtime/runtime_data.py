# {
#   "責務": {"runtime_data": "運転のテストで使う、固定の時刻と合成の価格、差し替える部品を作る"},
#   "補足": [
#     "時刻の起点は取引日D0の日本時間7時(火曜)です。価格は分ごとの決まった式で作ります",
#     "テストはdataとネットワークを使いません"
#   ]
# }
from decimal import Decimal
from pathlib import Path

from fx_trader.models import MINUTE_MS, Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.models import Prediction
from fx_trader.predict.sessions import trading_day
from fx_trader.runtime.runtime import Providers, RuntimeConfig, Target
from fx_trader.trading.risk import RiskConfig
from fx_trader.trading.virtual import jpy_only

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
# 2026-12-01(火)の取引日の番号。その日の日本時間7時が起点
D0 = int(trading_day(1_796_000_000_000))
START = D0 * DAY_MS - 2 * HOUR_MS
SYMBOL = "USD_JPY"
SOURCE = "gmo_fx"
BASE = 150.0
SPREAD = 0.003
PREDICT_CONFIG = Path(__file__).parent.parent.parent / "config" / "predict.toml"


# {
#   "責務": {"target": "15分の時間幅、15分おきの予測の対象を作る"},
#   "引数": {"symbol": "銘柄", "horizon": "時間幅(分)", "step": "予測の間隔(分)"},
#   "戻り値": {"target": "対象"}
# }
def target(symbol: str = SYMBOL, horizon: int = 15, step: int = 15) -> Target:
    return Target(symbol, SOURCE, f"v-{symbol}-{horizon}", horizon, step)


# {
#   "責務": {"Market": "分ごとの中値が式で決まる、合成の価格の取得元"},
#   "フィールド": {
#     "slope": "1分あたりの中値の変化", "interval_ms": "気配の間隔", "calls": "取得の回数",
#     "fail": "Trueなら取得が失敗する"
#   }
# }
class Market:
    # {
    #   "責務": {"__init__": "傾きと間隔を持つ"},
    #   "引数": {"slope": "1分あたりの変化", "interval_ms": "気配の間隔(ミリ秒)"},
    #   "戻り値": []
    # }
    def __init__(self, slope: float = 0.01, interval_ms: int = MINUTE_MS) -> None:
        self.slope = slope
        self.interval_ms = interval_ms
        self.calls = 0
        self.fail = False

    # {
    #   "責務": {"mid": "時刻の中値を返す"},
    #   "引数": {"ts_ms": "時刻"},
    #   "戻り値": {"mid": "中値"}
    # }
    def mid(self, ts_ms: int) -> float:
        return round(BASE + self.slope * (ts_ms - START) / MINUTE_MS, 4)

    # {
    #   "責務": {"fetch": "期間内の気配を、間隔の倍数の時刻で返す"},
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終了(含まない)"
    #   },
    #   "戻り値": {"quotes": "気配の一覧"},
    #   "エラー": {"OSError": "failがTrue"}
    # }
    def fetch(self, source: str, symbol: str, start_ms: int, end_ms: int) -> list[Quote]:
        self.calls += 1
        if self.fail:
            raise OSError("取得できません")
        first = -(-start_ms // self.interval_ms) * self.interval_ms
        quotes = []
        for ts in range(first, end_ms, self.interval_ms):
            mid = self.mid(ts)
            bid, ask = mid - SPREAD / 2, mid + SPREAD / 2
            quotes.append(Quote(source, symbol, ts, Decimal(f"{bid:.4f}"), Decimal(f"{ask:.4f}")))
        return quotes


# {
#   "責務": {"predictor": "予測の時刻の間隔に切り下げた時刻で、決まった予測を返す関数を作る"},
#   "引数": {
#     "direction": "向き", "expected": "予想の変化", "confidence": "自信", "weight": "建玉の重み"
#   },
#   "戻り値": {"predict": "(対象, 現在の時刻)から予測を返す関数"}
# }
def predictor(
    direction: int = 1, expected: float = 0.15, confidence: float = 0.7, weight: float = 1.0
):
    def predict(item: Target, now_ms: int) -> Prediction:
        step_ms = item.step_min * MINUTE_MS
        ts = now_ms // step_ms * step_ms
        return Prediction(
            ts,
            direction,
            confidence,
            direction * abs(expected),
            -abs(expected) / 2,
            abs(expected) * 1.5,
            0.6,
            decision="direction_size",
            cost=0.012,
            entry=direction,
            weight=weight,
        )

    return predict


# {
#   "責務": {"providers": "合成の価格と決まった予測で、差し替える部品を作る"},
#   "引数": {
#     "market": "価格", "predict": "予測の関数", "spread_limit": "スプレッドの境目", "atr": "ATR"
#   },
#   "戻り値": {"providers": "部品"}
# }
def providers(market: Market, predict=None, spread_limit: float | None = 0.01, atr: float = 0.05):
    return Providers(
        fetch_quotes=market.fetch,
        predict=predict or predictor(),
        spread_limit=lambda item, ts_ms: spread_limit,
        atr=lambda item, ts_ms: atr,
        rate=jpy_only,
    )


# {
#   "責務": {"config": "テスト用の設定を作る。モードの設定は指定した項目だけ上書きする"},
#   "引数": {"modes": "運用モードの設定の上書き"},
#   "戻り値": {"config": "設定"}
# }
def config(**modes) -> RuntimeConfig:
    predict = load_predict_config(PREDICT_CONFIG)
    risk = RiskConfig.from_predict(predict)
    return RuntimeConfig(
        risk=risk,
        modes=ModesConfig.from_risk(risk, **modes),
        predict=predict,
        fx_holidays=("01-01", "12-25"),
    )


# {
#   "責務": {"run": "始めから終わりまで、指定の間隔で時刻を進めて処理を呼ぶ"},
#   "引数": {
#     "runtime": "運転", "start_ms": "最初の時刻", "end_ms": "最後の時刻(含む)", "step_ms": "間隔"
#   },
#   "戻り値": {"last": "最後に処理した時刻"}
# }
def run(runtime, start_ms: int, end_ms: int, step_ms: int = MINUTE_MS) -> int:
    ts = start_ms
    while ts <= end_ms:
        runtime.tick(ts)
        ts += step_ms
    return ts - step_ms
