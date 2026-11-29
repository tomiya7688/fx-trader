# {
#   "責務": {"runtime.types": "常駐の運転の対象、差し替える部品、設定の型を定義する"},
#   "補足": [
#     "時刻と価格の取得は、関数として差し替えます。本番は保存した気配と版、テストは合成の値です",
#     "時刻はUTCのエポックミリ秒です"
#   ]
# }
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from fx_trader.models import Quote
from fx_trader.modes.config import ModesConfig
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.models import Prediction
from fx_trader.trading.risk import RiskConfig
from fx_trader.trading.virtual import RateFn

# 取得元、銘柄、開始(含む)、終了(含まない)から、気配を古い順に返す関数
FetchQuotes = Callable[[str, str, int, int], Sequence[Quote]]


# {
#   "責務": {"Target": "予測して建てる対象1件(採用した版)を保持する"},
#   "フィールド": {
#     "symbol": "取引する銘柄", "source": "気配の取得元", "version": "採用した版の名前",
#     "horizon_min": "予想の時間幅(分)", "step_min": "予測の時刻の間隔(分)"
#   }
# }
@dataclass(frozen=True)
class Target:
    symbol: str
    source: str
    version: str
    horizon_min: int
    step_min: int


# {
#   "責務": {"Providers": "運転が外から受け取る部品を保持する。テストでは合成の値に差し替える"},
#   "フィールド": {
#     "fetch_quotes": "期間の気配を返す関数",
#     "predict": "(対象, 現在の時刻)から、最新の予測を返す関数。作れなければNone",
#     "spread_limit": "(対象, 時刻)から、同じ時間帯の過去のスプレッドの上位10%の境目を返す関数",
#     "atr": "(対象, 時刻)から、時間幅の足のATR(価格差)を返す関数。分からなければNone",
#     "rate": "(銘柄, 時刻)から、価格の通貨を円に直す値を返す関数"
#   }
# }
@dataclass(frozen=True)
class Providers:
    fetch_quotes: FetchQuotes
    predict: Callable[[Target, int], Prediction | None]
    spread_limit: Callable[[Target, int], float | None]
    atr: Callable[[Target, int], float | None]
    rate: RateFn


# {
#   "責務": {"RuntimeConfig": "運転の設定を保持する"},
#   "フィールド": {
#     "risk": "予算とリスクの設定", "modes": "運用モードの設定", "predict": "予測の設定",
#     "fx_holidays": "FXの休日(MM-DD)",
#     "mode_interval_ms": "運用モードの on_tick を呼ぶ間隔",
#     "resume_interval_ms": "再開の基準の達成状況を作り直す間隔",
#     "outcome_lookback_ms": "予測の結果に使う価格を、時間幅の終わりの前に探す長さ",
#     "outcome_giveup_ms": "時間幅の終わりから、結果を作れなければあきらめるまでの長さ",
#     "alert_interval_ms": "同じ原因の通知を繰り返さない間隔"
#   },
#   "エラー": {"ValueError": "間隔が1未満"}
# }
@dataclass(frozen=True)
class RuntimeConfig:
    risk: RiskConfig
    modes: ModesConfig
    predict: PredictConfig
    fx_holidays: tuple[str, ...]
    mode_interval_ms: int = 10_000
    resume_interval_ms: int = 60_000
    outcome_lookback_ms: int = 5 * 60_000
    outcome_giveup_ms: int = 6 * 3_600_000
    alert_interval_ms: int = 5 * 60_000

    # {
    #   "責務": {"__post_init__": "間隔が正かを確かめる"},
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "1未満の間隔"}
    # }
    def __post_init__(self) -> None:
        for name in (
            "mode_interval_ms",
            "resume_interval_ms",
            "outcome_lookback_ms",
            "outcome_giveup_ms",
            "alert_interval_ms",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} は1以上にします")
