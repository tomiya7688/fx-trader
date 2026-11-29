# {
#   "責務": {"records": "生成戦略の模擬の取引を、戦略名つきで ledger に追記し、読み戻す"},
#   "補足": [
#     "種類は strategy_trade です。通常の運用の trade とは別の種類なので、混ざりません",
#     "実口座には流しません。口座の型 ACCOUNTS には入れません",
#     "account_id は口座の識別子の形(ledger.records.valid_account_id)です。",
#     "過去データの模擬では戦略名と同じ(例: random)、",
#     "仮想運用の取引では口座の識別子(例: random-01)です",
#     "account_id のない古い行は、戦略名を口座の識別子として読みます",
#     "同じ鍵の記録は、後の行が前の行を訂正します"
#   ]
# }
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields

import numpy as np

from fx_trader.ledger import journal
from fx_trader.ledger.journal import LedgerWriteError
from fx_trader.ledger.records import Prediction as LedgerPrediction
from fx_trader.ledger.records import Trade as LedgerTrade
from fx_trader.ledger.records import valid_account_id
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Trade
from fx_trader.predict.series import Series
from fx_trader.storage import Store

# ledger の種類の名前
KIND = "strategy_trade"
# 場面の番号の上限(blendのSCENE_COUNT-1)。-1は場面が分からない取引
_MAX_SCENE = 15


# {
#   "責務": {"StrategyTrade": "生成戦略の模擬の取引1件を表す"},
#   "フィールド": {
#     "strategy": "戦略の名前", "run": "乱数売買の回の番号。他は0", "account_id": "口座の識別子",
#     "symbol": "銘柄", "source": "取得元", "horizon_min": "時間幅(分)",
#     "scene": "予測の時刻の場面の番号。分からなければ-1", "entry_ms": "約定した足の開始",
#     "exit_ms": "決済の時刻。結果が確定する時刻", "direction": "買いが1、売りが-1",
#     "entry_price": "費用を含む建値", "exit_price": "費用を含む決済の価格",
#     "pnl_rate": "費用を引いた損益の、建値に対する割合",
#     "move_stops": "向きを掛けた値動き(決済-建値)を、損切りの幅で割った値",
#     "reason": "決済の理由"
#   }
# }
@dataclass(frozen=True)
class StrategyTrade:
    strategy: str
    run: int
    account_id: str
    symbol: str
    source: str
    horizon_min: int
    scene: int
    entry_ms: int
    exit_ms: int
    direction: int
    entry_price: float
    exit_price: float
    pnl_rate: float
    move_stops: float
    reason: str

    # {
    #   "責務": {"__post_init__": "取引の値を検査する"},
    #   "処理": ["名前、向き、場面、時刻、数値を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ValueError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        if not (self.strategy and self.symbol and self.reason):
            raise ValueError("戦略、銘柄、理由が必要です")
        if not valid_account_id(self.account_id):
            raise ValueError(f"口座の識別子が不正です: {self.account_id!r}")
        if self.direction not in (1, -1):
            raise ValueError("向きは1か-1です")
        if not -1 <= self.scene <= _MAX_SCENE:
            raise ValueError("場面の番号が不正です")
        if self.exit_ms < self.entry_ms or self.horizon_min <= 0:
            raise ValueError("時刻か時間幅が不正です")
        for value in (self.entry_price, self.exit_price, self.pnl_rate, self.move_stops):
            if not math.isfinite(value):
                raise ValueError("数値が不正です")
        if self.entry_price <= 0:
            raise ValueError("価格が不正です")

    # {
    #   "責務": {"key": "同じ取引を表す鍵を返す"},
    #   "処理": ["戦略、回、銘柄、時間幅、約定の時刻をつなげる"],
    #   "引数": {},
    #   "戻り値": {"key": "鍵"}
    # }
    @property
    def key(self) -> str:
        return f"{self.strategy}|{self.run}|{self.symbol}|{self.horizon_min}|{self.entry_ms}"


# {
#   "責務": {"make_trades": "simulateの取引を、場面と値動きを付けた記録にする"},
#   "処理": [
#     "予測の時刻(約定の足の開始の1分前)の場面を、場面の表から探す。なければ-1",
#     "合図の足の損切りの幅で、値動きを割る"
#   ],
#   "引数": {
#     "trades": "simulateの取引", "series": "1分足", "stop": "足の位置ごとの損切りの幅",
#     "strategy": "戦略の名前", "run": "回の番号", "symbol": "銘柄", "source": "取得元",
#     "horizon_min": "時間幅", "scene_ts": "場面の表の予測の時刻(昇順)",
#     "scene_codes": "場面の番号", "account_id": "口座の識別子。なければ戦略名"
#   },
#   "戻り値": {"records": "取引と同じ順の記録"}
# }
def make_trades(
    trades: Sequence[Trade],
    series: Series,
    stop: np.ndarray,
    *,
    strategy: str,
    run: int,
    symbol: str,
    source: str,
    horizon_min: int,
    scene_ts: np.ndarray,
    scene_codes: np.ndarray,
    account_id: str | None = None,
) -> list[StrategyTrade]:
    records = []
    for trade in trades:
        predicted = trade.entry_ms - MINUTE_MS
        at = int(np.searchsorted(scene_ts, predicted))
        found = at < len(scene_ts) and int(scene_ts[at]) == predicted
        scene = int(scene_codes[at]) if found else -1
        # 約定の足の開始は、合図の足の開始の2分後
        position = int(np.searchsorted(series.ts_ms, trade.entry_ms - 2 * MINUTE_MS))
        width = float(stop[position])
        move = trade.direction * (trade.exit_price - trade.entry_price) / width
        records.append(
            StrategyTrade(
                strategy,
                run,
                account_id or strategy,
                symbol,
                source,
                horizon_min,
                scene,
                trade.entry_ms,
                trade.exit_ms,
                trade.direction,
                trade.entry_price,
                trade.exit_price,
                trade.pnl_rate,
                float(move),
                trade.reason,
            )
        )
    return records


# {
#   "責務": {"save_trades": "生成戦略の取引を ledger に追記する"},
#   "引数": {"store": "保存先", "records": "StrategyTradeの一覧"},
#   "戻り値": {"count": "追記した件数"},
#   "エラー": {"LedgerWriteError": "保存できない。何も保存しない"}
# }
def save_trades(store: Store, records: Sequence[StrategyTrade]) -> int:
    rows = [(KIND, record.key, asdict(record)) for record in records]
    try:
        store.append_ledger(rows)
    except (sqlite3.Error, TypeError, ValueError) as error:
        raise LedgerWriteError(f"生成戦略の取引を保存できません: {error}") from error
    return len(rows)


# {
#   "責務": {"load_trades": "保存した生成戦略の取引を、追記した順に読む"},
#   "処理": [
#     "同じ鍵は後の行だけにする",
#     "account_id がない、または識別子の形でない古い行は、戦略名を口座の識別子にする",
#     "戦略か口座を指定すれば、その戦略か口座だけ返す"
#   ],
#   "引数": {"store": "保存先", "strategy": "戦略の名前かNone", "account_id": "口座の識別子かNone"},
#   "戻り値": {"records": "取引の一覧。読めない行は飛ばす"}
# }
def load_trades(
    store: Store, strategy: str | None = None, account_id: str | None = None
) -> list[StrategyTrade]:
    latest: dict[str, tuple[int, dict]] = {}
    for row_id, key, _, body in store.ledger_rows(KIND):
        latest[key] = (row_id, body)
    names = [field.name for field in fields(StrategyTrade)]
    records = []
    for _, body in sorted(latest.values(), key=lambda item: item[0]):
        values = {name: body.get(name) for name in names}
        if not valid_account_id(values["account_id"]):
            values["account_id"] = values["strategy"]
        try:
            record = StrategyTrade(**values)
        except TypeError, ValueError:
            continue
        if (strategy is None or record.strategy == strategy) and (
            account_id is None or record.account_id == account_id
        ):
            records.append(record)
    return records


# {
#   "責務": {"trades_from_ledger": "仮想口座の取引の記録を、場面を付けた StrategyTrade にする"},
#   "処理": [
#     "仮想口座の取引だけを読む(実口座は読まない)",
#     "取引の予測の鍵で予測を探し、版を戦略名、予測の時刻の場面を場面にする",
#     "損益の割合は 損益 ÷ (建値 × 数量)。値動きの欄は損切りの幅が分からないので0",
#     "予測が見つからない取引と、変換できない取引は飛ばす。保存先は変えない"
#   ],
#   "引数": {
#     "store": "記録の保存先", "source": "取得元(記録の取引は取得元を持たない)",
#     "scene_ts": "場面の表の予測の時刻(昇順)", "scene_codes": "場面の番号",
#     "account_ids": "対象の口座の識別子。Noneは全部", "symbol": "銘柄。Noneは全部"
#   },
#   "戻り値": {"records": "取引の一覧。記録した順"}
# }
def trades_from_ledger(
    store: Store,
    *,
    source: str,
    scene_ts: np.ndarray,
    scene_codes: np.ndarray,
    account_ids: Sequence[str] | None = None,
    symbol: str | None = None,
) -> list[StrategyTrade]:
    predictions = {item.key: item for item in journal.load(store, LedgerPrediction)}
    records = []
    for trade in journal.load(store, LedgerTrade):
        made = predictions.get(trade.prediction_key or "")
        if (
            made is None
            or trade.account != "virtual"
            or (account_ids is not None and trade.account_id not in account_ids)
            or (symbol is not None and trade.symbol != symbol)
        ):
            continue
        at = int(np.searchsorted(scene_ts, made.ts_ms))
        found = at < len(scene_ts) and int(scene_ts[at]) == made.ts_ms
        try:
            records.append(
                StrategyTrade(
                    made.version,
                    0,
                    trade.account_id,
                    trade.symbol,
                    source,
                    made.horizon_min,
                    int(scene_codes[at]) if found else -1,
                    trade.entry_ms,
                    trade.exit_ms,
                    1 if trade.side == "buy" else -1,
                    trade.entry_price,
                    trade.exit_price,
                    trade.pnl / (trade.entry_price * trade.qty),
                    0.0,
                    trade.exit_reason,
                )
            )
        except ValueError:
            continue
    return records
