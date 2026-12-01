# {
#   "責務": {"paper.modes": "仮想取引(paper)を運用モード(ModeManager)に接続し、停止ルールの効果を成績に入れる"},
#   "補足": [
#     "停止ルール(G1からG8、S1からS3)は、評価モードの間、判定の口座(judge)の新規を建てない形で、結果に入ります",
#     "研究の口座(research)は止めず、仮想の取引として、停止からの再開の判定(Wilson下限)に使います",
#     "取引日の終わりに、仮想の取引から日の損益を作って ModeManager.on_day_end を呼びます",
#     "予測の結果の組(pairs)は作らないので、正解率のルール(G6、S1、S3)は働きません。日の損益のルールが働きます",
#     "G3は日勝率のWilson上限(modes.rules.global_pnl_day_end)、再開もWilson下限を条件にします"
#   ]
# }
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from fx_trader.ledger.records import Trade
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.market_days import market_open_days
from fx_trader.modes.promotion import ModeData
from fx_trader.paper.account import JUDGE, RESEARCH
from fx_trader.paper.store import PaperStore
from fx_trader.storage import Store

# 仮想取引のモードの記録に使う口座の識別子
PAPER_ACCOUNT_ID = "paper"
# 暗号資産の取得元(それ以外はFX)
_CRYPTO_SOURCES = ("gmo_crypto", "bitflyer")
_MS_PER_DAY = 86_400_000
# 取引日の区切り(日本時間7時)のずれ。predict.sessions.trading_day と同じ(取引日=(時刻+2時間)÷1日)
_DAY_SHIFT_MS = 2 * 3_600_000
# 停止ルールの判定に読む、過去の取引日の数
_LOOKBACK_DAYS = 400


# {
#   "責務": {"PaperModes": "仮想取引の運用モードの管理と、取引日の終わりの判定を持つ"},
#   "フィールド": {
#     "manager": "運用モードの管理(口座の識別子はpaper)", "paper": "仮想取引の記録",
#     "account": "停止ルールで止める口座の名前(判定の口座。実際の口座に当たる)", "sources": "銘柄から取得元への対応",
#     "fx_holidays": "FXの休日", "last_day": "最後に判定した取引日"
#   }
# }
@dataclass
class PaperModes:
    manager: ModeManager
    paper: PaperStore
    account: str
    sources: dict[str, str]
    fx_holidays: Sequence[str]
    last_day: int | None = None

    # {
    #   "責務": {"open": "モードの記録を開き、新しい記録なら全体と全銘柄を実践にして始める"},
    #   "処理": ["paper専用の記録(ledger)を開く", "復元した状態が全部評価の初期状態なら、実践にする"],
    #   "引数": {
    #     "path": "モードの記録のSQLite", "config": "運用モードの設定", "paper": "仮想取引の記録",
    #     "symbols": "対象の(取得元, 銘柄)", "fx_holidays": "FXの休日", "now_ms": "今の時刻",
    #     "account": "判定に使う仮想口座の名前"
    #   },
    #   "戻り値": {"modes": "PaperModes"},
    #   "副作用": {"ファイル": "モードの記録を作る・追記する"}
    # }
    @classmethod
    def open(
        cls,
        path: Path,
        config: ModesConfig,
        paper: PaperStore,
        symbols: Sequence[tuple[str, str]],
        fx_holidays: Sequence[str],
        now_ms: int,
        account: str = JUDGE,
    ) -> PaperModes:
        names = [symbol for _, symbol in symbols]
        manager = ModeManager.open(Store(path), config, names, PAPER_ACCOUNT_ID)
        manager.start_practice(now_ms)
        sources = {symbol: source for source, symbol in symbols}
        return cls(manager, paper, account, sources, tuple(fx_holidays))

    # {
    #   "責務": {"may_enter": "この銘柄で、新規を建ててよいかを返す"},
    #   "処理": ["全体と銘柄の両方が実践の時だけ真にする(評価と緊急停止は建てない)"],
    #   "引数": {"symbol": "銘柄"},
    #   "戻り値": {"ok": "建ててよいならTrue"}
    # }
    def may_enter(self, symbol: str) -> bool:
        return self.manager.state.can_trade_real(symbol)

    # {
    #   "責務": {"on_day_end": "締めた取引日までの仮想の取引で、停止ルールを判定する"},
    #   "処理": [
    #     "判定の口座の取引は『実際』、研究の口座の取引は『仮想』として、ledgerのTradeにする",
    #     "(停止ルールは実際の口座を止め、仮想の取引で再開を判定するので、研究の口座は止めずに続ける)",
    #     "ModeManager.on_day_end を、次の取引日の始まり(日本時間7時)の時刻で呼ぶ"
    #   ],
    #   "引数": {"day": "締めた取引日"},
    #   "戻り値": {"changes": "保存したモードの変更"}
    # }
    def on_day_end(self, day: int) -> list:
        first = day - _LOOKBACK_DAYS
        trades = [
            self._trade(row, "real") for row in self.paper.trades_between(self.account, first, day)
        ]
        trades += [
            self._trade(row, "virtual")
            for row in self.paper.trades_between(RESEARCH, first, day)
        ]
        data = ModeData(trades, [], market_open_days(self.sources, self.fx_holidays))
        # 次の取引日の始まり(日本時間7時)の時刻。day_ofがday+1になる最初の時刻
        now_ms = (day + 1) * _MS_PER_DAY - _DAY_SHIFT_MS
        self.last_day = day
        return self.manager.on_day_end(now_ms, data)

    # {
    #   "責務": {"_trade": "仮想取引の行を、停止ルールが読む取引にする"},
    #   "引数": {"row": "paperの取引の行", "account": "realかvirtual(停止ルールが読む口座の区別)"},
    #   "戻り値": {"trade": "Trade"}
    # }
    def _trade(self, row: dict, account: str) -> Trade:
        crypto = row["source"] in _CRYPTO_SOURCES
        buy = row["direction"] > 0
        pnl = float(Decimal(row["pnl_yen"]))
        return Trade(
            f"{account}-{row['version']}-{row['pred_ms']}",
            account,
            "crypto" if crypto else "fx",
            row["symbol"],
            "buy" if buy else "sell",
            max(float(Decimal(row["quantity"])), 1e-9),
            1.0,
            int(row["entry_ms"]),
            max(int(row["exit_ms"]), int(row["entry_ms"])),
            max(float(Decimal(row["entry_price"])), 1e-12),
            float(Decimal(row["exit_price"])),
            float(Decimal(row["fee_yen"])),
            pnl,
            str(row["reason"]) or "exit",
            None,
            None,
            PAPER_ACCOUNT_ID,
        )


