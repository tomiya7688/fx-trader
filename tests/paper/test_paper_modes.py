# 仮想取引(paper)と運用モードの接続のテスト: 停止ルールで評価になり、新規を建てなくなる
from decimal import Decimal

from fx_trader.modes.config import ModesConfig
from fx_trader.modes.rules import day_of
from fx_trader.paper.modes import PaperModes

DAY_MS = 86_400_000
D0 = day_of(1_796_000_000_000)


class FakePaper:
    def __init__(self, rows):
        self.rows = rows

    def trades_between(self, account, first_day, last_day):
        return [
            r
            for r in self.rows
            if r["account"] == account and first_day <= r["exit_day"] <= last_day
        ]


def _row(day, pnl, n=0):
    exit_ms = day * DAY_MS - 2 * 3_600_000 + 3 * 3_600_000
    return {
        "account": "judge", "version": "v", "pred_ms": exit_ms - 1000 + n,
        "source": "gmo_fx", "symbol": "USD_JPY",
        "direction": 1, "quantity": "1000", "entry_ms": exit_ms - 1000, "exit_ms": exit_ms,
        "entry_price": "150.0", "exit_price": "150.1", "fee_yen": "0", "pnl_yen": str(Decimal(pnl)),
        "reason": "exit", "exit_day": day,
    }  # fmt: skip


def _modes(tmp_path, rows):
    manager_path = tmp_path / "m.sqlite3"
    modes = PaperModes.open(
        manager_path, ModesConfig(), FakePaper(rows), [("gmo_fx", "USD_JPY")], (), D0 * DAY_MS
    )
    return modes


def test_paper_starts_in_practice_and_stop_rule_blocks_new_entries(tmp_path):
    # 10取引日のうち勝ちは3日(日勝率のWilson上限が0.6未満)でG3に該当する
    rows = [_row(D0 + i, 100 if i < 3 else -100) for i in range(10)]
    modes = _modes(tmp_path, rows)
    assert modes.may_enter("USD_JPY")
    changes = modes.on_day_end(D0 + 9)
    assert changes, "停止ルールで評価になる"
    assert not modes.may_enter("USD_JPY")


def test_paper_keeps_trading_when_win_rate_is_fine(tmp_path):
    rows = [_row(D0 + i, 100 if i < 8 else -100) for i in range(10)]
    modes = _modes(tmp_path, rows)
    modes.on_day_end(D0 + 9)
    assert modes.may_enter("USD_JPY")
