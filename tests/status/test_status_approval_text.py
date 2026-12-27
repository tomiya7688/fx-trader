# {
#   "責務": {"test_status_approval_text": "承認の三段階の表示と基準の日本語を検査する"},
#   "補足": ["偽の記録と一時フォルダだけを使い、実際の業者や設定ファイルには触れない"]
# }
from status_data import sample_snapshot

from fx_trader.ledger.records import SCOPE_ALL, ModeChange
from fx_trader.modes.promotion import CHECKS, STRICT_CHECKS
from fx_trader.modes.state import make_reason, restore
from fx_trader.modes.status import (
    CHECK_TEXT,
    ORDER_NOTE,
    describe,
    row_approval_text,
    standing_text,
)
from fx_trader.status.snapshot import ResumeProgress, snapshot_from_dict, snapshot_to_dict

SYMBOL = "USD_JPY"


# {
#   "責務": {"test_every_check_has_a_short_japanese_text": "全部の判定の名前に日本語の文がある"},
#   "処理": ["CHECKSとSTRICT_CHECKSの全キーを、CHECK_TEXTが覆うことを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_every_check_has_a_short_japanese_text():
    for name in (*CHECKS, *STRICT_CHECKS):
        assert CHECK_TEXT[name], name
        assert len(CHECK_TEXT[name]) <= 40, name


# {
#   "責務": {"test_unapproved_is_stated_as_unapproved": "承認していない対象は未承認と出す"},
#   "処理": ["承認なしで、取引の対象でも未承認の文になることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_unapproved_is_stated_as_unapproved():
    assert standing_text(False, trading=False, reasons=["件数が足りません"]) == "未承認"
    assert standing_text(False, trading=True) == "未承認"


# {
#   "責務": {"test_approved_waiting_names_the_unmet_criteria": "基準待ちと未達の基準を出す"},
#   "処理": ["承認済みで対象外の時、基準待ちの文と未達の基準の文を含むことを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_approved_waiting_names_the_unmet_criteria():
    text = standing_text(True, trading=False, reasons=[CHECK_TEXT["trades"]])
    assert text.startswith("承認済み・基準待ち(取引しない)")
    assert CHECK_TEXT["trades"] in text
    assert "取引の対象" not in text


# {
#   "責務": {"test_trading_target_states_orders_are_not_sent": "取引の対象でも注文が出ないと書く"},
#   "処理": ["取引の対象の文に、注文が出ない理由の文を含むことを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_trading_target_states_orders_are_not_sent():
    text = standing_text(True, trading=True)
    assert text.startswith("承認済み・取引の対象")
    assert ORDER_NOTE in text
    assert "設定" in ORDER_NOTE and "未接続" in ORDER_NOTE


# {
#   "責務": {"test_revoke_stages_keep_their_text": "取り消しの段階は今までの文のまま出す"},
#   "処理": ["取り消し中と取消済みの文が変わらないことを確かめる", "承認の状態が無い時は未承認"],
#   "引数": [],
#   "戻り値": []
# }
def test_revoke_stages_keep_their_text():
    assert row_approval_text("requested", trading=False) == "承認の取消中"
    assert row_approval_text("done", trading=False) == "取消済み"
    assert row_approval_text(None, trading=False) == "未承認"
    assert row_approval_text("valid", trading=True).startswith("承認済み・取引の対象")


# {
#   "責務": {"test_old_snapshot_without_unmet_still_loads": "基準の欄が無い古い保存内容を読める"},
#   "処理": ["unmetは保存して同じ値に戻し、欄の無い内容は空の基準として読む"],
#   "引数": [],
#   "戻り値": []
# }
def test_old_snapshot_without_unmet_still_loads():
    snapshot = sample_snapshot()
    symbol = snapshot.symbols[0]
    changed = snapshot.__class__(
        virtual=snapshot.virtual,
        real=snapshot.real,
        symbols=(
            symbol.__class__(
                symbol.symbol,
                symbol.price,
                symbol.price_ms,
                ResumeProgress(1, 10, 2, 40, unmet=("trades", "c2_span")),
            ),
        ),
        alerts=snapshot.alerts,
        last_quote_ms=snapshot.last_quote_ms,
        needs_review=snapshot.needs_review,
        evaluation_running=snapshot.evaluation_running,
        accounts=snapshot.accounts,
    )
    loaded = snapshot_from_dict(snapshot_to_dict(changed))
    assert loaded.symbols[0].resume.unmet == ("trades", "c2_span")
    body = snapshot_to_dict(changed)
    del body["symbols"][0]["resume"]["unmet"]
    assert snapshot_from_dict(body).symbols[0].resume.unmet == ()


# {
#   "責務": {"test_describe_shows_three_states_from_records": "記録から承認と取引の文を出す"},
#   "処理": [
#     "全体は評価のまま銘柄だけ承認すると、銘柄は基準待ちになることを確かめる",
#     "全体と銘柄を承認して実践にすると、取引の対象の文になることを確かめる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_describe_shows_three_states_from_records():
    waiting = restore(
        [
            ModeChange(1, SCOPE_ALL, "evaluation", make_reason("permit")),
            ModeChange(2, SYMBOL, "evaluation", make_reason("permit")),
        ]
    )
    lines = "\n".join(describe(waiting))
    assert f"{SYMBOL}: 評価 / 承認済み・基準待ち(取引しない)" in lines

    trading = restore(
        [
            ModeChange(1, SCOPE_ALL, "practice", make_reason("approve")),
            ModeChange(2, SYMBOL, "practice", make_reason("approve")),
        ]
    )
    lines = "\n".join(describe(trading))
    assert f"{SYMBOL}: 実践 / 承認済み・取引の対象" in lines
    assert ORDER_NOTE in lines
