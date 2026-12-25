import re

from status_data import NOW, open_stores, sample_snapshot

from fx_trader.ledger.journal import save
from fx_trader.ledger.records import ModeChange
from fx_trader.status.render import (
    render_confirm,
    render_fragment,
    render_page,
    render_unreadable,
)
from fx_trader.status.snapshot import snapshot_from_dict, snapshot_to_dict
from fx_trader.status.view import build_view, judgement_lines


def view_of(tmp_path, snapshot=None, now_ms=NOW, updated_ms=NOW - 1000):
    ledger, status = open_stores(
        tmp_path, sample_snapshot() if snapshot is None else snapshot, updated_ms
    )
    return build_view(ledger, status, now_ms), ledger


def text_of(html: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html))


def test_fragment_shows_the_sample_values(tmp_path):
    view, _ = view_of(tmp_path)
    html = render_fragment(view)
    text = text_of(html)
    # 全体
    assert 'id="status-overall-mode">評価<' in html
    assert "日の損失が上限に達した" in text and "G1" not in text
    assert "見直しは不要です" in text
    # お金。仮想と実を分ける
    assert "仮想口座" in text and "実口座" in text and "使っていません" in text
    assert "+3,000円" in text and "812,500円" in text and "5,000円" in text
    assert "一部の建玉は逆指値がなく不明" in text
    # 建玉
    for expected in ("USD_JPY", "買い", "1,000", "+2,500円", "149.5", "2026-11-30 11:00"):
        assert expected in text
    assert "売り" in text and "-500円" in text and "なし" in text
    # 銘柄
    for expected in ("実践", "150.25", "上昇", "75%", "15分", "取引日 3/10", "件数 40/100"):
        assert expected in text
    # 動作
    assert "動作中" in text and "EUR_JPYの価格が遅れています" in text


def test_needs_review_is_stated_in_words(tmp_path):
    view, _ = view_of(tmp_path, sample_snapshot(needs_review=True))
    assert "見直しが必要です" in text_of(render_fragment(view))


def test_old_data_is_labelled_in_words(tmp_path):
    view, _ = view_of(tmp_path)
    # BTC_JPYの価格は30秒前、USD_JPYの価格は2秒前
    row = re.search(r'<tr id="symbol-BTC_JPY".*?</tr>', render_fragment(view), re.S).group(0)
    assert "古い" in text_of(row) and "9,600,000" in row
    fresh = re.search(r'<tr id="symbol-USD_JPY".*?</tr>', render_fragment(view), re.S).group(0)
    assert "最新" in text_of(fresh) and "古い" not in text_of(fresh)


def test_down_trader_is_stated_with_guidance(tmp_path):
    view, _ = view_of(tmp_path, now_ms=NOW + 20_000, updated_ms=NOW)
    html = render_fragment(view)
    text = text_of(html)
    assert "停止中" in text and "業者の画面で建玉を確認" in text
    assert 'id="status-trader"' in html and "古い情報" in text


def test_no_snapshot_is_stated_as_down(tmp_path):
    ledger, status = open_stores(tmp_path, None)
    text = text_of(render_fragment(build_view(ledger, status, NOW)))
    assert "停止中" in text and "応答がありません" in text


def test_emergency_is_shown_in_words(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    save(ledger, [ModeChange(NOW, "all", "emergency", "利用者が停止した")])
    text = text_of(render_fragment(build_view(ledger, status, NOW)))
    # 形式が読めない自由文は、情報を落とさず本文をそのまま出す
    assert "緊急停止" in text and "利用者が停止した" in text


def test_every_state_badge_has_text(tmp_path):
    view, _ = view_of(tmp_path)
    html = render_fragment(view)
    # 色の名前の部品だけで状態を表さない。バッジには必ず文字がある
    for badge in re.findall(r'<span class="badge[^"]*"[^>]*>(.*?)</span>', html):
        assert badge.strip()
    assert 'class="badge' in html


def test_secrets_and_unknown_fields_are_never_shown(tmp_path):
    body = snapshot_to_dict(sample_snapshot())
    body["api_key"] = "SECRET-KEY-123"
    body["account_number"] = "1234567890"
    body["virtual"]["account_number"] = "1234567890"
    view, _ = view_of(tmp_path, snapshot_from_dict(body))
    html = render_fragment(view)
    assert "SECRET-KEY-123" not in html and "1234567890" not in html


def test_dynamic_text_is_escaped(tmp_path):
    from fx_trader.status.snapshot import AlertView

    snapshot = sample_snapshot(
        alerts=(AlertView(NOW, "critical", "x", "<script>alert(1)</script>"),)
    )
    view, _ = view_of(tmp_path, snapshot)
    html = render_fragment(view)
    assert "<script>alert(1)" not in html and "&lt;script&gt;" in html


def test_request_results_are_shown(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    first = status.add_request("close_all", {}, NOW - 3000)
    status.claim(NOW - 2000)
    status.finish(first, True, "2件を決済しました", NOW - 1000)
    status.add_request("export_review", {}, NOW - 500)
    text = text_of(render_fragment(build_view(ledger, status, NOW)))
    assert "全建玉の決済" in text and "実行済み" in text and "2件を決済しました" in text
    assert "調査用の資料の出力" in text and "待機中" in text


def test_expired_request_is_shown_as_not_executed(tmp_path):
    ledger, status = open_stores(tmp_path, sample_snapshot())
    status.add_request("close_all", {}, NOW - 61_000)
    text = text_of(render_fragment(build_view(ledger, status, NOW)))
    assert "期限切れ" in text and "実行しません" in text


def test_page_has_operations_for_keyboard_use(tmp_path):
    view, _ = view_of(tmp_path)
    html = render_page(view, token="TOKEN123")
    assert '<html lang="ja">' in html and "<title>状態の画面</title>" in html
    # 緊急停止は確認なしで、その場で送る。他は確認の画面へ移る
    emergency = re.search(
        r'<form[^>]*action="/do"[^>]*>(?:(?!</form>).)*op-emergency-stop.*?</form>', html, re.S
    )
    assert emergency and 'name="op" value="emergency_stop"' in emergency.group(0)
    assert 'name="token" value="TOKEN123"' in emergency.group(0)
    assert "confirmed" not in emergency.group(0)
    for op in ("close_all", "release_emergency", "approve", "evaluation_stop"):
        assert re.search(
            rf'<form[^>]*action="/confirm"[^>]*method="get"(?:(?!</form>).)*value="{op}"',
            html,
            re.S,
        )
    for op in ("export_review", "evaluation_start"):
        assert f'name="op" value="{op}"' in html
    # 標準の部品だけを使い、順番を変える値や、ポインタだけの操作は使わない
    assert not re.search(r'tabindex="[1-9]', html)
    assert "onclick" not in html and '<div role="button"' not in html
    for ident in ("op-emergency-stop", "op-close-all", "op-release-emergency", "op-approve"):
        assert f'id="{ident}"' in html
    assert "画面を閉じても取引の処理は続きます" in text_of(html)
    # 自動更新と、スクリプトが使えない場合の更新
    assert "/fragment" in html and 'http-equiv="refresh"' in html
    assert 'id="live"' in html and 'id="status-overall-mode"' in html


def test_page_lists_scopes_for_approval(tmp_path):
    view, _ = view_of(tmp_path)
    html = render_page(view, token="T")
    assert '<option value="all">' in html and '<option value="USD_JPY">' in html


def test_unreadable_page_keeps_no_previous_values(tmp_path):
    html = render_unreadable("記録を開けません")
    text = text_of(html)
    assert "データベースを読めません" in text and "記録を開けません" in text
    assert "USD_JPY" not in html and 'id="status-overall-mode"' not in html


def test_confirm_page_shows_judgement_and_a_safe_default(tmp_path):
    view, ledger = view_of(tmp_path)
    html = render_confirm(
        "approve", "USD_JPY", "TOKEN123", judgement_lines(ledger, "USD_JPY"), trader_alive=True
    )
    text = text_of(html)
    assert "銘柄と全体の承認" in text and "USD_JPY" in text
    assert "仮想口座の取引" in text and "2件" in text and "+11,499円" in text
    assert 'name="confirmed" value="1"' in html and 'name="token" value="TOKEN123"' in html
    assert 'id="confirm-cancel"' in html and "autofocus" in html


def test_confirm_page_warns_when_the_trader_is_down(tmp_path):
    html = render_confirm("close_all", "", "T", [], trader_alive=False)
    assert "停止中" in text_of(html) and "依頼は作りません" in text_of(html)


def test_the_account_list_shows_pnl_positions_and_mode_for_each_account(tmp_path):
    from dataclasses import replace

    from status_data import T0, trade

    from fx_trader.status.snapshot import AccountDetail, BalanceView, PositionView

    base = sample_snapshot()
    other = AccountDetail(
        "trend-01",
        "external",
        "emergency",
        BalanceView(50_000.0, 50_800.0, 10_000.0, 40_000.0),
        (PositionView("q1", "EUR_JPY", -1, 300.0, 800.0, 151.0, None, 300.0),),
        False,
    )
    main = AccountDetail(
        "main", "model", "evaluation", base.virtual.balance, base.virtual.positions
    )
    ledger, status = open_stores(tmp_path, replace(base, accounts=(main, other)))
    save(
        ledger,
        [
            trade(trade_id="x1", pnl=700.0, account_id="trend-01"),
            ModeChange(T0, "all", "emergency", "emergency:user_stop 停止", "trend-01"),
        ],
    )
    html = render_fragment(build_view(ledger, status, NOW))
    text = text_of(html)
    assert 'id="accounts"' in html and 'id="account-main"' in html
    assert 'id="account-trend-01"' in html
    row = text_of(html[html.index('id="account-trend-01"') :].split("</tr>")[0])
    for expected in ("trend-01", "external", "緊急停止", "+1,500円", "+700円", "40,000円"):
        assert expected in row
    main_row = text_of(html[html.index('id="account-main"') :].split("</tr>")[0])
    assert "model" in main_row and "評価" in main_row and "+3,000円" in main_row
    # 口座ごとの建玉の表
    assert 'id="account-trend-01-position-q1"' in html
    assert "trend-01の建玉" in text


def test_a_single_old_snapshot_still_lists_main(tmp_path):
    view, _ = view_of(tmp_path)
    html = render_fragment(view)
    assert 'id="account-main"' in html and "model" in text_of(html)


def test_reason_is_shown_in_words_and_escaped(tmp_path):
    # 停止の理由は符号を出さず日本語にし、知らない部分は出したうえでHTMLにエスケープする
    ledger, status = open_stores(tmp_path, sample_snapshot(), NOW - 1000)
    save(ledger, [ModeChange(NOW, "all", "evaluation", "stop:G1+<i>未知</i> メモ")])
    html = render_fragment(build_view(ledger, status, NOW))
    reason = re.search(r'<dd id="status-reason">.*?</dd>', html, re.S).group(0)
    assert (
        "停止ルールで評価に変わりました（原因は日の損失が上限に達した、&lt;i&gt;未知&lt;/i&gt;）。"
        in reason
    )
    assert " メモ（変わった時刻: " in reason
    assert "G1" not in reason and "<i>" not in reason


def test_free_text_reason_is_shown_as_is_and_escaped(tmp_path):
    # 形式が読めない自由文は本文を出し、空の理由だけ「読めません」と示す
    ledger, status = open_stores(tmp_path, sample_snapshot(), NOW - 1000)
    save(ledger, [ModeChange(NOW, "all", "evaluation", "<b>手動</b>の停止")])
    html = render_fragment(build_view(ledger, status, NOW))
    reason = re.search(r'<dd id="status-reason">.*?</dd>', html, re.S).group(0)
    assert "&lt;b&gt;手動&lt;/b&gt;の停止" in reason and "<b>" not in reason
    save(ledger, [ModeChange(NOW + 1, "all", "evaluation", " ")])
    html = render_fragment(build_view(ledger, status, NOW + 1))
    reason = re.search(r'<dd id="status-reason">.*?</dd>', html, re.S).group(0)
    assert "理由の記録を読めません" in reason
