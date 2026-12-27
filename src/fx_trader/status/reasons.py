"""停止の理由の記録を、利用者向けの日本語の文にする(Qtに依存しない)。

画面(gui)とWeb表示(render)が同じ文を使うため、ここに1つだけ定義する。
"""

import re

from fx_trader.modes.state import ModeStateError, parse_reason

# 停止の理由の番号と内部の種類を、利用者の言葉にする(設計書 modes.md の表と rules.py の定義による)
_CODE_TEXT = {
    "G1": "日の損失が上限に達した",
    "G2": "日の損失が予算の一定割合に達した",
    "G3": "直近の日の勝率が低い",
    "G4": "大きな損失の日が続いた",
    "G5": "大きな損失の日が予算の一定割合で続いた",
    "G6": "日の正解率が低い",
    "G7": "日の利益が上限を超えた",
    "G8": "日の利益が予算の一定割合を超えた",
    "S1": "直近の方向の正解率が低い",
    "S2": "直近の利益÷損失が基準未満",
    "S3": "銘柄の日の正解率が低い",
    "user_stop": "利用者が緊急停止を操作した",
    "order_failures": "注文の失敗が続いた",
    "price_gap": "価格が届かない時間が続いた",
    "auto": "再開の条件がそろった",
    "repeat_stop": "短い期間に停止を繰り返した",
    "no_recovery": "評価のまま基準を満たせない日が続いた",
}
# 仮想の運用の開始(approve:paper)の文。成績は判定せず、承認の文と連結しない
_PAPER_TEXT = "仮想の運用を開始し、評価の対象を実践にしました(成績は判定していません)"
# モデルの版の変更種別を、利用者の言葉にする
_MODEL_KIND = {"changed": "手法や指標の組み合わせを変えた", "same": "手法や指標の組み合わせは同じ"}
_EVENT_TEXT = {
    "approve": "利用者が実践に変えました",
    "resume": "自動で実践に戻しました",
    "emergency": "緊急停止にしました",
    "release": "緊急停止を解除しました",
    "hit": "停止ルールに当てはまりましたが、評価のため記録だけです",
    "model": "モデルの版を固定しました",
    "review": "見直しが必要な状態にしました",
}
# 承認の取り消しの段階の文
_REVOKE_EVENT_TEXT = {
    "request": "承認の取り消しを求めました(実の新規注文は止めました)",
    "retry": "注文の取り消しに失敗したため、もう一度試します",
    "failed": "注文の取り消しに失敗しました。業者の画面で確認してください",
    "done": "承認を取り消しました",
}
# 旧形式の理由(「G1: 文」)を読むための形
_LEGACY_REASON = re.compile(r"^([A-Z]\d):\s*(.*)$")


# 依頼の状態の内部の語を、利用者の言葉にする(窓とWebの両方が使う)
REQUEST_STATES = {
    "pending": "待機中",
    "claimed": "実行中",
    "done": "実行済み",
    "failed": "失敗",
    "expired": "期限切れ",
}


# {
#   "責務": {"request_state_text": "依頼の状態の内部の語を日本語にする"},
#   "処理": ["対応表にあれば日本語を返し、無ければ元の語をそのまま返す"],
#   "引数": {"status": "依頼の状態(pending など)"},
#   "戻り値": {"text": "画面に出す文"}
# }
def request_state_text(status: str) -> str:
    return REQUEST_STATES.get(status, status)


# {
#   "責務": {"reason_text": "停止の理由の記録を、利用者向けの日本語の文にする"},
#   "処理": [
#     "実データの形式(種類:番号 メモ)を読み、種類と番号を日本語にする",
#     "approve:paperは仮想の運用の開始の文にし、承認の文と連結しない",
#     "model:<版>|<変更種別>は、版の名前と変更種別の日本語を出す",
#     "知らない番号は、符号のまま出して情報を落とさない",
#     "旧形式(G1: 文)は、番号を日本語にして、後ろの文をメモとして足す",
#     "形式が読めない自由文は、情報を落とさず本文をそのまま出す",
#     "空の理由だけは、読めないことを示す",
#     "記録が無いことを表す「-」は、停止の記録が無い旨の文にする"
#   ],
#   "引数": {"reason": "記録の理由の文"},
#   "戻り値": {"text": "画面に出す文"},
#   "補足": ["番号の意味は modes/rules.py と docs/features/modes.md の表による"]
# }
def reason_text(reason: str) -> str:
    # 記録が1件も無い時は、裸の「-」ではなく、無いことを文で出す
    if reason == "-":
        return "停止の記録はありません"
    try:
        event, codes, note = parse_reason(reason)
    except ModeStateError:
        legacy = _LEGACY_REASON.match(reason)
        if legacy is None:
            return reason if reason.strip() else "理由の記録を読めません"
        event, codes, note = "stop", [legacy.group(1)], legacy.group(2)
    if event == "approve" and codes == ["paper"]:
        return _PAPER_TEXT
    if event == "revoke" and codes:
        text = _REVOKE_EVENT_TEXT.get(codes[0], "承認の取り消しを進めました")
        if note == "close_now":
            return f"{text}。建玉は即時に決済します"
        return f"{text} {note}" if note else text
    if event == "model" and codes:
        return _model_text(codes[0])
    named = [_CODE_TEXT.get(c, c) for c in codes]
    if event == "stop":
        text = _stop_text(named)
    else:
        text = _EVENT_TEXT.get(event, "モードを変えました")
        if named:
            text += "(" + "、".join(named) + ")"
    if note and note not in text and note not in named:
        text += f" {note}"
    return text


# {
#   "責務": {"_stop_text": "停止ルールで実践から評価に変わった時の、利用者向けの文を作る"},
#   "処理": [
#     "停止の原因が分かれば「停止ルールで評価に変わりました（原因は原因の文）」の形にする",
#     "原因の文の語尾に依らず、括弧で囲むので自然な文になる",
#     "原因が無ければ「停止ルールに当てはまったため、評価に変わりました」にする",
#     "実の業者へ注文を出さないアプリのため、実の建玉はないと書く",
#     "この停止ルールでは仮想の取引は止めないと書く。利用者の操作は不要と書く"
#   ],
#   "引数": {"named": "停止の原因の日本語の文の一覧"},
#   "戻り値": {"text": "画面に出す文"},
#   "補足": ["緊急停止の案内は、止めたい時の手段として最後に添える"]
# }
def _stop_text(named: list[str]) -> str:
    if named:
        head = f"停止ルールで評価に変わりました（原因は{'、'.join(named)}）。"
    else:
        head = "停止ルールに当てはまったため、評価に変わりました。"
    return (
        head
        + "このアプリはまだ実際の業者へ注文を出さないため、"
        + "実の建玉はありません。この停止ルールでは仮想の取引は止めません。"
        + "利用者の操作は不要です。ほかに止める必要があれば、緊急停止を使ってください。"
    )


# {
#   "責務": {"_model_text": "モードの版の記録(版|変更種別)を、版の名前と変更の文にする"},
#   "処理": [
#     "最後の|で版と変更種別に分ける。|が無ければ版を出さない",
#     "変更種別は_MODEL_KINDで日本語にし、知らない種別は符号のまま出す"
#   ],
#   "引数": {"code": "版|変更種別の文"},
#   "戻り値": {"text": "画面に出す文"}
# }
def _model_text(code: str) -> str:
    version, bar, kind = code.rpartition("|")
    if not bar:
        return _EVENT_TEXT["model"]
    detail = _MODEL_KIND.get(kind, kind)
    return f"モードの版 {version} を固定しました({detail})"
