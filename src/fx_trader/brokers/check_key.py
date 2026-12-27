# {
#   "責務": {"check_key": "保存したAPIキーを読み取りだけで確認し、日本語で表示するコマンド"},
#   "補足": [
#     "私設の読み取りのパスと応答の項目は未確認なので、今は通信せず「未確認」と表示します",
#     "根拠は docs/features/gmo-fx-adapter.md です。注文、取消、決済は呼びません",
#     "キーの値は、出力、ログ、例外の文に出しません"
#   ]
# }
import argparse
from collections.abc import Callable, Mapping
from typing import Any, NoReturn

from fx_trader.brokers.errors import SpecUnconfirmed
from fx_trader.brokers.gmo_fx import CREDENTIAL_VENUE, GmoFxBroker, load_client
from fx_trader.status.credentials import (
    FIELDS,
    VENUE_LABELS,
    CredentialStoreError,
    WindowsCredentialStore,
    venue_state,
)

# 保存先を作る関数。試験では偽の保存先に差し替える
open_store: Callable[[], Any] = WindowsCredentialStore

# 終了コード。3は「キーは読めたが、照会で確かめていない」で、成功ではない
EXIT_NO_KEY = 1
EXIT_UNCONFIRMED = 3


# {
#   "責務": {"_closed_transport": "通信を常に断る。確認済みの読み取りがない間の通信の関数"},
#   "処理": ["呼ばれたら例外を起こす。引数は文に入れない"],
#   "引数": {"method": "メソッド", "url": "呼び出し先", "headers": "ヘッダー"},
#   "戻り値": [],
#   "エラー": {"SpecUnconfirmed": "常に出す"}
# }
def _closed_transport(method: str, url: str, headers: Mapping[str, str]) -> NoReturn:
    raise SpecUnconfirmed("確認済みの読み取りがないため、通信しません")


# {
#   "責務": {"check_key": "キーの保存と読み出しを確かめ、残高、建玉、注文一覧の状態を表示する"},
#   "処理": [
#     "有無を調べ、足りない項目を表示する",
#     "そろっていれば接続を作り、読み取りの3操作だけを呼ぶ",
#     "仕様が未確認の操作は「未確認」と理由を表示する"
#   ],
#   "引数": {"store": "資格情報の保存先。有無の確認と読み出しができるもの"},
#   "戻り値": {"code": "1はキーがそろわないか読めない。3は読めたが照会は未確認"}
# }
def check_key(store: Any) -> int:
    label = VENUE_LABELS[CREDENTIAL_VENUE]
    try:
        state = venue_state(store, CREDENTIAL_VENUE)
        missing = [FIELDS[field] for field, present in state.items() if not present]
        if missing:
            print(f"{label}: 未登録の項目があります: {'、'.join(missing)}")
            print("状態の画面の「APIキーの登録」で保存してください。")
            return EXIT_NO_KEY
        client = load_client(store, _closed_transport)
    except CredentialStoreError:
        # 保存先の例外の文は出さない(値が混ざらないことを、この部品だけで保証する)
        print(f"{label}: 資格情報の保存先を読めません。")
        return EXIT_NO_KEY
    if client is None:
        print(f"{label}: 保存された値が空です。登録し直してください。")
        return EXIT_NO_KEY
    print(f"{label}: APIキーとAPIシークレットは保存されていて、読み出せます。")
    broker = GmoFxBroker(client)
    reads = (
        ("残高", broker.get_balance),
        ("建玉", broker.list_positions),
        ("注文一覧", broker.list_orders),
    )
    for name, read in reads:
        # 応答の解析は仕様の確認後に作る。今はどの操作も SpecUnconfirmed で止まる
        try:
            read()
        except SpecUnconfirmed as error:
            print(f"{name}: 未確認({error})")
        else:
            print(f"{name}: 未確認(応答の表示は未実装です)")
    print("通信はしていません。キーが業者で有効かは確かめていません。")
    print("注文、取消、決済は送りません。")
    return EXIT_UNCONFIRMED


# {
#   "責務": {"_run": "コマンドを実行する"},
#   "処理": ["保存先を開いて確認する"],
#   "引数": {"context": "使わない", "args": "使わない"},
#   "戻り値": {"code": "終了コード"}
# }
def _run(context: object, args: argparse.Namespace) -> int:
    return check_key(open_store())


# {
#   "責務": {"add_parser": "check-key コマンドを登録する"},
#   "処理": ["サブコマンドと実行する関数を足す"],
#   "引数": {"commands": "サブコマンドの登録先"},
#   "戻り値": []
# }
def add_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "check-key", help="保存したGMOコインのAPIキーを確かめる(読み取りだけ。注文は送らない)"
    )
    parser.set_defaults(run=_run)
