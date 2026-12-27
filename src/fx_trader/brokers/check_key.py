# {
#   "責務": {"check_key": "保存したAPIキーを読み取りだけで確認し、日本語で表示するコマンド"},
#   "補足": [
#     "読み取りのGETだけを送ります。注文、取消、決済は呼びません",
#     "公式の仕様は二次情報で、実応答では未確認です。根拠は docs/features/gmo-fx-adapter.md です",
#     "キーと署名は、出力、ログ、例外の文に出しません"
#   ]
# }
import argparse
from collections.abc import Callable, Sequence
from typing import Any

from fx_trader.brokers.gmo_fx import (
    CREDENTIAL_VENUE,
    CRYPTO_HOST,
    HOST,
    GmoCryptoClient,
    Transport,
    load_client,
)
from fx_trader.brokers.gmo_https import https_get
from fx_trader.brokers.gmo_reads import read_crypto, read_fx
from fx_trader.status.credentials import (
    FIELDS,
    VENUE_LABELS,
    CredentialStoreError,
    WindowsCredentialStore,
    venue_state,
)

# 保存先を作る関数と通信の関数。試験では偽物に差し替える
open_store: Callable[[], Any] = WindowsCredentialStore
transport: Transport = https_get

# 終了コード。3は読めないものがある(成功ではない)
EXIT_NO_KEY = 1
EXIT_UNREADABLE = 3


# {
#   "責務": {"check_key": "キーの保存と読み出しを確かめ、FXと暗号資産の残高、建玉、注文を表示する"},
#   "処理": [
#     "有無を調べ、足りない項目を表示する",
#     "そろっていればFXと暗号資産の接続を作り、読み取りのGETだけを行う",
#     "読めない項目は「読めない」と表示する"
#   ],
#   "引数": {"store": "資格情報の保存先", "symbols": "暗号資産の照会する銘柄"},
#   "戻り値": {"code": "0は全部読めた。1はキーがそろわないか読めない。3は読めないものがある"}
# }
def check_key(store: Any, symbols: Sequence[str]) -> int:
    label = VENUE_LABELS[CREDENTIAL_VENUE]
    try:
        state = venue_state(store, CREDENTIAL_VENUE)
        missing = [FIELDS[field] for field, present in state.items() if not present]
        if missing:
            print(f"{label}: 未登録の項目があります: {'、'.join(missing)}")
            print("状態の画面の「APIキーの登録」で保存してください。")
            return EXIT_NO_KEY
        fx = load_client(store, transport)
        crypto = load_client(store, transport, GmoCryptoClient)
    except CredentialStoreError:
        # 保存先の例外の文は出さない(値が混ざらないことを、この部品だけで保証する)
        print(f"{label}: 資格情報の保存先を読めません。")
        return EXIT_NO_KEY
    if fx is None or crypto is None:
        print(f"{label}: 保存された値が空です。登録し直してください。")
        return EXIT_NO_KEY
    print(f"{label}: APIキーとAPIシークレットは保存されていて、読み出せます。")
    complete = True
    # FXと暗号資産でキーが共通かは未確認のため、片方が失敗しても、もう片方は照会する
    for title, read in (
        (f"外国為替FX({HOST})", lambda: read_fx(fx)),
        (f"暗号資産({CRYPTO_HOST})", lambda: read_crypto(crypto, symbols)),
    ):
        print(f"\n== {title} ==")
        report = read()
        print("\n".join(report.lines))
        complete = complete and report.complete
    print("\n送ったのは読み取りのGETだけです。注文、取消、決済は送りません。")
    print("表示は公式ページの二次情報に基づきます。取引所の画面と見比べてください。")
    return 0 if complete else EXIT_UNREADABLE


# {
#   "責務": {"_run": "コマンドを実行する"},
#   "処理": ["保存先を開き、設定の暗号資産の銘柄を渡して確認する"],
#   "引数": {"context": "設定を持つ実行の文脈", "args": "使わない"},
#   "戻り値": {"code": "終了コード"}
# }
def _run(context: Any, args: argparse.Namespace) -> int:
    return check_key(open_store(), context.config.gmo_crypto_symbols)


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
