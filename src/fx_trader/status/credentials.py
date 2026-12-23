# {
#   "責務": {"status.credentials": "APIキーを資格情報マネージャーに保存、削除、有無の確認をする"},
#   "補足": [
#     "保存先は CredentialStore の型で差し替えます。画面が使うのは3操作だけです",
#     "値は資格情報マネージャーだけに入ります。ログ、例外、記録には出しません",
#     "Windows以外では使えません。呼び出しは標準の ctypes(advapi32)で行います",
#     "キーを入れただけでは注文は出ません。キーを読んで業者へ接続する部分は、まだありません"
#   ]
# }
import sys
from typing import Any, Protocol

# 業者の名前と、画面に出す名前。対象は設計書の口座と注文の業者(GMOコインとbitFlyer)
VENUE_LABELS: dict[str, str] = {"gmo": "GMOコイン", "bitflyer": "bitFlyer"}
# 業者ごとに入れる項目と、画面に出す名前。公式仕様の項目名は未確認で、HMAC署名の一般的な組を使う
FIELDS: dict[str, str] = {"api_key": "APIキー", "api_secret": "APIシークレット"}

# 資格情報マネージャーの種類(汎用)と、保存の範囲(このPCだけ)
_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
# Win32 の「見つからない」エラー番号(ERROR_NOT_FOUND)
_ERROR_NOT_FOUND = 1168


# {
#   "責務": {"CredentialStoreError": "保存先の操作に失敗したことを表す。値は含めない"}
# }
class CredentialStoreError(Exception):
    pass


# {
#   "責務": {"CredentialStore": "画面が使う保存先の型。値を読み出す操作は含めない"},
#   "処理": ["保存、確認、削除の3つだけを持つ"],
#   "引数": {},
#   "戻り値": {}
# }
class CredentialStore(Protocol):
    # {
    #   "責務": {"save": "対象に値を保存する"},
    #   "引数": {"target": "対象の名前", "value": "保存する値"},
    #   "戻り値": [],
    #   "エラー": {"CredentialStoreError": "保存できない"}
    # }
    def save(self, target: str, value: str) -> None: ...

    # {
    #   "責務": {"exists": "対象が登録されているかを返す"},
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"present": "登録されていればTrue"},
    #   "エラー": {"CredentialStoreError": "確認できない"}
    # }
    def exists(self, target: str) -> bool: ...

    # {
    #   "責務": {"delete": "対象を削除する"},
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"removed": "消したならTrue。もともと無ければFalse"},
    #   "エラー": {"CredentialStoreError": "削除できない"}
    # }
    def delete(self, target: str) -> bool: ...


# {
#   "責務": {"target_name": "業者と項目から、資格情報マネージャーの対象の名前を作る"},
#   "処理": ["業者と項目が表にあるかを調べ、fx-trader:業者:項目 の形にする"],
#   "引数": {"venue": "業者の名前", "field": "項目の名前"},
#   "戻り値": {"name": "対象の名前"},
#   "エラー": {"ValueError": "知らない業者か項目"}
# }
def target_name(venue: str, field: str) -> str:
    if venue not in VENUE_LABELS or field not in FIELDS:
        raise ValueError(f"知らない業者か項目です: {venue}/{field}")
    return f"fx-trader:{venue}:{field}"


# {
#   "責務": {"_load_win_api": "Windowsの資格情報の関数を、ctypesで読み込んで包む"},
#   "処理": [
#     "Windows以外では呼ばない",
#     "CredWriteW、CredReadW、CredFree、CredDeleteW を使う",
#     "値のbytesは、呼び出しの間だけ生かす"
#   ],
#   "引数": {},
#   "戻り値": {"api": "書く、読む有無の確認、削除の3つを持つ関数の集まり"}
# }
def _load_win_api() -> Any:
    import ctypes
    from ctypes import wintypes

    class _Credential(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    advapi = ctypes.WinDLL("advapi32", use_last_error=True)

    # {
    #   "責務": {"_error": "直前のWin32エラーを、値を含まない例外にする"},
    #   "引数": {"action": "何をしたかの文"},
    #   "戻り値": {"error": "例外"}
    # }
    def _error(action: str) -> CredentialStoreError:
        return CredentialStoreError(f"{action}(Win32 エラー {ctypes.get_last_error()})")

    class _Api:
        # {
        #   "責務": {"write": "対象に値を書く"},
        #   "処理": ["構造体を作りCredWriteWを呼ぶ", "失敗は値を含まない例外にする"],
        #   "引数": {"target": "対象の名前", "blob": "値のbytes"},
        #   "戻り値": []
        # }
        def write(self, target: str, blob: bytes) -> None:
            buffer = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
            cred = _Credential(
                Type=_CRED_TYPE_GENERIC,
                TargetName=target,
                CredentialBlobSize=len(blob),
                CredentialBlob=ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)),
                Persist=_CRED_PERSIST_LOCAL_MACHINE,
            )
            if not advapi.CredWriteW(ctypes.byref(cred), 0):
                raise _error("資格情報マネージャーに保存できません")

        # {
        #   "責務": {"read_present": "対象が登録されているかを返す。値は読まない"},
        #   "処理": ["CredReadWで見て、あればCredFreeする。無ければ見つからない扱い"],
        #   "引数": {"target": "対象の名前"},
        #   "戻り値": {"present": "登録されていればTrue"}
        # }
        def read_present(self, target: str) -> bool:
            found = ctypes.POINTER(_Credential)()
            if advapi.CredReadW(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(found)):
                advapi.CredFree(found)
                return True
            if ctypes.get_last_error() == _ERROR_NOT_FOUND:
                return False
            raise _error("資格情報マネージャーを確認できません")

        # {
        #   "責務": {"delete": "対象を削除する"},
        #   "処理": ["CredDeleteWを呼ぶ。もともと無ければFalseを返す"],
        #   "引数": {"target": "対象の名前"},
        #   "戻り値": {"removed": "消したならTrue"}
        # }
        def delete(self, target: str) -> bool:
            if advapi.CredDeleteW(target, _CRED_TYPE_GENERIC, 0):
                return True
            if ctypes.get_last_error() == _ERROR_NOT_FOUND:
                return False
            raise _error("資格情報マネージャーから削除できません")

    return _Api()


# {
#   "責務": {"WindowsCredentialStore": "Windowsの資格情報マネージャーを保存先にする"},
#   "フィールド": {"_api": "実際の呼び出し。テストでは偽のものを渡す。未指定なら最初の使用時に作る"}
# }
class WindowsCredentialStore:
    # {
    #   "責務": {"__init__": "保存先を作る。OSには触らない"},
    #   "処理": ["渡された呼び出しを覚える。無ければ使う時に読み込む"],
    #   "引数": {"api": "偽の呼び出し(テスト用)。Noneなら実際のWindowsの呼び出し"},
    #   "戻り値": []
    # }
    def __init__(self, api: Any = None) -> None:
        self._api = api

    # {
    #   "責務": {"_apis": "使う呼び出しを返す。Windows以外は例外にする"},
    #   "処理": ["未読み込みならWindowsの呼び出しを読み込む"],
    #   "引数": {},
    #   "戻り値": {"api": "呼び出し"},
    #   "エラー": {"CredentialStoreError": "Windows以外"}
    # }
    def _apis(self) -> Any:
        if self._api is None:
            if sys.platform != "win32":
                raise CredentialStoreError("資格情報マネージャーは、Windowsでだけ使えます")
            self._api = _load_win_api()
        return self._api

    # {
    #   "責務": {"save": "対象に値を保存する"},
    #   "処理": ["空の値は保存しない", "資格情報マネージャーに書く"],
    #   "引数": {"target": "対象の名前", "value": "保存する値"},
    #   "戻り値": [],
    #   "エラー": {"CredentialStoreError": "空の値、または保存できない"}
    # }
    def save(self, target: str, value: str) -> None:
        if not value:
            raise CredentialStoreError("空の値は保存しません")
        self._apis().write(target, value.encode("utf-8"))

    # {
    #   "責務": {"exists": "対象が登録されているかを返す"},
    #   "処理": ["資格情報マネージャーで有無だけを見る。値は読まない"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"present": "登録されていればTrue"}
    # }
    def exists(self, target: str) -> bool:
        return bool(self._apis().read_present(target))

    # {
    #   "責務": {"delete": "対象を削除する"},
    #   "処理": ["資格情報マネージャーから消す"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"removed": "消したならTrue。もともと無ければFalse"}
    # }
    def delete(self, target: str) -> bool:
        return bool(self._apis().delete(target))


# {
#   "責務": {"venue_state": "業者ごとに、項目の登録の有無を返す"},
#   "処理": ["業者の各項目について有無を調べる"],
#   "引数": {"store": "保存先", "venue": "業者の名前"},
#   "戻り値": {"state": "項目の名前から登録の有無への辞書"},
#   "エラー": {"CredentialStoreError": "確認できない"}
# }
def venue_state(store: CredentialStore, venue: str) -> dict[str, bool]:
    return {field: store.exists(target_name(venue, field)) for field in FIELDS}
