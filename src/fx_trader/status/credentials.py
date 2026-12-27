# {
#   "責務": {
#     "status.credentials": "APIキーを資格情報マネージャーに保存、削除、有無の確認をする",
#     "読み出しは業者用"
#   },
#   "補足": [
#     "保存先は CredentialStore の型で差し替えます。画面が使うのは3操作だけです",
#     "値は資格情報マネージャーだけに入ります。ログ、例外、記録には出しません",
#     "Windows以外では使えません。呼び出しは標準の ctypes(advapi32)で行います",
#     "キーを入れただけでは注文は出ません。read_venue_secret は業者アダプタだけが使います",
#     "画面は読み出しを使いません"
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
        return CredentialStoreError(f"{action}(Windowsのエラー番号 {ctypes.get_last_error()})")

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
        #   "責務": {"read": "対象の値を読む。業者アダプタからだけ呼ばれる"},
        #   "処理": [
        #     "CredReadWで値のbytesを取り出し、コピーしてからCredFreeする",
        #     "無ければNone。失敗は値を含まない例外にする"
        #   ],
        #   "引数": {"target": "対象の名前"},
        #   "戻り値": {"blob": "値のbytes。無ければNone"},
        #   "エラー": {"CredentialStoreError": "読めない(値は含めない)"}
        # }
        def read(self, target: str) -> bytes | None:
            found = ctypes.POINTER(_Credential)()
            if not advapi.CredReadW(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(found)):
                if ctypes.get_last_error() == _ERROR_NOT_FOUND:
                    return None
                raise _error("資格情報マネージャーを読めません")
            try:
                size = found.contents.CredentialBlobSize
                if size == 0:
                    return b""
                address = ctypes.cast(found.contents.CredentialBlob, ctypes.c_void_p).value
                return ctypes.string_at(address, size)
            finally:
                advapi.CredFree(found)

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
    #   "責務": {"read": "対象の値を読む。業者アダプタ専用で、画面からは呼ばない"},
    #   "処理": ["資格情報マネージャーから値を読み、UTF-8の文字列にする"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"value": "値。無ければNone。空の値もNone"},
    #   "エラー": {"CredentialStoreError": "読めない、またはWindows以外"}
    # }
    def read(self, target: str) -> str | None:
        blob = self._apis().read(target)
        if not blob:
            return None
        # 例外の文脈に値を残さないため、捕まえた後で例外を出す(__context__ を付けない)
        try:
            return blob.decode("utf-8")
        except UnicodeDecodeError:
            pass
        raise CredentialStoreError("保存された値をUTF-8で読めません") from None


# {
#   "責務": {"CredentialReader": "業者アダプタが値を読むための保存先の型。画面は使わない"},
#   "処理": ["読み出しの1操作だけを持つ"],
#   "引数": {},
#   "戻り値": {}
# }
class CredentialReader(Protocol):
    # {
    #   "責務": {"read": "対象の値を読む"},
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"value": "値。無ければNone"},
    #   "エラー": {"CredentialStoreError": "読めない"}
    # }
    def read(self, target: str) -> str | None: ...


# {
#   "責務": {"VenueSecret": "業者の値を包み、表示・記録・複製で値が出ないようにする"},
#   "処理": ["値は reveal() でだけ取り出す。repr、str、format は伏せ字にする"],
#   "フィールド": {"_value": "値(外には出さない)"},
#   "補足": ["pickle と copy は拒否する。メモリにだけ置く前提"]
# }
class VenueSecret:
    __slots__ = ("_value",)

    # {
    #   "責務": {"__init__": "値を包む"},
    #   "処理": ["値を覚える"],
    #   "引数": {"value": "業者の値"},
    #   "戻り値": []
    # }
    def __init__(self, value: str) -> None:
        self._value = value

    # {
    #   "責務": {"reveal": "値を取り出す。業者への送信でだけ使う"},
    #   "処理": ["包んだ値をそのまま返す"],
    #   "引数": {},
    #   "戻り値": {"value": "値"}
    # }
    def reveal(self) -> str:
        return self._value

    # {
    #   "責務": {"__repr__": "表示用の文字列を、値を含まない伏せ字にする"},
    #   "処理": ["固定の文字列を返す"],
    #   "引数": {},
    #   "戻り値": {"text": "伏せ字"}
    # }
    def __repr__(self) -> str:
        return "VenueSecret(***)"

    # {
    #   "責務": {"__str__": "文字列化しても値が出ないようにする"},
    #   "処理": ["repr と同じ伏せ字を返す"],
    #   "引数": {},
    #   "戻り値": {"text": "伏せ字"}
    # }
    def __str__(self) -> str:
        return self.__repr__()

    # {
    #   "責務": {"__format__": "書式付きの文字列化でも値が出ないようにする"},
    #   "処理": ["書式の指定に関係なく伏せ字を返す"],
    #   "引数": {"spec": "書式の指定"},
    #   "戻り値": {"text": "伏せ字"}
    # }
    def __format__(self, spec: str) -> str:
        return "***"

    # {
    #   "責務": {"__reduce__": "pickle を拒否して値の複製を防ぐ"},
    #   "処理": ["常に TypeError を出す"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"TypeError": "常に出す"}
    # }
    def __reduce__(self) -> None:
        raise TypeError("VenueSecret は保存も複製もできません")


# {
#   "責務": {"read_venue_secret": "業者と項目から値を読み、包んで返す。業者アダプタ専用"},
#   "処理": [
#     "対象の名前を作って保存先から読む",
#     "空でなければVenueSecretに包む"
#   ],
#   "引数": {"reader": "保存先", "venue": "業者の名前", "field": "項目の名前"},
#   "戻り値": {"secret": "包んだ値。無ければNone"},
#   "エラー": {"ValueError": "知らない業者か項目", "CredentialStoreError": "読めない"}
# }
def read_venue_secret(reader: CredentialReader, venue: str, field: str) -> VenueSecret | None:
    value = reader.read(target_name(venue, field))
    if value is None:
        return None
    return VenueSecret(value)


# {
#   "責務": {"venue_state": "業者ごとに、項目の登録の有無を返す"},
#   "処理": ["業者の各項目について有無を調べる"],
#   "引数": {"store": "保存先", "venue": "業者の名前"},
#   "戻り値": {"state": "項目の名前から登録の有無への辞書"},
#   "エラー": {"CredentialStoreError": "確認できない"}
# }
def venue_state(store: CredentialStore, venue: str) -> dict[str, bool]:
    return {field: store.exists(target_name(venue, field)) for field in FIELDS}
