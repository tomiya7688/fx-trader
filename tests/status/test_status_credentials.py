# {
#   "責務": {"test_status_credentials": "APIキーの保存先の部品を、偽の保存先だけで検査する"},
#   "補足": [
#     "本物の資格情報マネージャーには書きません。Windowsの呼び出しは偽の関数に差し替えます",
#     "値がエラーの文や例外に出ないことも確かめます"
#   ]
# }
import pytest

from fx_trader.status import credentials
from fx_trader.status.credentials import (
    FIELDS,
    VENUE_LABELS,
    CredentialStoreError,
    WindowsCredentialStore,
    target_name,
)

SECRET = "SECRET-VALUE-123"


# {
#   "責務": {"FakeApi": "Windowsの資格情報の呼び出しを、メモリの中の辞書で置き換える"},
#   "フィールド": {"items": "対象の名前から値(bytes)への辞書", "fail": "次の呼び出しで失敗させるか"}
# }
class FakeApi:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}
        self.fail = False

    # {
    #   "責務": {"write": "偽の保存先に値を書く"},
    #   "処理": ["失敗の指示があれば、値を含まないエラーを出す", "辞書に書く"],
    #   "引数": {"target": "対象の名前", "blob": "値のbytes"},
    #   "戻り値": []
    # }
    def write(self, target: str, blob: bytes) -> None:
        if self.fail:
            raise CredentialStoreError("保存できません(Win32 エラー 5)")
        self.items[target] = blob

    # {
    #   "責務": {"read_present": "偽の保存先に対象があるかを返す"},
    #   "処理": ["辞書を調べる"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"present": "あればTrue"}
    # }
    def read_present(self, target: str) -> bool:
        return target in self.items

    # {
    #   "責務": {"delete": "偽の保存先から対象を消す"},
    #   "処理": ["あれば消してTrueを返し、無ければFalseを返す"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"removed": "消せたか"}
    # }
    def delete(self, target: str) -> bool:
        return self.items.pop(target, None) is not None


# {
#   "責務": {"test_target_names_are_unique": "対象の名前が一意で未知の業者を拒否する検査"},
#   "戻り値": []
# }
def test_target_names_are_unique():
    names = {target_name(v, f) for v in VENUE_LABELS for f in FIELDS}
    assert len(names) == len(VENUE_LABELS) * len(FIELDS)
    with pytest.raises(ValueError):
        target_name("unknown", "api_key")


# {
#   "責務": {"test_save_exists_delete_use_only_the_given_store": "渡された保存先だけに働く検査"},
#   "戻り値": []
# }
def test_save_exists_delete_use_only_the_given_store():
    api = FakeApi()
    store = WindowsCredentialStore(api)
    target = target_name("gmo", "api_key")
    assert store.exists(target) is False
    store.save(target, SECRET)
    assert api.items == {target: SECRET.encode("utf-8")}
    assert store.exists(target) is True
    assert store.delete(target) is True
    assert store.delete(target) is False


# {
#   "責務": {"test_errors_do_not_contain_the_value": "保存に失敗しても、値が例外の文に出ない検査"},
#   "戻り値": []
# }
def test_errors_do_not_contain_the_value():
    api = FakeApi()
    api.fail = True
    store = WindowsCredentialStore(api)
    with pytest.raises(CredentialStoreError) as caught:
        store.save(target_name("bitflyer", "api_secret"), SECRET)
    assert SECRET not in str(caught.value)


# {
#   "責務": {"test_empty_value_is_refused": "空の値を保存しない検査"},
#   "戻り値": []
# }
def test_empty_value_is_refused():
    store = WindowsCredentialStore(FakeApi())
    with pytest.raises(CredentialStoreError):
        store.save(target_name("gmo", "api_key"), "")


# {
#   "責務": {"test_non_windows_refuses": "Windows以外で拒否する検査"},
#   "処理": ["プラットフォームを偽にして、保存先を作らずに呼ぶ"],
#   "引数": {"monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_non_windows_refuses(monkeypatch):
    monkeypatch.setattr(credentials.sys, "platform", "linux")
    store = WindowsCredentialStore()
    with pytest.raises(CredentialStoreError):
        store.exists(target_name("gmo", "api_key"))
