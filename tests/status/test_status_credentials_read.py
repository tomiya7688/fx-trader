# {
#   "責務": {
#     "test_status_credentials_read": "業者用の資格情報の読み出しを偽の保存先で検査する"
#   },
#   "補足": [
#     "本物の資格情報マネージャーには書きません。Windowsの呼び出しは偽の関数に差し替えます",
#     "値が表示・記録・例外文・repr・pickleに出ないことを確かめます",
#     "状態の画面は読み出しの関数を使わないことを、ソースの検査で確かめます"
#   ]
# }
import logging
import pickle
from pathlib import Path

import pytest

from fx_trader.status import credentials
from fx_trader.status.credentials import (
    CredentialStoreError,
    VenueSecret,
    WindowsCredentialStore,
    read_venue_secret,
    target_name,
)

SECRET = "SECRET-VALUE-123"
SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "fx_trader"


# {
#   "責務": {
#     "FakeReadApi": "Windowsの資格情報の呼び出しを、メモリの中の辞書で置き換える。読み出しを含む"
#   },
#   "フィールド": {
#     "items": "対象の名前から値(bytes)への辞書",
#     "fail": "次の呼び出しで、値を含む文の例外を出すか"
#   }
# }
class FakeReadApi:
    def __init__(self) -> None:
        self.items: dict[str, bytes] = {}
        self.fail = False

    # {
    #   "責務": {"write": "偽の保存先に値を書く"},
    #   "処理": ["辞書に書く"],
    #   "引数": {"target": "対象の名前", "blob": "値のbytes"},
    #   "戻り値": []
    # }
    def write(self, target: str, blob: bytes) -> None:
        self.items[target] = blob

    # {
    #   "責務": {"read": "偽の保存先から値を読む"},
    #   "処理": ["失敗の指示があれば、値を含まない例外を出す", "辞書を調べる"],
    #   "引数": {"target": "対象の名前"},
    #   "戻り値": {"blob": "値のbytes。無ければNone"}
    # }
    def read(self, target: str) -> bytes | None:
        if self.fail:
            raise CredentialStoreError("読めません(Win32 エラー 5)")
        return self.items.get(target)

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
#   "責務": {
#     "store": "偽の呼び出しを使う資格情報の保存先を作る"
#   },
#   "引数": {},
#   "戻り値": {"store": "偽の呼び出しを持つ保存先"}
# }
def make_store() -> tuple[WindowsCredentialStore, FakeReadApi]:
    api = FakeReadApi()
    return WindowsCredentialStore(api=api), api


# {
#   "責務": {
#     "test_read_returns_saved_value": "保存した値を偽の保存先から読めることを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_read_returns_saved_value_through_fake_store():
    store, _ = make_store()
    target = target_name("gmo", "api_key")
    store.save(target, SECRET)

    secret = read_venue_secret(store, "gmo", "api_key")

    assert isinstance(secret, VenueSecret)
    assert secret.reveal() == SECRET
    assert store.exists(target)


# {
#   "責務": {
#     "test_read_missing_returns_none": "登録の無い項目は None を返すことを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_read_missing_returns_none():
    store, _ = make_store()
    assert read_venue_secret(store, "bitflyer", "api_secret") is None


# {
#   "責務": {
#     "test_read_then_delete_then_read_none": "読み書き・削除の後の状態を確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_read_then_delete_then_read_none():
    store, api = make_store()
    target = target_name("gmo", "api_secret")
    store.save(target, SECRET)
    assert read_venue_secret(store, "gmo", "api_secret").reveal() == SECRET

    assert store.delete(target) is True
    assert read_venue_secret(store, "gmo", "api_secret") is None
    assert store.delete(target) is False
    assert target not in api.items


# {
#   "責務": {
#     "test_unknown_venue_or_field_raises": "知らない業者や項目は読まずに拒否することを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
@pytest.mark.parametrize(("venue", "field"), [("unknown", "api_key"), ("gmo", "password")])
def test_unknown_venue_or_field_raises(venue, field):
    store, _ = make_store()
    with pytest.raises(ValueError):
        read_venue_secret(store, venue, field)


# {
#   "責務": {
#     "test_repr_str_format_hide_value": "読み出した値が repr・str・format に出ないことを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_repr_str_format_hide_value():
    secret = VenueSecret(SECRET)
    for text in (repr(secret), str(secret), f"{secret}", f"{secret!r:>30}", f"{secret}"):
        assert SECRET not in text


# {
#   "責務": {
#     "test_secret_cannot_be_pickled_or_copied": "値を含むものがpickle・copyされないことを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_secret_cannot_be_pickled_or_copied():
    import copy

    secret = VenueSecret(SECRET)
    with pytest.raises(TypeError):
        pickle.dumps(secret)
    with pytest.raises(TypeError):
        copy.copy(secret)
    with pytest.raises(TypeError):
        copy.deepcopy(secret)


# {
#   "責務": {
#     "test_error_text_never_contains_value": "読み出しの失敗の文に値が出ないことを確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_error_text_never_contains_value():
    store, api = make_store()
    store.save(target_name("gmo", "api_key"), SECRET)
    api.fail = True

    with pytest.raises(CredentialStoreError) as info:
        read_venue_secret(store, "gmo", "api_key")

    assert SECRET not in str(info.value)
    assert SECRET not in repr(info.value)


# {
#   "責務": {
#     "test_read_does_not_log_value": "読み出しと表示の間に、ログへ値が出ないことを確かめる"
#   },
#   "引数": {"caplog": "ログの記録器"},
#   "戻り値": []
# }
def test_read_does_not_log_value(caplog):
    store, _ = make_store()
    store.save(target_name("gmo", "api_key"), SECRET)
    caplog.set_level(logging.DEBUG)

    secret = read_venue_secret(store, "gmo", "api_key")
    _ = f"{secret}"

    assert SECRET not in caplog.text
    assert all(SECRET not in record.getMessage() for record in caplog.records)


# {
#   "責務": {
#     "test_read_requires_windows": "Windows以外では既定の呼び出しを拒否することを確かめる"
#   },
#   "引数": {"monkeypatch": "OSの値を差し替える道具"},
#   "戻り値": []
# }
def test_read_requires_windows_for_default_api(monkeypatch):
    monkeypatch.setattr(credentials.sys, "platform", "linux")
    store = WindowsCredentialStore()
    with pytest.raises(CredentialStoreError):
        read_venue_secret(store, "gmo", "api_key")


# {
#   "責務": {
#     "test_status_screen_no_read": "状態の画面が読み出しを使わないことをソースで確かめる"
#   },
#   "引数": {},
#   "戻り値": []
# }
def test_status_screen_does_not_read_values():
    for path in (SRC_ROOT / "status").glob("*.py"):
        if path.name == "credentials.py":
            continue
        text = path.read_text(encoding="utf-8")
        assert "read_venue_secret" not in text, path.name
        assert ".read(target_name" not in text, path.name


# {
#   "責務": {"test_non_utf8_error_hides_value": "非UTF-8の値で例外に値が出ないことを確かめる"},
#   "処理": ["非UTF-8の値を返す", "文・args・repr・__context__に値が無いことを見る"],
#   "引数": {},
#   "戻り値": []
# }
def test_non_utf8_value_error_hides_value():
    store, api = make_store()
    api.items[target_name("gmo", "api_key")] = SECRET.encode("utf-8") + b"\xff\xfe"

    with pytest.raises(CredentialStoreError) as info:
        read_venue_secret(store, "gmo", "api_key")

    err = info.value
    assert SECRET not in str(err)
    assert SECRET not in repr(err)
    assert all(SECRET not in str(arg) for arg in err.args)
    assert err.__context__ is None
    assert err.__cause__ is None
