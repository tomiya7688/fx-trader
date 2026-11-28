"""取り込みが、他の書き込みで少し待たされても落ちないことの確認。"""

import json
from pathlib import Path

import pytest

import fx_trader.cli as cli
from fx_trader.storage import Store

DEFAULT = Path(__file__).parent.parent / "config" / "default.toml"


# {
#   "責務": {"_busy_timeout_ms": "開いた保存先の、書き込みの待ち時間を返す"},
#   "処理": ["接続の設定を読む"],
#   "引数": {"store": "保存先"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _busy_timeout_ms(store: Store) -> int:
    return store._db.execute("PRAGMA busy_timeout").fetchone()[0]


# {
#   "責務": {"test_store_busy_timeout": "待ち時間の指定が接続に反映されることを確かめる"},
#   "処理": ["指定なしと指定ありで開く"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_store_busy_timeout(tmp_path):
    with Store(tmp_path / "a.sqlite3") as store:
        assert _busy_timeout_ms(store) == 5_000
    with Store(tmp_path / "b.sqlite3", busy_timeout_s=60) as store:
        assert _busy_timeout_ms(store) == 60_000


# {
#   "責務": "長い取り込みのコマンドが、長い待ち時間で保存先を開くことを確かめる",
#   "処理": "開き方を記録する保存先に差し替えて、通信なしで各コマンドを実行する",
#   "引数": ["tmp_path: 作業フォルダ", "monkeypatch: 差し替え", "command: コマンド"],
#   "戻り値": []
# }
@pytest.mark.parametrize("command", ["backfill", "backfill-bitflyer", "backfill-fxcm"])
def test_import_commands_wait_longer(tmp_path, monkeypatch, command):
    text = DEFAULT.read_text(encoding="utf-8")
    db = (tmp_path / "data" / "fx.sqlite3").as_posix()
    text = text.replace('"data/fx_trader.sqlite3"', json.dumps(db))
    path = tmp_path / "config.toml"
    path.write_text(text.replace("history_days = 2100", "history_days = 1"), encoding="utf-8")
    seen = []

    class Recording(Store):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            seen.append(_busy_timeout_ms(self))

    monkeypatch.setattr(cli, "Store", Recording)

    def get(url, params):
        return [] if "getexecutions" in url else {"status": 0, "data": []}

    def download(url):
        raise cli.fxcm.SourceError("テストでは取得しません")

    cli.main(
        ["--config", str(path), command],
        get=get,
        download=download,
        now_ms=1_700_000_000_000,
        sleep=lambda seconds: None,
    )

    assert seen == [60_000]
