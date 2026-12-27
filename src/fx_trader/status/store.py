# {
#   "責務": {"status.store": "状態のスナップショットと、画面からの操作の依頼を、SQLiteに保存する"},
#   "補足": [
#     "取引の処理は、publishでスナップショットを書き、claimで依頼を受け取り、finishで結果を書く",
#     "画面は snapshot と requests を読み、add_request で依頼を書きます",
#     "60秒を過ぎた依頼は無効です。claim は無効な依頼を返さず、finish も受け付けません",
#     "記録(ledger)のファイルとは別にして、画面の書き込みが記録の追記と混ざらないようにします"
#   ]
# }
import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from fx_trader.status.snapshot import (
    Snapshot,
    StatusDataError,
    snapshot_from_dict,
    snapshot_to_dict,
)

# 依頼が有効な長さ(ミリ秒)。これを過ぎた依頼は実行しない
REQUEST_TTL_MS = 60_000
# 取引の処理の応答と価格の受信が、この長さ以上ない場合に「停止中」「古い」と表示する(ミリ秒)
STALE_MS = 10_000
# 依頼の状態。待機中、実行中、実行済み、失敗、期限切れ
PENDING, CLAIMED, DONE, FAILED, EXPIRED = "pending", "claimed", "done", "failed", "expired"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1), updated_ms INTEGER NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, params TEXT NOT NULL,
    created_ms INTEGER NOT NULL, status TEXT NOT NULL, result TEXT NOT NULL DEFAULT '',
    finished_ms INTEGER
);
"""


# {
#   "責務": {"Request": "画面からの操作の依頼1件を保持する"},
#   "フィールド": {
#     "id": "依頼の番号", "kind": "操作の名前", "params": "操作の引数",
#     "created_ms": "依頼の時刻", "status": "待機中、実行中、実行済み、失敗、期限切れのどれか",
#     "result": "結果の文", "finished_ms": "結果が決まった時刻。決まっていなければNone"
#   }
# }
@dataclass(frozen=True)
class Request:
    id: int
    kind: str
    params: dict[str, Any]
    created_ms: int
    status: str
    result: str
    finished_ms: int | None


# {
#   "責務": {"StatusStore": "状態のスナップショットと依頼を持つSQLiteの1ファイルを扱う"},
#   "処理": ["表を作る", "スナップショットを保存する", "依頼を追加し、受け取り、結果を書く"]
# }
class StatusStore:
    # {
    #   "責務": {"__init__": "データベースを開き、表を用意する"},
    #   "処理": ["親フォルダを作る", "接続してWALと待ち時間を設定する", "表を作る"],
    #   "引数": {"path": "SQLiteファイルの場所", "busy_timeout_s": "他の書き込みを待つ最大の秒数"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "データベースを作る"}
    # }
    def __init__(self, path: Path, busy_timeout_s: float = 5.0) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=busy_timeout_s)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(_SCHEMA)

    # {
    #   "責務": {"__enter__": "with文で自身を使えるようにする"},
    #   "処理": ["自身を返す"],
    #   "引数": {},
    #   "戻り値": {"store": "自身"}
    # }
    def __enter__(self) -> StatusStore:
        return self

    # {
    #   "責務": {"__exit__": "with文の終わりに接続を閉じる"},
    #   "処理": ["closeを呼ぶ"],
    #   "引数": {"exc": "例外の情報"},
    #   "戻り値": []
    # }
    def __exit__(self, *exc: object) -> None:
        self.close()

    # {
    #   "責務": {"close": "接続を閉じる"},
    #   "処理": ["接続を閉じる"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def close(self) -> None:
        self._db.close()

    # {
    #   "責務": {"publish": "スナップショットを保存する。前のスナップショットは置き換える"},
    #   "処理": ["JSONにして、1行だけの表に書く"],
    #   "引数": {"snapshot": "スナップショット", "now_ms": "公開の時刻。画面は応答の時刻とする"},
    #   "戻り値": []
    # }
    def publish(self, snapshot: Snapshot, now_ms: int) -> None:
        body = json.dumps(snapshot_to_dict(snapshot))
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO snapshot (id, updated_ms, body) VALUES (1, ?, ?)",
                (now_ms, body),
            )

    # {
    #   "責務": {"snapshot": "最後に公開されたスナップショットを返す"},
    #   "処理": ["1行を読み、スナップショットに戻す"],
    #   "引数": {},
    #   "戻り値": {"found": "(公開の時刻, スナップショット)。まだ公開されていなければNone"},
    #   "エラー": {"StatusDataError": "保存内容を読めない"}
    # }
    def snapshot(self) -> tuple[int, Snapshot] | None:
        try:
            row = self._db.execute("SELECT updated_ms, body FROM snapshot WHERE id = 1").fetchone()
            if row is None:
                return None
            return int(row[0]), snapshot_from_dict(json.loads(row[1]))
        except (sqlite3.Error, ValueError) as error:
            raise StatusDataError(
                "状態の記録を読めません(データベースの読み取りに失敗しました)"
            ) from error

    # {
    #   "責務": {"add_request": "操作の依頼を待機中で追加する"},
    #   "処理": ["引数をJSONにして追加する"],
    #   "引数": {"kind": "操作の名前", "params": "操作の引数", "now_ms": "依頼の時刻"},
    #   "戻り値": {"request_id": "依頼の番号"}
    # }
    def add_request(self, kind: str, params: dict[str, Any], now_ms: int) -> int:
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO requests (kind, params, created_ms, status) VALUES (?, ?, ?, ?)",
                (kind, json.dumps(params), now_ms, PENDING),
            )
        return int(cursor.lastrowid)

    # {
    #   "責務": {"requests": "依頼を、依頼した順に返す"},
    #   "処理": ["番号の順に読み出す"],
    #   "引数": {},
    #   "戻り値": {"requests": "依頼の一覧"}
    # }
    def requests(self) -> list[Request]:
        cursor = self._db.execute(
            "SELECT id, kind, params, created_ms, status, result, finished_ms "
            "FROM requests ORDER BY id"
        )
        return [
            Request(row[0], row[1], json.loads(row[2]), row[3], row[4], row[5], row[6])
            for row in cursor
        ]

    # {
    #   "責務": {"expire": "60秒を過ぎた待機中の依頼を、期限切れにする"},
    #   "処理": ["依頼の時刻が60秒より前の待機中の依頼を、実行しない状態にする"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"count": "期限切れにした件数"}
    # }
    def expire(self, now_ms: int) -> int:
        with self._db:
            cursor = self._db.execute(
                "UPDATE requests SET status = ?, result = ?, finished_ms = ? "
                "WHERE status = ? AND created_ms < ?",
                (EXPIRED, "期限切れのため実行しません", now_ms, PENDING, now_ms - REQUEST_TTL_MS),
            )
        return cursor.rowcount

    # {
    #   "責務": {"claim": "実行する依頼を受け取る。期限切れの依頼は返さない"},
    #   "処理": ["期限切れにする", "待機中の依頼を実行中にして、依頼した順に返す"],
    #   "引数": {"now_ms": "現在の時刻"},
    #   "戻り値": {"requests": "実行する依頼。二度は返さない"}
    # }
    def claim(self, now_ms: int) -> list[Request]:
        self.expire(now_ms)
        claimed = []
        with self._db:
            for request in self.requests():
                if request.status != PENDING:
                    continue
                cursor = self._db.execute(
                    "UPDATE requests SET status = ? WHERE id = ? AND status = ?",
                    (CLAIMED, request.id, PENDING),
                )
                if cursor.rowcount == 1:
                    claimed.append(replace(request, status=CLAIMED))
        return claimed

    # {
    #   "責務": {"finish": "実行中の依頼の結果を書く"},
    #   "処理": ["実行中の依頼だけを、実行済みか失敗にする"],
    #   "引数": {
    #     "request_id": "依頼の番号", "ok": "成功したか", "message": "結果の文", "now_ms": "時刻"
    #   },
    #   "戻り値": {"updated": "結果を書けたか。期限切れなど、実行中でない依頼はFalse"}
    # }
    def finish(self, request_id: int, ok: bool, message: str, now_ms: int) -> bool:
        with self._db:
            cursor = self._db.execute(
                "UPDATE requests SET status = ?, result = ?, finished_ms = ? "
                "WHERE id = ? AND status = ?",
                (DONE if ok else FAILED, message, now_ms, request_id, CLAIMED),
            )
        return cursor.rowcount == 1
