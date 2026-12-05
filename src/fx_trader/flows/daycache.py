"""終わった日の計算結果を保存し、材料が同じなら使い回します。"""

import hashlib
import json
import os
import sqlite3
from pathlib import Path

# 保存の形を変えたら上げます
FORMAT = 1
# 測る範囲の終わりから、記録の書き込みが落ち着くまで待つ秒
SEAL_MARGIN_S = 600


# {
#   "責務": {"digest": "ファイルの中身と追加の値から、保存の鍵を作る"},
#   "処理": ["改行の形をそろえて名前の順にファイルを足す", "追加の値は鍵順のJSONで足す"],
#   "引数": {"files": "結果を決めるファイル", "extra": "結果を決めるほかの値"},
#   "戻り値": ["鍵(16進の文字列)"],
#   "エラー": ["ファイルが無ければFileNotFoundError"]
# }
def digest(files: list[Path], extra: dict) -> str:
    found = hashlib.sha256(f"format={FORMAT}".encode())
    for path in sorted(files, key=lambda p: (p.name, p.as_posix())):
        body = path.read_bytes().replace(b"\r\n", b"\n")
        found.update(f"\0{path.name}\0{len(body)}\0".encode())
        found.update(body)
    found.update(json.dumps(extra, sort_keys=True, ensure_ascii=False).encode())
    return found.hexdigest()


# {
#   "責務": {"endpoints": "1銘柄の記録の、範囲の中の最初と最後の受け取り時刻を返す"},
#   "処理": ["索引の端を1行ずつ引く。範囲の行は数えない"],
#   "引数": {
#     "link": "記録の接続", "table": "ticksかtops", "symbol": "銘柄",
#     "low_ms": "範囲の最初", "high_ms": "範囲の終わり(含まない)"
#   },
#   "戻り値": ["[最初, 最後]。行が無ければ空"],
#   "補足": [
#     "行数の確認は範囲を読むのと同じ時間がかかるため、端だけを見ます",
#     "範囲の中ほどだけを書き換えた記録は見分けられません。その時は作り直しを指定します"
#   ]
# }
def endpoints(
    link: sqlite3.Connection, table: str, symbol: str, low_ms: int, high_ms: int
) -> list[int]:
    if table not in ("ticks", "tops"):
        raise ValueError(f"知らない表です: {table}")
    found = []
    for order in ("ASC", "DESC"):
        row = link.execute(
            f"SELECT recv_ms FROM {table} WHERE symbol=? AND recv_ms>=? AND recv_ms<? "
            f"ORDER BY recv_ms {order} LIMIT 1",
            (symbol, low_ms, high_ms),
        ).fetchone()
        if row is None:
            return []
        found.append(int(row[0]))
    return found


# {
#   "責務": {"sealed": "測る範囲が終わり、結果を保存してよいかを返す"},
#   "引数": {"window_end_s": "範囲の終わりの秒", "now_s": "今の秒"},
#   "戻り値": ["保存してよければTrue"]
# }
def sealed(window_end_s: int, now_s: float) -> bool:
    return now_s >= window_end_s + SEAL_MARGIN_S


# {
#   "責務": {"load": "鍵が同じ保存を読む"},
#   "引数": {"path": "保存のファイル", "key": "今の鍵"},
#   "戻り値": ["日の行の列。無いか、壊れているか、鍵が違えばNone"]
# }
def load(path: Path, key: str) -> list | None:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        return found["rows"] if found["key"] == key else None
    except OSError, ValueError, KeyError, TypeError:
        return None


# {
#   "責務": {"store": "日の行を鍵と一緒に保存する"},
#   "処理": ["別の名前に書いてから置き換え、途中で止まっても壊れた保存を残さない"],
#   "引数": {"path": "保存のファイル", "key": "鍵", "rows": "日の行の列"},
#   "戻り値": [],
#   "副作用": ["ファイルを書きます"]
# }
def store(path: Path, key: str, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    part.write_text(json.dumps({"key": key, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    os.replace(part, path)
