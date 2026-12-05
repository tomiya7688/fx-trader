"""常駐する処理の一覧(config/services.toml)を読む。"""

import tomllib
from dataclasses import dataclass
from pathlib import Path


# {
#   "責務": {"Service": "常駐する処理1つの定義"},
#   "フィールド": {"name": "識別名", "title": "表示名", "args": "python -m fx_trader の後の引数", "freshness": "保存の新しさを見る行の名前(空なら見ない)", "quiet_with": "(自分の行, 照合する行, 取得元)の組。取得元も止まっていれば先方の停止とみなす"}
# }
@dataclass(frozen=True)
class Service:
    name: str
    title: str
    args: tuple[str, ...]
    freshness: tuple[str, ...] = ()
    quiet_with: tuple[tuple[str, str, str], ...] = ()


# {
#   "責務": {"load_registry": "一覧のTOMLを読み、Serviceの並びにする"},
#   "処理": ["[[service]] の表を順に読む", "freshness が無ければ空にする"],
#   "引数": {"path": "TOMLのパス"},
#   "戻り値": ["Serviceのリスト(ファイルの順)"]
# }
def load_registry(path: Path) -> list[Service]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    return [
        Service(
            name=row["name"],
            title=row["title"],
            args=tuple(row["args"]),
            freshness=tuple(row.get("freshness", ())),
            quiet_with=tuple(tuple(pair) for pair in row.get("quiet_with", ())),
        )
        for row in data["service"]
    ]
