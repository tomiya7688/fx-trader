# {
#   "責務": {"runtime.resident": "常駐の仮想運用が使う版を、一度だけ決めて固定する"},
#   "補足": [
#     "版が変わると昇格の期間が始めからになるため、選び直しません",
#     "選び直す時は固定のファイルを消します",
#     "版は、常駐のpaperの判定の口座の版にします。昇格の基準C7は同じ版の2口座を見るためです"
#   ]
# }
import json
import logging
import os
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path

from fx_trader.paper.account import JUDGE
from fx_trader.paper.runner import _load_history
from fx_trader.paper.signals import day_plan
from fx_trader.paper.store import PaperStore, open_market_readonly
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.sessions import trading_day

_logger = logging.getLogger("fx_trader")
# 版が無い間に、版を調べ直す間隔
_POLL_MS = 60_000


# {
#   "責務": {"VersionWatch": "版が無い間の運転を止めずに、版が決まったかを調べる"},
#   "フィールド": {
#     "versions": "決まった版の一覧。まだ無ければ空",
#     "_find": "版の一覧を返す関数", "_clock": "現在の時刻を返す関数",
#     "_last_ms": "最後に調べ始めた時刻", "_thread": "調べている別スレッド"
#   }
# }
class VersionWatch:
    # {
    #   "責務": {"__init__": "探索の関数と時計を持つ。最初の探索は呼ぶ側が済ませている"},
    #   "引数": {"find": "版の一覧を返す関数", "clock": "現在の時刻を返す関数"},
    #   "戻り値": []
    # }
    def __init__(self, find: Callable[[], list[str]], clock: Callable[[], int]) -> None:
        self.versions: list[str] = []
        self._find = find
        self._clock = clock
        self._last_ms = clock()
        self._thread: threading.Thread | None = None

    # {
    #   "責務": {"__call__": "版が決まっていればTrueを返し、間隔を過ぎていれば調べ始める"},
    #   "処理": ["探索は時間がかかるので、生存記録を止めないように別スレッドで動かす"],
    #   "引数": {},
    #   "戻り値": {"found": "版が決まっていればTrue"}
    # }
    def __call__(self) -> bool:
        if self.versions:
            return True
        if self._thread is not None and self._thread.is_alive():
            return False
        now_ms = self._clock()
        if now_ms - self._last_ms >= _POLL_MS:
            self._last_ms = now_ms
            self._thread = threading.Thread(target=self._search, daemon=True)
            self._thread.start()
        return False

    # {
    #   "責務": {"_search": "版を1回調べる"},
    #   "処理": ["失敗は記録して、次の間隔でやり直す。常駐は止めない"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def _search(self) -> None:
        try:
            self.versions = list(self._find())
        except Exception:
            _logger.exception("版を調べられません")


# {
#   "責務": {"_history": "組み合わせの選び直しに使うpaperの日の記録を読む"},
#   "処理": ["読み取り専用で開く。記録が無い時は空にする"],
#   "引数": {"paper_db_path": "paperの記録の場所"},
#   "戻り値": {"history": "日の記録の一覧"}
# }
def _history(paper_db_path: Path) -> list[dict]:
    if not paper_db_path.is_file():
        return []
    with closing(PaperStore.read_only(paper_db_path)) as paper:
        return _load_history(paper)


# {
#   "責務": {"pinned_versions": "固定した版の一覧を返す。無ければ今の判定の口座の版を固定する"},
#   "処理": [
#     "固定のファイルがあれば、その版を返す",
#     "無ければ、今の取引日のpaperと同じ決め方で、判定の口座の版を求める",
#     "運転は取得元が1つなので、版が最も多い取得元の版だけにする",
#     "版があれば固定のファイルに書く。無ければ書かずに空を返す"
#   ],
#   "引数": {
#     "pin_path": "固定のファイル", "db_path": "価格と試行の記録", "paper_db_path": "paperの記録",
#     "models_root": "模型の保存先", "predict_config": "予測の設定",
#     "symbols": "対象の(取得元, 銘柄)", "now_ms": "現在の時刻"
#   },
#   "戻り値": {"versions": "版の名前の一覧。決められない時は空"},
#   "副作用": {"ファイル": "固定のファイルを作る"},
#   "エラー": {"ValueError": "固定のファイルが壊れている", "sqlite3.Error": "記録を読めない"}
# }
def pinned_versions(
    pin_path: Path,
    *,
    db_path: Path,
    paper_db_path: Path,
    models_root: Path,
    predict_config: PredictConfig,
    symbols: Sequence[tuple[str, str]],
    now_ms: int,
) -> list[str]:
    if pin_path.is_file():
        found = json.loads(pin_path.read_text(encoding="utf-8"))
        versions = found.get("versions") if isinstance(found, dict) else None
        if not versions or not all(isinstance(item, str) for item in versions):
            raise ValueError(f"版の固定のファイルが不正です: {pin_path}")
        return versions
    day = int(trading_day(now_ms))
    with open_market_readonly(db_path) as market:
        plan = day_plan(market, models_root, predict_config, symbols, day, _history(paper_db_path))
    judged = plan.accounts.get(JUDGE, ())
    if not judged:
        return []
    source = Counter(item.source for item in judged).most_common(1)[0][0]
    versions = [item.version for item in judged if item.source == source]
    # 書きかけのファイルを残さないように、別名で書いてから置き換える
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    partial = pin_path.with_suffix(".tmp")
    partial.write_text(json.dumps({"day": day, "versions": versions}), encoding="utf-8")
    os.replace(partial, pin_path)
    return versions
