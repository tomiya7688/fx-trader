# {
#   "責務": {"compare_guard": "互換の入口。比べは predict.compare に統合済みで、同じ関数名で呼ぶ"},
#   "補足": [
#     "乱数基準と試行数の補正、合図の重みの有無は predict.compare が持ちます",
#     "ここは重みを使う既定と、試行の種類 compare_guard だけを足します",
#     "コマンド compare-guard は、compare --random-runs の別名です"
#   ]
# }
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fx_trader.market_hours import Exchange
from fx_trader.predict import compare
from fx_trader.predict.config import PredictConfig
from fx_trader.storage import Store


# {
#   "責務": {"compare_versions": "前と後の版を、重みを使う既定で compare.compare_versions に渡す"},
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "before": "前の版の名前", "after": "後の版の名前", "exchanges": "取引所の表",
#     "random_runs": "乱数売買の回数。0なら行わない", "seed": "乱数の種",
#     "weight_before": "前の版で合図の重みを使うか", "weight_after": "後の版で使うか"
#   },
#   "戻り値": {"result": "pairs(組ごとの成績、random、guard)とcount(組の数)"},
#   "エラー": {"ValueError": "組が合わない、重なりがない、合図か価格がない、手数料の設定がない"}
# }
def compare_versions(
    store: Store,
    root: Path,
    config: PredictConfig,
    before: Sequence[str],
    after: Sequence[str],
    exchanges: Mapping[str, Exchange] | None = None,
    random_runs: int = 0,
    seed: int = 0,
    weight_before: bool = True,
    weight_after: bool = True,
) -> dict[str, Any]:
    result = compare.compare_versions(
        store,
        root,
        config,
        before,
        after,
        exchanges,
        random_runs,
        seed,
        weight_before,
        weight_after,
    )
    return {"pairs": result["pairs"], "count": len(result["pairs"])}


# {
#   "責務": {"run_compare": "前と後の版を比べて、試行を compare_guard の種類で1件記録する"},
#   "引数": {
#     "store": "価格と試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "before": "前の版の名前", "after": "後の版の名前", "now_ms": "現在のUTCエポックミリ秒",
#     "exchanges": "取引所の表", "random_runs": "乱数売買の回数", "seed": "乱数の種",
#     "weight_before": "前の版で重みを使うか", "weight_after": "後の版で使うか"
#   },
#   "戻り値": {"record": "保存した試行の内容。pair_countを足す"},
#   "副作用": {"データベース": "kind=compare_guardの試行を1件保存する"},
#   "エラー": {"ValueError": "compare_versionsと同じ。失敗は試行に記録して、ValueErrorで伝える"}
# }
def run_compare(
    store: Store,
    root: Path,
    config: PredictConfig,
    before: Sequence[str],
    after: Sequence[str],
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    random_runs: int = 0,
    seed: int = 0,
    weight_before: bool = True,
    weight_after: bool = True,
) -> dict[str, Any]:
    record = compare.run_compare(
        store,
        root,
        config,
        before,
        after,
        now_ms,
        exchanges,
        random_runs,
        seed,
        weight_before,
        weight_after,
        kind="compare_guard",
    )
    if record["status"] != "ok":
        raise ValueError(record["reason"])
    return record
