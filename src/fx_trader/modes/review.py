# {
#   "責務": {"modes.review": "見直しが必要な時に、原因の調査用の資料を作る"},
#   "補足": [
#     "内容は、停止の理由、取引一覧、成績、予測の当たり方、設定、モデルの版です",
#     "APIキーと口座の番号は、この部品が扱う型に含まれないので、資料に入りません",
#     "利用者がこの資料を使って、Claudeに原因の調査を依頼します",
#     "ソフトがClaudeを呼び出すことはありません",
#     "保存先は data/reports/review/ です。呼ぶ側が保存先のフォルダを渡します"
#   ]
# }
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fx_trader.ledger.analytics import direction_metrics, trade_metrics
from fx_trader.ledger.records import SCOPE_ALL, to_dict
from fx_trader.modes.manager import ModeManager
from fx_trader.modes.promotion import ModeData


# {
#   "責務": {"review_bundle": "対象の調査用の資料を、JSONにできる辞書で返す"},
#   "処理": [
#     "モード、理由、停止の時刻、該当の記録、モデルの版、設定を集める",
#     "対象の取引の一覧と、口座ごとの損益の指標を求める",
#     "対象の予測の方向の指標を求める"
#   ],
#   "引数": {
#     "manager": "モードの管理", "scope": "allか銘柄", "now_ms": "時刻", "data": "取引と予測の結果"
#   },
#   "戻り値": {"body": "資料の辞書"}
# }
def review_bundle(manager: ModeManager, scope: str, now_ms: int, data: ModeData) -> dict[str, Any]:
    item = manager.state.scope(scope)
    model_ms, version = manager.state.model_of(scope)
    trades = [t for t in data.trades if scope == SCOPE_ALL or t.symbol == scope]
    pairs = [p for p in data.pairs if scope == SCOPE_ALL or p[0].symbol == scope]
    metrics = {
        account: trade_metrics([t for t in trades if t.account == account])
        for account in sorted({t.account for t in trades})
    }
    return {
        "scope": scope,
        "made_ms": now_ms,
        "mode": item.mode,
        "approved": item.approved,
        "reasons": list(item.reasons),
        "stops": list(item.stops_ms),
        "blocked": manager.state.blocked(scope),
        "hits": [[ts, code] for ts, code in manager.state.hits.get(scope, [])],
        "model_version": version,
        "model_fixed_ms": model_ms,
        "config": asdict(manager.config),
        "trades": [to_dict(t) for t in trades],
        "trade_metrics": metrics,
        "direction": direction_metrics(pairs),
    }


# {
#   "責務": {"write_review": "調査用の資料をJSONのファイルに書く"},
#   "処理": ["フォルダを作り、対象と時刻を名前にしたファイルに書く"],
#   "引数": {
#     "directory": "保存先のフォルダ", "manager": "モードの管理", "scope": "allか銘柄",
#     "now_ms": "時刻", "data": "取引と予測の結果"
#   },
#   "戻り値": {"path": "書いたファイル"}
# }
def write_review(
    directory: Path, manager: ModeManager, scope: str, now_ms: int, data: ModeData
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"review-{scope}-{now_ms}.json"
    body = review_bundle(manager, scope, now_ms, data)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return path
