# {
#   "責務": {"features_v2_fixture": "特徴の版2の列と値を、合成の足から作って保存する"},
#   "補足": [
#     "保存した値は、版3で群を空にした特徴が版2と同じことの確認に使います",
#     "保存は特徴の版が2のコードだけで行います。版を上げた後は作り直しません",
#     "合成の足は、保存した条件と乱数の種だけで作り直せます",
#     "保存の実行: .venv/Scripts/python.exe tests/predict/features_v2_fixture.py"
#   ]
# }
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from fx_trader.models import MINUTE_MS, to_ms
from fx_trader.predict.features import FEATURE_VERSION, build_features
from fx_trader.predict.series import Series

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "features_v2.npz"
# 合成の足の条件。gapsは足を除く区間の[最初の分, 本数]、flatは値を動かさない区間の[最初の分, 本数]
PARAMETERS = {
    # 月曜日の0時(UTC)
    "start_ms": to_ms(datetime(2026, 3, 2, tzinfo=UTC)),
    "minutes": 5760,
    "step_min": 5,
    "symbols": {
        "USD_JPY": {
            "seed": 11,
            "base": 150.0,
            "gaps": [[700, 1], [1500, 300], [3001, 3]],
            "flat": [[2000, 600]],
        },
        "EUR_JPY": {"seed": 12, "base": 163.0, "gaps": [[900, 20], [4100, 1]], "flat": []},
        "GBP_JPY": {"seed": 13, "base": 190.0, "gaps": [[4500, 60]], "flat": []},
    },
    "target": "USD_JPY",
}


# {
#   "責務": {"fixture_series": "条件と乱数の種から、1銘柄の合成の1分足を作る"},
#   "処理": [
#     "種から、終値の歩み、高値と安値の幅、スプレッドを作る",
#     "指定の区間は、4つの価格を同じ値にする",
#     "指定の区間の足を除く"
#   ],
#   "引数": {
#     "start_ms": "最初の足の開始", "minutes": "除く前の足の数",
#     "symbol": "seed、base、gaps、flatを持つ銘柄の条件"
#   },
#   "戻り値": {"series": "合成の1分足"}
# }
def fixture_series(start_ms: int, minutes: int, symbol: dict) -> Series:
    random = np.random.default_rng(symbol["seed"])
    close = symbol["base"] + np.cumsum(random.normal(0.0, 0.02, minutes))
    open_ = np.concatenate((close[:1], close[:-1]))
    high = np.maximum(open_, close) + random.uniform(0.0, 0.01, minutes)
    low = np.minimum(open_, close) - random.uniform(0.0, 0.01, minutes)
    spread = random.uniform(0.001, 0.03, minutes)
    for first, count in symbol["flat"]:
        part = slice(first, first + count)
        for values in (open_, high, low, close):
            values[part] = close[first]
    keep = np.ones(minutes, dtype=bool)
    for first, count in symbol["gaps"]:
        keep[first : first + count] = False
    ts = start_ms + np.arange(minutes, dtype=np.int64) * MINUTE_MS
    return Series(*(values[keep] for values in (ts, open_, high, low, close, spread)))


# {
#   "責務": {"fixture_inputs": "条件から、build_featuresの引数を作る"},
#   "処理": ["全部の銘柄の足を作り、対象と他の銘柄に分ける"],
#   "引数": {"parameters": "PARAMETERSの形の条件"},
#   "戻り値": ["対象の足", "予測の間隔(分)", "他の銘柄の名前と足"]
# }
def fixture_inputs(parameters: dict) -> tuple[Series, int, dict[str, Series]]:
    series = {
        name: fixture_series(parameters["start_ms"], parameters["minutes"], symbol)
        for name, symbol in parameters["symbols"].items()
    }
    target = series.pop(parameters["target"])
    return target, parameters["step_min"], series


# {
#   "責務": {"save_fixture": "今の特徴を作り、条件と一緒に保存する"},
#   "処理": ["特徴の版が2か調べる", "特徴を作る", "名前、時刻、行列、位置、条件を圧縮して保存する"],
#   "引数": {"path": "保存先のnpz"},
#   "戻り値": [],
#   "副作用": {"ファイル": "保存先を作る"},
#   "エラー": {"RuntimeError": "特徴の版が2でない"}
# }
def save_fixture(path: Path = FIXTURE) -> None:
    if FEATURE_VERSION != 2:
        raise RuntimeError(f"版2の値は、版2のコードだけで保存します: 今の版 {FEATURE_VERSION}")
    series, step_min, others = fixture_inputs(PARAMETERS)
    features = build_features(series, step_min=step_min, others=others)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        names=np.array(features.names),
        ts_ms=features.ts_ms,
        matrix=features.matrix,
        index=features.index,
        parameters=np.array(json.dumps(PARAMETERS)),
    )


if __name__ == "__main__":
    save_fixture()
