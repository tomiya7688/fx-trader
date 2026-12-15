"""予想の精度の段階A: 実行の計画を出すだけの起動口(フル実行はしない)。

設計: docs/verification/20261215-prediction-accuracy-preregistration.md
データの読込と特徴の作成は、足ごとの集約が決まってから足す(未実装)。
共通キューで走らせる時の起動コマンドの例を印字する。
"""

import argparse
import json

from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict.features import FEATURE_GROUPS


# {
#   "責務": {"main": "段階Aの計画(予想器の数・期間・足・群)を印字し、キュー経由の起動例を示す"},
#   "処理": ["引数を読む", "予想器の数と期間を集めてJSONで印字", "キューの起動例を印字"],
#   "引数": [],
#   "戻り値": {"code": "終了コード0"}
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset", choices=["fx", "crypto"], default="fx")
    a = ap.parse_args()
    plan = {
        "asset": a.asset,
        "period_start_ms": sa.period_start_ms(a.asset),
        "holdout_ms": sa.HOLDOUT_MS,
        "reps": list(sa.REPS),
        "frames": list(sa.FRAMES),
        "groups": list(FEATURE_GROUPS),
        "n_family": sa.N_FAMILY,
        "predictor_count": sa.predictor_count(),
        "min_bars": sa.MIN_BARS,
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    print(
        "キューの起動例: pwsh E:/projects/small_projects/shared-queue/Invoke-SharedQueue.ps1 "
        "-Resource gpu-training -Project fx_trader -WorkDir <作業dir> "
        f"-Command 'python scripts/research/accuracy_stage_a_run.py --asset {a.asset}'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
