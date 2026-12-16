"""予想の精度の段階A: 計画の表示、小さな合成入力での動作確認、測定の実行口。

設計: docs/verification/20261215-prediction-accuracy-preregistration.md
既定は計画の表示だけ。--smoke は合成データ(DBを読まない)で全経路を通す確認。
--execute は実データの測定で、共通キュー(gpu-training)経由で走らせる(今回は実行しない)。
保留(2026-08-29以降)の行は、どの経路でも読まない。
--execute は予想をコンパクト(npz、1組1ファイル)で DEFAULT_PRED_DIR(Fドライブ)か --pred-dir に保存する。
保存後のサイズは scripts/research/check_stage_a_preds.py で確認する(設計: docs/features/stage-a-trader.md)。
"""

import argparse
import json

import numpy as np

from fx_trader.models import MINUTE_MS
from fx_trader.predict import accuracy_stage_a as sa
from fx_trader.predict import accuracy_stage_a_data as da
from fx_trader.predict.features import FEATURE_GROUPS
from fx_trader.predict.series import Series

DEFAULT_PRED_DIR = "F:/fx_trader/data/stage_a_preds"  # Fドライブ(空き約5.2TB)。リポジトリの外なので.gitignore対象外


# {
#   "責務": {"resolve_pred_dir": "予想の保存先を決める(未指定なら既定のFドライブ)"},
#   "処理": ["Noneなら DEFAULT_PRED_DIR、指定があればそのまま"],
#   "引数": {"given": "--pred-dir の値またはNone"},
#   "戻り値": {"dir": "保存先フォルダ"}
# }
def resolve_pred_dir(given):
    return DEFAULT_PRED_DIR if given is None else given


# {
#   "責務": {"smoke": "合成の1分足(約2年、DBなし)で、足・特徴・歩進・検定・補正の全経路を小さく通す"},
#   "処理": ["ランダムウォークの1分足を作る", "4時間足・3つの持ち方・1つの群で run_symbol", "状態ごとの組の数を返す"],
#   "引数": [],
#   "戻り値": {"counts": "状態名→組の数"}
# }
def smoke() -> dict:
    n = 60 * 24 * 760
    rng = np.random.default_rng(0)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    start = int(np.datetime64("2021-06-01T00:00", "ms").astype(np.int64))
    ts = start + MINUTE_MS * np.arange(n, dtype=np.int64)
    series = Series(ts, close, close * 1.0002, close * 0.9998, close, np.zeros(n))
    res = da.run_symbol(
        series, "crypto", "SYNTH", frames=("4h",), reps=("bin2", "bin3", "level"),
        groups=("session",), min_train=100, min_half=20, boot=200,
    )  # fmt: skip
    counts: dict[str, int] = {}
    for c in res["family"]["cells"]:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    return counts


# {
#   "責務": {"build_parser": "引数の定義を作る(読み取りと既定値をテストできるよう、実行から分ける)"},
#   "処理": ["資産・smoke・execute・db・出力・予想の保存先の引数を定義する", "--execute の保存先は --pred-dir、未指定ならFドライブの既定(コンパクト保存)"],
#   "引数": [],
#   "戻り値": {"parser": "ArgumentParser"}
# }
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--asset",
        choices=["fx", "crypto"],
        default="fx",
        help="計画の表示用(--executeは両方を回す)",
    )
    ap.add_argument("--smoke", action="store_true", help="合成データで全経路を確認(DBを読まない)")
    ap.add_argument("--execute", action="store_true", help="実データの測定(キュー経由で実行)")
    ap.add_argument("--db", default=da.DEFAULT_DB)
    ap.add_argument("--out", default="results/prediction_accuracy/stage_a.json")
    ap.add_argument(
        "--pred-dir",
        default=None,
        help=f"予想をコンパクト(npz)で保存するフォルダ。--execute で未指定なら {DEFAULT_PRED_DIR}",
    )
    return ap


# {
#   "責務": {"main": "計画の印字、または --smoke / --execute の実行"},
#   "処理": ["引数を読む", "smokeなら合成で確認して終了", "executeなら実データを測ってJSONに書く(--pred-dirがあれば予想も保存)", "既定は計画とキューの起動例を印字"],
#   "引数": [],
#   "戻り値": {"code": "終了コード0"}
# }
def main() -> int:
    a = build_parser().parse_args()
    if a.smoke:
        print(json.dumps({"smoke": smoke()}, ensure_ascii=False))
        return 0
    if a.execute:
        # 補正(BH)はFXと暗号資産を合わせて1回だけ(事前登録: 分母3,720の全組で全体1回)
        res = da.run_stage_a(
            a.db,
            ["fx", "crypto"],
            out_path=a.out,
            pred_dir=resolve_pred_dir(a.pred_dir),
            pred_format="compact",
        )
        print(
            json.dumps(
                {
                    f"{k}/{s}": v.get("status", "完了")
                    for k, b in res["assets"].items()
                    for s, v in b["symbols"].items()
                },
                ensure_ascii=False,
            )
        )
        return 0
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
        f"-Command 'python scripts/research/accuracy_stage_a_run.py --execute'"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
