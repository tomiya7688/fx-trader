# {
#   "責務": {"splits": "予測の時刻の行を、時間の順に学習、補正、検証、最終確認の期間に分ける"}
# }
from dataclasses import dataclass

import numpy as np

from fx_trader.models import MINUTE_MS

_DAY_MS = 86_400_000


# {
#   "責務": {"Fold": "1回分の検証で使う行の番号を保持する"},
#   "フィールド": {
#     "train": "学習の行の番号(int64、昇順)", "calibrate": "自信の補正の行の番号",
#     "test": "検証の行の番号"
#   }
# }
@dataclass(frozen=True, eq=False)
class Fold:
    train: np.ndarray
    calibrate: np.ndarray
    test: np.ndarray


# {
#   "責務": {"walk_forward": "期間を検証の長さずつずらした分割を作る"},
#   "処理": [
#     "最後の検証の終わりを最終確認の期間の開始にそろえて、入る分割の数を求める",
#     "古い順に、学習、補正、検証の期間の行を選ぶ",
#     "正解の期間が次の区間の開始に届く行を除く",
#     "どれかの区間が空の分割は捨てる"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻のUTCエポックミリ秒(昇順)", "train_days": "学習の日数",
#     "calibrate_days": "補正の日数", "test_days": "検証の日数",
#     "embargo_min": "区間の境目で空ける分。時間幅と約定の遅れの合計以上",
#     "holdout_start_ms": "最終確認の期間の開始。trials.holdout_startで固定した値"
#   },
#   "戻り値": {"folds": "古い順の分割。期間が足りなければ空の一覧"},
#   "補足": [
#     "検証の期間の次の区間は最終確認の期間なので、その開始に届く検証の行も除きます",
#     "分割の数に満たない半端な期間は、先頭の側で使わずに残します"
#   ]
# }
def walk_forward(
    ts_ms: np.ndarray,
    *,
    train_days: int,
    calibrate_days: int,
    test_days: int,
    embargo_min: int,
    holdout_start_ms: int,
) -> list[Fold]:
    if not len(ts_ms):
        return []
    train_ms = train_days * _DAY_MS
    calibrate_ms = calibrate_days * _DAY_MS
    test_ms = test_days * _DAY_MS
    embargo_ms = embargo_min * MINUTE_MS
    count = (holdout_start_ms - int(ts_ms[0]) - train_ms - calibrate_ms) // test_ms
    folds = []
    # 後ろから何番目かを大きい方から数えると、古い順になる
    for back in range(count, 0, -1):
        test_start = holdout_start_ms - back * test_ms
        calibrate_start = test_start - calibrate_ms
        fold = Fold(
            _between(ts_ms, calibrate_start - train_ms, calibrate_start - embargo_ms),
            _between(ts_ms, calibrate_start, test_start - embargo_ms),
            _between(ts_ms, test_start, min(test_start + test_ms, holdout_start_ms - embargo_ms)),
        )
        if len(fold.train) and len(fold.calibrate) and len(fold.test):
            folds.append(fold)
    return folds


# {
#   "責務": {"holdout_rows": "最終確認の期間の行の番号を返す"},
#   "処理": ["境目以上の時刻の行を選ぶ"],
#   "引数": {
#     "ts_ms": "予測の時刻(昇順)",
#     "holdout_start_ms": "最終確認の期間の開始。trials.holdout_startで固定した値"
#   },
#   "戻り値": {"rows": "行の番号(int64、昇順)。該当する行がなければ長さ0"}
# }
def holdout_rows(ts_ms: np.ndarray, holdout_start_ms: int) -> np.ndarray:
    first = np.searchsorted(ts_ms, holdout_start_ms)
    return np.arange(first, len(ts_ms), dtype=np.int64)


# {
#   "責務": {"_between": "指定の時刻の範囲に入る行の番号を返す"},
#   "処理": ["範囲の両端の位置を二分探索で求める"],
#   "引数": {"ts_ms": "予測の時刻(昇順)", "start_ms": "開始(含む)", "end_ms": "終了(含まない)"},
#   "戻り値": {"rows": "行の番号(int64)。範囲が空なら長さ0"}
# }
def _between(ts_ms: np.ndarray, start_ms: int, end_ms: int) -> np.ndarray:
    first, stop = np.searchsorted(ts_ms, (start_ms, end_ms))
    return np.arange(first, stop, dtype=np.int64)
