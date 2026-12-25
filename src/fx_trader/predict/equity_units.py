# {
#   "責務": {"equity_units": "分割の情報から、分割の前の日の最小数量を調整後の株数で直す"},
#   "処理": [
#     "保存した分割の表を、end より前の分割だけにして読む",
#     "日ごとの最小数量を、基本の単位に、その日より後の分割の比の積を掛けて求める"
#   ],
#   "フィールド": {},
#   "補足": [
#     "保存価格は調整済み。分割の前の1株は、調整後の株数で比の分だけ多い",
#     "分割の日の当日には比を掛けない(日 < 分割の日 の時だけ掛ける)",
#     "end 以降の分割は読まず、その銘柄を unresolved で返す"
#   ]
# }
from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np


# {
#   "責務": {"min_unit_by_day": "日ごとの最小数量を、基本の単位と分割の表と調整の倍率から求める"},
#   "処理": [
#     "日ごとに基本の単位を入れた配列を作る",
#     "分割の各件について、その日の番号より前の日に比を掛ける",
#     "全日に調整の倍率を掛ける(保存価格が倍率の分だけ調整されている銘柄用)",
#     "比か倍率が有限で正でない時はエラーにする"
#   ],
#   "引数": {
#     "days": "日の番号の配列(昇順)",
#     "base_unit": "実際の1株(分割の前の株数)の単位。通常は1",
#     "splits": "(分割の日の番号, 比)の列。比は新しい株数/古い株数",
#     "factor": "保存価格の調整の倍率(実際の1単位が調整後の何株か)。倍率が無い銘柄は1.0"
#   },
#   "戻り値": {"units": "日ごとの最小数量の配列(同じ長さ)"},
#   "副作用": [],
#   "エラー": {"ValueError": "比か倍率が有限で正でない、または基本の単位が正でない"}
# }
def min_unit_by_day(
    days: np.ndarray,
    base_unit: float,
    splits: Sequence[tuple[int, float]],
    factor: float = 1.0,
) -> np.ndarray:
    if not (math.isfinite(base_unit) and base_unit > 0):
        raise ValueError(f"基本の単位が正ではありません: {base_unit}")
    if not (math.isfinite(factor) and factor > 0):
        raise ValueError(f"調整の倍率が正ではありません: {factor}")
    day_numbers = np.asarray(days, dtype=np.int64)
    units = np.full(len(day_numbers), float(base_unit))
    for split_day, ratio in splits:
        if not (math.isfinite(ratio) and ratio > 0):
            raise ValueError(f"分割の比が正ではありません: {ratio}")
        # 分割の日より前だけに比を掛ける。分割の日の当日は分割の後の株数の価格
        units = np.where(day_numbers < split_day, units * ratio, units)
    # 保留期間の分割は end より後にあるため、保存価格の全日に同じ倍率が掛かる
    return units * float(factor)


# {
#   "責務": {"lot_base_for": "銘柄の基本の単位を、上書きがあればその値、無ければ既定の単元で返す"},
#   "処理": [
#     "上書きの辞書に銘柄があれば、その値を基本の単位にする",
#     "無ければ市場の既定の単元を返す",
#     "上書きの値が有限で正でなければエラーにする"
#   ],
#   "引数": {
#     "symbol": "銘柄（例: 1321.T）",
#     "default": "市場の既定の単元（株数）",
#     "overrides": "銘柄 → 単元の上書き（口数。調整の倍率を掛ける前の値）。無ければ空の辞書"
#   },
#   "戻り値": {"base": "基本の単位（min_unit_by_day の base_unit に渡す値）"},
#   "副作用": [],
#   "エラー": {"ValueError": "上書きの値が有限で正でない"},
#   "補足": [
#     "1321.Tは1口に調整の倍率100を掛けると100調整株（1口の代金）になる",
#     "市場の単元100株に倍率を掛けると二重掛けになるため、上書きで1口を入れる",
#     "1306.Tの10口は運用会社の情報による（分割前も10口だったかは未確認）"
#   ]
# }
def lot_base_for(symbol: str, default: float, overrides: dict[str, float]) -> float:
    if symbol not in overrides:
        return float(default)
    value = float(overrides[symbol])
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"単元の上書きが正ではありません: {symbol} {value}")
    return value


# {
#   "責務": {"lot_units_by_day": "銘柄の日ごとの最小数量(調整後の株数)を求める"},
#   "処理": [
#     "lot_base_for で銘柄の基本の単位(上書きがあれば口数、無ければ市場の単元)を決める",
#     "min_unit_by_day に基本の単位と分割の表と倍率を渡し、日ごとの数量を求める"
#   ],
#   "引数": {
#     "days": "日の番号の配列(昇順)",
#     "default": "市場の既定の単元（株数）",
#     "symbol": "銘柄（例: 1306.T）",
#     "overrides": "銘柄 → 単元の上書き（口数。倍率を掛ける前の値）",
#     "splits": "(分割の日の番号, 比)の列",
#     "factor": "保存価格の調整の倍率。倍率が無い銘柄は1.0"
#   },
#   "戻り値": {"units": "日ごとの最小数量の配列（調整後の株数、days と同じ長さ）"},
#   "副作用": [],
#   "エラー": {"ValueError": "上書きの値、比、倍率のいずれかが有限で正でない"},
#   "補足": [
#     "上書き・分割・倍率を1回ずつ掛ける。二重掛けを防ぐため、単元の換算はこの関数だけで行う",
#     "symbol_series と equity_daily_run が共通で使う"
#   ]
# }
def lot_units_by_day(
    days: np.ndarray,
    default: float,
    symbol: str,
    overrides: dict[str, float],
    splits: Sequence[tuple[int, float]],
    factor: float,
) -> np.ndarray:
    base = lot_base_for(symbol, default, overrides)
    return min_unit_by_day(days, base, splits, factor)


# {
#   "責務": {"unit_factors_from_data": "読み込み済みの表から、調整の倍率を持つ銘柄の倍率を返す"},
#   "処理": [
#     "銘柄ごとに「調整の倍率」の項目があるものだけを取り出す",
#     "倍率が有限で正でない項目は、エラーにする"
#   ],
#   "引数": {"data": "config/equity_splits.json の内容(銘柄 → 情報を含む辞書)"},
#   "戻り値": {"factors": "銘柄 → 調整の倍率。倍率を持たない銘柄は含まない"},
#   "副作用": [],
#   "エラー": {"ValueError": "倍率が有限で正でない"}
# }
def unit_factors_from_data(data: dict) -> dict[str, float]:
    factors: dict[str, float] = {}
    for symbol, info in data["銘柄"].items():
        if "調整の倍率" not in info:
            continue
        factor = float(info["調整の倍率"])
        if not (math.isfinite(factor) and factor > 0):
            raise ValueError(f"調整の倍率が正ではありません: {symbol} {factor}")
        factors[symbol] = factor
    return factors


# {
#   "責務": {"load_unit_factors": "保存した分割の表から、調整の倍率を持つ銘柄の倍率を読む"},
#   "処理": ["JSONを読み、unit_factors_from_data に渡す"],
#   "引数": {"path": "config/equity_splits.json のパス"},
#   "戻り値": {"factors": "銘柄 → 調整の倍率"},
#   "副作用": ["ファイルを読む"],
#   "エラー": {"ValueError": "倍率が有限で正でない"}
# }
def load_unit_factors(path: Path) -> dict[str, float]:
    return unit_factors_from_data(json.loads(path.read_text(encoding="utf-8")))


# {
#   "責務": {"load_split_events": "保存した分割の表を、end より前の分割だけにして返す"},
#   "処理": [
#     "JSONの銘柄ごとに、分割の日(ISO)と比を読む",
#     "日付が end 以上の分割は、読まずに捨てる(保留期間)",
#     "保留期間の分割が件数で残る銘柄は、未確認の一覧に入れる",
#     "日付を日の番号にして返す"
#   ],
#   "引数": {
#     "path": "config/equity_splits.json のパス",
#     "end": "読んでよい最後の日の次の日(YYYY-MM-DD)",
#     "to_day": "ISOの日付を日の番号にする関数"
#   },
#   "戻り値": {
#     "events": "銘柄 → (日の番号, 比)の列",
#     "unresolved": "保留期間に分割があり、その比が使えない銘柄の一覧"
#   },
#   "副作用": ["ファイルを読む"],
#   "エラー": {"ValueError": "分割の比が正でない、または日付の形が違う"}
# }
def load_split_events(
    path: Path, end: str, to_day: Callable[[str], int]
) -> tuple[dict[str, list[tuple[int, float]]], list[str]]:
    return split_events_from_data(json.loads(path.read_text(encoding="utf-8")), end, to_day)


# {
#   "責務": {"split_events_from_data": "読み込み済みの分割の表を、日の番号にして返す"},
#   "処理": ["load_split_events と同じ規則で、保留期間の分割を捨てる"],
#   "引数": {
#     "data": "config/equity_splits.json の内容(銘柄 → 分割の一覧を含む辞書)",
#     "end": "読んでよい最後の日の次の日(YYYY-MM-DD)",
#     "to_day": "ISOの日付を日の番号にする関数"
#   },
#   "戻り値": {"events": "銘柄 → (日の番号, 比)の列", "unresolved": "保留期間に分割がある銘柄"},
#   "エラー": {"ValueError": "分割の比が正でない"}
# }
def split_events_from_data(
    data: dict, end: str, to_day: Callable[[str], int]
) -> tuple[dict[str, list[tuple[int, float]]], list[str]]:
    events: dict[str, list[tuple[int, float]]] = {}
    unresolved: list[str] = []
    for symbol, info in data["銘柄"].items():
        rows: list[tuple[int, float]] = []
        for split in info.get("splits", []):
            if split["date"] >= end:
                # 保留期間の分割は読まない。ここに来ることは無いが、念のため捨てる
                unresolved.append(symbol)
                continue
            ratio = float(split["ratio"])
            if not (math.isfinite(ratio) and ratio > 0):
                raise ValueError(f"分割の比が正ではありません: {symbol} {split}")
            rows.append((to_day(split["date"]), ratio))
        if int(info.get("held_after_end", 0)) > 0:
            unresolved.append(symbol)
        events[symbol] = sorted(rows)
    return events, sorted(set(unresolved))
