# {
#   "責務": {
#     "flows.settlement_skip": "決済日の売りの損益を費用の項目に分け、建てない条件の候補を判定する"
#   },
#   "補足": [
#     "分析だけに使います。本番の脚と設定は変えません",
#     "2026-08-29以後の足は読みません。特徴は建てる時刻の始値と、それより前の値だけで作ります"
#   ]
# }
import datetime as dt
import math
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import stationary_bootstrap_indices
from fx_trader.flows import calendar

TZ = "Asia/Tokyo"
# この日以後の足は読まない
FIRST_UNREAD = dt.date(2026, 8, 29)
ENTRY = "09:55"
EXIT = "10:10"
CANDIDATES = ("c1", "c2", "c3")

# (日, 時刻) → (買値の始値, 売値の始値)
Opens = dict[tuple[dt.date, str], tuple[float, float]]


# {
#   "責務": {"load_opens": "指定の日の指定の時刻に始まる1分足の始値を、読み取り専用で読む"},
#   "処理": [
#     "取り置きの日が混じる時は止める",
#     "組ごと時刻ごとに、時刻が一致する足だけを引き、買値と売値がそろうものを残す"
#   ],
#   "引数": {
#     "db": "価格の保存先", "source": "取得元", "pairs": "組", "days": "日", "clocks": "現地の時刻"
#   },
#   "戻り値": {"opens": "組→(日, 時刻)→(買値, 売値)"},
#   "エラー": {"ValueError": "2026-08-29以後の日がある"}
# }
def load_opens(
    db: Path, source: str, pairs: Sequence[str], days: Sequence[dt.date], clocks: Sequence[str]
) -> dict[str, Opens]:
    if any(day >= FIRST_UNREAD for day in days):
        raise ValueError(f"{FIRST_UNREAD}以後は読みません")
    stamps = {
        int(ms): (day, clock)
        for clock in clocks
        for day, ms in zip(days, calendar.local_ms(days, clock, TZ), strict=True)
    }
    limit = int(calendar.local_ms([FIRST_UNREAD], "00:00", TZ)[0])
    found: dict[str, Opens] = {}
    with closing(
        sqlite3.connect(f"file:{Path(db).resolve().as_posix()}?mode=ro", uri=True)
    ) as link:
        for pair in pairs:
            sides: dict[int, dict[str, float]] = {}
            wanted = sorted(stamps)
            for at in range(0, len(wanted), 500):
                part = wanted[at : at + 500]
                marks = ",".join("?" * len(part))
                rows = link.execute(
                    "SELECT start_ms, price_type, CAST(open AS REAL) FROM bars "
                    "WHERE source=? AND symbol=? AND timeframe='1m' "
                    f"AND price_type IN ('bid','ask') AND start_ms<? AND start_ms IN ({marks})",
                    (source, pair, limit, *part),
                )
                for ts, side, value in rows:
                    sides.setdefault(ts, {})[side] = value
            found[pair] = {
                stamps[ts]: (both["bid"], both["ask"])
                for ts, both in sides.items()
                if len(both) == 2
            }
    return found


# {
#   "責務": {"trade_parts": "1組の売りと買い戻しの円を、費用の項目に分ける"},
#   "処理": [
#     "数量は建ての買値で単位に切り下げる(脚と同じ)",
#     "中値の動き、価格差、滑り、手数料に分ける。4項目の和が費用の後の円になる",
#     "約定の値は中値から価格差の(0.5+滑り)倍だけ不利にする(仮想口座と同じ)"
#   ],
#   "引数": {
#     "entry": "建ての(買値, 売値)", "leave": "返しの(買値, 売値)", "per_pair": "組あたりの円",
#     "lot": "数量の単位", "fee_rate": "片道の手数料", "slippage": "片道の滑り(価格差の倍率)"
#   },
#   "戻り値": {"parts": "move、spread、slip、fee、net(円)とnotional(建て値の総額)"}
# }
def trade_parts(
    entry: tuple[float, float],
    leave: tuple[float, float],
    per_pair: float,
    lot: int,
    fee_rate: float,
    slippage: float,
) -> dict[str, float]:
    units = math.floor(per_pair / entry[0] / lot) * lot
    mid0, mid1 = (entry[0] + entry[1]) / 2, (leave[0] + leave[1]) / 2
    width0, width1 = entry[1] - entry[0], leave[1] - leave[0]
    sold = mid0 - width0 * (0.5 + slippage)
    bought = mid1 + width1 * (0.5 + slippage)
    move = units * (mid0 - mid1)
    spread = -units * (width0 + width1) * 0.5
    slip = -units * (width0 + width1) * slippage
    fee = -fee_rate * units * (sold + bought)
    return {
        "move": move,
        "spread": spread,
        "slip": slip,
        "fee": fee,
        "net": move + spread + slip + fee,
        "notional": units * sold,
    }


# {
#   "責務": {"basket_change": "2つの時点の中値の変化率を、両方そろう組で平均する"},
#   "処理": ["組ごとの中値の比から1を引いて平均する"],
#   "引数": {"opens": "組→始値", "before": "前の(日, 時刻)", "after": "後の(日, 時刻)"},
#   "戻り値": {"change": "平均の変化率。どの組もそろわなければNone"}
# }
def basket_change(
    opens: Mapping[str, Opens], before: tuple[dt.date, str], after: tuple[dt.date, str]
) -> float | None:
    values = [
        sum(book[after]) / sum(book[before]) - 1
        for book in opens.values()
        if before in book and after in book
    ]
    return sum(values) / len(values) if values else None


# {
#   "責務": {"regime_features": "営業日ごとに、前の営業日までの流れと揺れを作る"},
#   "処理": [
#     "営業日の9時55分の中値の変化率を並べる(値の無い日は飛ばす)",
#     "流れは、前の営業日までの trend_days 本の変化率の和",
#     "揺れは、前の営業日までの vol_days 本の標準偏差。基準は過去 vol_history 日の揺れの中央値"
#   ],
#   "引数": {
#     "opens": "組→始値(9時55分)", "days": "営業日の列(昇順)", "trend_days": "流れの本数",
#     "vol_days": "揺れの本数", "vol_history": "基準の本数", "vol_min_history": "基準の最少の本数"
#   },
#   "戻り値": {"features": "日→{trend, vol, vol_median}。足りない値はNone"}
# }
def regime_features(
    opens: Mapping[str, Opens],
    days: Sequence[dt.date],
    trend_days: int,
    vol_days: int,
    vol_history: int,
    vol_min_history: int,
) -> dict[dt.date, dict[str, float | None]]:
    changes: list[float] = []
    vols: list[float] = []
    features = {}
    last: dt.date | None = None
    for day in days:
        # この日の値を足す前に記録するので、前の営業日までの値だけを使う
        vol = float(np.std(changes[-vol_days:], ddof=1)) if len(changes) >= vol_days else None
        if vol is not None:
            vols.append(vol)
        past = vols[-vol_history:]
        features[day] = {
            "trend": sum(changes[-trend_days:]) if len(changes) >= trend_days else None,
            "vol": vol,
            "vol_median": float(np.median(past)) if len(past) >= vol_min_history else None,
        }
        if any((day, ENTRY) in book for book in opens.values()):
            if last is not None:
                change = basket_change(opens, (last, ENTRY), (day, ENTRY))
                if change is not None:
                    changes.append(change)
            last = day
    return features


# {
#   "責務": {"skip_flags": "1日の特徴から、3つの候補が見送るかを返す"},
#   "処理": ["値が足りない条件は見送らない", "c1は上げが無い、c2は上げの流れ、c3は揺れが小さい"],
#   "引数": {"pre_run": "9時からの変化率", "feature": "流れと揺れ", "pre_run_min": "c1の閾値"},
#   "戻り値": {"flags": "候補→見送るか"}
# }
def skip_flags(
    pre_run: float | None, feature: Mapping[str, float | None], pre_run_min: float
) -> dict[str, bool]:
    trend, vol, median = feature["trend"], feature["vol"], feature["vol_median"]
    return {
        "c1": pre_run is not None and pre_run <= pre_run_min,
        "c2": trend is not None and trend > 0,
        "c3": vol is not None and median is not None and vol < median,
    }


# {
#   "責務": {"welch_t": "建てる側の平均から見送る側の平均を引いた差のt値を返す"},
#   "処理": ["どちらかが2日未満か、散らばりが0なら0"],
#   "引数": {"values": "日ごとの値", "skip": "見送りの真偽"},
#   "戻り値": {"t": "t値"}
# }
def welch_t(values: np.ndarray, skip: np.ndarray) -> float:
    kept, left = values[~skip], values[skip]
    if len(kept) < 2 or len(left) < 2:
        return 0.0
    error = math.sqrt(kept.var(ddof=1) / len(kept) + left.var(ddof=1) / len(left))
    return float((kept.mean() - left.mean()) / error) if error > 0 else 0.0


# {
#   "責務": {"shift_maxt": "見送りの並びを円環でずらす帰無で、候補の数を補正した片側の確率を返す"},
#   "処理": [
#     "値は標本ごとの平均を引く",
#     "標本ごとに、3候補を同じ幅だけずらす(並びの続き方と候補どうしの関係を保つ)",
#     "各回の3候補のt値の最大と、実測のt値を比べる"
#   ],
#   "引数": {
#     "values": "標本ごとの日の値", "masks": "標本ごとの(候補×日)の見送り",
#     "draws": "回数", "seed": "乱数の種"
#   },
#   "戻り値": {"result": "tと、補正後のp(候補の順)"}
# }
def shift_maxt(
    values: Sequence[np.ndarray], masks: Sequence[np.ndarray], draws: int, seed: int
) -> dict[str, list[float]]:
    centered = np.concatenate([v - v.mean() for v in values])
    stacked = np.concatenate(masks, axis=1)
    actual = [welch_t(centered, mask) for mask in stacked]
    rng = np.random.default_rng(seed)
    hits = np.zeros(len(actual))
    for _ in range(draws):
        shifts = [int(rng.integers(0, m.shape[1])) for m in masks]
        moved = np.concatenate(
            [np.roll(m, s, axis=1) for m, s in zip(masks, shifts, strict=True)], axis=1
        )
        top = max(welch_t(centered, mask) for mask in moved)
        hits += top >= np.array(actual)
    return {"t": actual, "p": [float((h + 1) / (draws + 1)) for h in hits]}


# {
#   "責務": {"mean_ci": "平均の95%区間を、定常ブートストラップで返す"},
#   "処理": ["日の並びを塊で引き直して平均の分位を取る"],
#   "引数": {"values": "日ごとの値", "mean_block": "平均の塊の長さ", "draws": "回数", "seed": "種"},
#   "戻り値": {"ci": "[下限, 上限]"}
# }
def mean_ci(values: np.ndarray, mean_block: float, draws: int, seed: int) -> list[float]:
    values = np.asarray(values, dtype=float)
    index = stationary_bootstrap_indices(
        len(values), mean_block, draws, np.random.default_rng(seed)
    )
    return [float(q) for q in np.quantile(values[index].mean(axis=1), [0.025, 0.975])]


# {
#   "責務": {"gap_ci": "建てる側と見送る側の平均の差の95%区間を返す"},
#   "処理": ["日と見送りの組を塊で引き直す。片側が空の回は除く"],
#   "引数": {
#     "values": "日の値", "skip": "見送り", "mean_block": "塊の長さ", "draws": "回数", "seed": "種"
#   },
#   "戻り値": {"ci": "[下限, 上限]。片側が空ならNone"}
# }
def gap_ci(
    values: np.ndarray, skip: np.ndarray, mean_block: float, draws: int, seed: int
) -> list[float] | None:
    if skip.all() or not skip.any():
        return None
    index = stationary_bootstrap_indices(
        len(values), mean_block, draws, np.random.default_rng(seed)
    )
    taken, left = values[index], skip[index]
    count = left.sum(axis=1)
    keep = (count > 0) & (count < len(values))
    skipped = (taken * left).sum(axis=1)[keep] / count[keep]
    kept = (taken * ~left).sum(axis=1)[keep] / (len(values) - count[keep])
    return [float(q) for q in np.quantile(kept - skipped, [0.025, 0.975])]


# {
#   "責務": {"describe_skip": "1つの標本で、1候補の見送りの成績を出す"},
#   "処理": ["日数、合計、平均を建てる側と見送る側に分け、差の区間を付ける"],
#   "引数": {
#     "values": "日の円", "skip": "見送り", "mean_block": "塊の長さ", "draws": "回数", "seed": "種"
#   },
#   "戻り値": {"row": "集計の辞書"}
# }
def describe_skip(
    values: np.ndarray, skip: np.ndarray, mean_block: float, draws: int, seed: int
) -> dict:
    kept, left = values[~skip], values[skip]
    return {
        "days": len(values),
        "skip_days": int(skip.sum()),
        "total_jpy": float(values.sum()),
        "kept_total_jpy": float(kept.sum()),
        "skipped_total_jpy": float(left.sum()),
        "kept_mean_jpy": float(kept.mean()) if len(kept) else None,
        "skipped_mean_jpy": float(left.mean()) if len(left) else None,
        "gap_ci_jpy": gap_ci(values, skip, mean_block, draws, seed),
    }


# {
#   "責務": {"select_candidate": "固定した4条件で、採る候補を高々1つ選ぶ"},
#   "処理": [
#     "主の標本で見送りの合計が負、両方の標本で建てる側の平均が上、補正後のpがalpha未満、",
#     "主の標本の両側の日数がmin_days以上、の全部を満たす候補を残す",
#     "残った中で補正後のpが最小の1つを選ぶ"
#   ],
#   "引数": {
#     "gmo": "候補→主の標本の集計", "fxcm": "候補→副の標本の集計", "p": "候補→補正後のp",
#     "alpha": "水準", "min_days": "最少の日数"
#   },
#   "戻り値": {"result": "候補ごとの4条件と、選んだ候補(無ければNone)"}
# }
def select_candidate(
    gmo: Mapping[str, dict],
    fxcm: Mapping[str, dict],
    p: Mapping[str, float],
    alpha: float,
    min_days: int,
) -> dict:
    gates = {}
    for name, row in gmo.items():
        pair = (row, fxcm[name])
        gates[name] = {
            "g1_skipped_total_negative": row["skipped_total_jpy"] < 0,
            "g2_kept_better_both": all(
                r["kept_mean_jpy"] is not None
                and r["skipped_mean_jpy"] is not None
                and r["kept_mean_jpy"] > r["skipped_mean_jpy"]
                for r in pair
            ),
            "g3_adjusted_p": p[name] < alpha,
            "g4_days": min(row["skip_days"], row["days"] - row["skip_days"]) >= min_days,
        }
    passed = [name for name, g in gates.items() if all(g.values())]
    return {"gates": gates, "selected": min(passed, key=p.__getitem__) if passed else None}
