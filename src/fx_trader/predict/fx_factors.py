# {
#   "責務": {"fx_factors": "通貨のキャリー・モメンタム・バリューを毎月組み替え、日の損益を作る"},
#   "補足": [
#     "決まりは config/fx_factors.toml に、結果を見る前に固定しました(2026-12-02)",
#     "設計: docs/features/fx-factors.md",
#     "順位は、組み替えの日の前の日までの値だけで決めます(試験で確かめます)"
#   ]
# }
import csv
import datetime as dt
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FACTORS = ("carry", "momentum", "value")


# {
#   "責務": {"read_fred_csv": "FREDのCSVを、日付と値の列で読む"},
#   "処理": ["値が空か'.'の行は除く"],
#   "引数": {"path": "CSVのパス"},
#   "戻り値": ["日付の一覧", "値の配列"]
# }
def read_fred_csv(path: Path) -> tuple[list[dt.date], np.ndarray]:
    dates, values = [], []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 2 or row[1] in ("", "."):
                continue
            dates.append(dt.date.fromisoformat(row[0]))
            values.append(float(row[1]))
    return dates, np.array(values, dtype=np.float64)


# {
#   "責務": {"publication_lags": "金利の系列ごとの、公表の追加の遅れ(月)を設定から読む"},
#   "処理": ["[series]に無い系列は default_months を使う"],
#   "引数": {"path": "config/fred_publication_lag.toml", "series": "呼び名→FREDの系列ID"},
#   "戻り値": {"lags": "呼び名→月の数"},
#   "エラー": {"ValueError": "default_months または系列の遅れが0より小さい時"}
# }
def publication_lags(path: Path, series: dict[str, str]) -> dict[str, int]:
    config = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    table = config.get("series", {})
    default = int(config["default_months"])
    if default < 0:
        raise ValueError(f"default_months は0以上にしてください: {default}")
    lags = {name: int(table.get(sid, default)) for name, sid in series.items()}
    for name, lag in lags.items():
        if lag < 0:
            raise ValueError(f"公表の遅れは0以上にしてください: {name}={lag}")
    return lags


# {
#   "責務": {"Panel": "共通の営業日の、通貨ごとの為替と金利の表を保持する"},
#   "フィールド": {
#     "days": "営業日", "names": "通貨の名前", "spot": "1単位が何ドルか(日×通貨)",
#     "rate": "持ち越しに使う通貨の金利(年率の割合、日×通貨)。前の月の値",
#     "usd_rate": "持ち越しに使う米ドルの金利(日)",
#     "known_rate": "判断に使う金利。公表の遅れの後に知れた値(日×通貨)",
#     "known_usd_rate": "判断に使う米ドルの金利(日)"
#   }
# }
@dataclass(frozen=True, eq=False)
class Panel:
    days: list[dt.date]
    names: tuple[str, ...]
    spot: np.ndarray
    rate: np.ndarray
    usd_rate: np.ndarray
    known_rate: np.ndarray
    known_usd_rate: np.ndarray


# {
#   "責務": {"_on_days": "日々の系列を、指定の営業日に当てる(無い日は5日まで前の値で埋める)"},
#   "引数": {"dates": "系列の日付", "values": "値", "days": "営業日"},
#   "戻り値": {"values": "営業日ごとの値。埋められない日はnan"}
# }
def _on_days(dates: Sequence[dt.date], values: np.ndarray, days: Sequence[dt.date]) -> np.ndarray:
    source = np.array([d.toordinal() for d in dates], dtype=np.int64)
    target = np.array([d.toordinal() for d in days], dtype=np.int64)
    at = np.searchsorted(source, target, side="right") - 1
    found = at >= 0
    result = np.full(len(days), np.nan)
    result[found] = values[at[found]]
    stale = np.full(len(days), np.iinfo(np.int64).max)
    stale[found] = target[found] - source[at[found]]
    result[stale > 5] = np.nan
    return result


# {
#   "責務": {"monthly_usable": "月の値を、遅れの後の月の初めから使える値として当てる"},
#   "処理": [
#     "月mの値は、月m+1+lag_monthsの1日から使う(同じ月の日には使わない)",
#     "判断に使う時は公表の遅れを lag_months に渡す。持ち越しの積み上げは0"
#   ],
#   "引数": {
#     "dates": "月の始めの日付", "values": "月の値(%)", "days": "営業日",
#     "lag_months": "追加の遅れ(月)"
#   },
#   "戻り値": {"values": "営業日ごとの年率の割合。まだ無い日はnan"},
#   "エラー": {"ValueError": "lag_months が0より小さい時(未来の値を使う遅れになるため)"}
# }
def monthly_usable(
    dates: Sequence[dt.date], values: np.ndarray, days: Sequence[dt.date], lag_months: int = 0
) -> np.ndarray:
    if lag_months < 0:
        raise ValueError(f"lag_months は0以上にしてください: {lag_months}")
    # 0始まりの月の通し番号に、翌月の1と追加の遅れを足す
    serial = [d.year * 12 + d.month - 1 + 1 + lag_months for d in dates]
    usable = [dt.date(n // 12, n % 12 + 1, 1) for n in serial]
    source = np.array([d.toordinal() for d in usable], dtype=np.int64)
    target = np.array([d.toordinal() for d in days], dtype=np.int64)
    at = np.searchsorted(source, target, side="right") - 1
    result = np.full(len(days), np.nan)
    result[at >= 0] = values[at[at >= 0]] / 100.0
    return result


# {
#   "責務": {"build_panel": "通貨ごとの為替と金利から、全部の通貨がそろう営業日の表を作る"},
#   "処理": [
#     "米ドルの金利と全部の為替の日付の和を営業日の候補にする",
#     "1単位が何ドルかにそろえる(ドルが先の系列は逆数)",
#     "全部の通貨の為替と金利(持ち越し用と判断用)がそろう日だけを残す"
#   ],
#   "引数": {
#     "fx": "通貨→(日付, 値, usd_per_unit)", "rates": "通貨→(月の日付, 値%)",
#     "usd_rate": "米ドルの(月の日付, 値%)", "start": "最初の日", "end": "最後の日(含まない)",
#     "lags": "通貨と USD→判断用の金利の追加の遅れ(月)"
#   },
#   "戻り値": {"panel": "Panel"}
# }
def build_panel(
    fx: dict[str, tuple[Sequence[dt.date], np.ndarray, bool]],
    rates: dict[str, tuple[Sequence[dt.date], np.ndarray]],
    usd_rate: tuple[Sequence[dt.date], np.ndarray],
    start: dt.date,
    end: dt.date,
    lags: dict[str, int],
) -> Panel:
    names = tuple(fx)
    candidates = sorted({d for dates, _, _ in fx.values() for d in dates if start <= d < end})
    days = [d for d in candidates if d.weekday() < 5]
    spot = np.column_stack(
        [
            _on_days(dates, values if per_unit else 1.0 / values, days)
            for dates, values, per_unit in fx.values()
        ]
    )
    rate = np.column_stack([monthly_usable(*rates[name], days) for name in names])
    usd = monthly_usable(*usd_rate, days)
    known = np.column_stack([monthly_usable(*rates[n], days, lags[n]) for n in names])
    known_usd = monthly_usable(*usd_rate, days, lags["USD"])
    keep = np.isfinite(spot).all(axis=1) & np.isfinite(rate).all(axis=1) & np.isfinite(usd)
    keep &= np.isfinite(known).all(axis=1) & np.isfinite(known_usd)
    return Panel(
        [d for d, k in zip(days, keep, strict=True) if k],
        names,
        spot[keep],
        rate[keep],
        usd[keep],
        known[keep],
        known_usd[keep],
    )


# {
#   "責務": {"excess_returns": "通貨を1日持つ、米ドルに対する超過収益を求める"},
#   "処理": [
#     "為替の変化率に、前の日の金利差×日数÷365を足す。最初の日は0",
#     "known=True は判断用の金利(known_rate/known_usd_rate)で作る。順位づけに使う",
#     "損益の計算は実際の金利(rate/usd_rate)で行う"
#   ],
#   "引数": {"panel": "Panel", "known": "Trueなら公表の遅れの後の金利で作る(既定はFalse)"},
#   "戻り値": {"returns": "日×通貨の割合"}
# }
def excess_returns(panel: Panel, known: bool = False) -> np.ndarray:
    out = np.zeros_like(panel.spot)
    gap = np.diff(np.array([d.toordinal() for d in panel.days], dtype=np.float64))
    rate, usd = (panel.known_rate, panel.known_usd_rate) if known else (panel.rate, panel.usd_rate)
    carry = (rate[:-1] - usd[:-1, None]) * gap[:, None] / 365.0
    out[1:] = panel.spot[1:] / panel.spot[:-1] - 1 + carry
    return out


# {
#   "責務": {"rebalance_rows": "各月の最初の営業日の行の位置を返す"},
#   "引数": {"days": "営業日"},
#   "戻り値": {"rows": "位置(int64)。最初の行は含めない"}
# }
def rebalance_rows(days: Sequence[dt.date]) -> np.ndarray:
    rows = [i for i in range(1, len(days)) if days[i].month != days[i - 1].month]
    return np.array(rows, dtype=np.int64)


# {
#   "責務": {"signals": "組み替えの行の、前の日までの値で要因の値を求める"},
#   "処理": [
#     "キャリー: 前の日に公表済みの金利差",
#     "モメンタム: 前の日までのmomentum_days日の超過収益の合計",
#     "バリュー: 前の日の水準の、value_years年前の範囲の平均に対する対数の変化の逆"
#   ],
#   "引数": {
#     "panel": "Panel", "returns": "超過収益", "row": "組み替えの行",
#     "momentum_days": "モメンタムの日数", "value_years": "(近い方, 遠い方)の年数"
#   },
#   "戻り値": {"values": "要因の名前→通貨ごとの値。足りなければnan"}
# }
def signals(
    panel: Panel,
    returns: np.ndarray,
    row: int,
    momentum_days: int,
    value_years: tuple[float, float],
) -> dict[str, np.ndarray]:
    last = row - 1
    n = len(panel.names)
    carry = panel.known_rate[last] - panel.known_usd_rate[last]
    momentum = (
        returns[last - momentum_days + 1 : last + 1].sum(axis=0)
        if last - momentum_days + 1 >= 1
        else np.full(n, np.nan)
    )
    near = panel.days[last] - dt.timedelta(days=int(value_years[0] * 365.25))
    far = panel.days[last] - dt.timedelta(days=int(value_years[1] * 365.25))
    window = [i for i in range(last + 1) if far <= panel.days[i] <= near]
    if window and panel.days[0] <= far:
        base = panel.spot[window].mean(axis=0)
        value = -(np.log(panel.spot[last]) - np.log(base))
    else:
        value = np.full(n, np.nan)
    return {"carry": carry, "momentum": momentum, "value": value}


# {
#   "責務": {"rank_weights": "値の順位で、上位k通貨を買い、下位k通貨を売る建玉を作る"},
#   "処理": ["値にnanがあれば建てない", "上位kを+1/k、下位kを-1/kにする"],
#   "引数": {"values": "通貨ごとの値", "k": "片側の通貨の数"},
#   "戻り値": {"weights": "通貨ごとの建玉"}
# }
def rank_weights(values: np.ndarray, k: int) -> np.ndarray:
    weights = np.zeros(values.shape)
    if not np.isfinite(values).all() or values.size < 2 * k:
        return weights
    order = np.argsort(values, kind="stable")
    weights[order[-k:]] = 1.0 / k
    weights[order[:k]] = -1.0 / k
    return weights


# {
#   "責務": {"Backtest": "要因ごとの日の損益と、費用の内訳を保持する"},
#   "フィールド": {
#     "days": "営業日", "pnl": "要因の名前→日の損益(割合、費用の後)",
#     "cost": "要因の名前→日の費用(割合)", "weights": "要因の名前→日×通貨の建玉"
#   }
# }
@dataclass(frozen=True, eq=False)
class Backtest:
    days: list[dt.date]
    pnl: dict[str, np.ndarray]
    cost: dict[str, np.ndarray]
    weights: dict[str, np.ndarray]


# {
#   "責務": {"backtest": "要因ごとと組み合わせの、毎月組み替える建玉の日の損益を作る"},
#   "処理": [
#     "組み替えの行で、前の日までの値から建玉を決め、その行の超過収益から当てる",
#     "順位づけの超過収益は公表の遅れの後の金利で作り(known=True)、損益は実際の金利で当てる",
#     "組み合わせは、3つの要因の建玉の平均",
#     "組み替えの売買の量×片道の費用と、建玉の総額×取り分×日数÷365を引く"
#   ],
#   "引数": {
#     "panel": "Panel", "k": "片側の通貨の数", "momentum_days": "モメンタムの日数",
#     "value_years": "バリューの年数", "cost_bp": "通貨ごとの片道の費用(bp)",
#     "markup": "スワップの取り分(年率)"
#   },
#   "戻り値": {"backtest": "Backtest"}
# }
def backtest(
    panel: Panel,
    k: int,
    momentum_days: int,
    value_years: tuple[float, float],
    cost_bp: np.ndarray,
    markup: float,
) -> Backtest:
    returns = excess_returns(panel)
    # 順位づけのモメンタムは公表の遅れの後の金利で作る(実際の金利は未来の情報を含むため使わない)
    ranking = excess_returns(panel, known=True)
    rows = rebalance_rows(panel.days)
    count, n = returns.shape
    names = (*FACTORS, "combo")
    weights = {name: np.zeros((count, n)) for name in names}
    trade = {name: np.zeros(count) for name in names}
    current = {name: np.zeros(n) for name in names}
    starts = set(rows.tolist())
    for t in range(count):
        if t in starts:
            found = signals(panel, ranking, t, momentum_days, value_years)
            new = {name: rank_weights(found[name], k) for name in FACTORS}
            new["combo"] = sum(new[name] for name in FACTORS) / len(FACTORS)
            for name in names:
                trade[name][t] = float(np.abs(new[name] - current[name]) @ cost_bp) / 1e4
                current[name] = new[name]
        for name in names:
            weights[name][t] = current[name]
    gap = np.zeros(count)
    gap[1:] = np.diff(np.array([d.toordinal() for d in panel.days], dtype=np.float64))
    pnl, cost = {}, {}
    for name in names:
        hold = np.abs(weights[name]).sum(axis=1) * markup * gap / 365.0
        cost[name] = trade[name] + hold
        pnl[name] = (weights[name] * returns).sum(axis=1) - cost[name]
    return Backtest(panel.days, pnl, cost, weights)


# {
#   "責務": {"stats": "日の損益の、年率の成績を求める"},
#   "引数": {"pnl": "日の損益(割合)", "cost": "日の費用(割合)"},
#   "戻り値": {"stats": "日数、年率の収益と変動、シャープ、日勝率、最悪の日、落ち込み、費用、t値"}
# }
def stats(pnl: np.ndarray, cost: np.ndarray) -> dict[str, float]:
    active = pnl != 0
    if active.sum() < 2:
        return {"days": int(active.sum())}
    x = pnl[active]
    sd = float(x.std(ddof=1))
    wealth = np.cumsum(x)
    return {
        "days": int(x.size),
        "annual_return": float(x.mean() * 252),
        "annual_vol": float(sd * np.sqrt(252)),
        "sharpe": float(x.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
        "day_win": float((x > 0).mean()),
        "worst_day": float(x.min()),
        "max_drawdown": float((np.maximum.accumulate(np.maximum(wealth, 0)) - wealth).max()),
        "annual_cost": float(cost[active].mean() * 252),
        "t": float(x.mean() / sd * np.sqrt(x.size)) if sd > 0 else 0.0,
    }
