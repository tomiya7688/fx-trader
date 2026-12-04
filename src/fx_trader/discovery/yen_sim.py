"""取引の列を、資本に応じて建てる円の模擬にする(発注はしない)。

建玉は判断の時点の確定済みの資本の一定割合で、建玉の合計がレバレッジ上限を超える取引は建てない。
割合は較正の期間の同時数だけから決め、評価の期間は使わない。含み損益は資本に入れない。
設計: docs/features/discovery-forward.md
"""

from __future__ import annotations

import heapq
import math

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


# {
#   "責務": {"_check": "取引表の時刻・保有・損益・費用が有限で、保有が正であることを確かめる"},
#   "引数": {"t": "取引表", "cols": "調べる列"},
#   "戻り値": [],
#   "エラー": ["欠けや非有限、保有が0以下なら ValueError"]
# }
def _check(t: pd.DataFrame, cols: tuple[str, ...]) -> None:
    if not np.isfinite(t[list(cols)].to_numpy(dtype=float)).all():
        raise ValueError("取引表に欠けか非有限の値があります")
    if (t["hold_ms"] <= 0).any():
        raise ValueError("保有時間は正である必要があります")


# {
#   "責務": {"calibrate_fraction": "較正の期間の同時数の分位点から、1取引の建玉の割合を決める"},
#   "処理": ["開始と終了のイベントで、時間で重みをつけた同時数の分位点を求める", "上限÷分位点を返す"],
#   "引数": {"t": "較正の期間の取引(ts,hold_ms)", "lev": "レバレッジ上限", "q": "同時数の分位点"},
#   "戻り値": {"result": "資本に対する1取引の建玉の割合。取引がなければ例外"}
# }
def calibrate_fraction(t: pd.DataFrame, lev: float, q: float = 0.99) -> float:
    if t.empty:
        raise ValueError("較正の期間に取引がありません")
    _check(t, ("ts", "hold_ms"))
    ts, hold = t["ts"].to_numpy(), t["hold_ms"].to_numpy()
    ev = np.concatenate([ts, ts + hold])
    dv = np.concatenate([np.ones(len(ts)), -np.ones(len(ts))])
    order = np.lexsort((dv, ev))  # 同じ時刻は終了を先にする
    ev, level, dur = ev[order], np.cumsum(dv[order])[:-1], np.diff(ev[order])
    busy = (level > 0) & (dur > 0)  # 建玉のない時間は分位点に入れない
    srt = np.argsort(level[busy])
    cw = np.cumsum(dur[busy][srt])
    peak = level[busy][srt][np.searchsorted(cw, q * cw[-1])]
    return lev / float(peak)


# {
#   "責務": {"simulate": "取引を時刻順に建て、確定した損益で資本を複利にする"},
#   "処理": [
#     "建てる前に、終了済みの取引を確定して資本と建玉の空きへ反映する",
#     "建玉=割合×資本。最小注文の単位へ切り下げ、届かなければ建てない",
#     "建玉の合計が上限×資本を超える取引は建てない",
#     "確定した日ごとの損益を集める",
#     "上限は新規の建玉にだけ使う。保有中の建玉は、損で資本が減っても縮めない(超過は倍率として返す)"
#   ],
#   "引数": {
#     "t": "取引(ts,hold_ms,net[bp],cost_bp[追加の往復費用bp],min_jpy[最小注文の円])",
#     "fraction": "資本に対する建玉の割合", "lev": "レバレッジ上限", "capital": "元手(円)"
#   },
#   "戻り値": {"result": "最後の資本、建てた件数、見送りの件数、確定日→損益(円)、建てた直後と損の確定後の最大の建玉倍率"},
#   "エラー": ["取引表の値が不正、割合・上限・元手が有限の正でない場合は ValueError"]
# }
def simulate(t: pd.DataFrame, fraction: float, lev: float, capital: float) -> dict:
    if not all(math.isfinite(v) and v > 0 for v in (fraction, lev, capital)):
        raise ValueError("割合・上限・元手は有限の正の値である必要があります")
    _check(t, ("ts", "hold_ms", "net", "cost_bp", "min_jpy"))
    t = t.sort_values(["ts"], kind="stable")
    max_exposure = max_after_loss = 0.0
    equity = capital
    open_notional = 0.0
    queue: list[tuple[int, int, float, float]] = []  # (終了時刻, 順番, 建玉, 損益)
    daily: dict[int, float] = {}
    taken = skipped_cap = skipped_min = 0

    def settle(until: float) -> None:
        nonlocal equity, open_notional, max_after_loss
        while queue and queue[0][0] <= until:
            end, _, notional, pnl = heapq.heappop(queue)
            equity += pnl
            open_notional -= notional
            day = end // DAY_MS
            daily[day] = daily.get(day, 0.0) + pnl
            if pnl < 0 and equity > 0:
                max_after_loss = max(max_after_loss, open_notional / equity)

    cols = ["ts", "hold_ms", "net", "cost_bp", "min_jpy"]
    for i, (ts, hold, net, cost, min_jpy) in enumerate(t[cols].itertuples(index=False)):
        settle(ts)
        if equity <= 0:
            break
        notional = fraction * equity
        if min_jpy > 0:
            notional = math.floor(notional / min_jpy + 1e-9) * min_jpy
        if notional <= 0:
            skipped_min += 1
            continue
        if open_notional + notional > lev * equity * (1 + 1e-9):
            skipped_cap += 1
            continue
        taken += 1
        open_notional += notional
        max_exposure = max(max_exposure, open_notional / equity)
        heapq.heappush(queue, (int(ts + hold), i, notional, notional * (net - cost) / 1e4))
    settle(math.inf)
    return {
        "final": equity,
        "taken": taken,
        "skipped_cap": skipped_cap,
        "skipped_min": skipped_min,
        "daily": daily,
        "max_exposure": max_exposure,
        "max_exposure_after_loss": max_after_loss,
    }
