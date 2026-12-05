"""固定した決まりを、秒の気配の記録で前向きに確かめます。発注はしません。"""

import datetime as dt
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from fx_trader.flows import calendar

# 送る時刻の気配として使ってよい古さ(ミリ秒)
MAX_AGE_MS = 10_000


# {
#   "責務": {"Frozen": "登録した後は変えない決まり"},
#   "フィールド": {
#     "name": "名前", "registered": "登録日。この日より後の日だけを数える", "pairs": "対象の組",
#     "anchor": "基準の現地時刻", "tz": "時間帯", "entry_s": "基準から入りまでの秒",
#     "exit_s": "基準から出までの秒", "side": "+1買い、-1売り",
#     "days": "settlement(五十日と月末)かmonth_end", "fee_bp": "片道の手数料",
#     "latencies_ms": "送ってから約定するまでの遅れの想定"
#   }
# }
@dataclass(frozen=True)
class Frozen:
    name: str
    registered: dt.date
    pairs: tuple[str, ...]
    anchor: str
    tz: str
    entry_s: int
    exit_s: int
    side: int
    days: str
    fee_bp: float
    latencies_ms: tuple[int, ...]


# {
#   "責務": {"target_days": "決まりの対象の日を返す"},
#   "処理": ["日の種類を確かめる", "登録日より後の営業日のうち、月末、または五十日と月末を選ぶ"],
#   "引数": {"spec": "Frozen", "until": "最後の日(含む)"},
#   "戻り値": {"days": "対象の日の列"},
#   "エラー": {"ValueError": "知らない日の種類の時"}
# }
def target_days(spec: Frozen, until: dt.date) -> list[dt.date]:
    if spec.days not in ("settlement", "month_end"):
        raise ValueError(f"知らない日の種類です: {spec.days}")
    start = spec.registered + dt.timedelta(days=1)
    if until < start:
        return []
    wanted = calendar.month_end_days(start, until, "JP")
    if spec.days == "settlement":
        wanted |= calendar.gotobi_days(start, until)
    return sorted(wanted)


# {
#   "責務": {"_standing": "指定の時刻に出ている気配を返す"},
#   "処理": [
#     "時刻以前の最後の気配を引き、古すぎれば無しにする",
#     "買値が0以下か、売値より高い気配は無しにする"
#   ],
#   "引数": {"link": "接続", "pair": "組", "at_ms": "時刻"},
#   "戻り値": {"quote": "(買値, 売値)かNone"}
# }
def _standing(link: sqlite3.Connection, pair: str, at_ms: int) -> tuple[float, float] | None:
    row = link.execute(
        "SELECT CAST(bid AS REAL), CAST(ask AS REAL) FROM quotes WHERE source='gmo_fx' "
        "AND symbol=? AND ts_ms<=? AND ts_ms>=? ORDER BY ts_ms DESC LIMIT 1",
        (pair, at_ms, at_ms - MAX_AGE_MS),
    ).fetchone()
    if row is None or not 0 < row[0] <= row[1]:
        return None
    return row[0], row[1]


# {
#   "責務": {"evaluate": "対象の日と組と遅れごとに、約定できた場合の差し引きを返す"},
#   "処理": [
#     "入りと出の時刻に遅れを足し、その時刻の気配で約定する",
#     "買いは売値で建てて買値で閉じる。売りは逆にする",
#     "中値の損益を粗利にし、約定の損益との差を価格差の費用にする",
#     "片道の手数料の2回分を引く。気配が無ければ数えない",
#     "信号の時点(遅れ0)の仲値との差をexec_cost_bpにする",
#     "信号の時点の気配で約定した場合との差をslip_bpにする。信号の気配が無ければ2つはNone"
#   ],
#   "引数": {"db": "気配の保存先", "spec": "Frozen", "until": "最後の日(含む)"},
#   "戻り値": {
#     "found": [
#       "name、day、pair、latency_ms、gross_bp、spread_cost_bp、net_bp",
#       "exec_cost_bp、slip_bp、入りのspread_bp"
#     ]
#   }
# }
def evaluate(db: Path, spec: Frozen, until: dt.date) -> list[dict]:
    days = target_days(spec, until)
    if not days:
        return []
    anchors = calendar.local_ms(days, spec.anchor, spec.tz)
    found = []
    with closing(sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)) as link:
        for day, anchor in zip(days, anchors.tolist(), strict=True):
            for pair in spec.pairs:
                for late in spec.latencies_ms:
                    enter = _standing(link, pair, anchor + spec.entry_s * 1000 + late)
                    leave = _standing(link, pair, anchor + spec.exit_s * 1000 + late)
                    # 信号の時点(遅れ0)の気配。遅れで増える費用の基準にします
                    seen_in = _standing(link, pair, anchor + spec.entry_s * 1000)
                    seen_out = _standing(link, pair, anchor + spec.exit_s * 1000)
                    if enter is None or leave is None:
                        continue
                    mid_in, mid_out = sum(enter) / 2, sum(leave) / 2
                    if spec.side > 0:
                        gross = mid_out / mid_in - 1
                        done = leave[0] / enter[1] - 1
                    else:
                        gross = mid_in / mid_out - 1
                        done = enter[0] / leave[1] - 1
                    exec_cost = slip = None
                    if seen_in is not None and seen_out is not None:
                        seen_mid_in, seen_mid_out = sum(seen_in) / 2, sum(seen_out) / 2
                        if spec.side > 0:
                            seen_gross = seen_mid_out / seen_mid_in - 1
                            seen_done = seen_out[0] / seen_in[1] - 1
                        else:
                            seen_gross = seen_mid_in / seen_mid_out - 1
                            seen_done = seen_in[0] / seen_out[1] - 1
                        exec_cost = (seen_gross - done) * 1e4
                        slip = (seen_done - done) * 1e4
                    found.append(
                        {
                            "name": spec.name,
                            "day": day.isoformat(),
                            "pair": pair,
                            "latency_ms": late,
                            "gross_bp": gross * 1e4,
                            "spread_cost_bp": (gross - done) * 1e4,
                            "net_bp": done * 1e4 - 2 * spec.fee_bp,
                            "exec_cost_bp": exec_cost,
                            "slip_bp": slip,
                            "spread_bp": (enter[1] - enter[0]) / enter[0] * 1e4,
                        }
                    )
    return found
