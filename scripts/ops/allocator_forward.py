"""配分器の仮想の口座の前向き記録(Issue #49)。docs/features/allocator-forward.md。

入力はペソ円キャリーの前向きの台帳と、決済日の前向きの結果の2つで、どちらも読むだけです。発注はしません。
使い方: データのあるリポジトリの直下で `.venv/Scripts/python.exe scripts/ops/allocator_forward.py`
終了コード: 読めれば0。記録がまだ無い場合も0で、「なし」と表示します。
"""

import argparse
import datetime as dt
import json
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fx_trader.costs.canonical import load_fx_cost_model
from fx_trader.flows import forward

ROOT = Path(__file__).resolve().parents[2]
EPOCH = dt.date(1970, 1, 1)
DAY_MS = 86_400_000
KINDS = (("main", "主の費用"), ("stress", "辛い費用"))


# {
#   "責務": {"CarryDay": "キャリーの台帳の1行を、配分に使う形で保持する"},
#   "フィールド": {
#     "day": "日の番号", "hold": "この行から次の行まで持つか",
#     "ret": "前の行から持った建玉が受けた割合(値動きとスワップ。費用は含まない)"
#   }
# }
@dataclass(frozen=True)
class CarryDay:
    day: int
    hold: bool
    ret: float


# {
#   "責務": {"day_number": "日付の文字列を1970-01-01からの日数にする"},
#   "処理": ["日付を読み、基準の日との差を返す"],
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": ["日の番号"]
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


# {
#   "責務": {"carry_days": "台帳の表を、日の番号と持ち高と受けた割合の列にする"},
#   "処理": ["同じ日の行が2つ以上あれば止める", "前の行で持っていた時だけ、価格の変化とスワップを前の価格で割る"],
#   "引数": {"frame": "carry-forward の台帳の表"},
#   "戻り値": ["日の昇順の CarryDay の一覧"],
#   "エラー": {"ValueError": "同じ日の行が重なる"}
# }
def carry_days(frame: pd.DataFrame) -> list[CarryDay]:
    out: list[CarryDay] = []
    price = 0.0
    held = False
    twice = frame["day"].astype(str)[frame["day"].astype(str).duplicated()]
    if len(twice):
        raise ValueError(f"台帳の日が重なっています: {', '.join(sorted(set(twice)))}")
    for row in frame.sort_values("day").to_dict("records"):
        now = float(row["price_jpy"])
        ret = (now - price + float(row["swap_jpy_per_10k"]) / 10_000) / price if held else 0.0
        held, price = bool(int(row["hold"])), now
        out.append(CarryDay(day_number(str(row["day"])), held, ret))
    return out


# {
#   "責務": {"settlement_days": "決済日の前向きの結果から、日ごとの束の値を作る"},
#   "処理": [
#     "名前と遅れが合う行だけを使う",
#     "同じ日と組で値の違う行があれば止める",
#     "指定の組が全部そろった日だけ、組の平均を値にする",
#     "決済日なのに値を作れない日は欠けとして返す"
#   ],
#   "引数": {
#     "records": "flow_forward_run の行の一覧", "name": "決まりの名前", "latency_ms": "遅れ",
#     "pairs": "束の組", "expected": "数えるべき決済日の番号"
#   },
#   "戻り値": ["{日の番号: 費用後のbp}", "欠けた日の番号の一覧"],
#   "エラー": {"ValueError": "同じ日と組の値が食い違う"}
# }
def settlement_days(
    records: Sequence[dict],
    name: str,
    latency_ms: int,
    pairs: Sequence[str],
    expected: Sequence[int],
) -> tuple[dict[int, float], list[int]]:
    found: dict[int, dict[str, float]] = {}
    for r in records:
        if r["name"] == name and r["latency_ms"] == latency_ms:
            part = found.setdefault(day_number(r["day"]), {})
            net = float(r["net_bp"])
            if part.setdefault(r["pair"], net) != net:
                raise ValueError(f"決済日の記録が食い違います: {r['day']} {r['pair']}")
    values: dict[int, float] = {}
    missing: list[int] = []
    for day in expected:
        part = found.get(day, {})
        if all(p in part for p in pairs):
            values[day] = sum(part[p] for p in pairs) / len(pairs)
        else:
            missing.append(day)
    return values, missing


# {
#   "責務": {"_next_weekday": "次の平日の日の番号を返す"},
#   "処理": ["1日ずつ進め、土日を飛ばす"],
#   "引数": {"day": "日の番号"},
#   "戻り値": ["日の番号"]
# }
def _next_weekday(day: int) -> int:
    day += 1
    while (EPOCH + dt.timedelta(days=day)).weekday() >= 5:
        day += 1
    return day


# {
#   "責務": {"simulate": "2つの記録を、同じ元手と日の予算の仮想の口座の日の円にする"},
#   "処理": [
#     "キャリーの建玉は、予算÷固定した不利な動き と 倍率の上限の小さい方",
#     "決済日を先に配る版は、次の平日までに決済日がある行のキャリーを、残りの予算に縮める",
#     "キャリーの行は、前の行の建玉が受けた割合を得て、建玉の増減に片道の費用を引く",
#     "決済日の建玉は、その日より前の最後の行のキャリーが使った残りの予算で決める",
#     "どの日の値も、その日までの行だけで決まる"
#   ],
#   "引数": {
#     "carry": "CarryDay の昇順の一覧", "settle": "{日の番号: 費用後のbp}",
#     "half": "日の番号から(主の片道の費用, 辛い片道の費用)の割合を返す関数",
#     "version": "倍率の上限と配る順(carry か settlement)", "fixed": "元手、予算、不利な動き",
#     "settle_calendar": "決済日の番号の集合"
#   },
#   "戻り値": ["{日の番号: {main と stress の carry・settlement と建玉}}"]
# }
def simulate(
    carry: Sequence[CarryDay],
    settle: dict[int, float],
    half: Callable[[int], tuple[float, float]],
    version: dict,
    fixed: dict,
    settle_calendar: set[int],
) -> dict[int, dict]:
    capital, budget = fixed["capital_jpy"], fixed["budget_jpy"]
    adverse_c = fixed["carry_adverse"]
    adverse_s = fixed["settlement_adverse_bp"] / 1e4
    full_s = min(version["settlement_cap"] * capital, budget / adverse_s)
    positions: list[float] = []
    for row in carry:
        size = min(version["carry_cap"] * capital, budget / adverse_c) if row.hold else 0.0
        if version["first"] == "settlement" and any(
            d in settle_calendar for d in range(row.day + 1, _next_weekday(row.day) + 1)
        ):
            size = min(size, max(0.0, budget - full_s * adverse_s) / adverse_c)
        positions.append(size)

    out: dict[int, dict] = {}

    def cell(day: int) -> dict:
        blank = {"carry": 0.0, "settlement": 0.0, "carry_position": 0.0, "settlement_size": 0.0}
        return out.setdefault(
            day, {"main": dict(blank), "stress": dict(blank), "row": False, "event": False}
        )

    before = 0.0
    for row, size in zip(carry, positions, strict=True):
        today = cell(row.day)
        today["row"] = True
        costs = half(row.day)
        for (key, _), cost in zip(KINDS, costs, strict=True):
            today[key]["carry"] = before * row.ret - abs(size - before) * cost
            today[key]["carry_position"] = size
        before = size

    for day in sorted(settle):
        held = [s for row, s in zip(carry, positions, strict=True) if row.day < day]
        used = held[-1] * adverse_c if held else 0.0
        if version["first"] == "settlement":
            size = full_s
        else:
            size = min(version["settlement_cap"] * capital, max(0.0, budget - used) / adverse_s)
        today = cell(day)
        today["event"] = True
        for key, _ in KINDS:
            net = settle[day] - (fixed["stress_extra_bp"] if key == "stress" else 0.0)
            today[key]["settlement"] = size * net / 1e4
            today[key]["settlement_size"] = size
    return dict(sorted(out.items()))


# {
#   "責務": {"summarize": "日の円を、合計、最悪日、落ち込み、件数にする"},
#   "処理": ["日の順にキャリーと決済日を足し、元手からの山との差の最大を出す"],
#   "引数": {"days": "simulate の結果", "key": "main か stress"},
#   "戻り値": ["集計の辞書"]
# }
def summarize(days: dict[int, dict], key: str) -> dict:
    daily = [d[key]["carry"] + d[key]["settlement"] for d in days.values()]
    total = peak = drop = 0.0
    for value in daily:
        total += value
        peak = max(peak, total)
        drop = max(drop, peak - total)
    return {
        "total_jpy": total,
        "carry_jpy": sum(d[key]["carry"] for d in days.values()),
        "settlement_jpy": sum(d[key]["settlement"] for d in days.values()),
        "worst_day_jpy": min(daily, default=0.0),
        "max_drawdown_jpy": drop,
        "settlement_days": sum(d["event"] for d in days.values()),
        "carry_rows": sum(d["row"] for d in days.values()),
    }


# {
#   "責務": {"verdict": "結果を見る前に固定した判定を返す"},
#   "処理": [
#     "最悪日が下限を割れば、件数を待たずに停止",
#     "決済日の回数かキャリーの行が足りなければ記録中",
#     "合計が帰無の95%点を超えれば合格、0以下なら停止、間は判定不能"
#   ],
#   "引数": {"summary": "主の版・主の費用の集計", "rules": "固定した判定の値"},
#   "戻り値": ["記録中、合格、停止、判定不能のどれか"]
# }
def verdict(summary: dict, rules: dict) -> str:
    if summary["worst_day_jpy"] < rules["worst_day_floor_jpy"]:
        return "停止"
    if (
        summary["settlement_days"] < rules["min_settlement_days"]
        or summary["carry_rows"] < rules["min_carry_rows"]
    ):
        return "記録中"
    if summary["total_jpy"] > rules["pass_total_jpy"]:
        return "合格"
    return "停止" if summary["total_jpy"] <= 0 else "判定不能"


# {
#   "責務": {"judge": "判定を、2つの件数が初めてそろった日に1回だけ下す"},
#   "処理": [
#     "日の順に読み、両方の件数が初めてそろった日までの集計で判定して固定する",
#     "判定の日までの欠けた決済日が上限を超えれば、合格を判定不能にする",
#     "下限より悪い日が出たら、判定の後でも停止にする"
#   ],
#   "引数": {"days": "simulate の結果", "rules": "固定した判定の値", "missing": "欠けた決済日の番号"},
#   "戻り値": ["判定", "判定した日(YYYY-MM-DD)。記録中はNone"]
# }
def judge(
    days: dict[int, dict], rules: dict, missing: Sequence[int] = ()
) -> tuple[str, str | None]:
    seen: dict[int, dict] = {}
    decided: tuple[str, str | None] = ("記録中", None)
    for day, value in days.items():
        seen[day] = value
        date = str(EPOCH + dt.timedelta(days=day))
        daily = value["main"]["carry"] + value["main"]["settlement"]
        if daily < rules["worst_day_floor_jpy"]:
            return "停止", date
        if decided[1] is None:
            state = verdict(summarize(seen, "main"), rules)
            # 欠けが多いと、悪い日を落とした記録でも合格になり得る
            lost = sum(d <= day for d in missing)
            if state == "合格" and lost > rules.get("max_missing_settlement_days", 0):
                state = "判定不能"
            if state != "記録中":
                decided = (state, date)
    return decided


# {
#   "責務": {"carry_half": "日ごとのキャリーの片道の費用の割合を、費用の正本から返す関数を作る"},
#   "処理": ["R27の固定値の銘柄、時刻、滑り、分位で費用を引き、往復の半分を割合にする"],
#   "引数": {"r27": "R27の固定値", "notional": "費用を引く建玉の円", "days": "要る日の番号"},
#   "戻り値": ["日の番号から(主, 辛い)の割合を返す関数"]
# }
def carry_half(r27: dict, notional: float, days: Sequence[int]) -> Callable:
    c = r27["carry"]
    table: dict[int, tuple[float, float]] = {}
    if days:
        ts = [d * DAY_MS + c["execution_hour_utc"] * 3_600_000 for d in days]
        halves = []
        for key in ("main", "stress"):
            model = load_fx_cost_model(slip_roundtrip_bp=c[f"{key}_slip_roundtrip_bp"])
            cost = model.table(
                [c["symbol"]] * len(days),
                ts,
                0,
                notional,
                venue="gmo_fx",
                quantile=c[f"{key}_quantile"],
            )
            halves.append(cost["total_bp"].to_numpy() / 2 / 1e4)
        table = {d: (float(a), float(b)) for d, a, b in zip(days, *halves, strict=True)}
    return table.__getitem__


# {
#   "責務": {"run": "固定値と2つの記録から、全部の版の円と判定を作る"},
#   "処理": [
#     "開始の日より前の行と決済日は数えない",
#     "決済日の暦は固定の決まりから作り、値のない決済日は欠けとして残す",
#     "主の版と探索の版を、主の費用と辛い費用で集計する。判定は主の版の主の費用だけ"
#   ],
#   "引数": {"cfg": "固定値", "ledger": "キャリーの台帳", "records": "決済日の前向きの結果", "until": "最後の日"},
#   "戻り値": ["結果の辞書"],
#   "エラー": {"ValueError": "固定の決まりの名前が見つからない"}
# }
def run(cfg: dict, ledger: Path, records: Path, until: str) -> dict:
    start, end = day_number(cfg["start"]), day_number(until)
    r27 = tomllib.loads((ROOT / cfg["carry"]["cost_config"]).read_text(encoding="utf-8"))
    carry: list[CarryDay] = []
    if ledger.exists():
        carry = [d for d in carry_days(pd.read_csv(ledger)) if start <= d.day <= end]
    lines: list[dict] = []
    if records.exists():
        lines = [json.loads(x) for x in records.read_text(encoding="utf-8").splitlines() if x]
    frozen = tomllib.loads((ROOT / cfg["settlement"]["frozen_config"]).read_text(encoding="utf-8"))
    item = next((f for f in frozen["frozen"] if f["name"] == cfg["settlement"]["name"]), None)
    if item is None:
        raise ValueError(f"固定の決まりがありません: {cfg['settlement']['name']}")
    spec = forward.Frozen(
        **{
            **item,
            "registered": dt.date.fromisoformat(item["registered"]),
            "pairs": tuple(item["pairs"]),
            "latencies_ms": tuple(item["latencies_ms"]),
        }
    )
    ahead = forward.target_days(spec, EPOCH + dt.timedelta(days=end + 10))
    calendar_days = {(d - EPOCH).days for d in ahead}
    expected = sorted(d for d in calendar_days if start <= d <= end)
    fixed = {
        "capital_jpy": float(cfg["capital_jpy"]),
        "budget_jpy": float(cfg["day_budget_jpy"]),
        "carry_adverse": cfg["carry"]["adverse"],
        "settlement_adverse_bp": cfg["settlement"]["adverse_bp"],
        "stress_extra_bp": cfg["settlement"]["stress_extra_bp"],
    }
    versions = {}
    for version in (cfg["main"], *cfg["explore"]):
        values, missing = settlement_days(
            lines, version["name_rule"], version["latency_ms"], cfg["settlement"]["pairs"], expected
        )
        half = carry_half(r27, version["carry_cap"] * fixed["capital_jpy"], [d.day for d in carry])
        days = simulate(carry, values, half, version, fixed, calendar_days)
        entry = {label: summarize(days, key) for key, label in KINDS}
        entry["欠けた決済日"] = [str(EPOCH + dt.timedelta(days=d)) for d in missing]
        entry["日ごと"] = {str(EPOCH + dt.timedelta(days=d)): v for d, v in days.items()}
        if version is cfg["main"]:
            entry["判定"], entry["判定した日"] = judge(days, cfg["verdict"], missing)
        versions[version["name"]] = entry
    return {
        "開始": cfg["start"],
        "最後の日": until,
        "入力": {
            "キャリーの台帳": "あり" if ledger.exists() else "なし",
            "決済日の記録": "あり" if records.exists() else "なし",
        },
        "版": versions,
    }


# {
#   "責務": {"main": "記録を読み、版ごとの円と判定を表示して書き出す"},
#   "処理": ["引数のパスと固定値で run を呼び、版ごとの1行を表示する"],
#   "引数": {},
#   "戻り値": ["終了コード0"],
#   "副作用": ["--out の結果のファイルを書き直します"]
# }
def main() -> int:
    ap = argparse.ArgumentParser(description="配分器の仮想の口座の前向き記録")
    ap.add_argument("--config", type=Path, default=ROOT / "config/allocator_forward.toml")
    ap.add_argument("--ledger", type=Path, default=ROOT / "data/carry_forward/mxn_jpy.csv")
    ap.add_argument("--records", type=Path, default=ROOT / "results/flows/forward_daily.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "results/allocation/forward.json")
    ap.add_argument("--until", default=dt.date.today().isoformat())
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    result = run(cfg, args.ledger, args.records, args.until)
    print("入力", result["入力"], "開始", result["開始"], "最後の日", result["最後の日"])
    for name, v in result["版"].items():
        m, s = v["主の費用"], v["辛い費用"]
        print(
            f"{name}: 合計{m['total_jpy']:+,.0f}円(辛い{s['total_jpy']:+,.0f}円) "
            f"最悪日{m['worst_day_jpy']:+,.0f}円 落ち込み{m['max_drawdown_jpy']:,.0f}円 "
            f"決済日{m['settlement_days']}回 キャリー{m['carry_rows']}行 "
            f"欠け{len(v['欠けた決済日'])}日" + (f" 判定: {v['判定']}" if "判定" in v else "")
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
