"""決済日の売りの脚に、過去の1分足の始値から作った気配を流し、研究の日の記録と突き合わせます。

仮想の口座と一時の記録置き場だけを使います。価格の保存先は読むだけです。注文も通信もしません。
"""

import argparse
import csv
import datetime as dt
import json
import sys
import tempfile
import tomllib
from pathlib import Path

from fx_trader.flows import settlement_null as sn
from fx_trader.modes.config import load_modes_config
from fx_trader.predict.config import load_predict_config
from fx_trader.runtime import settlement_replay as sr
from fx_trader.runtime.settlement_sell import load_settlement_settings

ROOT = Path(__file__).resolve().parents[2]
EPOCH = dt.date(1970, 1, 1)
# GMOの1分足がそろう最初の営業日の前
START = dt.date(2023, 10, 28)
# 研究の流れの往復の手数料(bp)
FEE_BP = 0.4


# {
#   "責務": {"ladder": "研究の条件から本番の脚の条件まで、1つずつ足す条件の列を返す"},
#   "処理": ["滑り、遅れ、逆指値、休日、数量の単位の順に本番の値へ置き換える"],
#   "引数": {"latency_ms": "本番の遅れ", "lot": "本番の数量の単位", "slip": "本番の滑り"},
#   "戻り値": {"steps": "(表示名, 条件)の列"}
# }
def ladder(latency_ms: int, lot: int, slip: float) -> list[tuple[str, sr.Variant]]:
    v = sr.Variant
    return [
        ("研究の条件で脚を通す", v("s0", 0.0, 0, False, False, 1)),
        ("片道の滑り0.5スプレッドを足す", v("s1", slip, 0, False, False, 1)),
        ("約定の遅れ1,000ミリ秒を足す", v("s2", slip, latency_ms, False, False, 1)),
        ("逆指値0.5%を足す", v("s3", slip, latency_ms, True, False, 1)),
        ("FXの休日を除く", v("s4", slip, latency_ms, True, True, 1)),
        ("100通貨に切り下げる", v("s5", slip, latency_ms, True, True, lot)),
    ]


# {
#   "責務": {"research_from_bars": "研究の式で、読んだ足から日ごとのbpを作り直す"},
#   "処理": ["仲値の始値で売り、返しの始値で買い戻した値を、値のある組で平均する"],
#   "引数": {"bars": "日→足", "settings": "脚の固定値", "days": "対象の日"},
#   "戻り値": {"values": "日→bp(値が無い日は入れない)"}
# }
def research_from_bars(bars: dict, settings, days: list) -> dict:
    values = {}
    for day in days:
        data = {}
        for pair in settings.pairs:
            bid = {ts: b[0] for (p, ts), (b, _) in bars[day].items() if p == pair}
            ask = {ts: a[0] for (p, ts), (_, a) in bars[day].items() if p == pair}
            data[pair] = (bid, ask)
        anchor = sr.anchor_ms(settings, day)
        matrix = sn.variant_matrix(data, [anchor], [(0, settings.exit_s // 60, -1)], FEE_BP)
        if matrix[0, 0] == matrix[0, 0]:
            values[day] = float(matrix[0, 0])
    return values


# {
#   "責務": {"read_stream": "研究の決済日の日の流れを読む"},
#   "処理": ["期間の中の行の、日とbpを読む"],
#   "引数": {"path": "流れのCSV", "start": "開始日", "until": "終了日"},
#   "戻り値": {"values": "日→bp"}
# }
def read_stream(path: Path, start: dt.date, until: dt.date) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            (EPOCH + dt.timedelta(days=int(r["day"])), float(r["pnl_bp"]))
            for r in csv.DictReader(handle)
            if r["stream"] == "flow:settle_fix_sell"
        ]
    return {day: bp for day, bp in rows if start <= day <= until}


# {
#   "責務": {"main": "本番の脚の通しの再生と、研究との差の段ごとの分解と、感度を書き出す"},
#   "処理": [
#     "決済日の足を読み、通しの再生、日ごとの独立の再生、感度の版を回す",
#     "研究の流れ、足からの作り直し、段ごとの条件の合計の差を並べる",
#     "日ごとの値と集計をJSONに書く"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONと、一時のフォルダの記録を作ります"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="決済日の脚を過去の足で再生します")
    parser.add_argument("--db", type=Path, required=True, help="価格の保存先(読むだけ)")
    parser.add_argument("--start", type=dt.date.fromisoformat, default=START)
    parser.add_argument("--until", type=dt.date.fromisoformat, default=sr.LAST_DAY)
    parser.add_argument("--stream", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    parser.add_argument("--work", type=Path, default=None, help="一時の記録を置く親フォルダ")
    parser.add_argument("--out", type=Path, default=ROOT / "results/flows/settlement_replay.json")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    settings = load_settlement_settings(ROOT / "config/virtual_settlement.toml")
    modes = load_modes_config(ROOT / "config/modes.toml")
    predict = load_predict_config(ROOT / "config/predict.toml")
    holidays = tomllib.loads((ROOT / "config/default.toml").read_text(encoding="utf-8"))[
        "fx_holidays"
    ]
    fee, slip = predict.fee_rates["gmo_fx"], predict.slippage_spreads
    days = sr.replay_days(settings, args.start, args.until)
    bars = sr.load_day_bars(args.db, settings, days)
    steps = ladder(settings.latency_ms, settings.lot, slip)
    production = steps[-1][1]
    extra = [
        (
            "約定の値を1分後の始値にする",
            sr.Variant(
                "late1", slip, settings.latency_ms, True, True, settings.lot, fill_minutes=1
            ),
        ),
        (
            "逆指値を分の高値でも判定する",
            sr.Variant(
                "extremes", slip, settings.latency_ms, True, True, settings.lot, stop_extremes=True
            ),
        ),
    ]
    with tempfile.TemporaryDirectory(dir=args.work) as work:

        def replay(variant: sr.Variant, continuous: bool) -> list[sr.DayResult]:
            return sr.run_replay(
                settings, variant, bars, days, Path(work), modes, fee, holidays, continuous
            )

        main_run = replay(production, True)
        alone = {variant.name: replay(variant, False) for _, variant in steps}
        sensitivity = {name: replay(variant, True) for name, variant in extra}

    capital = settings.capital_jpy
    # 研究の流れの円。建玉の総額(元手×倍率の上限)にbpをかける
    yen = capital * settings.cap / 1e4
    stream = read_stream(args.stream, args.start, args.until)
    rebuilt = research_from_bars(bars, settings, days)
    columns = [
        ("研究の流れ(results/streams)", {d: bp * yen for d, bp in stream.items()}),
        ("同じ式を足から作り直す", {d: bp * yen for d, bp in rebuilt.items()}),
        *[(name, {r.day: r.pnl for r in alone[v.name]}) for name, v in steps],
        ("通しで回す(停止の床と緊急停止)", {r.day: r.pnl for r in main_run}),
    ]
    waterfall, previous = [], None
    for name, values in columns:
        row = {"step": name, "total_jpy": sum(values.values())}
        if previous is not None:
            gaps = [values.get(d, 0.0) - previous.get(d, 0.0) for d in set(values) | set(previous)]
            row["change_jpy"] = sum(gaps)
            row["changed_days"] = sum(abs(g) > 1 for g in gaps)
            row["largest_day_change_jpy"] = max(gaps, key=abs, default=0.0)
        waterfall.append(row)
        previous = values
    days_out = [
        {
            "day": day.isoformat(),
            **{f"col{i}": values.get(day) for i, (_, values) in enumerate(columns)},
            "status": row.status,
            "reason": row.reason,
            "pairs": row.pairs,
            "stops": row.stops,
            "notional_jpy": row.notional,
        }
        for day, row in zip(days, main_run, strict=True)
    ]
    out = {
        "period": [args.start.isoformat(), args.until.isoformat()],
        "quotes": "GMOの1分足の始値から作った気配(秒の気配は期間内に無い)",
        "summary": sr.summarize(main_run, capital),
        "research_days": len(stream),
        "research_missing_days": sorted(d.isoformat() for d in set(days) - set(stream)),
        "extra_research_days": sorted(d.isoformat() for d in set(stream) - set(days)),
        "independent": {name: sr.summarize(alone[v.name], capital) for name, v in steps},
        "sensitivity": {n: sr.summarize(r, capital) for n, r in sensitivity.items()},
        "waterfall": waterfall,
        "columns": [name for name, _ in columns],
        "days": days_out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    shown = {
        k: out[k]
        for k in (
            "summary",
            "research_days",
            "research_missing_days",
            "extra_research_days",
            "waterfall",
            "sensitivity",
        )
    }
    print(json.dumps(shown, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
