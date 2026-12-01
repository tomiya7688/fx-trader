# ruff: noqa: E501
# 凍結した仕様の結果の表: slow_frozen.pyのpickleから、追加の遅延・入りの不利・金額・手数料の感度と、前半・後半・直近の窓を並べる。日損益の流れのCSVも出す
# 使い方: python slow_report_frozen.py trades.pkl 流れの名前 出力csv(省略可) [開始日 終了日]
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
import slow_lib as sl  # noqa: E402
from fx_trader.integration.streams import save_streams, streams_from_trades  # noqa: E402


# {
#   "責務": {"collect": "取引の行を、追加の遅延ごとに(時刻, 粗利, 手数料, 金額別の滑り)の配列にする"},
#   "戻り値": "{追加の遅延: dict(ts, gross, fee, sym, slip{金額: 配列})}"
# }
def collect(cache, dates, feemul=1.0):
    out = {}
    for d in dates:
        for r in cache[d]:
            o = out.setdefault(r["extra"], dict(ts=[], gross=[], fee=[], sym=[], slip={}))
            o["ts"].append(r["ts"])
            o["gross"].append(r["gross"])
            o["fee"].append(2 * sl.fee_one_way(r["sym"], r["kind"]) * feemul)
            o["sym"].append(r["sym"] + ("_" + r["kind"]))
            for nt, v in r["slip"].items():
                o["slip"].setdefault(nt, []).append(v)
    return {
        k: {a: (np.array(b) if a != "slip" and a != "sym" else b) for a, b in v.items()}
        for k, v in out.items()
    }


# {
#   "責務": {"row": "取引の配列から、損益(粗利-手数料-不利)の複数の指標を1行の文字列にする"},
#   "引数": {"o": "collectの1要素", "days": "全取引日", "slip": "入りの不利(bp)", "nt": "金額(円)。Noneなら滑りなし"},
#   "戻り値": "(行の文字列, 指標の辞書)"
# }
def row(o, days, slip=0.0, nt=None, mask=None):
    pnl = o["gross"] - o["fee"] - slip
    if nt is not None:
        if nt not in o["slip"] or len(o["slip"][nt]) != len(pnl):
            return "n/a", None
        pnl = pnl - np.array(o["slip"][nt])
    ts = o["ts"]
    if mask is not None:
        pnl, ts = pnl[mask], ts[mask]
    m = sl.summarize(ts, pnl, days)
    s = f"{m['n']} | {m['tpd']:.0f} | {m['per_trade']:.2f} | {m['win_rate'] * 100:.0f}% | {m['daywin'] * 100:.1f}% | {m['lo'] * 100:.1f}% | {m['sharpe']:.2f} | {m['worst']:.0f}"
    return s, m


if __name__ == "__main__":
    cache = pickle.load(open(sys.argv[1], "rb"))
    name = sys.argv[2]
    csvp = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
    dates = sorted(cache)
    if len(sys.argv) > 5:
        dates = [d for d in dates if sys.argv[4] <= d <= sys.argv[5]]
    import datetime as dt

    days = sorted(
        {
            int(
                sl.day_index(
                    dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp() + 3600
                )
            )
            for d in dates
        }
    )
    o = collect(cache, dates)
    hdr = "取引数 | 取引/日 | 1回bp | 勝ち取引 | 日勝率 | 下限 | 日シャープ | 最悪の日bp |\n|---|---|---|---|---|---|---|---|---|"
    print(f"## {name}: 日数 {len(days)} ({dates[0]}〜{dates[-1]})")
    print("\n### 追加の遅延(手数料込み、不利なし)\n" + "| 追加の遅延 | " + hdr)
    for ex in sorted(o):
        print(f"| {ex}秒 | {row(o[ex], days)[0]} |")
    print("\n### 入りの不利(追加の遅延0)")
    for sp in (0.0, 1.0, 2.0):
        print(f"| 不利{sp}bp | {row(o[0.0], days, slip=sp)[0]} |")
    print("\n### 金額(追加の遅延0、板を歩いた滑り入り・出)")
    for nt in (20_000, 50_000, 100_000):
        print(f"| {nt}円 | {row(o[0.0], days, nt=nt)[0]} |")
    print("\n### 手数料なし(追加の遅延0)")
    oz = collect(cache, dates, feemul=0.0)
    print(f"| 手数料0 | {row(oz[0.0], days)[0]} |")
    print("\n### 窓(追加の遅延0)")
    ts = o[0.0]["ts"]
    di = sl.day_index(ts)
    half = days[len(days) // 2]
    last = days[-max(1, len(days) // 4) :]
    for lab, mk, dd in (
        ("前半", di < half, [d for d in days if d < half]),
        ("後半", di >= half, [d for d in days if d >= half]),
        ("直近1/4", np.isin(di, last), last),
    ):
        print(f"| {lab} | {row(o[0.0], dd, mask=mk)[0]} |")
    print("\n### 銘柄別(追加の遅延0)")
    syms = np.array(o[0.0]["sym"])
    for s in sorted(set(syms)):
        print(f"| {s} | {row(o[0.0], days, mask=(syms == s))[0]} |")
    if csvp:
        # 日損益の流れ。サンプルの取引日(days)に入る取引だけを日ごとに足す(日の端の2時間ぶんの取引日は除く)
        ts = np.array(o[0.0]["ts"])
        pnl = o[0.0]["gross"] - o[0.0]["fee"]
        keep = np.isin(sl.day_index(ts), days)
        st = streams_from_trades(
            name, "slow_leadlag", (ts[keep] * 1000).astype(np.int64), pnl[keep]
        )
        save_streams([st], Path(csvp))
        Path(csvp + ".days").write_text(
            ",".join(str(int(d) + 1) for d in days)
        )  # integration/streams.py の取引日の番号は、ここの日の番号より1大きい
        print("csv", csvp, len(st.days), "日")
