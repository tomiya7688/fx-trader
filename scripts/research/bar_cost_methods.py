"""同じ仮の予想に対して取引の方法を変え、費用の後の円を測る。

設計: docs/verification/20261223-bar-cost-methods.md
発見期間だけを読み取り専用で読む。予想は次の足の向きから作る仮の信号で、当たる根拠はない。
データの読み方・足・費用は bar_cost_breakeven.py と同じ。
結果: results/discovery/bar_cost_methods.json
"""

import argparse
import datetime as dt
import importlib.util
import json
import sqlite3
import tomllib
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.costs.canonical import CostModel, load_cost_model, load_fx_cost_model
from fx_trader.predict.adaptive import margin_carry_bp

_spec = importlib.util.spec_from_file_location(
    "bar_cost_breakeven", Path(__file__).with_name("bar_cost_breakeven.py")
)
bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bc)

OUT = bc.ROOT / "results" / "discovery" / "bar_cost_methods.json"
BASE = bc.ROOT / "results" / "discovery" / "bar_cost_breakeven.json"
CAPITAL = bc.CAPITAL_JPY
YEAR_MS = 365.25 * 86_400_000
SEED = 20261223
FORECAST_BARS = 20
QUANTILE_BARS = 500
QUANTILE_MIN = 100
KEEP_PROB = 0.6  # 向きが続く場合に、前の向きをそのまま出す確率
SIZE_FULL = 0.2  # 2q-1がこの値以上なら建玉を上限にする
MIN_HIT_BARS = 100  # 的中率の推定に要る、前の足の数(値動き0を除く)
NO_CONF = ("A", "B", "C", "D", "E2", "E3", "E5", "F50", "F80", "F90")
CONF = ("Q1", "Q2", "Q3", "Q4", "Q5")
METHODS = NO_CONF + CONF
EXTRA = ("G", "GQ1", "O")
HOLDING = {"B", "D", "E2", "E3", "E5", "Q2", "Q5"}  # 建玉の区間ごとに費用が掛かる方法


# {
#   "責務": {"_scenario": "仮の信号の場面を1つ作る"},
#   "引数": {
#     "p": "平均の的中率", "spread": "自信の散らばり(narrow|wide|full)",
#     "keep": "向きが続く場合はTrue", "over": "自信過剰はTrue"
#   },
#   "戻り値": ["場面の辞書"]
# }
def _scenario(p: float, spread: str, keep: bool = False, over: bool = False) -> dict:
    kind = "over" if over else ("keep" if keep else "iid")
    return {"name": f"p{p}-{spread}-{kind}", "p": p, "spread": spread, "keep": keep, "over": over}


SCENARIOS = [
    *(_scenario(p, s, k) for p in (0.52, 0.55) for k in (False, True) for s in ("narrow", "wide")),
    *(_scenario(p, "wide", over=True) for p in (0.52, 0.55)),
    _scenario(1.0, "full"),
]


# {
#   "責務": {"signed_moves": "次の足との対応を、符号つきの値動きで出す"},
#   "処理": ["穴の扱いは next_bar_moves と同じ(4日と足の1.5倍の大きい方を超える組は捨てる)"],
#   "引数": {"t_end": "足の終わり(ms)", "close": "終値", "frame_ms": "足の長さ(ms)"},
#   "戻り値": ["元の足の添字", "建てる時刻(ms)", "保有(ms)", "終値の変化の割合"]
# }
def signed_moves(t_end, close, frame_ms: int):
    t = np.asarray(t_end, dtype=np.int64)
    c = np.asarray(close, dtype=np.float64)
    hold = np.diff(t)
    idx = np.flatnonzero(hold <= max(4 * 86_400_000, int(1.5 * frame_ms)))
    return idx, t[idx], hold[idx], c[idx + 1] / c[idx] - 1


# {
#   "責務": {"make_signal": "次の足の向きから、足ごとに自信の違う仮の予想を作る"},
#   "処理": [
#     "d=自信-0.5を場面の分布から引き、確率0.5+dで実際の向き、残りは逆の向きにする",
#     "向きが続く場合は確率KEEP_PROBで前の向きを保ち(自信0.5)、新しい予想はdを1-KEEP_PROBで割る",
#     "自信過剰は表示の自信を0.5+2dにする",
#     "乱数は本数だけで決まる順に引くので、後の値動きは前の予想を変えない(自信は値動きによらない)"
#   ],
#   "引数": {"ret": "次の足の値動き", "sc": "場面", "rng": "乱数"},
#   "戻り値": ["向き(+1か-1)", "表示の自信(0.5〜1)"]
# }
def make_signal(ret, sc: dict, rng):
    n = len(ret)
    u, correct, fresh, coin = (rng.random(n) for _ in range(4))
    mu = sc["p"] - 0.5
    if sc["spread"] == "full":
        d = np.full(n, 0.5)
    else:
        d = mu * (0.5 + u) if sc["spread"] == "narrow" else -mu * np.log1p(-u)
        d = np.minimum(d / (1 - KEEP_PROB) if sc["keep"] else d, 0.49)
    true = np.sign(ret)
    true = np.where(true == 0, np.where(coin < 0.5, 1.0, -1.0), true)
    s = np.where(correct < 0.5 + d, true, -true)
    q = 0.5 + (np.minimum(2 * d, 0.49) if sc["over"] else d)
    if sc["keep"]:
        new = fresh >= KEEP_PROB
        new[:1] = True
        last = np.maximum.accumulate(np.where(new, np.arange(n), 0))
        s = s[last]
        q = np.where(new, q, 0.5)
    return s, q


# {
#   "責務": {"prepare": "1組の足から、場面によらない材料(値動き・費用・見込み)を作る"},
#   "処理": [
#     "値幅の見込みは、直前に終わったFORECAST_BARS本の絶対値幅の平均(その足の次の値動きは含まない)",
#     "F用の分位は、過去QUANTILE_BARS本の見込みの中で取る",
#     "実際の保有の費用(1本の建て)と、足の長さの保有の事前の費用を作る",
#     "穴の後と、前半後半の境を、建玉の区切り(brk)にする"
#   ],
#   "引数": {
#     "bars": "frame_barsの結果(t_end,c,h,l)", "frame_ms": "足の長さ(ms)", "symbol": "費用の銘柄",
#     "venue": "取引所の区分", "model": "費用の模型", "min_yen": "足ごとの最小注文の円(barsと同じ長さ)"
#   },
#   "戻り値": ["材料の辞書"]
# }
def prepare(bars: dict, frame_ms: int, symbol: str, venue: str, model: CostModel, min_yen) -> dict:
    idx, entry, hold, ret = signed_moves(bars["t_end"], bars["c"], frame_ms)
    n = len(ret)
    names = np.full(n, symbol, dtype=object)
    cost = model.table(names, entry, hold, CAPITAL, venue)
    nominal = model.table(names, entry, frame_ms, CAPITAL, venue)
    fc = pd.Series(np.abs(ret) * 1e4).shift(1).rolling(FORECAST_BARS).mean()
    rolling = fc.rolling(QUANTILE_BARS, min_periods=QUANTILE_MIN)
    gap = np.r_[True, entry[1:] != entry[:-1] + hold[:-1]] if n else np.zeros(0, bool)
    mid = (int(entry[0]) + int(entry[-1])) // 2 if n else 0
    half = int(np.searchsorted(entry, mid))
    brk = gap.copy()
    if half < n:
        brk[half] = True
    crypto = venue != "gmo_fx"
    return {
        "symbol": symbol,
        "venue": venue,
        "model": model,
        "entry": entry,
        "hold": hold,
        "ret": ret,
        "cost": cost["total_bp"].to_numpy(),
        "cost_flat": (cost["total_bp"] - cost["carry_bp"]).to_numpy(),
        "cost_nom": nominal["total_bp"].to_numpy(),
        # 指値: 建ての価格差の半分を引かない。暗号資産はメイカー手数料0(仮定)
        "cost_maker": (
            cost["total_bp"] - cost["spread_bp"] / 2 - (cost["fee_bp"] / 2 if crypto else 0)
        ).to_numpy(),
        "half_spread": cost["spread_bp"].to_numpy() / 2,
        "price": np.asarray(bars["c"], dtype=np.float64)[idx],
        "low_next": np.asarray(bars["l"], dtype=np.float64)[idx + 1],
        "high_next": np.asarray(bars["h"], dtype=np.float64)[idx + 1],
        "min_yen": np.asarray(min_yen, dtype=np.float64)[idx],
        "fc_bp": fc.to_numpy(),
        "fc_q": {f"F{k}": rolling.quantile(k / 100).to_numpy() for k in (50, 80, 90)},
        "gap": gap,
        "brk": brk,
        "half": half,
    }


# {
#   "責務": {"_ffill": "NaNを直前の値で埋める"},
#   "引数": {"x": "先頭が数値の配列"},
#   "戻り値": ["埋めた配列"]
# }
def _ffill(x):
    at = np.where(np.isnan(x), 0, np.arange(len(x)))
    return x[np.maximum.accumulate(at)]


# {
#   "責務": {"past_hit_rate": "各足で建てる時点までの結果だけから、予想の的中率を推定する"},
#   "処理": [
#     "それより前の足の当たりの割合。値動き0の足は数えない",
#     "前の足がMIN_HIT_BARS本に満たない間はNaN(条件が成り立たず、建てない)"
#   ],
#   "引数": {"s": "予想の向き", "ret": "次の足の値動き(その足の値は推定に使わない)"},
#   "戻り値": ["足ごとの推定の的中率"]
# }
def past_hit_rate(s, ret):
    moved = ret != 0
    count = np.r_[0, np.cumsum(moved)[:-1]]
    hits = np.r_[0, np.cumsum(moved & (s * ret > 0))[:-1]]
    return np.where(count >= MIN_HIT_BARS, hits / np.maximum(count, 1), np.nan)


# {
#   "責務": {"positions": "方法の規則で、足ごとの建玉(元手に対する符号つきの量)を作る"},
#   "処理": [
#     "A/Bは予想の向きそのまま。CとQ1は期待値が事前の費用を超える足だけ",
#     "CとDの的中率は past_hit_rate で過去の足だけから推定する",
#     "D/Q5は同じ向きが続く間に条件が一度でも成り立てば持つ",
#     "Eは同じ向きがk回続いた時に入れ替える(穴の後は最初の予想で建てる)",
#     "Q2は条件が成り立つ向きだけに入れ替え、ほかは持ち続ける。Q3/Q4は自信で量を変える"
#   ],
#   "引数": {
#     "method": "方法の記号", "case": "prepareの結果", "s": "予想の向き", "q": "表示の自信"
#   },
#   "戻り値": ["建玉の量の配列(-1〜1)"]
# }
def positions(method: str, case: dict, s, q):
    fc, cost, gap = case["fc_bp"], case["cost_nom"], case["gap"]
    if method in ("A", "B", "G"):
        return s.copy()
    if method == "C":
        return np.where((2 * past_hit_rate(s, case["ret"]) - 1) * fc > cost, s, 0.0)
    if method[0] == "F":
        return np.where(fc >= case["fc_q"][method], s, 0.0)
    confident = (2 * q - 1) * fc > cost
    if method in ("Q1", "GQ1"):
        return np.where(confident, s, 0.0)
    if method in ("Q3", "Q4"):
        size = np.minimum(1.0, np.maximum(0.0, 2 * q - 1) / SIZE_FULL)
        size = np.where(size * CAPITAL >= case["min_yen"], size, 0.0)
        return size * s if method == "Q3" else np.where(confident, size * s, 0.0)
    if method == "Q2":
        x = np.where(confident, s, np.where(gap, 0.0, np.nan))
        return _ffill(x)
    run_start = gap | np.r_[True, s[1:] != s[:-1]]
    start_at = np.maximum.accumulate(np.where(run_start, np.arange(len(s)), 0))
    if method[0] == "E":
        long_enough = np.arange(len(s)) - start_at + 1 >= int(method[1:])
        return _ffill(np.where(long_enough | gap, s, np.nan))
    if method in ("D", "Q5"):
        if method == "Q5":
            gate = confident
        else:
            gate = (2 * past_hit_rate(s, case["ret"]) - 1) * fc > cost
        total = np.cumsum(gate)
        opened = total - (total[start_at] - gate[start_at]) > 0
        return np.where(opened, s, 0.0)
    raise KeyError(method)


# {
#   "責務": {"maker_fill": "指値が約定しない足の建玉を0にする(仮定)"},
#   "処理": ["次の足の安値(買い)か高値(売り)が、指値から価格差の半分を超えた時だけ約定"],
#   "引数": {"case": "材料", "pos": "成行の場合の建玉"},
#   "戻り値": ["約定した建玉"]
# }
def maker_fill(case: dict, pos):
    edge = case["half_spread"] / 1e4
    bought = (pos > 0) & (case["low_next"] < case["price"] * (1 - edge))
    sold = (pos < 0) & (case["high_next"] > case["price"] * (1 + edge))
    return np.where(bought | sold, pos, 0.0)


# {
#   "責務": {"evaluate": "建玉の列から、足ごとの費用後の円と取引の数を出す"},
#   "処理": [
#     "損益は建玉×次の足の値動き×元手",
#     "1本の建ては足ごとに往復1回。持ち続ける方法は同じ建玉の区間を往復1回にし、区間の始めに費用を引く",
#     "費用は建玉10万円のbpに、建玉の量を掛ける"
#   ],
#   "引数": {
#     "case": "材料", "pos": "建玉", "mode": "bar|hold|maker", "brk": "建玉を必ず切る位置"
#   },
#   "戻り値": ["足ごとの円", "足ごとの取引の数(建てた位置に1)"]
# }
def evaluate(case: dict, pos, mode: str, brk):
    net = pos * case["ret"] * CAPITAL
    trades = np.zeros(len(pos))
    yen_per_bp = CAPITAL / 1e4
    if mode != "hold":
        cost = case["cost_maker" if mode == "maker" else "cost"]
        trades[pos != 0] = 1
        return net - np.abs(pos) * cost * yen_per_bp, trades
    change = brk | np.r_[True, pos[1:] != pos[:-1]]
    first = np.flatnonzero(change)
    last = np.r_[first[1:], len(pos)] - 1
    held = pos[first] != 0
    first, last = first[held], last[held]
    entry = case["entry"]
    model = case["model"]
    # 手数料・価格差・滑りは建てた足の値、持ち越しは区間全体。正本の table と同じ値になる
    carry = margin_carry_bp(
        entry[first],
        entry[last] + case["hold"][last],
        rate=model.carry_rate,
        hour_jst=model.carry_hour_jst,
    )
    net[first] -= np.abs(pos[first]) * (case["cost_flat"][first] + carry) * yen_per_bp
    trades[first] = 1
    return net, trades


# {
#   "責務": {"metrics": "足ごとの円から、年の円・取引数・最大ドローダウン・破産を出す"},
#   "処理": [
#     "累積の損が元手に達した足で止め、全損(-元手)にする",
#     "年数は最初の建てから最後の決済まで"
#   ],
#   "引数": {"net": "足ごとの円", "trades": "取引の数", "entry": "時刻", "hold": "保有"},
#   "戻り値": ["yen(年の円),per_year(年の取引数),mdd,trades,ruin_ms(なければNone)"]
# }
def metrics(net, trades, entry, hold) -> dict:
    if not len(net):
        return {"yen": 0.0, "per_year": 0.0, "mdd": 0.0, "trades": 0.0, "ruin_ms": None}
    years = (int(entry[-1] + hold[-1]) - int(entry[0])) / YEAR_MS
    cum = np.cumsum(net)
    broke = np.flatnonzero(cum <= -CAPITAL)
    stop = int(broke[0]) + 1 if len(broke) else len(net)
    cum = cum[:stop]
    total = -float(CAPITAL) if len(broke) else float(cum[-1])
    count = float(trades[:stop].sum())
    return {
        "yen": total / years,
        "per_year": count / years,
        "mdd": float(np.max(np.maximum(np.maximum.accumulate(cum), 0.0) - cum)),
        "trades": count,
        "ruin_ms": int(entry[stop - 1]) if len(broke) else None,
    }


# {
#   "責務": {"run_method": "1つの方法を、全期間・前半・後半で測る"},
#   "引数": {"method": "方法", "case": "材料", "s": "向き", "q": "自信"},
#   "戻り値": ["全期間の指標と、前半y1・後半y2の年の円"]
# }
def run_method(method: str, case: dict, s, q) -> dict:
    mode = "hold" if method in HOLDING else "bar"
    if method == "O":
        gate = (2 * q - 1) * np.abs(case["ret"]) * 1e4 > case["cost"]
        pos = np.where(gate, s, 0.0)
    elif method in ("G", "GQ1"):
        mode = "maker"
        pos = maker_fill(case, positions(method, case, s, q))
    else:
        pos = positions(method, case, s, q)
    net, trades = evaluate(case, pos, mode, case["brk"])
    entry, hold, half = case["entry"], case["hold"], case["half"]
    out = metrics(net, trades, entry, hold)
    for key, part in (("y1", slice(None, half)), ("y2", slice(half, None))):
        out[key] = metrics(net[part], trades[part], entry[part], hold[part])["yen"]
    return out


# {
#   "責務": {"measure_case": "1組の全場面・全方法を、複数の種で測って平均する"},
#   "処理": [
#     "回数は100万÷本数(1〜20)。種は(銘柄,足,場面,回)から決める",
#     "円などは回の平均。ruinは破産した回の割合、posは年の円が正の回の割合",
#     "実現した的中率、表示の自信の平均、向きが入れ替わった率も出す"
#   ],
#   "引数": {"case": "材料", "frame_index": "足の番号"},
#   "戻り値": ["場面名→結果の辞書"]
# }
def measure_case(case: dict, frame_index: int) -> dict:
    n = len(case["ret"])
    repeats = max(1, min(20, 1_000_000 // n))
    out = {}
    for number, sc in enumerate(SCENARIOS):
        runs = {m: [] for m in (*METHODS, *EXTRA)}
        hits, confs, flips = [], [], []
        for k in range(repeats):
            seed = [SEED, zlib.crc32(case["symbol"].encode()), frame_index, number, k]
            s, q = make_signal(case["ret"], sc, np.random.default_rng(seed))
            moved = case["ret"] != 0
            hits.append(float(np.mean(s[moved] * case["ret"][moved] > 0)) if moved.any() else 0.0)
            confs.append(float(q.mean()))
            flips.append(float(np.mean(s[1:] != s[:-1])) if n > 1 else 0.0)
            for method in runs:
                runs[method].append(run_method(method, case, s, q))
        methods = {}
        for method, rows in runs.items():
            row = {
                key: round(float(np.mean([r[key] for r in rows])), 1)
                for key in ("yen", "per_year", "mdd", "trades", "y1", "y2")
            }
            broke = [r["ruin_ms"] for r in rows if r["ruin_ms"] is not None]
            row["ruin"] = len(broke) / repeats
            if broke:
                stamp = dt.datetime.fromtimestamp(int(np.median(broke)) / 1000, dt.UTC)
                row["ruin_date"] = str(stamp.date())
            row["pos"] = float(np.mean([r["yen"] > 0 for r in rows]))
            methods[method] = row
        out[sc["name"]] = {
            "repeats": repeats,
            "hit": float(np.mean(hits)),
            "confidence": float(np.mean(confs)),
            "flip": float(np.mean(flips)),
            "methods": methods,
        }
    return out


# {
#   "責務": {"measure_symbol": "1銘柄の発見期間の1分足を読み、全部の足を測る"},
#   "処理": [
#     "読み方は bar_cost_breakeven と同じで、終わりは発見期間の終わり",
#     "最小注文の円は、暗号資産は建てる時の価格×最小数量、為替は固定値(Noneは0)"
#   ],
#   "引数": {
#     "store": "読み取り専用のStore", "asset": "fx|crypto", "source": "取得元", "symbol": "銘柄",
#     "cost_symbol": "費用の銘柄", "model": "費用の模型",
#     "min_order": "(暗号資産)最小数量か(為替)最小注文の円。なければNone"
#   },
#   "戻り値": ["frames(足ごとの結果)。行がなければNone"]
# }
def measure_symbol(store, asset, source, symbol, cost_symbol, model, min_order) -> dict | None:
    end = bc.discovery_end_ms(asset)
    series = bc.load_series(
        store, source, symbol, bc.sa.period_start_ms(asset), end, assumed_spread=lambda _ts: 0.0
    )
    if len(series.ts_ms) == 0:
        return None
    bc.check_discovery(series.ts_ms, end)
    venue = "gmo_fx" if asset == "fx" else "gmo_leverage"
    frames = {}
    for index, (name, frame_ms) in enumerate(bc.FRAMES.items()):
        bars = bc.frame_bars(series, name)
        if len(bars["c"]) < 2:
            continue
        units = min_order or 0.0
        min_yen = bars["c"] * units if asset == "crypto" else np.full(len(bars["c"]), units)
        case = prepare(bars, frame_ms, cost_symbol, venue, model, min_yen)
        n = len(case["ret"])
        if not n:
            continue
        frames[name] = {
            "n": n,
            "exact_next_share": float(np.mean(case["hold"] == frame_ms)),
            "scenarios": measure_case(case, index),
        }
        print(cost_symbol, name, n, flush=True)
    return {"frames": frames}


# {
#   "責務": {"summarize_results": "場面ごとに、足の最良の方法、Aの赤字が黒字になる数、前半で選んだ結果を数える"},
#   "処理": [
#     "対象は疎でなく本数30以上の組。黒字は年の円が正・取引30回以上・破産なし",
#     "足の最良は、銘柄の中央値の年の円が最大の方法(15の方法だけ)",
#     "前半の円が最大の方法を選び、後半の円をAと後半の最良と並べる",
#     "選んだ結果の0円は、全期間で取引なしと、後半だけ建てなかったに分ける"
#   ],
#   "引数": {"result": "runの結果"},
#   "戻り値": ["場面名→要約"]
# }
def summarize_results(result: dict) -> dict:
    cells = [
        (row["symbol"], name, frame)
        for row in result["symbols"]
        if row["status"] == "ok"
        for name, frame in row["frames"].items()
        if frame["exact_next_share"] >= 0.5 and frame["n"] >= 30
    ]

    def black(m):
        return m["yen"] > 0 and m["trades"] >= 30 and m["ruin"] == 0

    out = {}
    for sc in SCENARIOS:
        name = sc["name"]
        data = [(sym, fr, f["scenarios"][name]["methods"]) for sym, fr, f in cells]
        red = [m for _, _, m in data if m["A"]["yen"] <= 0]
        picks = []
        for sym, fr, m in data:
            chosen = max(METHODS, key=lambda k: m[k]["y1"])
            picks.append(
                {
                    "symbol": sym,
                    "frame": fr,
                    "method": chosen,
                    "y2": m[chosen]["y2"],
                    "a_y2": m["A"]["y2"],
                    "best_y2": max(m[k]["y2"] for k in METHODS),
                    "trades": m[chosen]["trades"],
                }  # fmt: skip
            )
        frames = {}
        for frame in bc.FRAMES:
            group = [m for _, fr, m in data if fr == frame]
            if not group:
                continue
            median = {k: float(np.median([m[k]["yen"] for m in group])) for k in (*METHODS, *EXTRA)}
            best = max(METHODS, key=median.get)
            split = [x for x in picks if x["frame"] == frame]
            frames[frame] = {
                "symbols": len(group),
                "best": best,
                "best_yen": median[best],
                "best_black": sum(black(m[best]) for m in group),
                "median_yen": median,
                "split_y2": float(np.median([x["y2"] for x in split])),
                "split_a_y2": float(np.median([x["a_y2"] for x in split])),
                "split_positive": sum(x["y2"] > 0 for x in split),
            }
        out[name] = {
            "target": len(data),
            "a_black": sum(black(m["A"]) for _, _, m in data),
            "a_red": len(red),
            "a_red_other_black": sum(any(black(m[k]) for k in METHODS) for m in red),
            "a_red_noconf_black": sum(any(black(m[k]) for k in NO_CONF) for m in red),
            "a_red_maker_black": sum(any(black(m[k]) for k in ("G", "GQ1")) for m in red),
            "black_by_method": {
                k: sum(black(m[k]) for _, _, m in data) for k in (*METHODS, *EXTRA)
            },
            "frames": frames,
            "split": {
                "chosen_positive": sum(x["y2"] > 0 for x in picks),
                "chosen_zero": sum(x["y2"] == 0 for x in picks),
                "chosen_never_traded": sum(x["trades"] == 0 for x in picks),
                "chosen_idle_second_half": sum(x["y2"] == 0 and x["trades"] > 0 for x in picks),
                "a_positive": sum(x["a_y2"] > 0 for x in picks),
                "a_red_chosen_positive": sum(x["a_y2"] <= 0 < x["y2"] for x in picks),
                "hindsight_positive": sum(x["best_y2"] > 0 for x in picks),
                "picks": picks,
            },
        }
    return out


# {
#   "責務": {"stage_a_confidence": "保存済みの段階Aの上下の予想の自信の散らばりと較正を、発見期間だけで数える"},
#   "処理": [
#     "*_bin2_*.npz だけを読む。判断の時刻+足の長さが発見期間の終わり以下の行だけを使う",
#     "足ごとに、自信-0.5の平均・標準偏差・分位と、実際の的中率を出す"
#   ],
#   "引数": {"preds": "予想の保存フォルダ"},
#   "戻り値": ["足→指標。ファイルがなければ空"]
# }
def stage_a_confidence(preds: Path) -> dict:
    found: dict[str, list] = {}
    for path in sorted(preds.glob("*_bin2_*.npz")):
        parts = path.name.split("_bin2_")[0].split("_")
        asset, frame = parts[0], parts[-1]
        if frame not in bc.FRAMES:
            continue
        with np.load(path) as z:
            keep = z["t"] + bc.FRAMES[frame] <= bc.discovery_end_ms(asset)
            p, d, r = z["p"][keep], z["d"][keep], z["r"][keep]
        ok = np.isfinite(p) & (r != 0) & (d != 0)
        found.setdefault(frame, []).append(
            (p[ok], (np.sign(r[ok]) == d[ok]), "_".join(parts[1:-1]))
        )
    out = {}
    for frame, parts in found.items():
        p = np.concatenate([x[0] for x in parts]).astype(np.float64)
        hit = np.concatenate([x[1] for x in parts])
        if not len(p):
            continue
        top = p >= np.quantile(p, 0.9)
        out[frame] = {
            "files": len(parts),
            "symbols": sorted({x[2] for x in parts}),
            "rows": int(len(p)),
            "mean_d": float(p.mean() - 0.5),
            "std_d": float(p.std()),
            "d_quantiles": {str(k): float(np.quantile(p, k / 100) - 0.5) for k in (10, 50, 90, 99)},
            "hit": float(hit.mean()),
            "top10_confidence": float(p[top].mean()),
            "top10_hit": float(hit[top].mean()),
        }
    return out


# {
#   "責務": {"run": "全銘柄を1つずつ測り、要約と段階Aの自信の散らばりを付けて書き出す"},
#   "処理": [
#     "対象の銘柄と現物の代用は損益分岐の測定の結果(BASE)に合わせる",
#     "読み取りの失敗は1回だけやり直し、理由を残す。1銘柄ごとに書き出す"
#   ],
#   "引数": {
#     "db": "SQLiteのパス", "out": "出力先", "preds": "段階Aの予想のフォルダ(Noneは読まない)",
#     "only": "測る銘柄(Noneは全部)"
#   },
#   "戻り値": ["結果の辞書"]
# }
def run(db: str, out: Path, preds: Path | None, only: list | None = None) -> dict:
    base = json.loads(BASE.read_text(encoding="utf-8"))
    units = tomllib.loads((bc.ROOT / "config" / "gmo_symbols.toml").read_text(encoding="utf-8"))
    models = {"fx": load_fx_cost_model(), "crypto": load_cost_model()}
    result = {
        "note": "予想は次の足の向きから作る仮の信号で、当たる根拠はない。円は単利、元手10万円",
        "scenarios": SCENARIOS,
        "stage_a_confidence": stage_a_confidence(preds) if preds else {},
        "symbols": [],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    for info in base["symbols"]:
        if info["status"] != "ok" or (only and info["symbol"] not in only):
            continue
        asset, symbol = info["asset"], info["symbol"]
        source = "fxcm" if asset == "fx" else "gmo_crypto"
        order = info.get("min_order_jpy") if asset == "fx" else units["min_units"][symbol]
        row = {"asset": asset, "symbol": symbol, "spot_proxy": info["spot_proxy"]}
        for attempt in (1, 2):
            try:
                with bc.Store.read_only(Path(db)) as store:
                    data = measure_symbol(
                        store, asset, source, info["stored_symbol"], symbol, models[asset], order
                    )
                row |= {"status": "ok"} | data if data else {"status": "no_data"}
                break
            except (sqlite3.Error, OSError) as error:
                row |= {"status": "read_error", "error": f"{attempt}: {type(error).__name__}"}
        result["symbols"].append(row)
        result["summary"] = summarize_results(result)
        out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


# {
#   "責務": {"main": "引数を読んで測定する"},
#   "引数": {},
#   "戻り値": ["終了コード。読み取りエラーが残れば1"]
# }
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    ap.add_argument("--preds", type=Path)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args()
    result = run(a.db, a.out, a.preds, a.symbols)
    return 1 if any(r["status"] == "read_error" for r in result["symbols"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
