# {
#   "責務": {"r41_fx_quote_check": "外国為替FXの費用の表を受け取った気配で突き合わせ、決済日の売りとペソ円の建て替えの費用を円で出す(R41)"},
#   "処理": [
#     "表の期間より後の気配を読み、土日の時刻を除く",
#     "分ごとに最初の気配1件にして、銘柄×日本時間の時の中央値を表と比べる",
#     "決済日とほかの営業日の9時55分の建てと15分後の返しの価格差を測る",
#     "ペソ円の建て替えの時刻の往復の費用と、1年の往復の回数を出す"
#   ],
#   "引数": {"--db": "気配の保存先", "--carry": "キャリーの日の損益のCSV", "--out": "結果のJSON"},
#   "補足": ["固定値: config/r41_fx_quote_check.toml。結果は集計だけで、気配の値は書きません。注文は送りません"]
# }
import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
import tomllib
from contextlib import closing
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from fx_trader.flows import calendar
from fx_trader.market_hours import is_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "research"))
from spread_profile_gmo_leverage import hourly_profile  # noqa: E402
from stream_money_table import recover_held  # noqa: E402

MINUTE_MS = 60_000
HOUR_MS = 3_600_000
JST = ZoneInfo("Asia/Tokyo")


# {
#   "責務": {"minute_first": "分ごとに最初の正しい気配1件を残す。表の元の1分足の始値と形をそろえる"},
#   "処理": ["買値が正で売値が買値より大きい気配だけにする", "分ごとに時刻の最も早い1件を選ぶ"],
#   "引数": {"ts": "時刻(ミリ秒、昇順)", "bid": "買値", "ask": "売値"},
#   "戻り値": ["時刻", "買値", "売値"]
# }
def minute_first(ts: np.ndarray, bid: np.ndarray, ask: np.ndarray):
    keep = np.isfinite(bid) & np.isfinite(ask) & (bid > 0) & (ask > bid)
    ts, bid, ask = ts[keep], bid[keep], ask[keep]
    first = np.unique(ts // MINUTE_MS, return_index=True)[1]
    return ts[first], bid[first], ask[first]


# {
#   "責務": {"hour_rows": "日本時間の時ごとに、記録の価格差の中央値を表の値と比べる"},
#   "処理": [
#     "分の数が足りる時だけ、比が帯の中か差が許す大きさ以下なら合うとする",
#     "日ごとの中央値の最小と最大を付ける"
#   ],
#   "引数": {
#     "ts": "分ごとの時刻", "bid": "買値", "ask": "売値", "table": "表の24時間の中央値(bp)",
#     "min_minutes": "判定に要る分の数", "band": "合うとする比の下と上", "tolerance": "合うとする差(bp)"
#   },
#   "戻り値": ["記録のある時の行の列。分が足りない時の agrees は None"]
# }
def hour_rows(ts, bid, ask, table, *, min_minutes: int, band, tolerance: float) -> list[dict]:
    profile = hourly_profile(ts, bid, ask, min_count=1)
    local = (ts + 9 * HOUR_MS) // HOUR_MS
    spread = (ask - bid) / ((ask + bid) / 2) * 1e4
    rows = []
    for hour in range(24):
        minutes = profile["count"][hour]
        if not minutes:
            continue
        recorded, base = profile["median_bp"][hour], float(table[hour])
        pick = local % 24 == hour
        days = [
            float(np.median(spread[pick & (local // 24 == d)]))
            for d in np.unique(local[pick] // 24)
        ]
        agrees = None
        if minutes >= min_minutes and np.isfinite(base) and base > 0:
            agrees = bool(
                band[0] <= recorded / base <= band[1] or abs(recorded - base) <= tolerance
            )
        rows.append(
            {
                "hour": hour,
                "minutes": minutes,
                "days": len(days),
                "recorded_bp": recorded,
                "table_bp": base,
                "ratio": recorded / base if base > 0 else None,
                "daily_median_bp": [min(days), max(days)],
                "agrees": agrees,
            }
        )
    return rows


# {
#   "責務": {"event_cost": "建ての時刻と返しの時刻の後の最初の気配から、またぐ価格差の費用を返す"},
#   "処理": [
#     "それぞれの時刻以後で、待ち時間の中の最初の正しい気配を選ぶ",
#     "片道は価格差の半分なので、費用は建てと返しの価格差の平均になる"
#   ],
#   "引数": {
#     "ts": "時刻(昇順)", "bid": "買値", "ask": "売値", "anchor_ms": "建ての時刻",
#     "hold_min": "保有の分", "max_wait_ms": "待ってよい時間"
#   },
#   "戻り値": ["費用の内訳。どちらかの気配がなければ None"]
# }
def event_cost(ts, bid, ask, anchor_ms: int, *, hold_min: int, max_wait_ms: int) -> dict | None:
    spreads, waits = [], []
    for at in (anchor_ms, anchor_ms + hold_min * MINUTE_MS):
        i = int(np.searchsorted(ts, at))
        while i < len(ts) and ts[i] <= at + max_wait_ms and not (bid[i] > 0 and ask[i] > bid[i]):
            i += 1
        if i >= len(ts) or ts[i] > at + max_wait_ms:
            return None
        spreads.append(float((ask[i] - bid[i]) / ((ask[i] + bid[i]) / 2) * 1e4))
        waits.append(int(ts[i] - at))
    return {
        "entry_spread_bp": spreads[0],
        "exit_spread_bp": spreads[1],
        "cross_bp": (spreads[0] + spreads[1]) / 2,
        "entry_wait_ms": waits[0],
        "exit_wait_ms": waits[1],
    }


# {
#   "責務": {"starts_per_year": "持ち始めの回数(往復の回数)を、期間の暦の年数で割る"},
#   "引数": {"held": "持つ日の印", "days": "日付の文字列", "first": "期間の始め", "end": "期間の終わり(含まない)"},
#   "戻り値": ["1年の回数"]
# }
def starts_per_year(held: np.ndarray, days, first: str, end: str) -> float:
    started = np.diff(np.asarray(held, dtype=float), prepend=0.0) > 0
    inside = np.array([first <= d < end for d in days])
    years = (dt.date.fromisoformat(end) - dt.date.fromisoformat(first)).days / 365.25
    return float((started & inside).sum() / years)


# {
#   "責務": {"yen": "bpの費用を建玉の円にする"},
#   "引数": {"bp": "費用", "notional": "建玉(円)"},
#   "戻り値": ["円"]
# }
def yen(bp: float, notional: float) -> float:
    return bp * notional / 1e4


# {
#   "責務": {"load": "市場が開いている時刻の気配を読み取り専用で読む"},
#   "引数": {"link": "接続", "source": "取得元", "symbol": "銘柄", "after": "始め(ミリ秒)", "before": "終わり(含まない)"},
#   "戻り値": ["時刻", "買値", "売値"]
# }
def load(link: sqlite3.Connection, source: str, symbol: str, after: int, before: int):
    rows = link.execute(
        "SELECT ts_ms, CAST(bid AS REAL), CAST(ask AS REAL) FROM quotes "
        "WHERE source=? AND symbol=? AND ts_ms>=? AND ts_ms<? ORDER BY ts_ms",
        (source, symbol, after, before),
    ).fetchall()
    rows = [r for r in rows if is_open(source, r[0], [])]
    data = np.array(rows, dtype=np.float64).reshape(len(rows), 3)
    return data[:, 0].astype(np.int64), data[:, 1], data[:, 2]


# {
#   "責務": {"gotobi_part": "決済日とほかの営業日の、売りの建てと返しの価格差の費用を円で出す"},
#   "処理": [
#     "期間の日本の営業日を、五十日と月末の日とほかに分ける",
#     "組ごとの費用を日ごとに平均する。欠けた組は数えて示す",
#     "表の9時と10時の中央値の平均を比べる相手にする"
#   ],
#   "引数": {"quotes": "組ごとの気配", "table": "費用の表", "cfg": "固定値の全体"},
#   "戻り値": ["日ごとの値と、束ごとの平均と、1年の円"]
# }
def gotobi_part(quotes: dict, table: dict, cfg: dict) -> dict:
    g = cfg["gotobi"]
    first, end = dt.date.fromisoformat(cfg["after"]), dt.date.fromisoformat(cfg["before"])
    last = end - dt.timedelta(days=1)
    events = calendar.gotobi_days(first, last) | calendar.month_end_days(first, last, "JP")
    clock = dt.time.fromisoformat(g["anchor"])
    fee = 2 * cfg["fee_oneway_bp"]
    table_cross = float(
        np.mean([(table[p]["median_bp"][9] + table[p]["median_bp"][10]) / 2 for p in g["pairs"]])
    )
    days = []
    for day in calendar.business_days(first, last, "JP"):
        anchor = int(dt.datetime.combine(day, clock, JST).timestamp() * 1000)
        costs = [
            event_cost(*quotes[p], anchor, hold_min=g["hold_min"], max_wait_ms=g["max_wait_ms"])
            for p in g["pairs"]
        ]
        found = [c for c in costs if c is not None]
        row = {"day": day.isoformat(), "event": day in events, "pairs": len(found)}
        if found:
            for key in ("entry_spread_bp", "exit_spread_bp", "cross_bp", "entry_wait_ms"):
                row[key] = float(np.mean([c[key] for c in found]))
        days.append(row)
    year = cfg["gotobi"]["count_year"]
    span = (dt.date(year, 1, 1), dt.date(year, 12, 31))
    per_year = len(calendar.gotobi_days(*span) | calendar.month_end_days(*span, "JP"))
    part = {
        "table_cross_bp": table_cross,
        "fee_roundtrip_bp": fee,
        "per_year": per_year,
        "days": days,
    }
    for name, flag in (("event", True), ("other", False)):
        have = [d["cross_bp"] for d in days if d["event"] is flag and d["pairs"] == len(g["pairs"])]
        if not have:
            part[name] = {"days": 0}
            continue
        mean = float(np.mean(have))
        part[name] = {
            "days": len(have),
            "cross_bp": mean,
            "range_bp": [min(have), max(have)],
            "yen_per_trade": yen(mean + fee, g["notional_jpy"]),
            "table_yen_per_trade": yen(table_cross + fee, g["notional_jpy"]),
            "extra_yen_per_year": yen(mean - table_cross, g["notional_jpy"]) * per_year,
        }
    return part


# {
#   "責務": {"carry_part": "ペソ円の建て替えの時刻の往復の費用を、記録と表で円にする"},
#   "処理": ["日の列から持った日を戻し、1年の往復の回数を数える", "時の行がなければ記録の値は出さない"],
#   "引数": {"hours": "ペソ円の時の行", "carry_csv": "日の損益のCSV", "cfg": "固定値の全体"},
#   "戻り値": ["往復の費用と円と回数"]
# }
def carry_part(hours: list[dict], carry_csv: Path, cfg: dict) -> dict:
    c = cfg["carry"]
    r29 = tomllib.loads((ROOT / "config/r29_carry_leverage.toml").read_text(encoding="utf-8"))
    d = pd.read_csv(carry_csv)
    d = d[d["day"] < c["count_period"][1]]
    name = c["symbol"].split("_")[0]
    _, held = recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        r29["series"]["old_roundtrip_bp"] / 2 / 1e4,
    )
    per_year = starts_per_year(held, d["day"].tolist(), *c["count_period"])
    row = next((r for r in hours if r["hour"] == c["jst_hour"]), None)
    part = {"roundtrips_per_year": per_year, "hour": row, "by_notional": []}
    if row is None:
        return part
    fee = 2 * cfg["fee_oneway_bp"]
    for notional in c["notionals_jpy"]:
        part["by_notional"].append(
            {
                "notional_jpy": notional,
                "recorded_yen_per_roundtrip": yen(row["recorded_bp"] + fee, notional),
                "table_yen_per_roundtrip": yen(row["table_bp"] + fee, notional),
                "extra_yen_per_year": yen(row["recorded_bp"] - row["table_bp"], notional)
                * per_year,
            }
        )
    return part


# {
#   "責務": {"spread_bp": "気配の価格差を仲値に対するbpにする"},
#   "引数": {"bid": "買値", "ask": "売値"},
#   "戻り値": ["bp"]
# }
def spread_bp(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    return (ask - bid) / ((ask + bid) / 2) * 1e4


# {
#   "責務": {"recent_row": "直近の1分足の時ごとの中央値と、表の同じ時の値の比を返す(追記の確認)"},
#   "処理": ["時ごとに、直近の中央値と表の値を並べる", "除く時を外し、時ごとの比の中央値を出す"],
#   "引数": {
#     "ts": "分の始めの時刻", "bid": "買値", "ask": "売値", "table": "表の24時間の中央値(bp)",
#     "skip_hours": "比から除く日本時間の時", "show_hours": "値を残す日本時間の時"
#   },
#   "戻り値": ["比の中央値と、残す時の[直近, 表]"]
# }
def recent_row(ts, bid, ask, table, *, skip_hours, show_hours) -> dict:
    profile = hourly_profile(ts, bid, ask, min_count=1)
    ratios = [
        profile["median_bp"][h] / table[h]
        for h in range(24)
        if h not in skip_hours and profile["count"][h] and table[h] > 0
    ]
    return {
        "minutes": int(len(ts)),
        "ratio": float(np.median(ratios)) if ratios else None,
        "hours": {
            str(h): [profile["median_bp"][h], float(table[h])]
            for h in show_hours
            if profile["count"][h]
        },
    }


# {
#   "責務": {"same_minute": "分ごとの最初の気配と、同じ分の1分足の始値の価格差を突き合わせる(追記の確認)"},
#   "処理": ["気配を分ごとの1件にする", "分の始めの時刻が同じ組だけを残し、除く時を外す"],
#   "引数": {
#     "quotes": "気配の(時刻, 買値, 売値)", "bars": "1分足の(始めの時刻, 買値の始値, 売値の始値)",
#     "skip_hours": "除く日本時間の時", "tolerance": "同じとみなす差(bp)"
#   },
#   "戻り値": ["分の数、それぞれの中央値、差が許す大きさ以下の割合。組がなければ分の数0"]
# }
def same_minute(quotes, bars, *, skip_hours, tolerance: float) -> dict:
    ts, bid, ask = minute_first(*quotes)
    b_ts, b_bid, b_ask = bars
    keep = (b_bid > 0) & (b_ask > b_bid)
    b_ts, b_bid, b_ask = b_ts[keep], b_bid[keep], b_ask[keep]
    common, i, j = np.intersect1d(ts // MINUTE_MS, b_ts // MINUTE_MS, return_indices=True)
    inside = ~np.isin((common * MINUTE_MS // HOUR_MS + 9) % 24, skip_hours)
    if not inside.any():
        return {"minutes": 0}
    q = spread_bp(bid[i][inside], ask[i][inside])
    b = spread_bp(b_bid[j][inside], b_ask[j][inside])
    return {
        "minutes": int(inside.sum()),
        "quote_bp": float(np.median(q)),
        "bar_bp": float(np.median(b)),
        "within_share": float((np.abs(q - b) <= tolerance).mean()),
    }


# {
#   "責務": {"year_rows": "日本時間の年ごとに、指定の時の価格差の中央値をbpと価格の単位で出す(追記の確認)"},
#   "引数": {"ts": "分の始めの時刻", "bid": "買値", "ask": "売値", "hours": "使う日本時間の時"},
#   "戻り値": ["年をキーにした分の数と中央値"]
# }
def year_rows(ts, bid, ask, *, hours) -> dict:
    keep = (bid > 0) & (ask > bid) & np.isin((ts // HOUR_MS + 9) % 24, hours)
    ts, bid, ask = ts[keep], bid[keep], ask[keep]
    years = (ts + 9 * HOUR_MS).astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
    rows = {}
    for year in np.unique(years):
        pick = years == year
        rows[str(year)] = {
            "minutes": int(pick.sum()),
            "median_bp": float(np.median(spread_bp(bid[pick], ask[pick]))),
            "median_units": float(np.median(ask[pick] - bid[pick])),
        }
    return rows


# {
#   "責務": {"long_gaps": "気配の間が指定の長さを超えた所を返す(追記の確認)"},
#   "引数": {"ts": "時刻(昇順)", "min_hours": "欠けとする長さ(時間)"},
#   "戻り値": ["始めと終わりのUTCと長さの列"]
# }
def long_gaps(ts: np.ndarray, *, min_hours: float) -> list[dict]:
    gaps = np.diff(ts)
    return [
        {
            "from_utc": dt.datetime.fromtimestamp(int(ts[i]) / 1000, dt.UTC).isoformat(),
            "to_utc": dt.datetime.fromtimestamp(int(ts[i + 1]) / 1000, dt.UTC).isoformat(),
            "hours": float(gaps[i] / HOUR_MS),
        }
        for i in np.flatnonzero(gaps > min_hours * HOUR_MS)
    ]


# {
#   "責務": {"load_bars": "買いと売りの1分足の始値を、同じ分がそろう所だけ読む"},
#   "引数": {"link": "接続", "source": "取得元", "symbol": "銘柄", "after": "始め(ミリ秒)", "before": "終わり(含まない)"},
#   "戻り値": ["分の始めの時刻", "買値の始値", "売値の始値"]
# }
def load_bars(link: sqlite3.Connection, source: str, symbol: str, after: int, before: int):
    rows = link.execute(
        "SELECT b.start_ms, CAST(b.open AS REAL), CAST(a.open AS REAL) FROM bars b "
        "JOIN bars a ON a.source=b.source AND a.symbol=b.symbol AND a.timeframe=b.timeframe "
        "AND a.start_ms=b.start_ms AND a.price_type='ask' "
        "WHERE b.source=? AND b.symbol=? AND b.timeframe='1m' AND b.price_type='bid' "
        "AND b.start_ms>=? AND b.start_ms<? ORDER BY b.start_ms",
        (source, symbol, after, before),
    ).fetchall()
    data = np.array(rows, dtype=np.float64).reshape(len(rows), 3)
    return data[:, 0].astype(np.int64), data[:, 1], data[:, 2]


# {
#   "責務": {"post_hoc_part": "判定の後に足した確認(直近の1分足と表の比、年ごと、同じ分、記録の欠け)をまとめる"},
#   "引数": {"link": "接続", "quotes": "銘柄ごとの気配", "table": "費用の表", "cfg": "固定値の全体"},
#   "戻り値": ["確認の結果"]
# }
def post_hoc_part(link, quotes: dict, table: dict, cfg: dict) -> dict:
    p = cfg["post_hoc"]
    since, recent, before = (to_ms(v) for v in (p["bars_since"], p["recent_since"], cfg["before"]))
    part = {"added_on": p["added_on"], "recent": {}, "years": {}, "same_minute": {}}
    for symbol in quotes:
        wanted = since if symbol in p["symbols"] else recent
        ts, bid, ask = load_bars(link, cfg["source"], symbol, wanted, before)
        keep = (bid > 0) & (ask > bid)
        ts, bid, ask = ts[keep], bid[keep], ask[keep]
        late = ts >= recent
        part["recent"][symbol] = recent_row(
            ts[late],
            bid[late],
            ask[late],
            table[symbol]["median_bp"],
            skip_hours=p["skip_hours"],
            show_hours=p["hours"],
        )
        if symbol in p["symbols"]:
            part["years"][symbol] = year_rows(ts, bid, ask, hours=p["hours"])
            part["same_minute"][symbol] = same_minute(
                quotes[symbol],
                (ts, bid, ask),
                skip_hours=p["skip_hours"],
                tolerance=p["same_minute_tolerance_bp"],
            )
    first = next(iter(cfg["gotobi"]["pairs"]))
    part["gaps"] = {
        "symbol": first,
        "rows": long_gaps(quotes[first][0], min_hours=p["min_gap_hours"]),
    }
    return part


# {
#   "責務": {"to_ms": "UTCの日付の文字列をミリ秒にする"},
#   "引数": {"day": "日付"},
#   "戻り値": ["ミリ秒"]
# }
def to_ms(day: str) -> int:
    return int(pd.Timestamp(day, tz="UTC").value // 10**6)


# {
#   "責務": {"main": "固定値を読み、気配と表の突き合わせと費用の円を計算して集計を書く"},
#   "引数": [],
#   "戻り値": ["終了コード。要る銘柄の気配がなければ1"]
# }
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=ROOT / "data/fx_trader.sqlite3")
    parser.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results/analysis/r41_fx_quote_check.json"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg_path = ROOT / "config/r41_fx_quote_check.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    table_path = ROOT / "config/spread_profile_gmo_fx_jst.toml"
    table = tomllib.loads(table_path.read_text(encoding="utf-8"))["symbols"]
    after, before = (to_ms(cfg[k]) for k in ("after", "before"))
    h = cfg["hours"]
    quotes, symbols = {}, {}
    with closing(sqlite3.connect(f"file:{args.db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        for symbol in table:
            ts, bid, ask = load(link, cfg["source"], symbol, after, before)
            if not len(ts):
                continue
            quotes[symbol] = (ts, bid, ask)
            one = minute_first(ts, bid, ask)
            gaps = np.diff(ts)
            symbols[symbol] = {
                "quotes": int(len(ts)),
                "minutes": int(len(one[0])),
                "median_gap_ms": float(np.median(gaps)) if len(gaps) else None,
                "hours": hour_rows(
                    *one,
                    table[symbol][f"{h['quantile']}_bp"],
                    min_minutes=h["min_minutes"],
                    band=h["ratio_band"],
                    tolerance=h["abs_tolerance_bp"],
                ),
            }
            judged = [r for r in symbols[symbol]["hours"] if r["agrees"] is not None]
            symbols[symbol]["judged"] = len(judged)
            symbols[symbol]["agreed"] = sum(r["agrees"] for r in judged)
        missing = [p for p in [*cfg["gotobi"]["pairs"], cfg["carry"]["symbol"]] if p not in quotes]
        if missing:
            print(f"気配がありません: {missing}")
            return 1
        post_hoc = post_hoc_part(link, quotes, table, cfg)
    result = {
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "table_sha256": hashlib.sha256(table_path.read_bytes()).hexdigest(),
        "symbols": symbols,
        "gotobi": gotobi_part(quotes, table, cfg),
        "carry": carry_part(symbols[cfg["carry"]["symbol"]]["hours"], args.carry, cfg),
        "post_hoc": post_hoc,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for symbol, row in symbols.items():
        print(
            f"{symbol}: 気配{row['quotes']}件 {row['minutes']}分 合う {row['agreed']}/{row['judged']}時"
        )
    for name in ("event", "other"):
        print(name, result["gotobi"][name])
    print(result["carry"]["roundtrips_per_year"], result["carry"]["by_notional"])
    for symbol, row in post_hoc["recent"].items():
        print(f"{symbol}: 直近の1分足/表 {row['ratio']:.3f}")
    for symbol, row in post_hoc["same_minute"].items():
        print(symbol, "同じ分", row, "年", post_hoc["years"][symbol])
    print(post_hoc["gaps"])
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
