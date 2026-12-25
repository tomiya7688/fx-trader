"""株・ETFの日足の予想の物差し(版1)。

設計は docs/features/prediction-scoreboard.md の「株・ETFの日足の版」、条件は config/scoreboard.toml の [equity_daily]。
読むのは end より前の日足と為替だけで、保留期間(end以降)は読まない。
実行: .venv/Scripts/python.exe scripts/research/equity_daily_run.py --count-only  (行数だけ数える)
      .venv/Scripts/python.exe scripts/research/equity_daily_run.py               (測定して results/ へ書く)
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import math
import sqlite3
import tomllib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fx_trader.predict.equity_symbol_series import to_day_number
from fx_trader.predict.equity_units import load_split_events, load_unit_factors, lot_units_by_day

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "scoreboard.toml"
DEFAULT_OUT = ROOT / "results" / "equity_daily"
DEFAULT_DATA = Path("F:/fx_trader/data")
EQUITY_SPLITS = ROOT / "config" / "equity_splits.json"
# 特徴を作るのに必要な過去の日数(r20と20日の窓)
WARMUP = 21


# {"責務": "日付文字列をUTCの日付にしたミリ秒から、YYYY-MM-DD形式の日付を作る", "引数": {"ms": "UTCのミリ秒"}, "戻り値": "YYYY-MM-DD形式の文字列"}
def utc_day(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date().isoformat()


# {"責務": "日付文字列をUTCの0時のミリ秒にする", "引数": {"day": "YYYY-MM-DD形式の文字列"}, "戻り値": "UTCのミリ秒"}
def day_ms(day: str) -> int:
    parsed = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(parsed.timestamp() * 1000)


# {"責務": "往復の費用の割合を、市場の設定から計算する", "処理": "片道の手数料×2と、片道の為替×2と、スプレッド(往復で1回分)を足す", "引数": {"market": "市場の設定"}, "戻り値": "往復の費用(価格に対する割合)"}
def round_trip_cost(market: dict) -> float:
    return 2 * market["fee_per_side"] + 2 * market["fx_per_side"] + market["spread_rate"]


# {"責務": "yahoo_aux.sqlite3から、1銘柄の日足を読み取り専用で読む", "処理": "end より前の日足を日付順に並べ、日付・寄値・終値の配列にする", "引数": {"db": "保存先のパス", "symbol": "銘柄", "start": "読み始めの日付", "end": "読む最後の日付(この日は含まない)"}, "戻り値": "(日付のリスト, 寄値の配列, 終値の配列)"}
def load_daily(
    db: Path, symbol: str, start: str, end: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT start_ms, open, close FROM bars WHERE source='yahoo_1d' AND symbol=? "
            "AND timeframe='1m' AND price_type='trade' AND start_ms>=? AND start_ms<? ORDER BY start_ms",
            (symbol, day_ms(start), day_ms(end)),
        ).fetchall()
    finally:
        con.close()
    days = [utc_day(row[0]) for row in rows]
    opens = np.array([float(row[1]) for row in rows])
    closes = np.array([float(row[2]) for row in rows])
    return days, opens, closes


# {"責務": "FREDのドル円の日次を読み取り専用で読む", "処理": "end より前の値を日付順に並べる", "引数": {"db": "外部データのパス", "end": "読む最後の日付(この日は含まない)"}, "戻り値": "(日付のリスト, 値の配列)"}
def load_usdjpy(db: Path, end: str) -> tuple[list[str], np.ndarray]:
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT date, value FROM series WHERE source='fred' AND series_id='DEXJPUS' AND date<? ORDER BY date",
            (end,),
        ).fetchall()
    finally:
        con.close()
    return [row[0] for row in rows], np.array([float(row[1]) for row in rows])


# {"責務": "指定の日付の最新のドル円を返す(その日以前で最後の値)", "処理": "日付で二分探索し、直前の値を使う", "引数": {"days": "為替の日付のリスト", "values": "為替の値", "day": "日付"}, "戻り値": "ドル円(円/ドル)"}
def usdjpy_on(days: list[str], values: np.ndarray, day: str) -> float:
    position = bisect.bisect_right(days, day) - 1
    if position < 0:
        raise ValueError(f"為替がありません: {day}")
    return float(values[position])


# {"責務": "1銘柄の特徴と目的を、日tの時点で分かる値だけで作る", "処理": "寄りから引けの対数騰落(当日の値動き)、直近1・5・20日の騰落、20日の荒さ、20日の値動きの絶対値の平均を計算する", "引数": {"opens": "寄値", "closes": "終値"}, "戻り値": "(特徴の行列[t, 4列], 当日の値動きの配列, 直近20日の値動きの絶対値の平均)"}
def build_features(
    opens: np.ndarray, closes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    trade_ret = np.log(closes / opens)  # 日tの寄りから引けの対数騰落。日tの終わりに分かる
    step = np.full(n, np.nan)
    step[1:] = np.log(closes[1:] / closes[:-1])
    features = np.full((n, 4), np.nan)
    magnitude = np.full(n, np.nan)
    for t in range(WARMUP, n):
        window = step[t - 19 : t + 1]
        features[t] = [
            step[t],
            math.log(closes[t] / closes[t - 5]),
            math.log(closes[t] / closes[t - 20]),
            float(np.std(window, ddof=1)),
        ]
        magnitude[t] = float(np.mean(np.abs(trade_ret[t - 19 : t + 1])))
    return features, trade_ret, magnitude


# {"責務": "1銘柄の歩進の予想(90日ごとに730日で学び直す)を作る", "処理": "各検証の開始より前に目的が確定する行だけで標準化とロジスティック回帰を学び、検証の日の上昇の確率を出す", "引数": {"features": "特徴の行列", "trade_ret": "当日の値動き", "train_days": "学習の日数", "block_days": "検証の日数"}, "戻り値": "日tごとの確率の配列(検証の外はNaN)"}
def walk_forward(
    features: np.ndarray, trade_ret: np.ndarray, train_days: int, block_days: int
) -> np.ndarray:
    n = len(trade_ret)
    prob = np.full(n, np.nan)
    # 目的(t+1の当日の値動き)が確定するのは t+1 の引けなので、検証の開始sより前に確定する行は t <= s-2
    start = WARMUP + train_days + 1
    for s in range(start, n - 1, block_days):
        train = np.arange(s - 1 - train_days, s - 1)
        test_end = min(s + block_days, n - 1)
        x_train = features[train]
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0, ddof=1)
        scale[scale == 0] = 1.0
        y_train = (trade_ret[train + 1] > 0).astype(int)
        model = LogisticRegression()
        model.fit((x_train - mean) / scale, y_train)
        test = np.arange(s, test_end)
        prob[test] = model.predict_proba((features[test] - mean) / scale)[:, 1]
    return prob


# {"責務": "1銘柄の1日の建玉を、割り当ての元手と単元から決めて損益を出す", "処理": "寄値で単元の数量を買えるか確かめ、買えれば終値で売る。費用を引く。為替は建ての日と決済の日の値を使う", "引数": {"market": "市場の設定", "rate": "ドル円の関数", "open_px": "寄値", "close_px": "終値", "alloc_jpy": "割り当ての元手(円)", "fx_in": "建ての日の換算(円/通貨)", "fx_out": "決済の日の換算(円/通貨)", "lot": "建ての日の単元(調整後の株数。銘柄の上書きと分割を反映済み)"}, "戻り値": "(建てたか, 数量, 円の建値, 費用の前の円, 費用の後の円)"}
def simulate_trade(
    market: dict,
    open_px: float,
    close_px: float,
    alloc_jpy: float,
    fx_in: float,
    fx_out: float,
    lot: float,
) -> tuple[bool, float, float, float, float]:
    price_jpy = open_px * fx_in
    lots = math.floor(alloc_jpy / (price_jpy * lot))
    if lots < 1:
        return False, 0.0, 0.0, 0.0, 0.0
    shares = lots * lot
    notional = shares * price_jpy
    gross = shares * (close_px * fx_out - open_px * fx_in)
    cost = notional * round_trip_cost(market)
    return True, float(shares), notional, gross, gross - cost


# {"責務": "1市場の全銘柄の予想を、検証の日ごとの損益の表にまとめる", "処理": "検証の日の銘柄ごとに買いを決め、同じ日の買いの元手を均等に割り、為替で円にして損益を積む。毎日の買いと買い持ちの比較も同じ関数で作る", "引数": {"market": "市場の設定", "series": "銘柄ごとの(日付, 寄値, 終値, 特徴, 当日の値動き, 荒さ, 確率)", "capital": "元手(円)", "mode": "signal(模型)・daily(毎日の買い)"}, "戻り値": "{日付: {net, gross, trades, unaffordable}}"}
def run_market(market: dict, series: dict, capital: float, mode: str, usd: tuple) -> dict:
    cost = round_trip_cost(market)
    book: dict[str, dict] = {}
    signals: dict[str, list] = {}
    for symbol, item in series.items():
        days = item["days"]
        for t in item["test"]:
            p = item["prob"][t]
            size = (2 * p - 1) * item["magnitude"][t]
            take = mode == "daily" or (p > 0.5 and size > cost)
            if take:
                signals.setdefault(days[t + 1], []).append((symbol, t))
    for day, entries in signals.items():
        alloc = capital / len(entries)
        for symbol, t in entries:
            item = series[symbol]
            days = item["days"]
            fx_in = 1.0 if market["currency"] == "JPY" else usdjpy_on(usd[0], usd[1], days[t])
            fx_out = 1.0 if market["currency"] == "JPY" else usdjpy_on(usd[0], usd[1], days[t + 1])
            traded, _, notional, gross, net = simulate_trade(
                market,
                item["open"][t + 1],
                item["close"][t + 1],
                alloc,
                fx_in,
                fx_out,
                item["lot"][t + 1],
            )
            row = book.setdefault(day, {"net": 0.0, "gross": 0.0, "trades": 0, "unaffordable": 0})
            if traded:
                row["net"] += net
                row["gross"] += gross
                row["trades"] += 1
            else:
                row["unaffordable"] += 1
    return book


# {"責務": "市場ごとの買い持ち(検証の最初の寄りで買い、最後の引けで売る)の費用の後の円を出す", "処理": "銘柄ごとに元手を均等に割り、単元で買える数量を求め、往復の費用を1回分だけ引く", "引数": {"market": "市場の設定", "series": "銘柄ごとの系列", "capital": "元手(円)", "usd": "(日付, ドル円)"}, "戻り値": "費用の後の円(float)"}
def buy_and_hold(market: dict, series: dict, capital: float, usd: tuple) -> float:
    total = 0.0
    alloc = capital / len(series)
    for item in series.values():
        if not item["test"]:
            continue
        first, last = item["test"][0], item["test"][-1]
        days = item["days"]
        fx_in = 1.0 if market["currency"] == "JPY" else usdjpy_on(usd[0], usd[1], days[first])
        fx_out = 1.0 if market["currency"] == "JPY" else usdjpy_on(usd[0], usd[1], days[last + 1])
        traded, _, _, _, _ = simulate_trade(
            market,
            item["open"][first + 1],
            item["close"][last + 1],
            alloc,
            fx_in,
            fx_out,
            item["lot"][first + 1],
        )
        if traded:
            lot = item["lot"][first + 1]
            shares = math.floor(alloc / (item["open"][first + 1] * fx_in * lot)) * lot
            notional = shares * item["open"][first + 1] * fx_in
            gross = shares * (item["close"][last + 1] * fx_out - item["open"][first + 1] * fx_in)
            total += gross - notional * round_trip_cost(market)
    return total


# {"責務": "日の損益(bp)の20日ブロックの再標本化で、平均の95%区間の下限を出す", "処理": "ブロックを復元抽出して平均を2,000回求め、2.5%点を返す。seedは設定のbootstrap_seedで固定する", "引数": {"daily_bp": "日ごとの損益(bp)", "block": "ブロックの日数", "n": "再標本化の回数", "seed": "乱数の種"}, "戻り値": "{下限, 上限, 平均}"}
def block_interval(daily_bp: np.ndarray, block: int, n: int, seed: int) -> dict:
    size = len(daily_bp)
    if size < block:
        return {"下限": None, "上限": None, "平均": float(daily_bp.mean()) if size else None}
    rng = np.random.default_rng(seed)
    blocks = math.ceil(size / block)
    means = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, size - block + 1, size=blocks)
        sample = np.concatenate([daily_bp[s : s + block] for s in starts])[:size]
        means[i] = sample.mean()
    return {
        "下限": float(np.percentile(means, 2.5)),
        "上限": float(np.percentile(means, 97.5)),
        "平均": float(daily_bp.mean()),
    }


# {"責務": "日ごとの表を、全期間と直近365日の円と判定の4条件にまとめる", "処理": "日の損益(bp)の区間、全期間の円、直近365日の円、毎日の買いの円を比べ、4条件を全部満たすかを判定する", "引数": {"book": "模型の日ごとの表", "daily_book": "毎日の買いの日ごとの表", "capital": "元手(円)", "end": "終わりの日付", "cfg": "[equity_daily]の設定"}, "戻り値": "市場ごとの結果(dict)"}
def summarize(book: dict, daily_book: dict, capital: float, end: str, cfg: dict) -> dict:
    days = sorted(set(book) | set(daily_book))
    if not days:
        return {"判定": "比べられません: 検証の日がありません"}
    net = np.array([book.get(d, {"net": 0.0})["net"] for d in days])
    gross = np.array([book.get(d, {"gross": 0.0})["gross"] for d in days])
    base = np.array([daily_book.get(d, {"net": 0.0})["net"] for d in days])
    daily_bp = net / capital * 1e4
    interval = block_interval(
        daily_bp, cfg["block_len_days"], cfg["bootstrap_n"], cfg["bootstrap_seed"]
    )
    last_from = (dt.date.fromisoformat(end) - dt.timedelta(days=365)).isoformat()
    recent = sum(book.get(d, {"net": 0.0})["net"] for d in days if d >= last_from)
    conditions = {
        "日の損益の95%区間の下限が0超": interval["下限"] is not None and interval["下限"] > 0,
        "全期間の費用の後の円が正": float(net.sum()) > 0,
        "直近365日の費用の後の円が正": bool(recent > 0),
        "毎日の買い(同じ費用)の円を上回る": float(net.sum()) > float(base.sum()),
    }
    return {
        "検証の日数": len(days),
        "建てた回数": sum(row["trades"] for row in book.values()),
        "買えなかった回数": sum(row["unaffordable"] for row in book.values()),
        "費用の前の円": float(gross.sum()),
        "費用の後の円": float(net.sum()),
        "直近365日の費用の後の円": float(recent),
        "毎日の買いの費用の後の円": float(base.sum()),
        "日の損益(bp)の区間": interval,
        "条件": conditions,
        "判定": "強くなった(探索)" if all(conditions.values()) else "強くなっていません",
        "元手(円)": capital,
    }


# {"責務": "設定を読み、市場ごとの測定を回して結果を保存する(または行数だけを数える)", "処理": "銘柄ごとに特徴と歩進の予想を作り、市場ごとに模型・毎日の買いを測る。--count-onlyでは検証の行数と単元の検査だけを出す", "引数": {"--config": "設定のパス", "--data-dir": "保存先のフォルダ", "--out": "結果の保存先", "--count-only": "行数だけ出す"}, "戻り値": "[]"}
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        cfg = tomllib.load(handle)["equity_daily"]
    end = cfg["end"]
    yahoo = args.data_dir / "yahoo_aux.sqlite3"
    usd = load_usdjpy(args.data_dir / "external.sqlite3", end)
    split_events, _unresolved = load_split_events(EQUITY_SPLITS, end, to_day_number)
    unit_factors = load_unit_factors(EQUITY_SPLITS)
    results: dict[str, dict] = {}
    counts: dict[str, dict] = {}
    for name, market in cfg["markets"].items():
        series: dict[str, dict] = {}
        for symbol in market["symbols"]:
            days, opens, closes = load_daily(yahoo, symbol, market["start"], end)
            features, trade_ret, magnitude = build_features(opens, closes)
            step = np.abs(np.log(closes[1:] / closes[:-1]))
            # 日ごとの単元(調整後の株数)。単元の上書き・分割の比・調整の倍率を1回ずつ掛ける
            lot = lot_units_by_day(
                np.array([to_day_number(d) for d in days], dtype=np.int64),
                float(market["lot"]),
                symbol,
                {k: float(v) for k, v in market.get("lot_overrides", {}).items()},
                split_events.get(symbol, []),
                unit_factors.get(symbol, 1.0),
            )
            lot_yen = (
                float(closes[-1])
                * lot[-1]
                * (1.0 if market["currency"] == "JPY" else usdjpy_on(*usd, days[-1]))
            )
            counts[symbol] = {
                "行数": len(days),
                "最初": days[0],
                "最後": days[-1],
                "検証の行数の見込み": max(0, len(days) - 1 - (WARMUP + cfg["train_days"] + 1)),
                "最大の日次変化(対数)": round(float(step.max()), 4),
                "最後の終値": float(closes[-1]),
                "最後の1単元(円、概算)": round(lot_yen, 0),
            }  # fmt: skip
            if args.count_only:
                continue
            prob = walk_forward(features, trade_ret, cfg["train_days"], cfg["block_days"])
            test = [t for t in range(len(prob)) if not math.isnan(prob[t]) and t + 1 < len(days)]
            series[symbol] = {
                "days": days, "open": opens, "close": closes, "prob": prob,
                "magnitude": magnitude, "test": test, "lot": lot,
            }  # fmt: skip
        if args.count_only:
            continue
        book = run_market(market, series, cfg["capital_jpy"], "signal", usd)
        daily_book = run_market(market, series, cfg["capital_jpy"], "daily", usd)
        results[name] = summarize(book, daily_book, cfg["capital_jpy"], end, cfg)
        results[name]["費用の往復"] = round_trip_cost(market)
        results[name]["買い持ちの費用の後の円"] = buy_and_hold(
            market, series, cfg["capital_jpy"], usd
        )
    if args.count_only:
        print(json.dumps(counts, ensure_ascii=False, indent=1))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"version": cfg["version"], "end": end, "markets": results, "銘柄": counts}
    (args.out / "equity_daily_v1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
