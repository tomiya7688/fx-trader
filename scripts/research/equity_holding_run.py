"""株・ETFの保有日数版の物差し(版1の延長。保有日数を config の holding_days にする)。

設計は docs/features/prediction-scoreboard.md の「株・ETFの日足の版」、条件は config/scoreboard.toml の [equity_holding]。
日tの引けまでの値で予想し、翌日の寄りで買い、t+H営業日の引けで売る。同じ銘柄の建玉は重ねない。
読むのは end より前の日足と為替だけ。版1(scripts/research/equity_daily_run.py)の関数を再利用する。
実行: .venv/Scripts/python.exe scripts/research/equity_holding_run.py --count-only  (行数だけ数える)
      .venv/Scripts/python.exe scripts/research/equity_holding_run.py               (測定して results/ へ書く)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import equity_daily_run as edr  # noqa: E402
from fx_trader.predict.equity_symbol_series import to_day_number  # noqa: E402
from fx_trader.predict.equity_units import (  # noqa: E402
    load_split_events,
    load_unit_factors,
    lot_units_by_day,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "scoreboard.toml"
DEFAULT_OUT = ROOT / "results" / "equity_holding"
DEFAULT_DATA = Path("F:/fx_trader/data")
EQUITY_SPLITS = ROOT / "config" / "equity_splits.json"
WARMUP = edr.WARMUP


# {"責務": "保有H日の目的(日kの寄りで買い、k+Hの引けで売る対数騰落)を作る", "処理": "k+Hの引けと、k+1の寄りから対数騰落を計算する。範囲外はNaN", "引数": {"opens": "寄値", "closes": "終値", "hold": "保有日数H"}, "戻り値": "目的の配列(NaNは確定しない行)"}
def hold_target(opens: np.ndarray, closes: np.ndarray, hold: int) -> np.ndarray:
    n = len(closes)
    y = np.full(n, np.nan)
    # 目的は k+H の引けで確定する。k+1 の寄りが存在する k だけ使う
    for k in range(max(0, n - hold)):
        y[k] = math.log(closes[k + hold] / opens[k + 1])
    return y


# {"責務": "保有H日版の特徴・目的・荒さを作る", "処理": "版1の特徴を使い、目的を保有H日で作る。荒さは日tの時点で確定した目的(k+H<=t)の直近20個の絶対値の平均", "引数": {"opens": "寄値", "closes": "終値", "hold": "保有日数H"}, "戻り値": "(特徴の行列, 目的の配列, 荒さの配列)"}
def build_holding_features(
    opens: np.ndarray, closes: np.ndarray, hold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features, _, _ = edr.build_features(opens, closes)
    y = hold_target(opens, closes, hold)
    n = len(closes)
    magnitude = np.full(n, np.nan)
    for t in range(hold + 19, n):
        # 窓の最後は k=t-H。その目的は t の引けまでに確定している
        window = y[t - hold - 19 : t - hold + 1]
        if np.isfinite(window).all():
            magnitude[t] = float(np.mean(np.abs(window)))
    return features, y, magnitude


# {"責務": "保有H日版の歩進の予想(block_daysごとに学び直す)を作る", "処理": "検証の開始sより前に目的が確定する行(k+H<=s-1)だけで学び、検証の日の上昇の確率を出す", "引数": {"features": "特徴の行列", "y": "保有H日の目的", "hold": "保有日数H", "train_days": "学習の日数", "block_days": "検証の日数"}, "戻り値": "日tごとの確率の配列(検証の外はNaN)"}
def walk_forward_holding(
    features: np.ndarray, y: np.ndarray, hold: int, train_days: int, block_days: int
) -> np.ndarray:
    n = len(y)
    prob = np.full(n, np.nan)
    start = WARMUP + train_days + hold
    for s in range(start, n, block_days):
        # 学習の行 t は t+H <= s-1 を満たす(目的が検証の開始より前に確定する)
        train = np.arange(s - hold - train_days, s - hold)
        test = np.arange(s, min(s + block_days, n))
        x_train = features[train]
        mean = x_train.mean(axis=0)
        scale = x_train.std(axis=0, ddof=1)
        scale[scale == 0] = 1.0
        y_train = (y[train] > 0).astype(int)
        model = LogisticRegression()
        model.fit((x_train - mean) / scale, y_train)
        prob[test] = model.predict_proba((features[test] - mean) / scale)[:, 1]
    return prob


# {"責務": "1市場を保有H日で測り、決済の日ごとの損益と建玉の記録を返す", "処理": "日付を順に進め、決済の日に損益を計上する。同じ銘柄は決済まで建てない。新規の建ては、シグナル日dの終わりの空き現金(元手+実現損益-建玉の金額)を候補数で均等に割り、約定は翌日(建てた日=days[t+1])の寄値で行う。検証の日が無いときは空の結果を返す。mode=signalは規則を満たす候補だけ、mode=allは検証の日の候補を全部建てる", "引数": {"market": "市場の設定", "series": "銘柄ごとの(日付, 寄値, 終値, 予想, 荒さ, 検証の行の集合, 日ごとの単元)", "capital": "元手(円)", "hold": "保有日数H", "mode": "signal(模型)またはall(毎回買う)", "usd": "(日付, ドル円)", "cost": "往復の費用(割合)"}, "戻り値": "{settle: {決済日: {net, gross}}, trades: [取引], unaffordable: 買えなかった回数, axis: 損益を並べる日付の一覧}"}
def simulate_market(
    market: dict,
    series: dict,
    capital: float,
    hold: int,
    mode: str,
    usd: tuple,
    cost: float,
) -> dict:
    symbols = sorted(series)
    calendar = sorted(set().union(*[set(series[s]["days"]) for s in symbols]))
    index = {s: {d: i for i, d in enumerate(series[s]["days"])} for s in symbols}
    # 検証の日が1つも無いときは、空の結果を返して「検証の日がありません」の処理へ進める
    test_days = [series[s]["days"][t] for s in symbols for t in series[s]["test_set"]]
    if not test_days:
        return {"settle": {}, "trades": [], "unaffordable": 0, "axis": []}
    first_day = min(test_days)
    axis = [d for d in calendar if d >= first_day]
    holding: dict[str, dict] = {}
    settle: dict[str, dict] = {}
    trades: list[dict] = []
    unaffordable = 0
    realized = 0.0
    locked = 0.0
    for d in calendar:
        # 1) 決済の日の引けで売る。損益はその日に計上する
        for sym in sorted(holding):
            pos = holding[sym]
            if pos["exit_day"] != d:
                continue
            row = settle.setdefault(d, {"net": 0.0, "gross": 0.0})
            row["net"] += pos["net"]
            row["gross"] += pos["gross"]
            realized += pos["net"]
            locked -= pos["notional"]
            del holding[sym]
        # 2) 日dの引けの予想で候補を選ぶ(同じ銘柄の建玉があれば除く)
        candidates = []
        for sym in symbols:
            t = index[sym].get(d)
            if t is None or sym in holding or t not in series[sym]["test_set"]:
                continue
            item = series[sym]
            if t + hold >= len(item["days"]):
                continue
            if mode == "signal":
                p = item["prob"][t]
                size = (2 * p - 1) * item["magnitude"][t]
                if not (p > 0.5 and size > cost):
                    continue
            candidates.append((sym, t))
        if not candidates:
            continue
        # 3) 翌日の寄りで買う。空き現金を候補数で均等に割る
        alloc = (capital + realized - locked) / len(candidates)
        for sym, t in candidates:
            item = series[sym]
            days = item["days"]
            fx_in = 1.0 if market["currency"] == "JPY" else edr.usdjpy_on(usd[0], usd[1], days[t])
            exit_t = t + hold
            fx_out = (
                1.0 if market["currency"] == "JPY" else edr.usdjpy_on(usd[0], usd[1], days[exit_t])
            )
            traded, shares, notional, gross, net = edr.simulate_trade(
                market,
                item["open"][t + 1],
                item["close"][exit_t],
                alloc,
                fx_in,
                fx_out,
                item["lot"][t + 1],
            )
            if not traded:
                unaffordable += 1
                continue
            holding[sym] = {
                "exit_day": days[exit_t],
                "notional": notional,
                "gross": gross,
                "net": net,
            }
            locked += notional
            trades.append(
                {
                    "銘柄": sym,
                    "シグナル日": d,
                    "建てた日": days[t + 1],
                    "決済の日": days[exit_t],
                    "株数": shares,
                    "建値の円": round(notional, 1),
                    "費用の後の円": round(net, 1),
                }
            )
    return {"settle": settle, "trades": trades, "unaffordable": unaffordable, "axis": axis}


# {"責務": "信号の表と毎回買いの表を、全期間と直近365日の円と判定の4条件にまとめる", "処理": "axisの各日の損益(bp)の20日ブロック区間を出し、全期間・直近365日・毎回買いとの比べ方の4条件を満たすかを判定する。版1と同じ式", "引数": {"result": "信号のsimulate_marketの結果", "baseline": "毎回買いのsimulate_marketの結果", "capital": "元手(円)", "end": "終わりの日付", "cfg": "[equity_holding]の設定"}, "戻り値": "市場・保有日数ごとの結果(dict)"}
def summarize_holding(result: dict, baseline: dict, capital: float, end: str, cfg: dict) -> dict:
    axis = result["axis"]
    if not axis:
        return {"判定": "比べられません: 検証の日がありません"}
    settle = result["settle"]
    base_settle = baseline["settle"]
    net = np.array([settle.get(d, {"net": 0.0})["net"] for d in axis])
    gross = np.array([settle.get(d, {"gross": 0.0})["gross"] for d in axis])
    base = np.array([base_settle.get(d, {"net": 0.0})["net"] for d in axis])
    daily_bp = net / capital * 1e4
    interval = edr.block_interval(
        daily_bp, cfg["block_len_days"], cfg["bootstrap_n"], cfg["bootstrap_seed"]
    )
    last_from = (dt.date.fromisoformat(end) - dt.timedelta(days=365)).isoformat()
    recent = float(sum(settle[d]["net"] for d in axis if d >= last_from and d in settle))
    conditions = {
        "日の損益の95%区間の下限が0超": interval["下限"] is not None and interval["下限"] > 0,
        "全期間の費用の後の円が正": float(net.sum()) > 0,
        "直近365日の費用の後の円が正": recent > 0,
        "毎回買い(同じ費用・同じ保有日数)の円を上回る": float(net.sum()) > float(base.sum()),
    }
    return {
        "検証の日数": len(axis),
        "建てた回数": len(result["trades"]),
        "買えなかった回数": result["unaffordable"],
        "費用の前の円": float(gross.sum()),
        "費用の後の円": float(net.sum()),
        "直近365日の費用の後の円": recent,
        "毎回買いの費用の後の円": float(base.sum()),
        "日の損益(bp)の区間": interval,
        "条件": {k: bool(v) for k, v in conditions.items()},
        "判定": "強くなった(探索)" if all(conditions.values()) else "強くなっていません",
        "元手(円)": capital,
    }


# {"責務": "設定を読み、市場ごとの保有日数版の測定を回して結果を保存する(または行数だけを数える)", "処理": "銘柄ごとに特徴・目的・予想を作り、保有日数ごとに信号と毎回買いを測る。--count-onlyでは行数だけ出す", "引数": {"--config": "設定のパス", "--data-dir": "データのフォルダ", "--out": "結果の保存先", "--count-only": "行数だけ出す"}, "戻り値": "[]"}
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--count-only", action="store_true")
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        cfg = tomllib.load(handle)["equity_holding"]
    end = cfg["end"]
    yahoo = args.data_dir / "yahoo_aux.sqlite3"
    usd = edr.load_usdjpy(args.data_dir / "external.sqlite3", end)
    split_events, _unresolved = load_split_events(EQUITY_SPLITS, end, to_day_number)
    unit_factors = load_unit_factors(EQUITY_SPLITS)
    results: dict[str, dict] = {}
    counts: dict[str, dict] = {}
    for name, market in cfg["markets"].items():
        cost = edr.round_trip_cost(market)
        overrides = {k: float(v) for k, v in market.get("lot_overrides", {}).items()}
        per_symbol: dict[str, dict] = {}
        for symbol in market["symbols"]:
            days, opens, closes = edr.load_daily(yahoo, symbol, market["start"], end)
            counts[symbol] = {"行数": len(days), "最初": days[0], "最後": days[-1]}
            if not args.count_only:
                per_symbol[symbol] = {"days": days, "open": opens, "close": closes}
        if args.count_only:
            continue
        results[name] = {"費用の往復": cost}
        for hold in cfg["holding_days"]:
            series: dict[str, dict] = {}
            for symbol, raw in per_symbol.items():
                features, y, magnitude = build_holding_features(raw["open"], raw["close"], hold)
                prob = walk_forward_holding(features, y, hold, cfg["train_days"], cfg["block_days"])
                test_set = {
                    t
                    for t in range(len(prob))
                    if not np.isnan(prob[t]) and t + hold < len(raw["days"])
                }
                # 日ごとの単元(調整後の株数)。上書き・分割の比・調整の倍率を1回ずつ掛ける
                lot = lot_units_by_day(
                    np.array([to_day_number(d) for d in raw["days"]], dtype=np.int64),
                    float(market["lot"]),
                    symbol,
                    overrides,
                    split_events.get(symbol, []),
                    unit_factors.get(symbol, 1.0),
                )
                series[symbol] = {
                    "days": raw["days"],
                    "open": raw["open"],
                    "close": raw["close"],
                    "prob": prob,
                    "magnitude": magnitude,
                    "test_set": test_set,
                    "lot": lot,
                }
            signal = simulate_market(market, series, cfg["capital_jpy"], hold, "signal", usd, cost)
            baseline = simulate_market(market, series, cfg["capital_jpy"], hold, "all", usd, cost)
            summary = summarize_holding(signal, baseline, cfg["capital_jpy"], end, cfg)
            summary["取引"] = signal["trades"]
            results[name][f"保有{hold}日"] = summary
    if args.count_only:
        print(json.dumps(counts, ensure_ascii=False, indent=1))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"version": cfg["version"], "end": end, "markets": results, "銘柄": counts}
    (args.out / "equity_holding_v1.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    # 取引の一覧は結果ファイルにだけ書き、画面には要約だけを出す
    summary_only = {
        market: {
            key: {k: v for k, v in val.items() if k != "取引"} if isinstance(val, dict) else val
            for key, val in body.items()
        }
        for market, body in results.items()
    }
    print(json.dumps(summary_only, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
