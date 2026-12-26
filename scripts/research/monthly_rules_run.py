# ruff: noqa: E501
# 月次の売買2案(R63の候補2: 10か月線の出し入れ、候補3: 月次の乗り換え)を、版1の固定値で測る。
# 設定: config/monthly_rules.toml(結果を見る前に固定)。純粋な計算: src/fx_trader/predict/monthly_rules.py
# 入力: --data のフォルダの yahoo_aux.sqlite3、external.sqlite3、fx_trader.sqlite3(読み取り専用)
# 出力: --out(既定は results/monthly_rules/v1.json。既存のファイルは上書きせず失敗する)。注文は送らない。投資の助言ではない。
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accumulate_sell_run as acc  # noqa: E402
import holding_fx_account_run as hfx  # noqa: E402

from fx_trader.predict import monthly_rules as mr  # noqa: E402
from fx_trader.predict.accumulate_sell import convert_to_jpy  # noqa: E402
from fx_trader.predict.equity_units import load_split_events, lot_units_by_day  # noqa: E402
from fx_trader.predict.trend_trade import block_interval  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "monthly_rules.toml"
# DBから実際に使った行の内容のハッシュ
USED_ROWS: dict[str, str] = {}


# {"責務": {"toml": "config/ の TOML を読む"}, "引数": {"name": "ファイル名"}, "戻り値": "辞書"}
def toml(name: str) -> dict:
    return tomllib.loads((ROOT / "config" / name).read_text(encoding="utf-8"))


# {
#   "責務": {"record": "読んだ系列が締切より前だけであることを確かめ、ハッシュを残す"},
#   "引数": {"name": "系列の名前", "series": "(日番号, 寄値, 終値)", "end": "締切(含まない)"},
#   "戻り値": "同じ系列",
#   "エラー": {"AssertionError": "系列が無い、または締切以後の行がある"}
# }
def record(name: str, series: tuple, end: str) -> tuple:
    days = series[0]
    if len(days) == 0 or days[-1] >= hfx.day_number(end):
        raise AssertionError(f"系列が無いか、締切以後の行があります: {name}")
    USED_ROWS[name] = hfx.rows_sha(hfx.series_rows(*series))
    return series


# {
#   "責務": {"yahoo": "yahoo_1d の日足を日番号で読み、指定ならドル建てを円に直す"},
#   "処理": ["end より前だけ読む。円は寄値を前日まで、終値を当日までの DEXJPUS で直す"],
#   "引数": {"data": "データのフォルダ", "symbol": "銘柄", "end": "締切", "usd": "円に直すか"},
#   "戻り値": "(日番号, 寄値, 終値)"
# }
def yahoo(data: Path, symbol: str, end: str, usd: bool = False) -> tuple:
    dates, o, c = acc.load_yahoo_daily(data / "yahoo_aux.sqlite3", symbol, "1990-01-01", end)
    series = (np.array([hfx.day_number(x) for x in dates], dtype=np.int64), o, c)
    if usd:
        fx_days, fx_values = acc.fred_series("DEXJPUS", end, data)
        series = convert_to_jpy(*series, fx_days, fx_values)
    return record(symbol, series, end)


# {
#   "責務": {"align": "複数の系列を、全部の値がある日にそろえる"},
#   "引数": {"series": "(日番号, 寄値, 終値)の列"},
#   "戻り値": "(日番号, 行×資産の寄値, 行×資産の終値)"
# }
def align(series: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    days = series[0][0]
    for other in series[1:]:
        days = np.intersect1d(days, other[0])
    picks = [np.searchsorted(s[0], days) for s in series]
    opens = np.column_stack([s[1][p] for s, p in zip(series, picks, strict=True)])
    closes = np.column_stack([s[2][p] for s, p in zip(series, picks, strict=True)])
    return days, opens, closes


# {
#   "責務": {"describe": "口座の結果を、指標の辞書にする"},
#   "引数": {"days": "日番号", "equity": "口座の円", "capital": "元手", "judge": "設定の[judge]", "trades": "売買の回数", "invested": "建玉のある日の割合"},
#   "戻り値": "指標の辞書"
# }
def describe(
    days: np.ndarray, equity: np.ndarray, capital: float, judge: dict, trades: int, invested: float
) -> dict:
    returns = equity / np.concatenate(([capital], equity[:-1])) - 1.0
    out = mr.summarize(days, equity, capital)
    out["途中で半分を割る確率"] = mr.half_probability(
        returns, judge["block_days"], judge["half_paths"], judge["bootstrap_seed"]
    )
    out["売買の回数"] = trades
    out["建玉のある日の割合"] = invested
    return out


# {
#   "責務": {"difference": "規則と持ち続けの日の騰落の差の区間を、元手あたりの円で出す"},
#   "処理": ["日の騰落の差×元手を、ブロックの再標本にかける。95%と、判定本数で割った幅の2つ"],
#   "引数": {"rule": "規則の口座", "hold": "持ち続けの口座", "capital": "元手", "judge": "設定の[judge]"},
#   "戻り値": "日の円の平均と区間の辞書"
# }
def difference(rule: np.ndarray, hold: np.ndarray, capital: float, judge: dict) -> dict:
    # 口座の大きさの違いに左右されないように、騰落の割合の差を元手に掛ける
    r = rule / np.concatenate(([capital], rule[:-1]))
    h = hold / np.concatenate(([capital], hold[:-1]))
    diff = (r - h) * capital
    block = np.arange(len(diff)) // judge["block_days"]
    args = (diff, block, judge["bootstrap_n"], judge["bootstrap_seed"])
    return {
        "95%": block_interval(*args, judge["alpha"]),
        "補正後": block_interval(*args, judge["alpha"] / judge["comparisons"]),
    }


# {
#   "責務": {"verdict": "固定した4条件を判定する"},
#   "引数": {"rule": "主の費用の規則の指標", "hold": "主の費用の持ち続けの指標", "interval": "差の区間", "stress_rule": "辛い費用の規則", "stress_hold": "辛い費用の持ち続け"},
#   "戻り値": "J1〜J4の真偽の辞書"
# }
def verdict(rule: dict, hold: dict, interval: dict, stress_rule: dict, stress_hold: dict) -> dict:
    key = "年の円÷最大の落ち込み"
    return {
        "J1": rule["合計の円"] > hold["合計の円"],
        "J2": interval["補正後"]["lower"] > 0,
        "J3": (rule[key] or 0.0) >= (hold[key] or 0.0),
        "J4": stress_rule["合計の円"] > stress_hold["合計の円"],
    }


# {
#   "責務": {"account": "1つ以上の口座(元手を等分)を同じ日にそろえて動かし、合計する"},
#   "処理": ["各口座を開始日から共通の最終日までの行だけで動かし、最終日の売る費用を全口座に入れる", "全部にある日で足す"],
#   "引数": {"legs": "口座ごとの(日番号, 寄値の行列, 終値の行列, 建玉, 費用, 刻み, 最小数量)", "start": "開始の日番号", "last": "共通の最終日の日番号(mr.common_last_day)", "capital": "合計の元手"},
#   "戻り値": "(日番号, 口座の円, 売買の回数, 建玉のある日の割合)"
# }
def account(legs: list[tuple], start: int, last: int, capital: float) -> tuple:
    share = capital / len(legs)
    runs = []
    for days, opens, closes, target, cost, step, minimum in legs:
        # 共通の最終日より後の行を入れないことで、期末の売る費用が途中で捨てられないようにする
        keep = (days >= start) & (days <= last)
        run = mr.simulate(
            opens[keep],
            closes[keep],
            target[keep],
            share,
            cost,
            None if step is None else step[keep],
            days[keep],
            None if minimum is None else minimum[keep],
        )
        runs.append((days[keep], run))
    days = runs[0][0]
    for other, _ in runs[1:]:
        days = np.intersect1d(days, other)
    equity = sum(run.equity[np.searchsorted(d, days)] for d, run in runs)
    trades = sum(run.trades for _, run in runs)
    invested = float(np.mean([run.invested_days / len(d) for d, run in runs]))
    return days, equity, trades, invested


# {
#   "責務": {"compare": "規則と持ち続けを主と辛い費用で動かし、差の区間と判定を作る"},
#   "引数": {"make": "(費用の版, 規則か)から口座の一覧を作る関数", "start": "開始日", "capital": "元手", "judge": "設定の[judge]"},
#   "戻り値": "結果の辞書"
# }
def compare(make, start: str, capital: float, judge: dict) -> dict:
    first = hfx.day_number(start)
    out: dict = {}
    curves: dict = {}
    # 規則と持ち続け、主と辛いの全部の口座で同じ最終日を使う(4口座の入力を先に集める)
    variants = {
        (cost_name, is_rule): make(cost_name, is_rule)
        for cost_name in ("主", "辛い")
        for is_rule in (True, False)
    }
    last = mr.common_last_day([leg[0] for legs in variants.values() for leg in legs])
    for cost_name in ("主", "辛い"):
        for name, is_rule in (("規則", True), ("持ち続け", False)):
            days, equity, trades, invested = account(
                variants[cost_name, is_rule], first, last, capital
            )
            out[f"{name}_{cost_name}"] = describe(days, equity, capital, judge, trades, invested)
            curves[name, cost_name] = (days, equity)
    days, rule = curves["規則", "主"]
    hold_days, hold = curves["持ち続け", "主"]
    if not np.array_equal(days, hold_days):
        raise AssertionError("規則と持ち続けの日がそろいません")
    out["期間"] = [str(np.datetime64(int(days[0]), "D")), str(np.datetime64(int(days[-1]), "D"))]
    out["取引日数"] = len(days)
    out["差の日の円の区間"] = difference(rule, hold, capital, judge)
    out["判定"] = verdict(
        out["規則_主"],
        out["持ち続け_主"],
        out["差の日の円の区間"],
        out["規則_辛い"],
        out["持ち続け_辛い"],
    )
    return out


# {
#   "責務": {"cash_parts": "口座ごとの現金の区間を、開始日から共通の最終日までの行だけで集計する"},
#   "処理": ["開始日以上かつ共通の最終日以下の行だけで現金の区間を数える", "避けた下げと逃した上げを対数騰落の合計で分ける"],
#   "引数": {"legs": "口座ごとの(日番号, 寄値の行列, 終値の行列, 建玉, 費用, 刻み, 最小数量)", "names": "口座の名前", "first": "開始の日番号", "last": "共通の最終日の日番号"},
#   "戻り値": "口座名ごとの現金の区間の辞書"
# }
def cash_parts(legs: list[tuple], names: list[str], first: int, last: int) -> dict:
    parts = {}
    for label, (d, o, x, target_all, _, _, _) in zip(names, legs, strict=True):
        # 開始日以上かつ共通の最終日以下の行だけを使い、account() と同じ範囲で切る
        keep = (d >= first) & (d <= last)
        moves = mr.cash_episodes(o[keep, 0], x[keep, 0], target_all[keep])
        parts[label] = {
            "現金の区間": len(moves),
            "避けた下げの対数騰落の合計": float(sum(m for m in moves if m < 0)),
            "逃した上げの対数騰落の合計": float(sum(m for m in moves if m > 0)),
        }
    return parts


# {
#   "責務": {"candidate2": "10か月線の出し入れを、指数・1306.T・暗号資産の現物で測る"},
#   "処理": ["対象ごとに信号を作り、先読みの検査をしてから、主と隣の月数を測る"],
#   "引数": {"cfg": "固定値", "data": "データのフォルダ"},
#   "戻り値": "対象ごとの結果の辞書"
# }
def candidate2(cfg: dict, data: Path) -> dict:
    c, judge, end = cfg["cand2"], cfg["judge"], cfg["end"]
    jp = toml("accumulate.toml")["markets"]["jp"]
    jp_cost = jp["fee_per_side"] + jp["spread_rate"] / 2
    spot = toml("trend_venue.toml")["venue"]["spot"]
    lots = hfx.find_lot_overrides(toml("scoreboard.toml"))
    splits, _ = load_split_events(ROOT / "config/equity_splits.json", end, hfx.day_number)

    index = yahoo(data, c["index_symbol"], end)
    real = yahoo(data, c["real_symbol"], end)
    steps = lot_units_by_day(
        real[0], 100, c["real_symbol"], lots, splits.get(c["real_symbol"], []), 1.0
    )
    crypto = [
        record(s, acc.crypto_daily(s, end, c["crypto_day_shift_hours"] * 3_600_000, data), end)
        for s in c["crypto_symbols"]
    ]
    crypto_cost = [
        (spot["taker_fee_bp"] + spot["spread_bp"][s] / 2) / 1e4 for s in c["crypto_symbols"]
    ]
    # 暗号資産の刻みと最小数量は trend_venue.toml の現物の値を、行ごとに同じ値で並べる
    crypto_step = [
        np.full((len(s[0]), 1), spot["step_units"][sym])
        for s, sym in zip(crypto, c["crypto_symbols"], strict=True)
    ]
    crypto_min = [
        np.full((len(s[0]), 1), spot["min_units"][sym])
        for s, sym in zip(crypto, c["crypto_symbols"], strict=True)
    ]
    targets = {
        "指数": (c["index_start"], [(index, jp_cost, None, None)]),
        "実物1306.T": (c["real_start"], [(real, jp_cost, steps[:, None], None)]),
        "暗号現物BTC・ETH": (
            c["crypto_start"],
            [
                (s, k, st, mn)
                for s, k, st, mn in zip(crypto, crypto_cost, crypto_step, crypto_min, strict=True)
            ],
        ),
    }
    out: dict = {}
    for name, (start, assets) in targets.items():
        results: dict = {}
        for months in (c["months"], *c["neighbor_months"]):
            legs = []
            for (days, opens, closes), cost, step, minimum in assets:
                # {"責務": "この月数の信号を作る", "引数": {"d": "日番号", "x": "終値"}, "戻り値": "建玉"}
                def build(d, x, months=months):
                    return mr.ma_target(d, x, months)

                mr.assert_no_lookahead(build, days, closes)
                target = build(days, closes)
                if np.any(target[days >= hfx.day_number(start)] == mr.UNKNOWN):
                    raise AssertionError(f"開始日に信号がありません: {name} {months}")
                legs.append((days, opens[:, None], closes[:, None], target, cost, step, minimum))

            # {"責務": "費用の版と規則の有無から口座の一覧を作る", "引数": {"cost_name": "主か辛い", "is_rule": "規則か持ち続け"}, "戻り値": "口座の一覧"}
            def make(cost_name, is_rule, legs=legs):
                scale = 1.0 if cost_name == "主" else c["stress_cost_multiplier"]
                return [
                    (
                        d,
                        o,
                        x,
                        t if is_rule else np.zeros(len(d), dtype=np.int64),
                        np.array([k * scale]),
                        s,
                        m,
                    )
                    for d, o, x, t, k, s, m in legs
                ]

            results[f"{months}か月"] = compare(make, start, cfg["capital_jpy"], judge)
            if months == c["months"]:
                first = hfx.day_number(start)
                names = c["crypto_symbols"] if len(legs) > 1 else [name]
                parts = cash_parts(legs, names, first, mr.common_last_day([leg[0] for leg in legs]))
                free = account(
                    [(d, o, x, t, np.zeros(1), s, m) for d, o, x, t, _, s, m in legs],
                    first,
                    mr.common_last_day([leg[0] for leg in legs]),
                    cfg["capital_jpy"],
                )[1][-1]
                main_total = results[f"{months}か月"]["規則_主"]["合計の円"]
                results["分解"] = {
                    "区間": parts,
                    "費用の円(費用0との差)": float(free - cfg["capital_jpy"] - main_total),
                }
                small = cfg["small_capital_jpy"]
                results["3万円"] = compare(make, start, small, judge)
        out[name] = results
    return out


# {
#   "責務": {"candidate3": "日本株指数・米国株指数(円)・金(円)・現金の月次の乗り換えを測る"},
#   "処理": ["共通の日にそろえて信号を作り、先読みの検査をする", "3資産の等分の持ち続けと比べ、各資産の持ち続けも書く"],
#   "引数": {"cfg": "固定値", "data": "データのフォルダ"},
#   "戻り値": "月数ごとの結果の辞書"
# }
def candidate3(cfg: dict, data: Path) -> dict:
    c, judge, end = cfg["cand3"], cfg["judge"], cfg["end"]
    markets = toml("accumulate.toml")["markets"]
    jp = markets["jp"]["fee_per_side"] + markets["jp"]["spread_rate"] / 2
    us = markets["us"]["fee_per_side"] + markets["us"]["fx_per_side"]
    us += markets["us"]["spread_rate"] / 2
    costs = {
        "主": [jp] * len(c["assets"]),
        "辛い": [us if a in c["usd_assets"] else jp for a in c["assets"]],
    }
    days, opens, closes = align([yahoo(data, a, end, a in c["usd_assets"]) for a in c["assets"]])
    start = hfx.day_number(c["start"])
    # 3資産は align で同じ日にそろっているので、共通の最終日は全資産の最後の日
    last = mr.common_last_day([days])
    out: dict = {}
    for lookback in (c["lookback"], *c["neighbor_lookbacks"]):
        # {"責務": "この月数の信号を作る", "引数": {"d": "日番号", "x": "終値の行列"}, "戻り値": "建玉"}
        def build(d, x, lookback=lookback):
            return mr.momentum_target(d, x, lookback)

        mr.assert_no_lookahead(build, days, closes)
        target = build(days, closes)
        if np.any(target[days >= start] == mr.UNKNOWN):
            raise AssertionError(f"開始日に信号がありません: {lookback}")

        # {"責務": "乗り換えの口座か、3資産の等分の持ち続けを作る", "引数": {"cost_name": "主か辛い", "is_rule": "規則か持ち続け"}, "戻り値": "口座の一覧"}
        def make(cost_name, is_rule, target=target):
            cost = np.array(costs[cost_name])
            if is_rule:
                return [(days, opens, closes, target, cost, None, None)]
            return [
                (days, opens, closes, np.full(len(days), i), cost, None, None)
                for i in range(len(c["assets"]))
            ]

        result = compare(make, c["start"], cfg["capital_jpy"], judge)
        chosen = target[days >= start]
        result["持った日の割合"] = {
            name: float(np.mean(chosen == i))
            for i, name in [*enumerate(c["assets"]), (mr.CASH, "現金")]
        }
        if lookback == c["lookback"]:
            keep = days >= start
            logs = mr.held_log_returns(opens[keep], closes[keep], chosen)
            free = account(
                [(days, opens, closes, target, np.zeros(len(c["assets"])), None, None)],
                start,
                last,
                cfg["capital_jpy"],
            )[1][-1]
            result["分解"] = {
                "持った間の対数騰落": dict(zip(c["assets"], logs.tolist(), strict=True)),
                "費用の円(費用0との差)": float(
                    free - cfg["capital_jpy"] - result["規則_主"]["合計の円"]
                ),
                "各資産を持ち通した対数騰落": {
                    a: float(np.log(closes[keep][-1, i] / opens[keep][0, i]))
                    for i, a in enumerate(c["assets"])
                },
            }
        out[f"{lookback}か月"] = result
    singles: dict = {}
    for i, name in enumerate(c["assets"]):
        leg = (days, opens, closes, np.full(len(days), i), np.array(costs["主"]), None, None)
        d, equity, trades, invested = account([leg], start, last, cfg["capital_jpy"])
        singles[name] = describe(d, equity, cfg["capital_jpy"], judge, trades, invested)
    out["各資産の持ち続け"] = singles
    return out


# {
#   "責務": {"file_sha": "設定ファイルの中身のSHA256を返す"},
#   "引数": {"path": "ファイルのパス"},
#   "戻り値": "16進数のSHA256"
# }
def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# {
#   "責務": {"main": "2案を測り、結果を書いて要約を表示する"},
#   "処理": [
#     "既存の --out があれば、計算の前に失敗する(既存の結果を上書きしない)",
#     "読んだ設定ファイルのSHA256を入力のハッシュに入れる",
#     "書く時も新規作成のみにし、既存ファイルがあれば失敗する"
#   ],
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "--out を新規に書く"},
#   "エラー": {"SystemExit": "--out が既に存在する"}
# }
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "results/monthly_rules/v1.json")
    args = ap.parse_args()
    if args.out.exists():
        ap.error(f"既存の結果を上書きしません。別の --out を指定してください: {args.out}")
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    # 計算に使った設定ファイルの中身も、入力のハッシュとして残す
    for name in ("accumulate.toml", "trend_venue.toml", "scoreboard.toml", "equity_splits.json"):
        USED_ROWS[f"config/{name}"] = file_sha(ROOT / "config" / name)
    out = {
        "固定値": cfg,
        "固定値のSHA256": file_sha(CONFIG),
        "候補2": candidate2(cfg, args.data),
        "候補3": candidate3(cfg, args.data),
    }
    out["入力のSHA256"] = USED_ROWS
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(out, ensure_ascii=False, indent=1))
    groups = [(f"候補2 {n}", r) for n, r in out["候補2"].items()]
    groups.append(("候補3", {k: v for k, v in out["候補3"].items() if k != "各資産の持ち続け"}))
    for title, results in groups:
        for label, r in results.items():
            if label == "分解":
                print(f"[{title} 分解] {r}")
                continue
            print(f"[{title} {label}] {r['期間']} 判定{r['判定']}")
            for key in ("規則_主", "持ち続け_主", "規則_辛い", "持ち続け_辛い"):
                x = r[key]
                print(
                    f"  {key}: 合計{x['合計の円']:+,.0f} 年{x['年の円']:+,.0f} 複利{x['年率の複利']:.4f} "
                    f"落込{x['最大の落ち込みの円']:,.0f}({x['最大の落ち込みの割合']:.3f}) "
                    f"効率{x['年の円÷最大の落ち込み'] or 0:.3f} 最悪日{x['最悪の日の円']:,.0f} "
                    f"半分{x['途中で半分を割る確率']:.4f} 回{x['売買の回数']} 建{x['建玉のある日の割合']:.2f}"
                )
            sharpes = {k: round(r[f"{k}_主"]["年率シャープ"], 3) for k in ("規則", "持ち続け")}
            print(f"  差 {r['差の日の円の区間']} {r.get('持った日の割合', '')} シャープ{sharpes}")
            if "分解" in r:
                print(f"  分解 {r['分解']}")
    for name, x in out["候補3"]["各資産の持ち続け"].items():
        print(
            f"単独 {name}: 合計{x['合計の円']:+,.0f} 年{x['年の円']:+,.0f} 落込{x['最大の落ち込みの円']:,.0f}"
        )


if __name__ == "__main__":
    main()
