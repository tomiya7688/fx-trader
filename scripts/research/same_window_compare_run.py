# 同じ期間（2021-12-06〜2026-08-28）で、持ち続けと積立てて売る方式を、同じ元手・同じ費用で並べる。
# 事前登録は config/same_window_compare.toml（版1、2026-12-27）。結果を見た後は設定を変えない。
# 版: A=1306.T持ち続け、B=^N225持ち続け(参考)、C=BTC・ETH持ち続け、D=キャリーだけの口座(参考)、
#     E1=日本株の積立てて売る(weekly・10%・損切りなし)、E2=暗号資産の積立てて売る(monthly・10%・−30%)。
# 既存の部品を使う（新しい売買規則は作らない）:
#   holding_fx_account_run.etf_leg / crypto_leg（持ち続け）、r30_one_account.carry_series（キャリー）、
#   accumulate_sell_run.build_markets（日足・費用・最小数量）、predict/accumulate_sell.simulate_symbol（積立てて売る）、
#   predict/holding_fx.buy_and_hold・max_drawdown、predict/trend_trade.block_interval（区間）。
# 入力: --data の框（読み取り専用。fx_trader.sqlite3・yahoo_aux.sqlite3）、--carry（キャリーのCSV）
# 出力: results/same_window/v1.json（版ごとの年あたりの円・合計・最大の下げ、組の差の区間、合否、再現の検査）
# 使い方: python scripts/research/same_window_compare_run.py --data <データの框>
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "research"))

import accumulate_sell_run as acc  # noqa: E402
import holding_fx_account_run as hfa  # noqa: E402
import r30_one_account as r30  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.predict.accumulate_sell import contribution_days, simulate_symbol  # noqa: E402
from fx_trader.predict.holding_fx import buy_and_hold, max_drawdown  # noqa: E402
from fx_trader.predict.trend_trade import block_interval  # noqa: E402

CONFIG = REPO / "config" / "same_window_compare.toml"
OUT = REPO / "results" / "same_window" / "v1.json"
EPOCH = dt.date(1970, 1, 1)
EXPECTED_END = "2026-08-29"


# {
#   "責務": {"check_config": "事前登録の値が、この台本の前提と合うかを確かめる（違えば止める）"},
#   "処理": ["end が 2026-08-29 か、start < end か、比べる組が E1→A・E2→C か、版の名前が揃うかを見る"],
#   "引数": {"cfg": "same_window_compare.toml を読んだ辞書"},
#   "戻り値": [],
#   "エラー": {"ValueError": "前提と違う"}
# }
def check_config(cfg: dict) -> None:
    if cfg["end"] != EXPECTED_END:
        raise ValueError(f"end が事前登録と違います: {cfg['end']}")
    if not cfg["start"] < cfg["end"]:
        raise ValueError("start は end より前である必要があります")
    if cfg["pairs"] != {"E1": "A", "E2": "C"}:
        raise ValueError("比べる組が事前登録と違います")
    if cfg["versions"]["names"] != ["A", "B", "C", "D", "E1", "E2"]:
        raise ValueError("版の名前が事前登録と違います")


# {
#   "責務": {"day_number": "日付の文字列を、1970-01-01 からの日数にする"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": "日数（整数）"
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - EPOCH).days


# {
#   "責務": {"sell_leg_with_count": "積立てて売る方式を、窓（a〜b）の暦日の損益の列にして返す"},
#   "処理": [
#     "窓の開始日（a）に保存データが始まっている銘柄だけ使う（窓の途中から始まる銘柄は除く）",
#     "元手を使える銘柄へ等分し、銘柄ごとに simulate_symbol で積立てと売りを模擬する",
#     "銘柄の損益を暦日の列に並べて足す（取引の無い日は0）"
#   ],
#   "引数": {
#     "series": "銘柄名 → 日足の辞書（days・opens・closes・cost・unit または unit_by_day）",
#     "freq": "積立ての頻度（weekly か monthly）", "target": "利益の目標（割合、無しは None）",
#     "stop": "損切りの水準（割合、無しは None）", "capital": "元手（円）", "a": "窓の最初の日番号", "b": "窓の終わり（含まない）"
#   },
#   "戻り値": "(暦日の損益の配列, 使った銘柄の数)",
#   "エラー": {"ValueError": "窓に使える銘柄が無い"}
# }
def sell_leg_with_count(
    series: dict,
    freq: str,
    target: float | None,
    stop: float | None,
    capital: float,
    a: int,
    b: int,
) -> tuple[np.ndarray, int]:
    usable: dict[str, tuple[dict, np.ndarray]] = {}
    for sym, s in series.items():
        days = s["days"]
        if len(days) == 0 or int(days[0]) > a:
            continue
        mask = (days >= a) & (days < b)
        if mask.any():
            usable[sym] = (s, mask)
    if not usable:
        raise ValueError("窓に使える銘柄がありません")
    slot = capital / len(usable)
    total = np.zeros(b - a)
    for s, mask in usable.values():
        days = s["days"][mask]
        unit = s["unit_by_day"][mask] if "unit_by_day" in s else s["unit"]
        cidx = contribution_days(days, freq)
        run = simulate_symbol(
            days,
            s["opens"][mask],
            s["closes"][mask],
            slot=slot,
            cost=s["cost"],
            unit=unit,
            contrib_idx=cidx,
            amount=slot / len(cidx),
            target=target,
            stop=stop,
        )
        total += smt.calendar_series(days, run.pnl, a, b)
    return total, len(usable)


# {
#   "責務": {"sell_leg": "積立てて売る方式の暦日の損益の列だけを返す"},
#   "処理": ["sell_leg_with_count を呼び、銘柄の数を捨てる"],
#   "引数": {"series": "sell_leg_with_count と同じ", "freq": "同じ", "target": "同じ", "stop": "同じ", "capital": "同じ", "a": "同じ", "b": "同じ"},
#   "戻り値": "暦日の損益の配列"
# }
def sell_leg(
    series: dict,
    freq: str,
    target: float | None,
    stop: float | None,
    capital: float,
    a: int,
    b: int,
) -> np.ndarray:
    return sell_leg_with_count(series, freq, target, stop, capital, a, b)[0]


# {
#   "責務": {"hold_leg": "初日の寄りで買って、期末の引けで売る持ち続けの暦日の損益の列を返す"},
#   "処理": ["既存の buy_and_hold で数量と費用を決め、暦日の列に並べる"],
#   "引数": {"series": "日足の辞書（days・opens・closes・cost）", "budget": "予算の円", "a": "窓の最初の日番号",
#     "b": "窓の終わり（含まない）", "step": "数量の刻み（0 は端数）"},
#   "戻り値": "暦日の損益の配列"
# }
def hold_leg(series: dict, budget: float, a: int, b: int, step: float) -> np.ndarray:
    days = series["days"]
    mask = (days >= a) & (days < b)
    held = buy_and_hold(
        series["opens"][mask], series["closes"][mask], budget, series["cost"], step, 0.0
    )
    return smt.calendar_series(days[mask], held.pnl, a, b)


# {
#   "責務": {"summarize": "暦日の損益の列から、合計・年あたりの円・最大の下げを出す"},
#   "処理": ["合計 = 損益の和", "年あたり = 合計 ÷ (窓の暦日数 ÷ 年の日数)", "最大の下げ = 累計の山からの下げの最大（円）"],
#   "引数": {"pnl": "暦日の損益（円）", "a": "窓の最初の日番号", "b": "窓の終わり（含まない）", "years_days": "1年の日数（365.25）"},
#   "戻り値": {"合計の円": "float", "年あたりの円": "float", "最大の下げ": "float（0以上の円）"}
# }
def summarize(pnl: np.ndarray, a: int, b: int, years_days: float) -> dict:
    total = float(pnl.sum())
    years = (b - a) / years_days
    return {
        "合計の円": total,
        "年あたりの円": total / years,
        "最大の下げ": max_drawdown(pnl),
    }


# {
#   "責務": {"cagr_pct": "終値の初日から最後の日までの年率（%）を返す"},
#   "処理": ["(最後の終値 ÷ 初日の終値)^(年の日数 ÷ 暦日数) − 1 を%にする"],
#   "引数": {"closes": "終値の列（昇順）", "days": "初日から最後の日までの暦日数", "years_days": "1年の日数"},
#   "戻り値": "年率（%）"
# }
def cagr_pct(closes: np.ndarray, days: float, years_days: float = 365.25) -> float:
    return float(((closes[-1] / closes[0]) ** (years_days / days) - 1.0) * 100.0)


# {
#   "責務": {"pair_judge": "版と相手の日の損益の差を、20日ブロックの再標本で区間にして合否を出す"},
#   "処理": [
#     "差の列を20日ごとのブロックに分け、block_interval で平均の区間を出す",
#     "α は設定の値を比べる組の数で割る（Bonferroni）",
#     "区間の下限が0より大きい時だけ合格にする"
#   ],
#   "引数": {"diff": "日の損益の差（版 − 相手、円、暦日）", "judge": "[judge] の設定の辞書"},
#   "戻り値": {"平均の円/暦日": "float", "下限": "float", "上限": "float", "合格": "bool"}
# }
def pair_judge(diff: np.ndarray, judge: dict) -> dict:
    block = np.arange(len(diff)) // judge["block_days"]
    alpha = judge["alpha"] / judge["comparisons"]
    res = block_interval(diff, block, judge["bootstrap_n"], judge["bootstrap_seed"], alpha)
    return {
        "平均の円/暦日": res["mean"],
        "下限": res["lower"],
        "上限": res["upper"],
        "合格": bool(res["lower"] > 0.0),
    }


# {
#   "責務": {"file_sha256": "ファイルの SHA256 を返す（結果に残す設定と入力の指紋）"},
#   "引数": {"path": "ファイル"},
#   "戻り値": "16進の文字列"
# }
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# {
#   "責務": {"index_check": "^N225 の終値から年率を出し、補足の値（20.11%）と合うかを記録する（補足だけで使う）"},
#   "処理": [
#     "^N225 の日足を開始日から終わりの前まで読む（終わりは 2026-08-29 で切る）",
#     "初日と最後の日の終値から、暦日数で年に直した年率を出す",
#     "補足の値 20.11% と 0.01 ポイント以内なら一致とする（停止条件ではない）"
#   ],
#   "引数": {"data": "データの框", "cfg": "事前登録の設定", "start": "主の開始日", "end": "終わり（含まない）", "years_days": "1年の日数"},
#   "戻り値": {"年率（%）": "float", "初日の終値の日付": "str", "最後の終値の日付": "str", "暦日数": "int", "期待の値（%）": "float", "一致": "bool"}
# }
def index_check(data: Path, cfg: dict, start: str, end: str, years_days: float) -> dict:
    symbol = "^N225"
    expected, tolerance = 20.11, 0.01
    dates, _, closes = acc.load_yahoo_daily(data / "yahoo_aux.sqlite3", symbol, start, end)
    span = day_number(dates[-1]) - day_number(dates[0])
    value = cagr_pct(np.asarray(closes, dtype=float), span, years_days)
    return {
        "銘柄": symbol,
        "年率（%）": value,
        "初日の終値の日付": dates[0],
        "最後の終値の日付": dates[-1],
        "暦日数": span,
        "期待の値（%）": expected,
        "一致": bool(abs(value - expected) <= tolerance),
    }


# {
#   "責務": {"output_path": "結果の出力先を決める。補足の開始日なら --out を必須にし、主の結果と同じ出力先は拒否する"},
#   "処理": [
#     "補足でない時は主の出力先を使う",
#     "補足の時は --out が無ければ止め、主の出力先と同じ（絶対パスで比べる）なら止める",
#     "それ以外は --out を使う"
#   ],
#   "引数": {"supplement": "補足の開始日か", "out": "--out の値（無しは None）", "main_out": "主の結果の出力先"},
#   "戻り値": {"path": "書き込む出力先（Path）"},
#   "エラー": {"ValueError": "補足で --out が無い、または主の出力先と同じ"}
# }
def output_path(supplement: bool, out: Path | None, main_out: Path) -> Path:
    if not supplement:
        return main_out
    if out is None:
        raise ValueError("補足の開始日では --out を指定してください（主の結果は上書きしません）")
    if Path(out).resolve() == Path(main_out).resolve():
        raise ValueError("補足の出力先が主の結果と同じです。別の --out を指定してください")
    return Path(out)


# {
#   "責務": {"reproduction_passed": "1306.T の年率が事前登録の値と許容差の中で合うかを返す"},
#   "処理": ["実測の年率と期待の値の差の絶対値が許容差以下なら合格"],
#   "引数": {"cagr": "実測の年率（%）", "expected": "期待の値（%）", "tolerance": "許容差（ポイント）"},
#   "戻り値": {"result": "合格なら True"}
# }
def reproduction_passed(cagr: float, expected: float, tolerance: float) -> bool:
    return bool(abs(cagr - expected) <= tolerance)


# {
#   "責務": {"check_start_override": "補足の開始日が、事前登録の終わりより前かを確かめる"},
#   "引数": {"start": "補足の開始日（YYYY-MM-DD）", "end": "終わり（YYYY-MM-DD）"},
#   "戻り値": [],
#   "エラー": {"ValueError": "開始日が終わり以後"}
# }
def check_start_override(start: str, end: str) -> None:
    if not start < end:
        raise ValueError("開始日は終わりより前である必要があります（2026-08-29 以降は読まない）")


# {
#   "責務": {"main": "事前登録の設定で版を測り、結果のJSONを書く"},
#   "処理": [
#     "設定を読み、前提を確かめる（end・組・版の名前）",
#     "accumulate.toml の end と一致するか確かめ、日足を作る（end より前の日だけ）",
#     "版A・B・C・Dを持ち続け・キャリーで、版E1・E2を積立てて売る方式で測る",
#     "1306.T の年率で再現の検査をし、外れたら止める",
#     "組の差の区間と合否を出し、JSONに書く"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data・--carry・--out）"},
#   "戻り値": {"code": "0 は正常終了。再現の検査が外れた時は1"},
#   "エラー": ["設定の前提と違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--carry", type=Path, default=REPO / "results" / "fx_em_carry" / "daily.csv")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="結果の出力先。補足の開始日では必須（主の結果 v1.json とは別のファイル）",
    )
    ap.add_argument(
        "--start",
        default=None,
        help="補足の測定だけに使う開始日（結果を見た後の補足。合否には使わない。省略時は事前登録の開始日）",
    )
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = tomllib.loads(CONFIG.read_text(encoding="utf-8"))
    check_config(cfg)
    main_start, end = cfg["start"], cfg["end"]
    start = args.start or main_start
    check_start_override(start, end)
    supplement = start != main_start
    out_path = output_path(supplement, args.out, OUT)
    a, b = day_number(start), day_number(end)
    capital = float(cfg["capital_jpy"])
    years_days = float(cfg["years_days"])

    acc_cfg = acc.load_config()
    if acc_cfg["acc"]["end"] != end:
        raise ValueError("same_window_compare.toml の end が accumulate.toml の end と違います")
    built = acc.build_markets(acc_cfg, args.data)

    etf_cfg = {
        "end": end,
        "etf": {
            "real_symbol": cfg["hold"]["real_symbol"],
            "long_symbol": cfg["hold"]["long_symbol"],
        },
    }
    crypto_cfg = {
        "end": end,
        "crypto": {
            "symbols": cfg["hold"]["crypto_symbols"],
            "day_shift_hours": cfg["hold"]["day_shift_hours"],
        },
    }
    etf_cache: dict = {}
    crypto_cache: dict = {}
    a_pnl, a_info = hfa.etf_leg(etf_cfg, args.data, "real", capital, a, a, b, etf_cache)
    b_pnl, b_info = hfa.etf_leg(etf_cfg, args.data, "long", capital, a, a, b, etf_cache)
    c_pnl, c_info = hfa.crypto_leg(crypto_cfg, args.data, capital, a, a, b, crypto_cache)

    base = tomllib.loads((REPO / "config" / "stream_money_table.toml").read_text(encoding="utf-8"))
    lev = float(cfg["carry"]["lev"])
    # 末日に持ち高が残る時は決済の片道費用を末日に引く（A・Cの持ち続けの末日の費用と揃える）
    d_pnl = (
        r30.carry_series(base, args.carry, lev, "main", a, b, end, close_at_end=True)
        * lev
        * capital
    )

    jp_series = {
        s: built["jp"]["series"][s] for s in cfg["e_jp"]["symbols"] if s in built["jp"]["series"]
    }
    e1_freq, e1_target, e1_stop = (
        cfg["e_jp"]["freq"],
        cfg["e_jp"]["target"],
        cfg["e_jp"]["stop"] or None,
    )
    e2_freq, e2_target, e2_stop = (
        cfg["e_crypto"]["freq"],
        cfg["e_crypto"]["target"],
        cfg["e_crypto"]["stop"] or None,
    )
    e1_pnl, e1_used = sell_leg_with_count(jp_series, e1_freq, e1_target, e1_stop, capital, a, b)
    e2_pnl, e2_used = sell_leg_with_count(
        built["crypto"]["series"], e2_freq, e2_target, e2_stop, capital, a, b
    )

    pnls = {"A": a_pnl, "B": b_pnl, "C": c_pnl, "D": d_pnl, "E1": e1_pnl, "E2": e2_pnl}
    versions = {name: summarize(p, a, b, years_days) for name, p in pnls.items()}
    versions["A"]["情報"] = a_info
    versions["B"]["情報"] = b_info
    versions["C"]["情報"] = c_info
    versions["E1"]["使った銘柄の数"] = e1_used
    versions["E2"]["使った銘柄の数"] = e2_used

    # 再現の検査: 1306.T の終値の初日から最後の日までの年率（R64 の 17.39%）
    # 補足の測定でも、再現の検査は事前登録の開始日で行う（補足の開始日で変えない）
    dates, _, closes = acc.load_yahoo_daily(
        args.data / "yahoo_aux.sqlite3", cfg["reproduce"]["symbol"], main_start, end
    )
    span = day_number(dates[-1]) - day_number(dates[0])
    cagr = cagr_pct(np.asarray(closes, dtype=float), span, years_days)
    reproduced = reproduction_passed(
        cagr, cfg["reproduce"]["expected_cagr_pct"], cfg["reproduce"]["tolerance_pct"]
    )

    if not reproduced:
        # 再現が外れたら、組の判定も結果の書込みもせず止める（既定の v1.json を上書きしない）
        print(f"再現の検査が外れたため止めます: 1306.T 年率 {cagr:.3f}%")
        return 1

    judge = cfg["judge"]
    pairs = {}
    for name, other in cfg["pairs"].items():
        diff = pnls[name] - pnls[other]
        res = pair_judge(diff, judge)
        res["差の年あたりの円"] = float(diff.sum()) / ((b - a) / years_days)
        pairs[f"{name} − {other}"] = res

    report = {
        "version": cfg["version"],
        "registered": cfg["registered"],
        "期間": [start, end],
        "元手（円）": capital,
        "設定のSHA256": file_sha256(CONFIG),
        "再現の検査": {
            "1306.T の年率（%）": cagr,
            "期待の値（%）": cfg["reproduce"]["expected_cagr_pct"],
            "合格": reproduced,
        },
        "版": versions,
        "組の差": pairs,
        "合格": bool(reproduced and all(p["合格"] for p in pairs.values())),
        "揃えられなかった点": cfg["notes"]["not_aligned"],
    }
    if supplement:
        # 結果を見た後の補足。主の結果（事前登録の開始日）とは別ファイルに書き、合否には使わない
        report["補足"] = {
            "注意": "結果を見た後の補足。事前登録の主の結果は変えない。合否には使わない",
            "開始日": start,
            "主の開始日": main_start,
            "組の合否": "使わない（参考）",
        }
        report.pop("合格")
        report["^N225 照合"] = index_check(args.data, cfg, main_start, end, years_days)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    for name, v in versions.items():
        print(
            f"{name}: 年あたり {v['年あたりの円']:.0f}円 合計 {v['合計の円']:.0f}円 最大の下げ {v['最大の下げ']:.0f}円"
        )
    for name, p in pairs.items():
        print(f"{name}: 平均 {p['平均の円/暦日']:.2f}円/暦日 下限 {p['下限']:.2f} 合格 {p['合格']}")
    print(f"再現の検査: 1306.T 年率 {cagr:.3f}% 合格 {reproduced}")
    return 0 if reproduced else 1


if __name__ == "__main__":
    raise SystemExit(main())
