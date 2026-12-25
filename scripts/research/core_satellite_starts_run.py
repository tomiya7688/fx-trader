# 核と衛星（core-satellite）の「始めた時期の偶然」チェック（事前登録 config/core_satellite_starts.toml 版1）。
# 開始日を毎月1日にずらし、開始日から365日の窓ごとに、9版（持つ分×売る分の規則）と「一括で持つ」を比べる。
# 版ごとに、窓ごとの差（版 − 一括）の勝ち割合・中央値・最悪値、窓ごとの最大下落の中央値（版と一括）を出す。
# 合否は事前登録の基準（勝ち割合0.70以上かつ中央値>0）だけで決める。最良の版は表示のみで、合否に使わない。
# 窓の模擬は core_satellite.simulate_core_satellite を使い、一括も同じ関数（hold_frac=1.0・目標なし）で作る。
# 入力: --data の框（fx_trader.sqlite3・yahoo_aux.sqlite3・external.sqlite3、読み取り専用）、
#       config/core_satellite_starts.toml、config/core_satellite.toml、config/accumulate_starts.toml（暗号資産の開始日）
# 出力: results/core_satellite/starts_v1.json（市場ごとの版の表、窓ごとの統計、合否）
# 使い方: python scripts/research/core_satellite_starts_run.py --data <データの框> [--out 出力先]
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "research"))

from accumulate_starts_run import (  # noqa: E402
    _EPOCH,
    _last_start,
    judge_pair,
    start_days,
    window_end,
)
from core_satellite_run import load_core_config, version_label  # noqa: E402
from accumulate_sell_run import build_markets  # noqa: E402
from fx_trader.predict.accumulate_sell import max_drawdown_jpy, total_on_axis  # noqa: E402
from fx_trader.predict.core_satellite import simulate_core_satellite  # noqa: E402

STARTS_CONFIG = REPO / "config" / "core_satellite_starts.toml"
CORE_CONFIG = REPO / "config" / "core_satellite.toml"
OUT = REPO / "results" / "core_satellite" / "starts_v1.json"
BUY_AND_HOLD = "一括で持つ"


# {
#   "責務": {"load_starts_config": "事前登録の開始日チェックの設定と、版1の格子を読む"},
#   "処理": [
#     "core_satellite_starts.toml と core_satellite.toml を読む",
#     "終わりの日が一致するかを確かめる（違えば止める）",
#     "版の数（持つ分×売る分の規則）が sell_versions と一致するかを確かめる"
#   ],
#   "引数": {},
#   "戻り値": {"sc": "開始日チェックの設定", "core": "版1の設定（core_satellite.toml）"},
#   "エラー": ["終わりの日が違う時、版の数が違う時は ValueError"]
# }
def load_starts_config() -> tuple[dict, dict]:
    sc = tomllib.loads(STARTS_CONFIG.read_text(encoding="utf-8"))
    core = tomllib.loads(CORE_CONFIG.read_text(encoding="utf-8"))
    if sc["end"] != core["end"]:
        raise ValueError(
            "core_satellite_starts.toml の end が core_satellite.toml の end と違います"
        )
    n = len(core["hold_fracs"]) * len(core["rules"])
    if n != core["measure"]["sell_versions"]:
        raise ValueError(f"sell_versions({core['measure']['sell_versions']}) が格子({n})と違います")
    return sc, core


# {
#   "責務": {"window_core": "1つの窓で、窓の開始日に保存データが有る銘柄だけを使い、版を模擬して費用の後の円と最大の下落を出す"},
#   "処理": [
#     "窓の開始日より後に始まる銘柄は使わない。窓の中の日（開始日以上、窓の終わり未満）だけを切り出す",
#     "元手を使う銘柄の数で等分し、銘柄ごとに simulate_core_satellite で模擬する（一括は hold=1.0・目標なし）",
#     "銘柄の日の損益を窓の日の和集合の軸に足し、最大の下落（円、負の値）を求める"
#   ],
#   "引数": {
#     "series": "build_markets の市場の銘柄ごとの日足（days, opens, closes, cost, unit）",
#     "start": "窓の開始日の日の番号", "end": "窓の終わり（含まない）の日の番号",
#     "hold": "持つ分の割合", "target": "利益の目標（割合）、無しは None", "dip": "買い戻しの下落幅（割合）、無しは None",
#     "capital": "元手（円）"
#   },
#   "戻り値": {"結果": "{net: 費用の後の円, n: 使った銘柄の数, maxdd: 最大の下落（円、負）}"},
#   "エラー": ["窓に使える銘柄が無い時は ValueError"]
# }
def window_core(
    series: dict,
    start: int,
    end: int,
    *,
    hold: float,
    target: float | None,
    dip: float | None,
    capital: float,
) -> dict:
    usable = {}
    for sym, s in series.items():
        days = s["days"]
        if len(days) == 0 or int(days[0]) > start:
            continue
        mask = (days >= start) & (days < end)
        if not mask.any():
            continue
        usable[sym] = (s, mask)
    if not usable:
        raise ValueError("窓に使える銘柄がありません")
    slot = capital / len(usable)
    net = 0.0
    runs = []
    for sym, (s, mask) in usable.items():
        days = s["days"][mask]
        # 日ごとの最小数量（株の分割で変わる日本株）があれば、窓の中の日だけ切り出す。無ければ固定の値
        unit = s["unit_by_day"][mask] if "unit_by_day" in s else s["unit"]
        run = simulate_core_satellite(
            days,
            s["opens"][mask],
            s["closes"][mask],
            slot=slot,
            cost=s["cost"],
            unit=unit,
            hold_frac=hold,
            target=target,
            dip=dip,
        )
        net += run.final_value - run.invested
        runs.append((days, run))
    axis = np.unique(np.concatenate([d for d, _ in runs]))
    pnl = total_on_axis(axis, runs)
    return {"net": float(net), "n": len(usable), "maxdd": max_drawdown_jpy(pnl)}


# {
#   "責務": {"version_specs": "版1の格子と一括の相手を、名前つきの引数の一覧にする"},
#   "処理": ["一括で持つ（hold=1.0・目標なし）を先頭に置き、hold_fracs × rules の9版を version_label の名前で並べる"],
#   "引数": {"core": "core_satellite.toml の設定"},
#   "戻り値": {"specs": "名前 → (hold, target, dip) の辞書"}
# }
def version_specs(core: dict) -> dict:
    specs: dict[str, tuple[float, float | None, float | None]] = {BUY_AND_HOLD: (1.0, None, None)}
    for hold in core["hold_fracs"]:
        for target, dip in core["rules"]:
            specs[version_label(hold, target, dip)] = (hold, target, dip)
    return specs


# {
#   "責務": {"window_stats": "窓ごとの値から、中央値・最悪値を出す"},
#   "処理": ["中央値と最小値を取る"],
#   "引数": {"values": "窓ごとの値の配列"},
#   "戻り値": {"統計": "中央値・最悪値・件数の辞書"}
# }
def window_stats(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    return {"中央値": float(np.median(v)), "最悪値": float(np.min(v)), "件数": int(len(v))}


# {
#   "責務": {"measure_market": "1市場について、開始日ごとの窓で9版と一括を模擬し、版ごとの判定を付ける"},
#   "処理": [
#     "開始日ごとに、一括と9版の窓の値（費用の後の円・最大の下落）を求める",
#     "版ごとに、窓ごとの差（版 − 一括）の判定（勝ち割合・中央値・最悪値・合否）を judge_pair で付ける",
#     "版ごと・一括の最大の下落の中央値を付ける。報告用に中央値が一番良い版を表示する（合否には使わない）"
#   ],
#   "引数": {
#     "series": "build_markets の市場の銘柄ごとの日足", "starts": "開始日の日の番号の配列", "to_end": "読む最後の日の次の日の番号",
#     "sc": "開始日チェックの設定", "core": "版1の設定", "capital": "元手（円）"
#   },
#   "戻り値": {"結果": "版ごとの判定の表・窓ごとの値・報告用の最良版の名前"}
# }
def measure_market(
    series: dict, starts: np.ndarray, to_end: int, sc: dict, core: dict, capital: float
) -> dict:
    window_days = sc["starts"]["window_days"]
    specs = version_specs(core)
    rows: list[dict] = []
    for s in starts:
        e = window_end(int(s), window_days, to_end)
        row = {
            "開始日": str(_EPOCH + dt.timedelta(days=int(s))),
            "窓の終わり": str(_EPOCH + dt.timedelta(days=int(e))),
        }
        for label, (hold, target, dip) in specs.items():
            row[label] = window_core(
                series, int(s), e, hold=hold, target=target, dip=dip, capital=capital
            )
        rows.append(row)
    base = [r[BUY_AND_HOLD]["net"] for r in rows]
    base_dd = [r[BUY_AND_HOLD]["maxdd"] for r in rows]
    j = sc["judge"]
    verdicts: dict[str, dict] = {}
    for label in specs:
        if label == BUY_AND_HOLD:
            continue
        diffs = np.array([r[label]["net"] - b for r, b in zip(rows, base)])
        judged = judge_pair(diffs, j["win_share_min"], j["median_diff_min"])
        judged["最大の下落の中央値（版）"] = float(np.median([r[label]["maxdd"] for r in rows]))
        judged["最大の下落の中央値（一括）"] = float(np.median(base_dd))
        verdicts[label] = judged
    best = max(verdicts, key=lambda k: verdicts[k]["中央値"])
    return {
        "判定": verdicts,
        "合格数": int(sum(v["合格"] for v in verdicts.values())),
        "報告用の最良版（中央値の差が最大・合否には使わない）": best,
        "窓の数": len(rows),
        "窓ごとの値": rows,
    }


# {
#   "責務": {"main": "事前登録の設定で3市場の開始日チェックを測り、結果のJSONを書く"},
#   "処理": [
#     "設定を読み、build_markets で市場の日足を作る（終わりの日より前だけ）",
#     "市場ごとに、毎月1日の開始日の窓を measure_market で測る（市場の最初の開始日は first_by_market）",
#     "結果をJSONにし、市場ごとの合格数を表示する"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data データの框、--out 出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["設定の検査（load_starts_config）に失敗した時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    sc, core = load_starts_config()
    cfg = load_core_config()
    to_end = (dt.date.fromisoformat(sc["end"]) - _EPOCH).days
    built = build_markets(cfg, args.data)
    st = sc["starts"]
    report: dict = {
        "version": sc["version"],
        "registered": sc["registered"],
        "end": sc["end"],
        "元手（円）": float(sc["capital_jpy"]),
        "方式": f"開始日から{st['window_days']}日の窓（end で切る）。差は版−一括。合否は勝ち割合・中央値の基準だけ",
        "市場": {},
    }
    for mk in sc["markets"]["names"]:
        series = built[mk]["series"]
        first = st["first_by_market"][mk]
        starts = start_days(first, _last_start(to_end, st["window_days"]), st["step_months"])
        res = measure_market(series, starts, to_end, sc, core, float(sc["capital_jpy"]))
        res["開始日の範囲"] = [first, str(_EPOCH + dt.timedelta(days=int(starts[-1])))]
        res["銘柄"] = sorted(series)
        res["除外"] = built[mk]["excluded"]
        res["注意"] = (
            "銘柄は測定時点で選ばれている（消えた銘柄を含まない。生存者バイアス）。窓は月ごとに重なる"
        )
        report["市場"][mk] = res
        print(
            f"{mk}: 窓{res['窓の数']} 合格数{res['合格数']} 最良(表示)={res['報告用の最良版（中央値の差が最大・合否には使わない）']}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
