# 積立てて売る方式の「始めた時期の偶然」を、日本株・ETF と為替で測る（暗号資産の開始日チェックと同じ規則）。
# 市場ごとの固定の版（版2の表の売る版の最大）を、毎月1日を開始日にして、窓ごとに
# 「積立てのみ（同じ頻度・売らない）」と「一括で持つ」と比べる。事前登録は config/accumulate_starts_markets.toml。
# 版の規則・銘柄・費用・最小数量は config/accumulate.toml の版2をそのまま使う（build_markets）。
# 窓の模擬（window_net）・判定（judge_pair）・開始日（start_days）は accumulate_starts_run.py の関数をそのまま使う。
# 入力: --data で指定したデータの框（読み取り専用。fx_trader.sqlite3・external.sqlite3・yahoo_aux.sqlite3）、
#       config/accumulate.toml、config/accumulate_starts_markets.toml、config/equity_splits.json など
# 出力: results/accumulate/starts_markets_v1.json（市場ごとの開始日の値、勝ち割合、中央値、最悪値、窓ごとの一括の統計、合否）
# 使い方: python scripts/research/accumulate_starts_markets_run.py --data <データの框> [--out 出力先]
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

from accumulate_sell_run import build_markets, load_config  # noqa: E402
from accumulate_starts_run import (  # noqa: E402
    _EPOCH,
    _last_start,
    judge_pair,
    start_days,
    window_end,
    window_net,
)

MARKETS_CONFIG = REPO / "config" / "accumulate_starts_markets.toml"
OUT = REPO / "results" / "accumulate" / "starts_markets_v1.json"


# {
#   "責務": {"load_markets_config": "市場別の開始日チェックの事前登録（config/accumulate_starts_markets.toml）を読む"},
#   "処理": ["TOML を読み、市場・固定の版・開始日・窓・比べる相手・合否の設定を返す"],
#   "引数": {},
#   "戻り値": {"cfg": "設定の辞書"}
# }
def load_markets_config() -> dict:
    return tomllib.loads(MARKETS_CONFIG.read_text(encoding="utf-8"))


# {
#   "責務": {"window_stats": "窓ごとの値（費用の後の円）から、中央値・最悪値・プラスの窓の割合を出す"},
#   "処理": [
#     "中央値と最小値を取る",
#     "0 より大きい値の件数を、件数で割ってプラスの窓の割合にする"
#   ],
#   "引数": {"values": "窓ごとの費用の後の円の配列"},
#   "戻り値": {"統計": "中央値・最悪値・プラスの窓の割合・件数の辞書"}
# }
def window_stats(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    return {
        "中央値": float(np.median(v)),
        "最悪値": float(np.min(v)),
        "プラスの窓の割合": float(np.sum(v > 0) / len(v)),
        "件数": int(len(v)),
    }


# {
#   "責務": {"measure_market": "1市場について、開始日ごとの窓の値と比べる相手の判定を作る"},
#   "処理": [
#     "固定の版（頻度・目標・損切り）と比べる相手（積立てのみ・一括）で、開始日ごとに方式Aの窓の値を模擬する",
#     "相手ごとに差（売る版 − 相手）の判定（勝ち割合・中央値・最悪値・合否）を付ける",
#     "一括・積立てのみ・売る版それぞれの窓ごとの統計を付ける"
#   ],
#   "引数": {
#     "series": "build_markets の市場の銘柄ごとの日足",
#     "starts": "開始日の日の番号の配列", "to_end": "読む最後の日の次の日の番号",
#     "sc": "事前登録の設定（load_markets_config の結果）", "capital": "元手（円）",
#     "fx": "この市場の固定の版（freq・target・stop）"
#   },
#   "戻り値": {"結果": "開始日ごとの行・判定・合否・窓ごとの統計"}
# }
def measure_market(
    series: dict, starts: np.ndarray, to_end: int, sc: dict, capital: float, fx: dict
) -> dict:
    st = sc["starts"]
    freq = fx["freq"]
    target = fx["target"]
    stop = fx["stop"] or None
    names = sc["compare"]["names"]
    rows = []
    for s in starts:
        e = window_end(int(s), st["window_days"], to_end)
        sell, n = window_net(
            series, int(s), e, freq=freq, target=target, stop=stop, capital=capital
        )
        row = {
            "開始日": str(_EPOCH + dt.timedelta(days=int(s))),
            "売る版": sell,
            "使った銘柄": n,
            names[0]: window_net(
                series, int(s), e, freq=freq, target=None, stop=None, capital=capital
            )[0],
            names[1]: window_net(
                series, int(s), e, freq=None, target=None, stop=None, capital=capital
            )[0],
        }
        rows.append(row)
    j = sc["judge"]
    judge = {
        name: judge_pair(
            np.array([r["売る版"] - r[name] for r in rows]),
            j["win_share_min"],
            j["median_diff_min"],
        )
        for name in names
    }
    stats = {"売る版": window_stats(np.array([r["売る版"] for r in rows]))}
    for name in names:
        stats[name] = window_stats(np.array([r[name] for r in rows]))
    return {
        "判定": judge,
        "合否": bool(all(judge[name]["合格"] for name in names)),
        "窓ごとの統計": stats,
        "開始日ごと": rows,
    }


# {
#   "責務": {"main": "市場別の事前登録の設定で開始日ごとに窓を測り、判定と結果のJSONを書く"},
#   "処理": [
#     "end が accumulate.toml の end と一致するか確かめる（違えば止める）",
#     "build_markets で市場の日足を作る（end より前の日だけ）",
#     "市場ごとに measure_market で測り、使った銘柄の範囲・除外・単位の未確認を付けて書く",
#     "結果をJSONにし、市場ごとの合否を表示する"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data データの框、--out 出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["設定の end と accumulate.toml の end が違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    cfg = load_config()
    sc = load_markets_config()
    if sc["end"] != cfg["acc"]["end"]:
        raise ValueError(
            "accumulate_starts_markets.toml の end が accumulate.toml の end と違います"
        )
    to_end = (dt.date.fromisoformat(sc["end"]) - _EPOCH).days
    built = build_markets(cfg, args.data)
    st = sc["starts"]
    report: dict = {
        "version": sc["version"],
        "registered": sc["registered"],
        "end": sc["end"],
        "元手（円）": float(sc["capital_jpy"]),
        "方式": f"開始日から{st['window_days']}日の窓（end で切る）。合否はこの方式で判定",
        "市場": {},
    }
    for mk in sc["markets"]["names"]:
        series = built[mk]["series"]
        first = st.get("first_by_market", {}).get(mk, st["first"])
        starts = start_days(first, _last_start(to_end, st["window_days"]), st["step_months"])
        res = measure_market(
            series, starts, to_end, sc, float(sc["capital_jpy"]), sc["fixed_version"][mk]
        )
        res["開始日の範囲"] = [first, str(_EPOCH + dt.timedelta(days=int(starts[-1])))]
        res["固定の版"] = sc["fixed_version"][mk]
        res["銘柄"] = sorted(series)
        res["除外"] = built[mk]["excluded"]
        res["単位が未確認の銘柄"] = sorted(k for k, v in series.items() if v.get("unit_unresolved"))
        res["使った銘柄の数の範囲"] = [
            min(r["使った銘柄"] for r in res["開始日ごと"]),
            max(r["使った銘柄"] for r in res["開始日ごと"]),
        ]
        res["注意"] = "銘柄は測定時点で選ばれている（消えた銘柄を含まない。生存者バイアス）"
        report["市場"][mk] = res
        print(f"{mk}: 合否 {res['合否']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
