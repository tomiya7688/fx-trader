# 積立てて売る方式の「始めた時期の偶然」を、暗号資産の保存データで測る(版1の開始日チェック)。
# 売る版(月次・目標10%・損切り−30%)を、毎月1日を開始日にして、窓ごとに
# 「積立てのみ・monthly」と「一括で持つ」と比べる。事前登録は config/accumulate_starts.toml。
# 版の規則・銘柄・費用は config/accumulate.toml の版2をそのまま使う（build_markets の暗号資産の部分）。
# 入力: --data で指定したデータの框の fx_trader.sqlite3（読み取り専用）、external.sqlite3（DEXJPUS。読み取り専用）、
#       yahoo_aux.sqlite3（yahoo_1d。読み取り専用）、config/accumulate.toml、
#       config/accumulate_starts.toml、config/gmo_symbols.toml、config/spread_profile_gmo_fx.toml
# 出力: results/accumulate/starts_v2.json（開始日ごとの差、勝ち割合、中央値、最悪値、合否）
# 使い方: python scripts/research/accumulate_starts_run.py --data <データの框> [--out 出力先]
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
from fx_trader.predict.accumulate_sell import (  # noqa: E402
    contribution_days,
    simulate_symbol,
)

STARTS_CONFIG = REPO / "config" / "accumulate_starts.toml"
OUT = REPO / "results" / "accumulate" / "starts_v2.json"
_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"start_days": "毎月1日（step_months ごと）の開始日の日の番号を、first から last まで並べる"},
#   "処理": ["first の年月から last の年月まで step_months ずつ進め、1日の日の番号を集める"],
#   "引数": {"first": "最初の開始日（YYYY-MM-DD、1日）", "last": "最後の開始日（YYYY-MM-DD、1日）", "step_months": "何か月ごとか（1 なら毎月）"},
#   "戻り値": {"days": "開始日の日の番号（昇順）"}
# }
def start_days(first: str, last: str, step_months: int) -> np.ndarray:
    f = dt.date.fromisoformat(first)
    la = dt.date.fromisoformat(last)
    out: list[int] = []
    y, m = f.year, f.month
    while (y, m) <= (la.year, la.month):
        out.append((dt.date(y, m, 1) - _EPOCH).days)
        m += step_months
        while m > 12:
            m -= 12
            y += 1
    return np.asarray(out, dtype=np.int64)


# {
#   "責務": {"window_end": "窓の終わり（その日を含まない）を、開始日＋窓の長さと end の小さい方にする"},
#   "処理": ["窓の長さが無い（None）なら end を返す", "そうでなければ 開始日＋窓の長さ と end の小さい方を返す"],
#   "引数": {"start": "開始日の日の番号", "window_days": "窓の長さ（日）。末尾までなら None", "end": "読む最後の日の次の日の番号"},
#   "戻り値": {"e": "窓の終わりの日の番号（その日を含まない）"}
# }
def window_end(start: int, window_days: int | None, end: int) -> int:
    if window_days is None:
        return end
    return min(start + window_days, end)


# {
#   "責務": {"window_net": "1つの窓で、窓の開始日に保存データが有る銘柄だけを使い、版を模擬して費用の後の円を足し合わせる"},
#   "処理": [
#     "窓の開始日より前から有る銘柄を使う（開始日より後に始まる銘柄は使わない）",
#     "窓の中の日（開始日以上、窓の終わり未満）だけを、その銘柄の日足として取る",
#     "元手を使う銘柄の数で等分し、積立ての頻度（freq）があれば積立ての日に等分して入金、無ければ窓の最初の日に全額を入金する",
#     "目標と損切りを使って模擬し、銘柄ごとの（最終の値 − 入金の合計）を足す"
#   ],
#   "引数": {
#     "series": "build_markets の暗号資産の銘柄ごとの日足（days, opens, closes, cost, unit）",
#     "start": "窓の開始日の日の番号", "end": "窓の終わり（含まない）の日の番号",
#     "freq": "積立ての頻度（weekly/monthly）、一括は None", "target": "利益の目標（割合）、無しは None",
#     "stop": "損切りの水準（割合）、無しは None", "capital": "元手（円）"
#   },
#   "戻り値": {"net": "費用の後の円の合計", "n": "使った銘柄の数"},
#   "エラー": ["窓に使える銘柄が無い時は ValueError"]
# }
def window_net(
    series: dict,
    start: int,
    end: int,
    *,
    freq: str | None,
    target: float | None,
    stop: float | None,
    capital: float,
) -> tuple[float, int]:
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
    for sym, (s, mask) in usable.items():
        days = s["days"][mask]
        opens = s["opens"][mask]
        closes = s["closes"][mask]
        # 日ごとの最小数量（株の分割で変わる日本株）があれば、窓の中の日だけ切り出す。無ければ固定の値
        unit = s["unit_by_day"][mask] if "unit_by_day" in s else s["unit"]
        if freq is None:
            cidx = np.array([0], dtype=np.int64)
            amount = slot
        else:
            cidx = contribution_days(days, freq)
            amount = slot / len(cidx)
        run = simulate_symbol(
            days,
            opens,
            closes,
            slot=slot,
            cost=s["cost"],
            unit=unit,
            contrib_idx=cidx,
            amount=amount,
            target=target,
            stop=stop,
        )
        net += run.final_value - run.invested
    return float(net), len(usable)


# {
#   "責務": {"judge_pair": "1つの比べる相手について、窓ごとの差から勝ち割合・中央値・最悪値と合否を出す"},
#   "処理": [
#     "差が 0 より大きい件数を数え、件数で割って勝ち割合にする",
#     "差の中央値と最悪値（最小）を取る",
#     "勝ち割合が win_min 以上で、中央値が median_min より大きい時だけ合格にする"
#   ],
#   "引数": {"diffs": "窓ごとの差（売る版 − 相手、費用の後の円）", "win_min": "勝ち割合の下限（0.70）", "median_min": "中央値の下限（0）"},
#   "戻り値": {"判定": "勝ち割合・中央値・最悪値・合格（bool）"}
# }
def judge_pair(diffs: np.ndarray, win_min: float, median_min: float) -> dict:
    d = np.asarray(diffs, dtype=float)
    share = float(np.sum(d > 0) / len(d))
    med = float(np.median(d))
    return {
        "勝ち割合": share,
        "中央値": med,
        "最悪値": float(np.min(d)),
        "件数": int(len(d)),
        "合格": bool(share >= win_min and med > median_min),
    }


# {
#   "責務": {"load_starts_config": "事前登録の開始日チェックの設定（config/accumulate_starts.toml）を読む"},
#   "処理": ["TOML を読み、固定の版・開始日・窓・比べる相手・合否の設定を返す"],
#   "引数": {},
#   "戻り値": {"cfg": "設定の辞書"}
# }
def load_starts_config() -> dict:
    return tomllib.loads(STARTS_CONFIG.read_text(encoding="utf-8"))


# {
#   "責務": {"main": "事前登録の設定で開始日ごとに窓を測り、判定と結果のJSONを書く"},
#   "処理": [
#     "暗号資産の日足を、版1の設定（build_markets）から作る（end より前だけ）",
#     "毎月1日の開始日ごとに、方式Aの365日の窓と方式Bの末尾までの窓で、売る版と2つの相手を模擬する",
#     "相手ごとに差を取り、判定（勝ち割合・中央値・最悪値・合否）を付ける。合否は方式Aだけで決める",
#     "開始日ごとの値と判定をJSONにする"
#   ],
#   "引数": {"argv": "コマンドライン引数（--data データの框、--out 出力先）"},
#   "戻り値": {"code": "0 は正常終了"},
#   "エラー": ["設定の end と版1の end が違う時は ValueError"]
# }
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="fx_trader.sqlite3 などの框")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    cfg = load_config()
    sc = load_starts_config()
    if sc["end"] != cfg["acc"]["end"]:
        raise ValueError("accumulate_starts.toml の end が accumulate.toml の end と違います")
    to_end = (dt.date.fromisoformat(sc["end"]) - _EPOCH).days
    series = build_markets(cfg, args.data)["crypto"]["series"]
    fx = sc["fixed_version"]
    capital = float(sc["capital_jpy"])
    st = sc["starts"]
    starts = start_days(st["first"], _last_start(to_end, st["window_days"]), st["step_months"])
    names = sc["compare"]["names"]
    rows = []
    for s in starts:
        row: dict = {"開始日": str(_EPOCH + dt.timedelta(days=int(s)))}
        for scheme, wd in (("A", st["window_days"]), ("B", None)):
            e = window_end(int(s), wd, to_end)
            sell, n = window_net(
                series,
                int(s),
                e,
                freq=fx["freq"],
                target=fx["target"],
                stop=fx["stop"],
                capital=capital,
            )
            cmp_vals = {
                names[0]: window_net(
                    series, int(s), e, freq=fx["freq"], target=None, stop=None, capital=capital
                )[0],
                names[1]: window_net(
                    series, int(s), e, freq=None, target=None, stop=None, capital=capital
                )[0],
            }
            row[scheme] = {"売る版": sell, "使った銘柄": n, **cmp_vals}
        rows.append(row)
    judge = {}
    j = sc["judge"]
    for scheme in ("A", "B"):
        judge[scheme] = {}
        for name in names:
            diffs = np.array([r[scheme]["売る版"] - r[scheme][name] for r in rows])
            judge[scheme][name] = judge_pair(diffs, j["win_share_min"], j["median_diff_min"])
    passed = all(judge["A"][name]["合格"] for name in names)
    report = {
        "version": sc["version"],
        "registered": sc["registered"],
        "end": sc["end"],
        "固定の版": {"頻度": fx["freq"], "目標": fx["target"], "損切り": fx["stop"]},
        "元手（円）": capital,
        "開始日の件数": len(rows),
        "方式": {
            "A": f"開始日から{st['window_days']}日の窓（end で切る）",
            "B": "開始日から末尾まで",
        },
        "判定": judge,
        "合否（方式Aで判定）": passed,
        "開始日ごと": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    print(f"開始日{len(rows)}件 合否{passed}")
    print(f"wrote {args.out}")
    return 0


# {
#   "責務": {"_last_start": "窓の長さを全部収められる最後の開始日（1日）を、日の番号で返す"},
#   "処理": ["窓の終わりが end を超えない最後の月初めを求める（窓の長さが無ければ end より前の最後の月初め）"],
#   "引数": {"end": "読む最後の日の次の日の番号", "window_days": "窓の長さ（日）"},
#   "戻り値": {"last": "最後の開始日（YYYY-MM-DD）"}
# }
def _last_start(end: int, window_days: int) -> str:
    # 開始日 + 窓の長さ <= end を満たす最大の開始日は、(end − 窓の長さ) を含む月の1日
    cut = _EPOCH + dt.timedelta(days=end - window_days)
    return dt.date(cut.year, cut.month, 1).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
