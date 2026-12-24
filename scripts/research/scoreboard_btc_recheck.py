"""版7(為替の行にBTCの列)の検証記録の数値を、作業フォルダの控えから再現する。

版8(cotの列)は --candidate v11_cot で同じ分解を出す。
判定と今の版は変えない。出力は標準出力のJSONだけで、結果のファイルは作らない。
  python scripts/research/scoreboard_btc_recheck.py --cache <作業フォルダ>

作業フォルダには pred-ens-fx-v3_pooled.npz と pred-ens-fx-v10_btc.npz が必要です。
差の向き: 値幅・範囲の誤差は「基準−候補」（正が良い）、日の損益は「候補−基準」（正が良い）。
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from fx_trader.predict import scoreboard as sb

SUBSET_START = datetime(2021, 7, 1, tzinfo=timezone.utc)
SYMBOLS = ["USD_JPY", "EUR_JPY", "GBP_JPY", "AUD_JPY", "EUR_USD"]
BASE, CANDIDATE = "v3_pooled", "v10_btc"


# {
#   "責務": {"load_variant": "1版の控えの予想を読み、指定の時刻以降の行だけを残す"},
#   "処理": ["控えの予想を読む", "開始時刻以降の行だけを取り出す（開始なしなら全行）"],
#   "引数": {"cache": "作業フォルダ", "variant": "版の名前", "start_ms": "開始時刻(ミリ秒、Noneなら全期間)"},
#   "戻り値": {"predictions": "行を絞った予想"}
# }
def load_variant(cache: Path, variant: str, start_ms):
    found = sb.load_predictions(cache / f"pred-ens-fx-{variant}.npz")
    if start_ms is None:
        return found
    return sb._subset(found, found.ts_ms >= start_ms)


# {
#   "責務": {"measure": "基準と候補の一組を、誤差・損益・円・費用の前後で測る"},
#   "処理": [
#     "各版の要約と日別の指標を出す",
#     "誤差は基準−候補、損益は候補−基準の日別の差で、ブロック区間を出す",
#     "円は元手10万円・為替20倍で出し、費用の前後を分解する"
#   ],
#   "引数": {"base": "基準の予想", "candidate": "候補の予想", "candidate_name": "候補の版の名前"},
#   "戻り値": {"summary": "各版の要約", "interval": "差の平均と区間", "yen": "各版の全期間の円", "cost": "各版の費用の前後と全体の分解"}
# }
def measure(base, candidate, candidate_name: str = CANDIDATE) -> dict:
    daily_base = sb.daily_metrics(base)
    daily_cand = sb.daily_metrics(candidate)
    out = {"summary": {}, "interval": {}, "yen": {}, "cost": {}}
    for name, p, daily in ((BASE, base, daily_base), (candidate_name, candidate, daily_cand)):
        summ = sb.summarize(p)
        out["summary"][name] = {
            k: summ[k] for k in ("size_err", "pinball", "brier", "money_per_day_bp")
        }
        out["yen"][name] = sb.yen_windows(daily, 100000, 20.0)["all"]["total_jpy"]
        dec = sb.decompose(p)
        out["cost"][name] = {k: dec["total"][k] for k in ("gross_bp", "cost_bp", "net_bp")}
        out["cost"][name]["by_symbol"] = {
            SYMBOLS[int(k)]: {"gross_bp": v["gross_bp"], "cost_bp": v["cost_bp"]}
            for k, v in dec["symbol"].items()
        }
    out["interval"]["size_err_base_minus_cand"] = sb._interval(
        daily_base["size_err"] - daily_cand["size_err"]
    )
    out["interval"]["money_cand_minus_base"] = sb._interval(
        daily_cand["money"] - daily_base["money"]
    )
    return out


# {
#   "責務": {"main": "版7か版8の2つの期間の数値を再現してJSONで標準出力へ書く"},
#   "処理": ["全期間と2021-07以降で、基準と候補の控えを読んで測る"],
#   "引数": {"--cache": "作業フォルダ", "--candidate": "候補の版の名前"},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--candidate", default=CANDIDATE)
    args = parser.parse_args()
    start_ms = int(SUBSET_START.timestamp() * 1000)
    result = {}
    for label, start in (("full", None), ("from_2021_07", start_ms)):
        base = load_variant(args.cache, BASE, start)
        cand = load_variant(args.cache, args.candidate, start)
        result[label] = measure(base, cand, args.candidate)
    print(json.dumps(result, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
