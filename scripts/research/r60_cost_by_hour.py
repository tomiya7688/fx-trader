"""R60の測定: キャリーの建て替えの費用が時刻でどう変わるかと、年の回数を数える(損益の向きは見ない)。"""

import argparse
import datetime as dt
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

root = Path.cwd()
sys.path.insert(0, str(root / "scripts/research"))
import r30_one_account as r30  # noqa: E402

from fx_trader.costs import load_fx_cost_model  # noqa: E402

DEFAULT_CARRY_CSV = "results/fx_em_carry/daily.csv"
DEFAULT_OUT = "results/costs/r60_cost_by_hour.json"


# {
#   "責務": {"parse_args": "コマンドラインの入力CSVと出力先を受け取る"},
#   "処理": "位置引数 carry_csv(既定 results/fx_em_carry/daily.csv) と --out(既定 results/costs/r60_cost_by_hour.json) を読む",
#   "引数": {"argv": "コマンドライン引数の列(None のとき sys.argv を使う)"},
#   "戻り値": {"args": "carry_csv と out を持つ名前空間"}
# }
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="R60: キャリーの建て替え費用を時刻別に測る")
    parser.add_argument("carry_csv", nargs="?", default=DEFAULT_CARRY_CSV, help="キャリーの日次CSV")
    parser.add_argument("--out", default=DEFAULT_OUT, help="出力JSONのパス")
    return parser.parse_args(argv)


# {
#   "責務": {"main": "R60の費用測定を実行し、結果のJSONを書き出す"},
#   "処理": [
#     "設定とキャリーCSVを読み、保有の再現と年あたりの建て替え回数を求める",
#     "UTCの0時から23時までの時刻ごとに、中央値とp75の費用(bp・円)を求める",
#     "結果をJSONにしてout のパスへ書く"
#   ],
#   "引数": {"argv": "コマンドライン引数の列(None のとき sys.argv を使う)"},
#   "戻り値": {"exit_code": "正常終了は0"},
#   "副作用": "out のパスへJSONファイルを書き、親フォルダがなければ作る。標準出力へ結果を書く"
# }
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    carry_csv = Path(args.carry_csv)
    cfg = tomllib.loads((root / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    c = cfg["carry"]
    d = pd.read_csv(carry_csv)
    d = d[d["day"] < "2026-08-29"]
    name = c["symbol"].split("_")[0]
    _, held = r30.smt.recover_held(
        d[f"{name}:always"].to_numpy(),
        d[f"{name}:filtered"].to_numpy(),
        c["old_roundtrip_bp"] / 2 / 1e4,
    )
    held = np.asarray(held, dtype=float)
    switches = np.abs(np.diff(np.concatenate([[0.0], held]))).sum()
    years = (
        dt.date.fromisoformat(d["day"].iloc[-1]) - dt.date.fromisoformat(d["day"].iloc[0])
    ).days / 365.25
    roundtrips = switches / 2 / years

    model = load_fx_cost_model(slip_roundtrip_bp=0.0)
    days = [dt.datetime(2024, 1, 1, tzinfo=dt.UTC) + dt.timedelta(days=i) for i in range(0, 364, 7)]
    rows = []
    for hour in range(24):
        ts = np.array([int(x.replace(hour=hour).timestamp() * 1000) for x in days])
        row = {"utc_hour": hour}
        for q in ("median", "p75"):
            t = model.table([c["symbol"]] * len(ts), ts, 0, 100000, venue="gmo_fx", quantile=q)
            vals = t["total_bp"].to_numpy()
            row[f"{q}_bp"] = round(float(np.median(vals)), 3)
            row[f"{q}_spread_over_weeks_bp"] = round(float(vals.max() - vals.min()), 3)
            # 元手10万円・1倍の建て替え1往復あたりの円と、年の回数を掛けた円
            row[f"{q}_year_yen"] = round(row[f"{q}_bp"] * 1e-4 * 100000 * roundtrips)
        rows.append(row)

    text = json.dumps(
        {
            "input_sha256": hashlib.sha256(carry_csv.read_bytes()).hexdigest(),
            "first_day": d["day"].iloc[0],
            "last_day": d["day"].iloc[-1],
            "roundtrips_per_year": round(float(roundtrips), 2),
            "execution_hour_utc": c["execution_hour_utc"],
            "hours": rows,
        },
        ensure_ascii=False,
        indent=1,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
