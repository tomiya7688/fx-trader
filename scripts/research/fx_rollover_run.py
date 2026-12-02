# {
#   "責務": {"fx_rollover_run": "水曜のスワップの付与の前後の決まりを、円クロスの束で測り、水曜以外の対照と比べる"},
#   "処理": ["config/fx_rollover.toml の決まりを、4組の等分の束の日の損益にする", "期間ごとの成績、対照、合否を書く"],
#   "引数": {"--db": "1分足の保存先", "--cache": "控えのフォルダ"},
#   "補足": ["設計: docs/features/fx-stage2-flows.md の「スワップの付与の時刻」"]
# }
import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows.analyze import bonferroni_t, summary
from fx_trader.flows.prices import load_quotes
from fx_trader.flows.windows import Rule, trades

ROOT = Path(__file__).resolve().parents[2]
_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"_basket": "銘柄ごとの取引を、日ごとの等分の束の損益にする"},
#   "引数": {"parts": "銘柄ごとのTrades"},
#   "戻り値": ["日の番号", "束の損益", "束の粗利"]
# }
def _basket(parts):
    day = np.concatenate([p.day for p in parts])
    net = np.concatenate([p.net for p in parts])
    gross = np.concatenate([p.gross for p in parts])
    unique, place = np.unique(day, return_inverse=True)
    count = np.bincount(place)
    return (
        unique,
        np.bincount(place, weights=net) / count,
        np.bincount(place, weights=gross) / count,
    )


# {
#   "責務": {"_table": "期間ごとの成績を返す"},
#   "引数": {"day": "日", "net": "損益", "gross": "粗利", "periods": "期間"},
#   "戻り値": {"table": "期間→成績"}
# }
def _table(day, net, gross, periods):
    spans = dict(periods)
    spans["confirm+recent"] = (periods["confirm"][0], periods["recent"][1])
    out = {}
    for name, (a, b) in spans.items():
        keep = (day >= (a - _EPOCH).days) & (day < (b - _EPOCH).days)
        row = summary(day[keep], net[keep])
        if keep.any():
            row["gross"] = float(gross[keep].mean())
        out[name] = row
    return out


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/fx_rollover/summary.json"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_rollover.toml").read_text(encoding="utf-8"))
    periods = {
        k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for k, (a, b) in config["periods"].items()
    }
    first, last = periods["discovery"][0], periods["recent"][1]
    start_ms = int(dt.datetime.combine(first, dt.time(), dt.UTC).timestamp() * 1000)
    end_ms = int(dt.datetime.combine(last, dt.time(), dt.UTC).timestamp() * 1000)
    all_days = [first + dt.timedelta(days=i) for i in range((last - first).days)]
    quotes = {
        p: load_quotes(args.db, config["source"], p, start_ms, end_ms, args.cache)
        for p in config["pairs"]
    }
    need_t = bonferroni_t(int(config["trials"]))
    out = {"need_t": need_t, "rules": {}}
    for spec in config["rule"]:
        rule = Rule(
            spec["name"],
            spec["anchor"],
            spec["tz"],
            spec["entry_min"],
            spec["exit_min"],
            spec["side"],
        )
        result = {}
        for label, weekdays in (("wednesday", {spec["weekday"]}), ("control", {0, 1, 3})):
            days = [d for d in all_days if d.weekday() in weekdays]
            parts = [
                trades(quotes[p], rule, days, fee_bp=float(config["fee_bp"]))
                for p in config["pairs"]
            ]
            day, net, gross = _basket(parts)
            result[label] = _table(day, net, gross, periods)
        wed = result["wednesday"]
        passed = bool(
            wed["confirm"].get("n")
            and wed["recent"].get("n")
            and wed["confirm"]["mean"] > 0
            and wed["recent"]["mean"] > 0
            and wed["confirm+recent"].get("t", 0) >= need_t
        )
        out["rules"][spec["name"]] = result | {"passed": passed}
    target = ROOT / "results" / "fx_rollover"
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"補正したt値の基準: {need_t:.2f}")
    for name, item in out["rules"].items():
        for label in ("wednesday", "control"):
            cells = []
            for p in ("discovery", "confirm", "recent", "confirm+recent"):
                row = item[label][p]
                cells.append(
                    f"{p} n={row['n']} 粗{row.get('gross', 0):+.2f} 純{row['mean']:+.2f} t={row['t']:.2f} 日勝{row['day_win']:.0%}"
                )
            print(
                f"{name} {label}: {'合格' if item['passed'] and label == 'wednesday' else ''} | "
                + " | ".join(cells)
            )


if __name__ == "__main__":
    main()
