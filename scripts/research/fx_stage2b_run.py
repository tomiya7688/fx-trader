# {
#   "責務": {"fx_stage2b_run": "調査の後に固定した時間帯の型(B・A)を測り、期間ごとの成績と合否を書く"},
#   "処理": ["config/fx_stage2b.toml の決まりを flows.windows.trades で測る", "足ごとと合計の成績を期間で出す"],
#   "引数": {"--db": "1分足の保存先", "--cache": "控えのフォルダ"},
#   "補足": ["設計: docs/features/fx-stage2-flows.md の「追加の事前固定」"]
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


# {
#   "責務": {"_table": "日と損益から、期間ごとの成績を返す"},
#   "引数": {"day": "日の番号", "net": "損益", "gross": "粗利", "periods": "期間"},
#   "戻り値": {"table": "期間→成績"}
# }
def _table(day, net, gross, periods):
    out = {}
    epoch = dt.date(1970, 1, 1)
    spans = dict(periods)
    spans["confirm+recent"] = (periods["confirm"][0], periods["recent"][1])
    for name, (a, b) in spans.items():
        keep = (day >= (a - epoch).days) & (day < (b - epoch).days)
        row = summary(day[keep], net[keep])
        if keep.any():
            row["gross"] = float(gross[keep].mean())
        out[name] = row
    return out


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/fx_stage2b/summary.json"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config" / "fx_stage2b.toml").read_text(encoding="utf-8"))
    periods = {
        k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for k, (a, b) in config["periods"].items()
    }
    first, last = periods["discovery"][0], periods["recent"][1]
    start_ms = int(dt.datetime.combine(first, dt.time(), dt.UTC).timestamp() * 1000)
    end_ms = int(dt.datetime.combine(last, dt.time(), dt.UTC).timestamp() * 1000)
    days = [
        first + dt.timedelta(days=i)
        for i in range((last - first).days)
        if (first + dt.timedelta(days=i)).weekday() < 5
    ]
    need_t = bonferroni_t(int(config["trials"]))
    quotes = {}
    legs = {}
    for spec in config["rule"]:
        pair = spec["pair"]
        if pair not in quotes:
            quotes[pair] = load_quotes(
                args.db, config["source"], pair, start_ms, end_ms, args.cache
            )
        rule = Rule(
            spec["name"],
            spec["anchor"],
            spec["tz"],
            spec["entry_min"],
            spec["exit_min"],
            spec["side"],
        )
        legs[spec["name"]] = (
            spec["group"],
            trades(quotes[pair], rule, days, fee_bp=float(config["fee_bp"])),
        )
    out = {"need_t": need_t, "rules": {}}

    def verdict(table):
        c, r, both = table["confirm"], table["recent"], table["confirm+recent"]
        return bool(
            c.get("n")
            and r.get("n")
            and c["mean"] > 0
            and r["mean"] > 0
            and both.get("t", 0) >= need_t
        )

    for name, (_, t) in legs.items():
        table = _table(t.day, t.net, t.gross, periods)
        out["rules"][name] = {"periods": table, "passed": verdict(table)}
    for group in sorted({g for g, _ in legs.values()}):
        parts = [t for g, t in legs.values() if g == group]
        day = np.concatenate([t.day for t in parts])
        net = np.concatenate([t.net for t in parts])
        gross = np.concatenate([t.gross for t in parts])
        table = _table(day, net, gross, periods)
        out["rules"][f"{group}_total"] = {"periods": table, "passed": verdict(table)}
    target = ROOT / "results" / "fx_stage2b"
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"補正したt値の基準: {need_t:.2f}")
    for name, item in out["rules"].items():
        cells = []
        for p in ("discovery", "confirm", "recent", "confirm+recent"):
            row = item["periods"][p]
            cells.append(
                f"{p} n={row['n']} 粗{row.get('gross', 0):+.2f} 純{row['mean']:+.2f} t={row['t']:.2f} 日勝{row['day_win']:.0%}"
            )
        print(f"{name}: {'合格' if item['passed'] else '不合格'} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
