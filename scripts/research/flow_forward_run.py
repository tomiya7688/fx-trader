# {
#   "責務": {"flow_forward_run": "固定した決まりの前向きの結果を、気配の記録から作り直す"},
#   "補足": ["何度実行しても同じ結果になります。記録のある日だけが増えます。発注はしません"]
# }
import argparse
import datetime as dt
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import forward


# {
#   "責務": {"main": "全部の固定の決まりを評価し、1行1件で書いて、日の束の要約を出す"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のファイルを書き直します"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="固定した決まりを前向きに確かめます")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/flow_frozen.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/forward.jsonl"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    today = dt.date.today()
    rows = []
    for item in tomllib.loads(args.config.read_text(encoding="utf-8"))["frozen"]:
        spec = forward.Frozen(
            **{
                **item,
                "registered": dt.date.fromisoformat(item["registered"]),
                "pairs": tuple(item["pairs"]),
                "latencies_ms": tuple(item["latencies_ms"]),
            }
        )
        found = forward.evaluate(args.db, spec, today)
        rows += found
        upcoming = forward.target_days(spec, today + dt.timedelta(days=40))
        upcoming = [d for d in upcoming if d > today][:3]
        print(f"{spec.name}: records={len(found)} next={[d.isoformat() for d in upcoming]}")
        for late in spec.latencies_ms:
            part = [r for r in found if r["latency_ms"] == late]
            if not part:
                continue
            days = sorted({r["day"] for r in part})
            daily = np.array([np.mean([r["net_bp"] for r in part if r["day"] == d]) for d in days])
            print(
                f"  latency={late}ms days={len(days)} mean={daily.mean():+.2f}bp "
                f"win={(daily > 0).mean() * 100:.0f}%"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
