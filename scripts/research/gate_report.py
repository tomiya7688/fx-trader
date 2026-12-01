# {
#   "責務": {"gate_report": "results/gated/gate_result_*.json から、設計書に貼る表(Markdown)を出す"},
#   "補足": ["使い方: python scripts/research/gate_report.py results/gated/gate_result_main.json"]
# }
import json
import sys


# {
#   "責務": {"pct": "割合を%の文字列にする"}, "引数": {"x": "割合かNone"}, "戻り値": {"s": "文字列"}
# }
def pct(x):
    return "-" if x is None else f"{x * 100:.1f}%"


# {
#   "責務": {"main": "要約・placebo・統合・取引単位・流れ別の上位を出す"},
#   "引数": {"path": "JSONのパス"}
# }
def main(path):
    import gzip

    d = json.load((gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8"))
    s = d["summary"]
    print("## 要約", d["tag"])
    for k, v in s.items():
        print(f"- {k}: {v:.4g}" if isinstance(v, float) else f"- {k}: {v}")
    print("\n## placebo")
    for k, v in d["placebo"].items():
        print(f"- {k}: " + ", ".join(f"{a}={b:.3f}" for a, b in v.items()))
    for vn, ms in d.get("integration", {}).items():
        if vn == "d0":
            continue
        for m, r in ms.items():
            print(
                f"| {vn} | {m} | {r['active_days']}/{r['eval_days']} | {pct(r['win_active'])} | {pct(r['win_all'])} | "
                f"{r['sharpe_all']:.3f} | {r['worst_bp']:.0f} | {pct(r.get('win_all_90'))} | {pct(r.get('win_all_180'))} | {pct(r.get('win_all_365'))} |"
            )
    for k, v in d.get("trades", {}).items():
        print(k, json.dumps(v, ensure_ascii=False))
    for k, v in d.get("portfolio", {}).items():
        print("portfolio", k, v["off"], v["on"], v["z_skill"])
    rows = sorted(d["streams"], key=lambda r: -r["z_skill"])[:12]
    print("\n| 流れ | 上積みbp | 技量bp | z | 補正p | 前半技量 | 後半技量 |")
    for r in rows:
        print(
            f"| {r['name']} | {r['uplift']:+.2f} | {r['skill']:+.2f} | {r['z_skill']:.2f} | {r['p_adj']:.3f} | {r['first_skill']:+.2f} | {r['second_skill']:+.2f} |"
        )


if __name__ == "__main__":
    main(sys.argv[1])
