# ruff: noqa: E501
# {
#   "責務": {"relative_print": "relative_report.py のJSONを、設計書に貼れる表(Markdownの行)にして出す"},
#   "補足": ["使い方: relative_print.py JSON 先読み(1h|4h|1d) モデル名[,モデル名...]"]
# }
import json
import sys


# {
#   "責務": {"f": "数値か空を文字にする"}, "引数": {"v": "値", "p": "小数の桁", "pct": "百分率にするか"}, "戻り値": {"s": "文字"}
# }
def f(v, p=2, pct=False):
    if v is None:
        return "-"
    return f"{v * 100:.{p}f}%" if pct else f"{v:+.{p}f}" if p == 2 and not pct else f"{v:.{p}f}"


if __name__ == "__main__":
    r = json.load(open(sys.argv[1]))
    hn = sys.argv[2]
    for name in sys.argv[3].split(","):
        a = r[hn]["agg"][name]
        for cv in ("1.0", "0.2", "0.05"):
            c = a["cov"].get(cv)
            if not c:
                continue
            s = c["stream"]
            g = lambda k, key: (s.get(k) or {}).get(key)  # noqa: E731
            print(
                f"| {hn} | {name} | {cv} | {a['acc'] * 100:.2f}% | {a['brier_skill']:+.4f} | {a['ece']:.3f} | {a['slope']:.2f} | {c['n']} | {c['acc'] * 100:.1f}% | {c['gross_bp']:+.2f} | {c['net_bp']:+.2f} | "
                f"{f(g('all', 'win_rate'), 1, True)} | {f(g('all', 'sharpe'), 3)} | {f(g('first', 'win_rate'), 1, True)}/{f(g('second', 'win_rate'), 1, True)} | {f(g('r90', 'win_rate'), 1, True)}/{f(g('r180', 'win_rate'), 1, True)}/{f(g('r365', 'win_rate'), 1, True)} | {s['p_bonf']:.2g} |"
            )
