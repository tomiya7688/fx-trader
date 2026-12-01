# ruff: noqa: E501
# 遅れに強い先行遅行の流れを、既存の流れ(60本)に足した時の、統合の日勝率の変化を測る
# 比較は、サンプルした取引日だけに絞った同じ日の上で行う(既存の流れも同じ日だけ使う)。基準 = 既存だけ、追加 = 既存+新しい流れ
# 使い方: python slow_integrate.py 基準のCSV 新しい流れのCSV(カンマ区切り) 取引日の番号(カンマ区切り)
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_integrate import integrate  # noqa: E402


# {
#   "責務": {"filtered_merge": "基準のCSVを指定の取引日だけに絞り、新しい流れのCSVを足して1つのCSVにする"},
#   "引数": {"base": "基準のCSV", "extra": "足す流れのCSVの一覧", "days": "使う取引日の集合", "out": "出力先"},
#   "副作用": "CSVを書く"
# }
def filtered_merge(base, extra, days, out):
    with Path(out).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "group", "day", "pnl_bp", "trades"])
        for src in [base, *extra]:
            with Path(src).open(newline="", encoding="utf-8") as g:
                for r in csv.DictReader(g):
                    if int(r["day"]) in days:
                        w.writerow([r["stream"], r["group"], r["day"], r["pnl_bp"], r["trades"]])


# {
#   "責務": {"wr": "統合の結果から日勝率と下限の文字列を作る(勝率が無い=評価モードで全日見送りの時は「なし」)"},
#   "引数": {"x": "統合の結果の辞書"},
#   "戻り値": "文字列"
# }
def wr(x):
    return (
        "なし"
        if x.get("win_rate") is None
        else f"{x['win_rate'] * 100:.1f}%(下限{x['win_low'] * 100:.1f}%)"
    )


# {
#   "責務": {"f1": "辞書の値を書式で文字列にする(Noneは「なし」)"},
#   "引数": {"x": "辞書", "k": "キー", "fm": "書式"},
#   "戻り値": "文字列"
# }
def f1(x, k, fm):
    return "なし" if x.get(k) is None else format(x[k], fm)


if __name__ == "__main__":
    base, extra, days = (
        sys.argv[1],
        [x for x in sys.argv[2].split(",") if x],
        {int(x) for x in sys.argv[3].split(",")},
    )
    cfg = ROOT / "config/default.toml"
    out = {}
    for lab, ex in (("基準(既存60本)", []), ("既存+新", extra)):
        p = f"/tmp/slow_int_{len(ex)}.csv"
        filtered_merge(base, ex, days, p)
        r = integrate(p, cfg)
        out[lab] = dict(integrated=r["integrated"], equal_weight=r["equal_weight"])
        i, e = r["integrated"], r["equal_weight"]
        print(
            f"{lab}: 統合 日数{i['days']} 日勝率{wr(i)} 平均{f1(i, 'mean_bp', '.1f')}bp 日シャープ{f1(i, 'sharpe', '.3f')} 最悪{f1(i, 'worst_bp', '.0f')}bp | 等配分 日数{e['days']} 日勝率{wr(e)} 平均{f1(e, 'mean_bp', '.1f')}bp 日シャープ{f1(e, 'sharpe', '.3f')} 最悪{f1(e, 'worst_bp', '.0f')}bp"
        )
    json.dump(out, open("/tmp/slow_integrate.json", "w"), ensure_ascii=False)
