# ruff: noqa: E501, E741
# 見つけた流れを既存の流れ(streams_cr_fx.csv)に足した時の、統合の日勝率の変化と、日損益の相関を出す
# 使い方: python3 scripts/research/edge_integrate.py EDGE_DIR BASE_CSV CONFIG_TOML
#   EDGE_DIR に edge_streams_all.csv がある前提。結果は EDGE_DIR/integrate_report.json と標準出力
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fx_trader.integration.streams import build_book, load_streams  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


# {"責務": {"merge_csv": "複数の流れのCSVを、名前の重複を避けて1つにまとめる"}, "引数": {"paths": "CSVの一覧", "keep": "残す流れの名前の判定(Noneなら全部)", "out": "出力先"}, "副作用": {"ファイル": "outを書く"}}
def merge_csv(paths, keep, out):
    with Path(out).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "group", "day", "pnl_bp", "trades"])
        for i, p in enumerate(paths):
            with Path(p).open(newline="", encoding="utf-8") as g:
                for r in csv.DictReader(g):
                    if i == 0 or keep is None or keep(r["stream"]):
                        w.writerow([r["stream"], r["group"], r["day"], r["pnl_bp"], r["trades"]])


# {"責務": {"integrate": "統合コマンドを実行して、統合・等配分の日勝率などをJSONで受け取る"}, "引数": {"csv": "流れのCSV", "config": "設定のtoml"}, "戻り値": {"res": "JSONの辞書"}}
def integrate(csv_path, config):
    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "fx_trader",
        "--config",
        str(config),
        "integrate",
        "--streams",
        str(csv_path),
        "--json",
    ]
    r = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-500:])
    return json.loads(r.stdout)


# {"責務": {"main": "基準・追加の組ごとに統合を測り、日損益の相関の表を出す"}}
def main():
    edge, base, config = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    allp = edge / "edge_streams_all.csv"
    sets = {
        "基準(既存20本)": None,
        "基準+歩進(未来を使わない)全家族": lambda s: s.endswith(":wf"),
        "基準+歩進のうち有望(t>2)": "sel",
        "基準+全期間当てはめ(全家族。後知恵あり)": lambda s: s.endswith(":full"),
        "基準+開発で選んだ(全家族)": lambda s: s.endswith(":dev"),
    }
    out = {}
    for name, keep in sets.items():
        csvp = edge / "merged.csv"
        if keep is None:
            csvp = base
        elif keep == "sel":
            merge_csv([base, edge / "edge_streams_sel.csv"], None, csvp)
        else:
            merge_csv([base, allp], keep, csvp)
        res = integrate(csvp, config)
        out[name] = dict(integrated=res["integrated"], equal_weight=res["equal_weight"])
        i = res["integrated"]
        e = res["equal_weight"]
        print(
            f"{name}: 統合 稼働{i['days']}日 日勝率{i['win_rate'] * 100:.1f}%(下限{i['win_low'] * 100:.1f}) 日シャープ{i['sharpe']:.3f} 最悪{i['worst_bp']:.0f}bp 見送り{i['abstain_days']}"
            f" | 等配分 日勝率{e['win_rate'] * 100:.1f}% シャープ{e['sharpe']:.3f}",
            flush=True,
        )
    # 日損益の相関: 新しい流れ(歩進)と、基準の群(cr60m等)の等配分
    streams = load_streams(allp) + [s for s in load_streams(base)]
    book = build_book(streams)
    names = list(book.names)
    groups = {}
    for j, n in enumerate(names):
        g = "基準:" + n.split(":")[0] if not n.startswith("edge:") else n
        groups.setdefault(g, []).append(j)
    cols, labels = [], []
    for g, js in groups.items():
        if g.startswith("edge:") and not g.endswith(":wf"):
            continue
        a = book.active[:, js]
        pn = np.where(a.any(1), book.pnl[:, js].sum(1) / np.maximum(a.sum(1), 1), np.nan)
        cols.append(pn)
        labels.append(g)
    M = np.stack(cols, 1)
    C = np.full((len(labels), len(labels)), np.nan)
    for a in range(len(labels)):
        for b in range(len(labels)):
            ok = np.isfinite(M[:, a]) & np.isfinite(M[:, b])
            if ok.sum() > 100:
                C[a, b] = np.corrcoef(M[ok, a], M[ok, b])[0, 1]
    out["corr_labels"] = labels
    out["corr"] = np.round(C, 3).tolist()
    print("相関(日損益。稼働日の重なりのみ)")
    print("\t".join([""] + [lab[:14] for lab in labels]))
    for a, lab in enumerate(labels):
        print(lab[:14] + "\t" + "\t".join("-" if np.isnan(x) else f"{x:.2f}" for x in C[a]))
    (edge / "integrate_report.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
