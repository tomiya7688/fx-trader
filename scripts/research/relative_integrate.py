# ruff: noqa: E501
# {
#   "責務": {"relative_integrate": "既存の流れのCSVに、相対値の流れのCSVを足した組み合わせごとに、fx_trader の integrate を回し、統合と等配分の日勝率・日シャープ・直近の窓を表にする"},
#   "補足": ["使い方: relative_integrate.py 設定.toml 既存の流れ.csv 追加の流れ.csv[,追加2.csv...] ... (追加は組み合わせごとに1引数。名前=ファイル,ファイル の形)", "合成したCSVは、追加と同じ場所に merged_名前.csv として書く"]
# }
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


# {
#   "責務": {"run_integrate": "1つのCSVで integrate を回し、主な行を辞書にする"},
#   "引数": {"cfg": "設定", "csv": "流れのCSV"}, "戻り値": {"m": "辞書: integ, equal, r90, r180, r365 の行の文字列"}
# }
def run_integrate(cfg: Path, csv: Path) -> dict:
    out = subprocess.run(
        [str(REPO / ".venv/bin/python"), "-m", "fx_trader", "--config", str(cfg), "integrate", "--streams", str(csv)],
        capture_output=True, text=True, cwd=REPO, env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"}, check=False,
    ).stdout  # fmt: skip
    m = {}
    for line in out.splitlines():
        for key, tag in (
            ("integ", "[統合・全期間]"),
            ("equal", "[等配分]"),
            ("r90", "[統合・直近90日]"),
            ("r180", "[統合・直近180日]"),
            ("r365", "[統合・直近365日]"),
            ("ext", "[統合・追加の指標]"),
        ):
            if tag in line and key not in m:
                m[key] = line.strip()
    return m


# {
#   "責務": {"parse_row": "integrateの行から、稼働日・日勝率・平均・日シャープを取り出す"},
#   "引数": {"line": "行"}, "戻り値": {"d": "辞書"}
# }
def parse_row(line: str) -> dict:
    r = re.search(
        r"稼働(\d+)日 日勝率([\d.]+)%\(95%区間(\d+)〜(\d+)%\) 平均([+-][\d.]+)bp/日 日シャープ([+-][\d.]+)",
        line,
    )
    return (
        {
            "days": int(r[1]),
            "win": float(r[2]),
            "lo": int(r[3]),
            "mean": float(r[5]),
            "sharpe": float(r[6]),
        }
        if r
        else {}
    )


if __name__ == "__main__":
    cfg, base = Path(sys.argv[1]), Path(sys.argv[2])
    combos = {"base": base}
    for a in sys.argv[3:]:
        name, files = a.split("=")
        merged = base.parent / f"merged_{name}.csv"
        lines = base.read_text().splitlines()
        for f in files.split(","):
            lines += Path(f).read_text().splitlines()[1:]
        merged.write_text("\n".join(lines) + "\n")
        combos[name] = merged
    print(
        "名前 | 統合 稼働 勝率(下限) 平均 シャープ | 等配分 勝率 シャープ | 直近90 勝率 | 直近180 勝率 | 直近365 勝率"
    )
    for name, csv in combos.items():
        m = run_integrate(cfg, csv)
        g, e = parse_row(m.get("integ", "")), parse_row(m.get("equal", ""))
        r = [parse_row(m.get(k, "")) for k in ("r90", "r180", "r365")]
        print(
            f"{name} | {g.get('days')} {g.get('win')}% ({g.get('lo')}) {g.get('mean')} {g.get('sharpe')} | {e.get('win')}% {e.get('sharpe')} | "
            + " | ".join(f"{x.get('win')}% ({x.get('days')}日)" for x in r),
            flush=True,
        )
