# ruff: noqa: E501
# {
#   "責務": {"rel_integrate": "既存の流れ(60本)に、関係の測定で出た流れを足した時の、統合の日勝率の変化を測る(integrate を別プロセスで呼ぶ)"},
#   "補足": ["使い方: python3 scripts/research/rel_integrate.py 基準CSV 追加CSV", "統合の呼び出しは edge_integrate.py と同じ(.venv の python、config/default.toml)"]
# }
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"integrate": "流れのCSVを統合して、結果のJSONを返す"},
#   "引数": {"csv_path": "流れのCSV"}, "戻り値": {"out": "integrate --json の結果"}, "エラー": {"RuntimeError": "統合が失敗した時"}
# }
def integrate(csv_path):
    cmd = [
        str(ROOT / ".venv/bin/python"),
        "-m",
        "fx_trader",
        "--config",
        str(ROOT / "config/default.toml"),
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


# {
#   "責務": {"main": "基準と、基準+追加の両方で統合を走らせて、日勝率などを並べる"},
#   "引数": {"argv": "基準CSV、追加CSV"}, "戻り値": {"code": "0"}, "副作用": ["結合CSVを書く", "表示"]
# }
def main(argv) -> int:
    base, extra = Path(argv[0]), Path(argv[1])
    comb = extra.with_name("streams_combined.csv")
    comb.write_text(base.read_text() + "".join(extra.read_text().splitlines(True)[1:]))
    for label, path in (("基準", base), ("基準+追加", comb)):
        o = integrate(path)
        for key in ("equal_weight", "integrated"):
            m = o[key]
            print(
                f"{label} {key}: days={m['days']} win={m['win_rate'] * 100:.1f}% low={m['win_low'] * 100:.1f}% mean={m['mean_bp']:+.1f} sharpe={m['sharpe']:+.3f} worst={m['worst_bp']:.0f}"
            )
        g = o["integrated"].get("guard")
        if g:
            print(f"{label} guard: {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
