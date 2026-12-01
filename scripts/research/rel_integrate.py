# ruff: noqa: E501
# {
#   "責務": {"rel_integrate": "既存の流れ(60本)に、関係の測定で出た流れを足した時の、統合の日勝率の変化を測る(integrate と同じ部品を直接呼ぶ)"},
#   "補足": ["使い方: PYTHONPATH=src nice -n 10 python3 scripts/research/rel_integrate.py 基準CSV 追加CSV", "cli.py を経由せず integration.command を呼ぶ"]
# }
import argparse
import sys
from pathlib import Path

from fx_trader.integration import command


# {
#   "責務": {"main": "基準と、基準+追加の両方で統合を走らせて表示する"},
#   "引数": {"argv": "基準CSV、追加CSV"}, "戻り値": {"code": "0"}, "副作用": ["一時CSVを書く", "表示"]
# }
def main(argv) -> int:
    base, extra = Path(argv[0]), Path(argv[1])
    comb = extra.with_name("streams_combined.csv")
    comb.write_text(base.read_text() + "".join(extra.read_text().splitlines(True)[1:]))
    for label, path in (("基準", base), ("基準+追加", comb)):
        print("==", label, flush=True)
        parser = argparse.ArgumentParser()
        command.add_arguments(parser)
        args = parser.parse_args(["--streams", str(path)])
        command.run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
