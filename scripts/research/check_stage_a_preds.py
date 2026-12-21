"""段階Aのコンパクト保存のサイズ確認: 総バイト数と、組ごとの行数を印字する。

使い方: python scripts/research/check_stage_a_preds.py [保存先フォルダ]
既定は F:/fx_trader/data/stage_a_preds。ファイルは読むだけで、書かない。
"""

import json
import sys

from fx_trader.predict.accuracy_stage_a_store import compact_report

DEFAULT_PRED_DIR = "F:/fx_trader/data/stage_a_preds"


# {
#   "責務": {"main": "保存先のコンパクト保存を数えて、総バイト数と組ごとの行数を印字する"},
#   "処理": ["引数か既定のフォルダを compact_report で数える", "総バイト数・組数・行数の合計・組ごとの行数をJSONで印字"],
#   "引数": [],
#   "戻り値": {"code": "終了コード0"}
# }
def main() -> int:
    rep = compact_report(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PRED_DIR)
    print(
        json.dumps(
            {
                "total_bytes": rep["total_bytes"],
                "n_cells": len(rep["rows"]),
                "total_rows": sum(rep["rows"].values()),
                "rows_per_cell": rep["rows"],
            },
            ensure_ascii=False,
            indent=1,
        )  # fmt: skip
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
