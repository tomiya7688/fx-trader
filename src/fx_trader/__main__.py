# {
#   "責務": {"__main__": "python -m fx_trader の入口"}
# }
import sys
from pathlib import Path

from fx_trader.cli import main
from fx_trader.streams import prepare_streams

# 日本語の出力が文字化けせず、画面がなくても起動の失敗が残るようにする
prepare_streams(Path("data/logs/startup.err.log"))
sys.exit(main())
