# {
#   "責務": {"streams": "起動の方法に関係なく、出力を日本語で残せるようにする"}
# }
import sys
from pathlib import Path


# {
#   "責務": {"prepare_streams": "標準出力と標準エラーを使える状態にする"},
#   "処理": [
#     "出力先がない場合(画面のないpythonw)はログファイルに向ける",
#     "ある場合はUTF-8にする"
#   ],
#   "引数": {"log_path": "出力先がない場合に追記するファイル"},
#   "戻り値": [],
#   "副作用": {"sys": "stdoutとstderrを設定する", "ファイル": "必要な場合だけ作る"}
# }
def prepare_streams(log_path: Path) -> None:
    if sys.stdout is None or sys.stderr is None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # プロセスの終了まで開いたままにする。行ごとに書き出す
        stream = log_path.open("a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
