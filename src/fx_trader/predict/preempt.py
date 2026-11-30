"""共通キュー(別のリポジトリ small_projects の shared-queue)の協調プリエンプト用の小さな複製。

shared-queueの preempt_support.py と同じ動作を、fx_traderの中だけで持つ。
複製した理由: fx_traderのパッケージ・CI・他PCがこのPCにあるsmall_projectsに依存すると、
共通キューが無い環境でimportに失敗するため。環境変数だけを読むので、共通キュー外では無害に動く。
"""

import os
import sys

# プリエンプト完了を表す終了コード(共通キューは失敗扱いにせず待機へ戻す)
EXIT_PREEMPTED = 75
ENV_PREEMPT_FILE = "SHARED_QUEUE_PREEMPT_FILE"
ENV_RESUME = "SHARED_QUEUE_RESUME"


# {
#   "責務": {"should_preempt": "高優先の待機が来て、止まってほしい要求が出ているかを返す"},
#   "処理": ["要求ファイルのパスの環境変数を読み、そのファイルが存在すれば要求ありとする"],
#   "引数": {},
#   "戻り値": ["要求が出ていればTrue。環境変数かファイルが無ければFalse"]
# }
def should_preempt() -> bool:
    path = os.environ.get(ENV_PREEMPT_FILE)
    return bool(path) and os.path.exists(path)


# {
#   "責務": {"is_resume": "プリエンプト後の再実行か(チェックポイントから再開するか)を返す"},
#   "処理": ["SHARED_QUEUE_RESUMEが1かを見る"],
#   "引数": {},
#   "戻り値": ["再開ならTrue。通常起動と共通キュー外はFalse"]
# }
def is_resume() -> bool:
    return os.environ.get(ENV_RESUME) == "1"


# {
#   "責務": {"exit_preempted": "プリエンプト完了として終了コード75でプロセスを終了する"},
#   "処理": ["標準出力と標準エラーを書き出し、終了コード75で終了する"],
#   "引数": {},
#   "戻り値": [],
#   "補足": ["必ず保存してから呼ぶ。SystemExitなので呼出し側のfinallyは動く"]
# }
def exit_preempted() -> None:
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(EXIT_PREEMPTED)
