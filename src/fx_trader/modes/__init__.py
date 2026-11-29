# {
#   "責務": {
#     "modes": "運用モード(評価、実践、緊急停止)の停止、昇格、自動の再開、状態の保存をまとめる"
#   },
#   "補足": [
#     "config: 設定(ModesConfig)と、停止の理由ごとの再開の条件",
#     "state: モード変更の記録(ModeChange)から状態を復元する(ModeState、restore)",
#     "rules: 停止ルールG1からG8、S1からS3の判定",
#     "promotion: 昇格と再開の条件の判定(Candidate、evaluate_candidate)",
#     "emergency: 緊急停止の検知(価格の停止、注文の失敗の連続)",
#     "manager: 状態の変更と保存、日の区切りの判定(ModeManager)",
#     "review: 見直しが必要な時の調査用の資料",
#     "実際の業者への注文は送りません。ModeManager.may_enter が、注文を建てる前の許可を返します"
#   ]
# }
