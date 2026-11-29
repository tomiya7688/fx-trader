# {
#   "責務": {
#     "runtime": "価格の到着から予測、注文、決済、記録、モード判定、画面の公開までを通す運転"
#   },
#   "補足": [
#     "types: 対象(Target)、差し替える部品(Providers)、設定(RuntimeConfig)",
#     "accounts: 仮想口座の設定(AccountSpec、load_accounts_config)と、外部の戦略の差し込み口",
#     "(ExternalStrategy、StrategyView)",
#     "convert: 口座の型を記録の型にする変換と、注文の記録先(LedgerOrderJournal)",
#     "entry: 予測から、建てるかどうかと注文の依頼を決める(plan_entries)",
#     "sources: 保存した気配と版を使う部品(store_quote_feed、atr_from_store ほか)",
#     "runtime: 運転(Runtime。口座ごとの状態はAccountSlot)と、間隔を空けて進める run_loop",
#     "app: 部品を組み立てて仮想運用を続ける run_virtual(コマンド run-virtual)",
#     "実際の業者へは注文を送りません"
#   ]
# }
