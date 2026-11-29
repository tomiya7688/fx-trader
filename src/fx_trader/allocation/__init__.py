# {
#   "責務": {
#     "allocation": "勝てそうな商品から順に割合を大きくし、順位と割合を定期的に見直して変動させる"
#   },
#   "補足": [
#     "config: 設定(AllocationConfig)と、商品の種類(kind_of)。種類は名前の文字列と設定で決める",
#     "scoring: 確定した記録だけから、商品ごとの信頼度を求める(score_symbols)",
#     "review: 順位と割合を決める(decide_review)。平滑化、上限、仮組み入れ、除外",
#     "state: 見直しを ledger に保存し、再起動で復元する(restore、review_if_due)",
#     "status: 今の順位と割合を文にする(describe)",
#     "wiring: 割合を risk.allocate につなぐ(allocate_by_state)",
#     "実際の業者へは何も送りません。配分の計算と保存だけです"
#   ]
# }
