"""流れの名前から、流れを作る台本が引いた1取引の往復の費用(bp)を読みます。

対象は、暗号資産の1銘柄を取引する newB と newC の束です。値は scripts/research/new_methods_run.py の
ASSETS と newc_slow_run.py の COST と同じです。設計は docs/features/regime-allocation.md。
"""

import re

# 暗号資産の1往復の費用(bp)。過去の流れを作った台本が引いた値の控えで、新しく引く費用ではありません
FEE_BP = {  # rules: 過去の流れが引いた費用を再現する控え
    "BTC": 2.7,
    "ETH": 5.7,
    "XRP": 4.1,
    "SOL": 11.1,
    "DOGE": 8.1,
}

# 上の表がそのまま1取引の費用になる束。2銘柄の組、為替、銘柄の平均の束は入れない
FAMILIES = frozenset(
    "newB_revert newB_posit newB_basis newB_basis2 "
    "newC_cb newC_dvol newC_fund newC_prem newC_stable".split()
)

_COIN = re.compile(r"(?<![A-Za-z])(BTC|ETH|XRP|SOL|DOGE)(?=_)")


# {
#   "責務": {"fee_bp": "流れの1取引の往復の費用を返す"},
#   "処理": {"束の確認": "費用の表が当てはまる束だけを対象にする", "銘柄の確認": "名前の最後に現れる銘柄を、取引する銘柄とする"},
#   "引数": {"name": "「束|流れ」の形の名前"},
#   "戻り値": {"fee": "往復の費用(bp)。分からない場合はNone"}
# }
def fee_bp(name: str) -> float | None:
    bundle, _, stream = name.partition("|")
    if bundle not in FAMILIES:
        return None
    coins = _COIN.findall(stream)
    return FEE_BP[coins[-1]] if coins else None
