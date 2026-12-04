"""統合の入力にしてよい流れの台帳。

流れのファイル(results/streams/<束>.csv(.gz))は足すたびにここへ登録します。登録のない束は、
all 以外の版では誤りになります。理由は docs/features/stream-admissibility.md にあります。

版:
- all: 全部(過去の記録の再現用)
- known: 文書が無効や別の仮定とした束を除く(順位と P7 が使ってきた一覧)
- clean: known に加え、実行する商品でない GMO 現物の価格で売りを含む流れを除く
- strict: clean に加え、全期間の結果を見て選んだ束と、約定の仮定が未確認の束を除く
"""

import re

POOLS = ("all", "known", "clean", "strict")

# 実際には取れない仮定の束。理由は docs/features/crypto-streams.md と new-methods.md
EXCLUDED_FILES = {
    "ll25_lev_sp0": "レバレッジで売買差0の仮定",
    "ll25_lev_sp50": "売買差を半分だけ払う仮定",
    "ll25_lev_sp0_ext": "レバレッジで売買差0の仮定(SOL・DOGEを足した版)",
    "ll25_lev_sp50_ext": "売買差を半分だけ払う仮定(SOL・DOGEを足した版)",
    "ll25_spot_fee0": "現物で手数料0の仮定",
    "crypto_leadlag_multi_fee0": "現物の価格にレバレッジの手数料0を当てた無効な組み合わせ",
    "newB_basis": "最後の約定の価格の跳ね返りによる見かけ",
}

# 除外でない束の一覧(新しいファイルは、生成の処理の価格と売りを確かめてから足す)
REGISTERED = frozenset(
    """base_cr_fx_20 combo_combinations combo_singles combo_walkforward_all
    combo_walkforward_selected commodity_streams discovery_rules flow_gap flow_grp flow_macro
    flow_minll flow_pm_models flow_pred flow_rel flow_season flow_settlement flow_tech
    gap_streams ideas_tick_streams impA_60m_cr impA_60m_fx impA_gap_vt impA_lit_vt impA_mm_vt
    literature_26plus ll25_lev_sp100 ll25_lev_sp100_ext ll25_spot_fee5 ml_walkforward
    mm_hedged_streams mm_streams newB_basis2 newB_cal_day newB_cal_hour newB_fwd newB_fx
    newB_pair newB_posit newB_revert newB_xsec newC_cal newC_cb newC_dvol newC_flow newC_flow2
    newC_fund newC_fwd newC_macro newC_pool newC_prem newC_rev newC_stable newC_xl newC_xl2
    relationships survey_S01_S07 survey_all""".split()
)

_COINS = "(XRP|SOL|DOGE)"
# 束全体が GMO 現物の価格で売りを含む(複数の銘柄の合算)
_SPOT_FILES = frozenset(
    ("combo_combinations", "combo_singles", "combo_walkforward_all", "combo_walkforward_selected")
)
# (束の名前の正規表現, 流れの名前の正規表現)。GMO 現物の価格で建玉が負になる流れ
_SPOT_SHORT = tuple(
    (re.compile(f), re.compile(s))
    for f, s in (
        (r"base_cr_fx_20|survey_all", r"^cr(60|240)m:(BTC|ETH|XRP|SOL)$"),
        (r"survey_S01_S07|survey_all", r"^S0[1-7]r?_.+_(BTC|ETH|XRP|SOL)$"),
        (r"literature_26plus|impA_lit_vt", r"^lit:[a-z0-9_]+:gmo(BTC|ETH|XRP|SOL)(_vt)?$"),
        (r"discovery_rules", r"^disc_(spike60|crowd240):(BTC|ETH|XRP|SOL)$"),
        (r"impA_60m_cr", r"^cr60m_imp:.+:(BTC|ETH|XRP|SOL)$"),
        (
            r"flow_(tech|season|pred|grp|minll)",
            r"^(tech|season|pred|grp|minll):[^:]+:(XRP|SOL|DOGE|LTC)$",
        ),
        (r"flow_rel", r"^rel:(xs(mom|rev)\d+:(XRP|SOL|DOGE|LTC)$|pair\d+:.*(XRP|SOL|DOGE|LTC))"),
        (r"flow_macro", r"^macro:[^:]+:(XRP|SOL)$"),
        (
            r"newB_(revert|cal_hour|cal_day)",
            rf"^{_COINS}_(rev|mom|rev_lowvol|calhour|caldom\d*|caldow)_",
        ),
        (r"newB_(basis2|posit)", r"^(XRP|SOL)_(basis2?|posit)_"),
        (r"newB_pair", r"^(ETHSOL|BTCSOL|XRPDOGE)_pair_"),
        (r"newB_xsec", r"^xsec_"),
        (r"newB_fwd", r"^fwd_(basis2?|cal_day|cal_hour|pair|posit|revert|xsec)$"),
        (r"newC_(fund|prem)", rf"^(fund|fundwin|prem)_{_COINS}_"),
        (r"newC_dvol", rf"^dvol(chg|cheap_follow|notrich_fade|rich_fade)_(BTC|ETH)_{_COINS}_"),
        (r"newC_cb", r"^cbprem(chg)?_[a-z]+_XRP_"),
        (r"newC_stable", rf"^stable_[A-Za-z]+_{_COINS}_"),
        (r"newC_cal", rf"^cal_.+_{_COINS}_(post_(fade|follow)|pre\d+_short)$"),
        (r"newC_macro", rf"^macro_.+_{_COINS}_z"),
        (r"newC_pool", r"^(fund|fundwin|prem|dvol[a-z_]*|cbprem(chg)?|stable|macro)_.*ALL"),
        (r"newC_pool", r"^cal_.+_ALL_(post_(fade|follow)|pre\d+_short)$"),
        (r"newC_fwd", r"^fwd_(cal_opt_expiry|cbprem|dvol|fund|macro_.+|prem|stable)$"),
        (r"ll25_spot_fee5", r"^(BTC|ETH|XRP)_spot_(flow|jump)_(both|dn)_"),
    )
)

# 全期間の結果を見て選んだ束と、約定の仮定が未確認の束(strict でだけ外す)
_HINDSIGHT = {
    "discovery_rules": "全期間の探索で見つけた規則",
    "literature_26plus": "過去の日足で有意とした手法を選んだ",
    "impA_lit_vt": "literature_26plus の選択を引き継ぐ",
    "relationships": "全体の平均が正の流れだけを出力した",
    "mm_streams": "指値の約定の仮定が未確認",
    "mm_hedged_streams": "指値の約定の仮定が未確認",
    "impA_mm_vt": "指値の約定の仮定が未確認",
    "flow_pm_models": "生成の処理が特定できない",
}


# {
#   "責務": {"refusal": "流れがその版に入れない理由を返す"},
#   "処理": ["名前は「束|流れ」", "all は何も外さない", "束の除外、現物の売り、後知恵の順に調べる"],
#   "引数": {"name": "束|流れ の名前", "pool": "版"},
#   "戻り値": {"reason": "外す理由。入れてよければ None"},
#   "エラー": "版が不明、束が台帳に無い、名前に束がない場合は ValueError"
# }
def refusal(name: str, pool: str) -> str | None:
    if pool not in POOLS:
        raise ValueError(f"版が不明です: {pool}")
    if pool == "all":
        return None
    tag, sep, stream = name.partition("|")
    if not sep:
        raise ValueError(f"名前が「束|流れ」の形ではありません: {name}")
    if tag in EXCLUDED_FILES:
        return EXCLUDED_FILES[tag]
    if tag not in REGISTERED:
        raise ValueError(f"台帳に無い流れのファイルです: {tag}")
    if pool == "known":
        return None
    if tag in _SPOT_FILES or any(f.fullmatch(tag) and s.search(stream) for f, s in _SPOT_SHORT):
        return "GMO現物の価格で売りを含む"
    if pool == "strict":
        return _HINDSIGHT.get(tag)
    return None


# {
#   "責務": {"keep_columns": "版に入れてよい流れの名前だけを、順を保って返す"},
#   "引数": {"names": "束|流れ の名前の列", "pool": "版"},
#   "戻り値": {"kept": "残す名前の一覧"}
# }
def keep_columns(names, pool: str) -> list:
    return [n for n in names if refusal(n, pool) is None]
