"""流れのカード(Issue #67)が、過去の取引だけから値を作るかを確かめます。"""

import numpy as np
import pandas as pd
import pytest

from fx_trader.allocation import cards as cd

DAY = 86_400_000
HOUR = 3_600_000


# {
#   "責務": {"table": "検査用の取引表を作る"},
#   "引数": {"n": "件数", "mean": "費用後の平均bp", "seed": "乱数の種", "sym": "銘柄"},
#   "戻り値": ["取引表"]
# }
def table(n=400, mean=15.0, seed=1, sym="BTC"):
    rng = np.random.default_rng(seed)
    ts = np.arange(n, dtype=np.int64) * (DAY // 2)
    net = rng.normal(mean, 40.0, n)
    return pd.DataFrame(
        {
            "ts": ts,
            "exit": ts + HOUR,
            "rule": "disc_a",
            "sym": sym,
            "net": net,
            "gross": net + 5.0,
            "cost_ref": 5.0,
            "day": ts // DAY,
            "荒さ": np.where(np.arange(n) % 2, "荒れ", "静か"),
            "JST時間帯": (ts // HOUR + 9) % 24,
            "強さ": rng.uniform(0, 1, n),
        }
    )


CFG = {
    "min_trades": 100,
    "sign_disagree_factor": 0.5,
    "adverse_quantile": 0.99,
    "adverse_floor_bp": 10.0,
    "session_hours": 6,
}


# {
#   "責務": {"test_cluster_se_is_larger_when_days_move_together":
#     "同じ日の取引がそろって動くと、日でまとめた標準誤差は大きくなる"},
#   "引数": {},
#   "戻り値": []
# }
def test_cluster_se_is_larger_when_days_move_together():
    day = np.repeat(np.arange(100), 10)
    rng = np.random.default_rng(2)
    shared = np.repeat(rng.normal(0, 10, 100), 10)
    alone = rng.normal(0, 10, 1000)
    assert cd.day_cluster_se(shared, day) > 2 * cd.day_cluster_se(alone, day)


# {
#   "責務": {"test_shrink_goes_to_zero_for_noise_and_negative_mean":
#     "誤差より小さい平均と負の平均は0へ縮め、前半後半の不一致はさらに縮める"},
#   "引数": {},
#   "戻り値": []
# }
def test_shrink_goes_to_zero_for_noise_and_negative_mean():
    assert cd.shrink_weight(10.0, 20.0, True, 0.5) == 0.0
    assert cd.shrink_weight(-10.0, 1.0, True, 0.5) == 0.0
    assert cd.shrink_weight(10.0, 5.0, True, 0.5) == pytest.approx(0.75)
    assert cd.shrink_weight(10.0, 5.0, False, 0.5) == pytest.approx(0.375)


# {
#   "責務": {"test_card_uses_only_trades_closed_before_cutoff":
#     "区切りより後に決済する取引を変えても、カードは同じ"},
#   "引数": {},
#   "戻り値": []
# }
def test_card_uses_only_trades_closed_before_cutoff():
    t = table()
    cut = int(t["ts"].iloc[200])
    base = cd.build_cards(t, cut, CFG)
    changed = t.copy()
    later = changed["exit"] > cut
    changed.loc[later, ["net", "gross"]] = -9999.0
    changed.loc[later, "ts"] += 0
    again = cd.build_cards(changed, cut, CFG)
    assert base == again
    card = base["cards"]["disc_a|BTC"]
    assert card["件数"] == int((t["exit"] <= cut).sum())


# {
#   "責務": {"test_card_shrinks_toward_zero_and_keeps_reference_cost":
#     "カードは値幅を0の側へ縮め、費用を戻した値幅も持つ"},
#   "引数": {},
#   "戻り値": []
# }
def test_card_shrinks_toward_zero_and_keeps_reference_cost():
    card = cd.build_cards(table(), 10**15, CFG)["cards"]["disc_a|BTC"]
    assert 0 < card["縮めた値幅bp"] < card["値幅bp"]
    assert card["縮めた費用の前の値幅bp"] == pytest.approx(card["縮めた値幅bp"] + 5.0)
    assert card["不利な動き99%bp"] >= 10.0
    assert card["段"] == "研究"


# {
#   "責務": {"test_few_trades_card_gets_nothing": "件数が足りない流れの重みは0"},
#   "引数": {},
#   "戻り値": []
# }
def test_few_trades_card_gets_nothing():
    card = cd.build_cards(table(n=50), 10**15, CFG)["cards"]["disc_a|BTC"]
    assert card["縮めの重み"] == 0.0


# {
#   "責務": {"test_expected_concurrency_counts_overlap_by_regime":
#     "見込みの同時件数は局面ごとの平均で、未知の局面は全体の平均"},
#   "引数": {},
#   "戻り値": []
# }
def test_expected_concurrency_counts_overlap_by_regime():
    t = table(n=300)
    t["exit"] = t["ts"] + 3 * DAY // 2 + 1
    built = cd.build_cards(t, 10**15, CFG)
    got = cd.expected_concurrency(t, built, CFG)
    assert got.mean() == pytest.approx(4.0, abs=0.2)
    assert (got >= 1.0).all()
    unseen = t.assign(荒さ="未知")
    assert cd.expected_concurrency(unseen, built, CFG) == pytest.approx(
        np.full(len(t), built["同時件数の全体の平均"])
    )


# {
#   "責務": {"test_card_inputs_gives_nothing_without_weight":
#     "重み0の流れとカードのない流れは値幅0、不利な動きはカードの値"},
#   "引数": {},
#   "戻り値": []
# }
def test_card_inputs_gives_nothing_without_weight():
    good, noise = table(mean=15.0), table(mean=-15.0, sym="ETH")
    built = cd.build_cards(pd.concat([good, noise], ignore_index=True), 10**15, CFG)
    unknown = table(n=3, sym="XRP")
    t = pd.concat([good.head(2), noise.head(2), unknown], ignore_index=True)
    edge, adverse = cd.card_inputs(t, built, CFG)
    card = built["cards"]["disc_a|BTC"]
    assert edge[:2] == pytest.approx(card["縮めた費用の前の値幅bp"])
    assert (edge[2:] == 0.0).all()
    assert adverse[0] == pytest.approx(card["不利な動き99%bp"] / 1e4)
    assert (adverse >= CFG["adverse_floor_bp"] / 1e4).all()
