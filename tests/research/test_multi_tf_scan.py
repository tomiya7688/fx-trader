import importlib.util
from pathlib import Path

import numpy as np

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "multi_tf_scan.py"
_s = importlib.util.spec_from_file_location("multi_tf_scan", _p)
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)

MIN = 60000
T0 = m.to_ms("2024-01-01")


# {
#   "責務": {"_minutes": "テスト用の1分足(連続・乱数の対数歩み)を作る"},
#   "引数": {"n": "本数", "seed": "乱数の種", "r": "対数の変化を指定する場合の配列"},
#   "戻り値": {"ts,o,h,l,c": "1分足の配列"}
# }
def _minutes(n, seed=0, r=None):
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 1e-4, n) if r is None else r
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    h = np.maximum(o, c) * (1 + rng.uniform(0, 1e-4, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 1e-4, n))  # noqa: E741
    return T0 + np.arange(n) * MIN, o, h, l, c


# {
#   "責務": {"_bounds": "テスト用の期間(前半が発見、後半が確認)を返す"},
#   "引数": {"n": "全体の本数"},
#   "戻り値": {"bounds": "(発見の始め, 発見の終わり, 確認の始め, 確認の終わり)"}
# }
def _bounds(n):
    half = T0 + (n // 2) * MIN
    return (T0, half, half, T0 + n * MIN)


# {
#   "責務": {"test_aggregate_matches_minutes": "5分足のOHLCが1分足の集計と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_aggregate_matches_minutes():
    ts, o, h, l, c = _minutes(60, 1)  # noqa: E741
    a = m.aggregate(ts, o, h, l, c, 5)
    assert len(a["c"]) == 12
    for i in range(12):
        sl = slice(i * 5, i * 5 + 5)
        assert a["o"][i] == o[sl][0] and a["c"][i] == c[sl][-1]
        assert a["h"][i] == h[sl].max() and a["l"][i] == l[sl].min()
        assert a["n"][i] == 5 and a["t"][i] == ts[sl][0]


# {
#   "責務": {"test_aggregate_drops_thin_bucket": "欠けが多い足は作らず、埋めない"},
#   "引数": {},
#   "戻り値": []
# }
def test_aggregate_drops_thin_bucket():
    ts, o, h, l, c = _minutes(20, 2)  # noqa: E741
    keep = np.ones(20, bool)
    keep[5:9] = False  # 2本目の足は1分しか残らない
    a = m.aggregate(ts[keep], o[keep], h[keep], l[keep], c[keep], 5)
    assert len(a["c"]) == 3 and list(a["k"] - a["k"][0]) == [0, 2, 3]
    r = m.log_returns(a["k"], a["c"])
    assert np.isnan(r[1])  # 欠けをまたぐ変化は作らない


# {
#   "責務": {"test_no_lookahead": "判断時刻より後の値を変えても、その時刻の状態が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_no_lookahead():
    n = 3000
    ts, o, h, l, c = _minutes(n, 3)  # noqa: E741
    cut = 2000
    c2 = c.copy()
    c2[cut + 1 :] *= 1.5
    c2[cut + 1 :] += np.random.default_rng(9).normal(0, 1, n - cut - 1)
    base = m.aggregate(ts, o, h, l, c, 1)
    alt = m.aggregate(ts, o, h, l, c2, 1)
    for rep in m.REPS:
        r1, r2 = m.log_returns(base["k"], base["c"]), m.log_returns(alt["k"], alt["c"])
        z1, z2 = m.standardize(r1), m.standardize(r2)
        edges = m.fit_edges(rep, r1, z1, base["t"] < ts[1000])  # 区切りは固定
        s1 = m.state_codes(rep, r1, z1, edges)
        s2 = m.state_codes(rep, r2, z2, edges)
        assert np.array_equal(s1[: cut + 1], s2[: cut + 1]), rep


# {
#   "責務": {"test_perm_reproducible": "同じ種で同じ値、違う種ではp値の細部が変わりうる"},
#   "引数": {},
#   "戻り値": []
# }
def test_perm_reproducible():
    T = np.array([[40, 30], [35, 45]])
    a = m.perm_test(T, 2000, 7)
    b = m.perm_test(T, 2000, 7)
    assert a == b
    assert 0 < a[1] <= 1


# {
#   "責務": {"test_perm_matches_shuffle": "表の抽出が、次の状態の並べ替えとほぼ同じp値になる"},
#   "引数": {},
#   "戻り値": []
# }
def test_perm_matches_shuffle():
    rng = np.random.default_rng(5)
    a = rng.integers(0, 3, 400)
    b = np.where(rng.random(400) < 0.25, a, rng.integers(0, 3, 400))
    T = m.count_table(a, b, 3)
    mi, p = m.perm_test(T, 4000, 11)
    null = np.array([m.mi_bits(m.count_table(a, rng.permutation(b), 3)) for _ in range(4000)])
    p_shuf = (1 + np.sum(null >= mi - 1e-12)) / 4001
    assert abs(p - p_shuf) < 0.02


# {
#   "責務": {"test_planted_signal_detected": "今の符号から次の符号を作った人工データを検出する"},
#   "処理": ["前の符号を70%の確率で繰り返す系列を作り、発見と確認の両方で見つかることを確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_planted_signal_detected():
    n = 60000
    rng = np.random.default_rng(21)
    sign = np.empty(n)
    sign[0] = 1
    flip = rng.random(n) < 0.3
    for i in range(1, n):
        sign[i] = -sign[i - 1] if flip[i] else sign[i - 1]
    ts, o, h, l, c = _minutes(n, r=sign * 1e-4)  # noqa: E741
    agg = m.aggregate(ts, o, h, l, c, 1)
    u = m.scan_series(agg, "bin2", _bounds(n), 500, 1)
    u["key"] = "x"
    s = m.finalize([u])
    assert u["judged"] and u["disc"]["p"] <= 1 / 501 + 1e-12
    assert u["verdict"] == "pass" and s["passed"] == 1


# {
#   "責務": {"test_random_data_rarely_passes": "ランダムなデータでは補正後の合格がほぼ出ない"},
#   "処理": ["独立な乱数の歩みを複数作り、全単位を1つの族として補正する"],
#   "引数": {},
#   "戻り値": []
# }
def test_random_data_rarely_passes():
    n = 40000
    units = []
    for seed in range(6):
        ts, o, h, l, c = _minutes(n, 100 + seed)  # noqa: E741
        for fm in (1, 5):
            agg = m.aggregate(ts, o, h, l, c, fm)
            for rep in m.REPS:
                u = m.scan_series(agg, rep, _bounds(n), 300, 1000 * seed + fm)
                u["key"] = f"{seed}/{fm}/{rep}"
                units.append(u)
    s = m.finalize(units)
    assert s["trials"] == 48
    assert s["passed"] <= 1


# {
#   "責務": {"test_bh_adjust": "BH補正が既知の値と一致する"},
#   "引数": {},
#   "戻り値": []
# }
def test_bh_adjust():
    q = m.bh_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(q, [0.04, 0.0533333333, 0.0533333333, 0.5])


# {
#   "責務": {"test_boundary_bar_not_used": "発見の終わりをまたぐ日足は区切りにも遷移にも入らない"},
#   "処理": ["12-31 15:00 UTC開始の日足が境界をまたぐ", "その値を変えても表が同じ"],
#   "引数": {},
#   "戻り値": []
# }
def test_boundary_bar_not_used():
    d0 = m.to_ms("2024-06-01")
    d1 = m.to_ms("2025-01-01")
    n = 300 * 1440
    rng = np.random.default_rng(4)
    ts = d0 + np.arange(n) * MIN
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n)))
    c2 = c.copy()
    i = int(np.searchsorted(ts, d1))  # 2025-01-01 00:00 UTC以後を極端にする
    c2[i:] *= 3.0
    bounds = (d0, d1, d1, d1 + 20 * 86400000)
    res = []
    for cc in (c, c2):
        agg = m.aggregate(ts, cc, cc, cc, cc, 1440, m.DAY_OFFSET_MIN)
        res.append(m.scan_series(agg, "bin7", bounds, 50, 3))
    # 境界をまたぐ足(15:00UTC開始)以後の値が変わっても、発見の区切りと表は同じ
    assert res[0]["edges"] == res[1]["edges"]
    assert res[0]["disc"]["table"] == res[1]["disc"]["table"]


# {
#   "責務": {"_chain": "状態を保つ確率stayで0/1を行き来する、自己相関だけを持つ系列を作る"},
#   "引数": {"rng": "乱数", "n": "長さ", "stay": "同じ状態に留まる確率"},
#   "戻り値": {"x": "0/1の配列"}
# }
def _chain(rng, n, stay):
    x = np.empty(n, dtype=np.int64)
    x[0] = 0
    f = rng.random(n) > stay
    for i in range(1, n):
        x[i] = 1 - x[i - 1] if f[i] else x[i - 1]
    return x


# {
#   "責務": {"test_dep_null_controls_false_positive": "自己相関だけの2系列(互いに独立)で、依存を保つ帰無は偽の有意をほぼ出さず、並べ替えは多く出す"},
#   "処理": ["注釈: 採用はshift(循環シフト)。ずらし量はsqrt(n)以上で、先行遅行の遅れ(1足)より十分大きい。"
#            "代替のblock(ブロック並べ替え、長さsqrt(n)=足の数の平方根。ブロック内の依存を保つ)も実装したが、"
#            "人工データで有意水準よりやや甘く(約6%)、shiftは5%以下だった。"
#            "根拠: 長さnの系列の自己相関の長さは数十〜数百足で、ブロックをその程度にしないと依存が保てず、sqrt(n)は目安に過ぎない"],
#   "引数": {},
#   "戻り値": []
# }
def test_dep_null_controls_false_positive():
    rng = np.random.default_rng(1)
    reps = 100
    fp = {"perm": 0, "shift": 0}
    for r in range(reps):
        a = _chain(rng, 3000, 0.98)
        b = _chain(rng, 3000, 0.98)
        fp["perm"] += m.perm_test(m.count_table(a, b, 2), 200, r)[1] <= 0.05
        fp["shift"] += m.dep_null_test(a, b, 2, 200, r, "shift")[1] <= 0.05
    assert fp["perm"] / reps > 0.3  # 並べ替えは自己相関で偽の有意を多く出す
    assert fp["shift"] / reps <= 0.10  # 循環シフトは水準(5%)の近くに収まる


# {
#   "責務": {"test_shift_planted_signal_detected": "循環シフトの帰無でも、仕込んだ信号が合格する"},
#   "処理": ["前の符号を70%で繰り返す系列を作り、nullをshiftにして合格を確かめる"],
#   "引数": {},
#   "戻り値": []
# }
def test_shift_planted_signal_detected():
    n = 60000
    rng = np.random.default_rng(21)
    sign = _chain(rng, n, 0.7) * 2.0 - 1
    ts, o, h, l, c = _minutes(n, r=sign * 1e-4)  # noqa: E741
    agg = m.aggregate(ts, o, h, l, c, 1)
    u = m.scan_series(agg, "bin2", _bounds(n), 500, 1, "shift")
    u["key"] = "x"
    s = m.finalize([u])
    assert u["verdict"] == "pass" and s["passed"] == 1
    assert u["disc"]["mi_null_mean"] is not None


# {
#   "責務": {"test_shift_reproducible": "同じ種で循環シフトの結果が同じになる"},
#   "引数": {},
#   "戻り値": []
# }
def test_shift_reproducible():
    rng = np.random.default_rng(3)
    a = _chain(rng, 2000, 0.9)
    b = np.where(rng.random(2000) < 0.2, a, _chain(rng, 2000, 0.9))
    r1 = m.dep_null_test(a, b, 2, 300, 7, "shift", with_mean=True)
    r2 = m.dep_null_test(a, b, 2, 300, 7, "shift", with_mean=True)
    assert r1 == r2
    assert m.dep_null_test(a, b, 2, 300, 7, "block") == m.dep_null_test(a, b, 2, 300, 7, "block")


# {
#   "責務": {"test_shift_random_data_rarely_passes": "ランダムなデータで、循環シフトの帰無でも合格がほぼ出ない"},
#   "引数": {},
#   "戻り値": []
# }
def test_shift_random_data_rarely_passes():
    n = 40000
    units = []
    for seed in range(4):
        ts, o, h, l, c = _minutes(n, 200 + seed)  # noqa: E741
        for fm in (1, 5):
            agg = m.aggregate(ts, o, h, l, c, fm)
            for rep in m.REPS:
                u = m.scan_series(agg, rep, _bounds(n), 300, 1000 * seed + fm, "shift")
                u["key"] = f"{seed}/{fm}/{rep}"
                units.append(u)
    assert m.finalize(units)["passed"] <= 1


# {
#   "責務": {"test_rule_pnl_cost": "状態→向きの規則の損益が、費用10bpを引いた値になる"},
#   "処理": ["前の符号を繰り返す大きな動き(100bp)の系列で、確認期間の損益が正になる", "費用を引く前後の差がCOST_BPに等しい"],
#   "引数": {},
#   "戻り値": []
# }
def test_rule_pnl_cost():
    n = 40000
    rng = np.random.default_rng(8)
    sign = _chain(rng, n, 0.8) * 2.0 - 1
    ts, o, h, l, c = _minutes(n, r=sign * 1e-2)  # noqa: E741
    agg = m.aggregate(ts, o, h, l, c, 1)
    u = m.scan_series(agg, "bin2", _bounds(n), 100, 1, "shift")
    rl = u["rule"]
    assert rl["n_trades"] > 1000 and rl["net_bp"] > 0
    assert abs(rl["gross_bp"] - rl["net_bp"] - m.COST_BP) < 1e-9
    assert rl["direction"] == [-1, 1]


# {
#   "責務": {"test_shift_enumerates_when_few_shifts": "ずらし量の通り数が回数以下なら全部を数え、p値が通り数の分解能を下回らない"},
#   "処理": ["n=200で完全に依存する組を作る", "p>=1/(通り数+1)で、種を変えても同じ値になる"],
#   "引数": {},
#   "戻り値": []
# }
def test_shift_enumerates_when_few_shifts():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 2, 200)
    ways = 200 - 2 * int(np.ceil(np.sqrt(200))) + 1
    r1 = m.dep_null_test(a, a, 2, 5000, 1, "shift", with_mean=True)
    r2 = m.dep_null_test(a, a, 2, 5000, 99, "shift", with_mean=True)
    assert r1 == r2
    assert r1[3] <= ways and r1[1] >= 1 / (ways + 1) - 1e-12


# {
#   "責務": {"test_garch_like_direction_not_passed": "符号は独立で大きさだけ集まる系列では、向き(bin2)は通らず大きさの持ち方は通る(shiftの帰無)"},
#   "処理": ["注釈: 実データの次の状態は今の状態の1足先で、shiftはラグ1の依存がラグsqrt(n)以上より強いかを問う。"
#            "ボラの集まりはラグ1が最も強いため、大きさの関係は本物として残り、向きには関係がない"],
#   "引数": {},
#   "戻り値": []
# }
def test_garch_like_direction_not_passed():
    n = 60000
    rng = np.random.default_rng(31)
    sig = np.empty(n)
    sig[0] = 1e-4
    eps = rng.normal(0, 1, n)
    r = np.empty(n)
    for i in range(n):
        if i:
            sig[i] = np.sqrt(1e-9 + 0.15 * r[i - 1] ** 2 + 0.8 * sig[i - 1] ** 2)
        r[i] = sig[i] * eps[i]
    ts, o, h, l, c = _minutes(n, r=r)  # noqa: E741
    agg = m.aggregate(ts, o, h, l, c, 1)
    res = {}
    for rep in ("bin2", "bin7"):
        u = m.scan_series(agg, rep, _bounds(n), 500, 5, "shift")
        u["key"] = rep
        res[rep] = u
    m.finalize(list(res.values()))
    assert res["bin2"]["verdict"] != "pass"
    assert res["bin7"]["verdict"] == "pass"
