"""段階2bの候補13件を局面で分ける(段階2c)。

事前登録: docs/verification/20261214-multi-tf-candidate-regime-preregistration.md
候補(13)×局面の区分(18)=234単位を1つの族として、発見期間だけで判定する。
取引・向き・費用は段階2bと同じ。局面は段階2の定義(判断の時刻までの値だけ、荒れの閾値は発見だけ)。
確認期間は参考として出すだけで、合否に使わない。保留(2026-08-29以降)は読まない。
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_tf_hold as hold  # noqa: E402
import multi_tf_regime as rg  # noqa: E402
import multi_tf_scan as m  # noqa: E402

ASSET = "crypto"
# 事前登録の13候補(資産, 銘柄, 足, 持ち方, 保有足H)。順番は文書の表のとおり
CANDIDATES = (
    ("crypto", "BCH", "1m", "logret", 5),
    ("crypto", "BCH", "1m", "bin2", 5),
    ("crypto", "ETH", "5m", "logret", 20),
    ("crypto", "SOL", "1m", "bin3", 20),
    ("crypto", "BCH", "5m", "logret", 5),
    ("crypto", "ETH", "5m", "bin3", 20),
    ("crypto", "SOL", "5m", "bin2", 20),
    ("crypto", "SOL", "1m", "bin7", 20),
    ("crypto", "XRP", "15m", "bin3", 20),
    ("crypto", "ETH", "15m", "bin3", 20),
    ("crypto", "XRP", "15m", "logret", 20),
    ("crypto", "XRP", "4h", "bin2", 5),
    ("crypto", "SOL", "15m", "logret", 20),
)
MIN_N = m.MIN_CELL  # 区分の取引数がこれ以上
YEAR_MS = hold.YEAR_MS
DEFAULT_HOLD_JSON = "results/discovery/multi_tf_hold.json"
DEFAULT_OUT = "results/discovery/multi_tf_candidate_regime.json"


# {
#   "責務": {"region_list": "暗号資産の局面の区分18個(族の名前・値・表示名)を固定の順で返す"},
#   "引数": {},
#   "戻り値": {"regions": "[(族名, 値, 表示名)]の一覧(長さ18)"}
# }
def region_list() -> list:
    out = []
    for fam in rg.FAMILIES:
        names = rg.VALUE_NAMES[fam][: rg.FAMILY_SIZES[ASSET][fam]]
        for v, nm in enumerate(names):
            out.append((fam, v, nm))
    return out


# {
#   "責務": {"mean_test": "区分の損益の平均が0より大きいかをHAC(Newey-West、Bartlett核、ラグ=H)のt値と片側p値で測る"},
#   "処理": ["既存のhac_tstatを使う。件数が2未満なら検定せずp=1"],
#   "引数": {"y": "取引ごとの費用の後の損益(bp、時刻順)", "lags": "ラグ(=H)"},
#   "戻り値": {"res": "dict(mean, t, p)。pは片側"}
# }
def mean_test(y, lags: int) -> dict:
    from fx_trader.analysis.inference_overfit import hac_tstat

    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return {"mean": float(y.mean()) if len(y) else 0.0, "t": 0.0, "p": 1.0}
    r = hac_tstat(y, lags)
    return {"mean": r["mean"], "t": r["t"], "p": r["p_one_sided"]}


# {
#   "責務": {"diff_test": "区分の平均と他の取引の平均の差が0より大きいかを、HACのt値と片側p値で測る"},
#   "処理": ["y=a+b*I(区分)をOLSで当てはめ、スコア(X*残差)のBartlett核(ラグ=H)の長期分散でサンドイッチの分散を作る",
#            "b=区分の平均−他の平均。t=b/標準誤差。pは正規近似の片側。区分か他が2件未満・分散0ならp=1"],
#   "引数": {"y": "全取引の費用の後の損益(時刻順)", "ind": "区分に入る取引の真偽配列", "lags": "ラグ(=H)"},
#   "戻り値": {"res": "dict(diff, t, p)"}
# }
def diff_test(y, ind, lags: int) -> dict:
    y = np.asarray(y, dtype=np.float64)
    ind = np.asarray(ind, dtype=bool)
    n = len(y)
    n1 = int(ind.sum())
    if n1 < 2 or n - n1 < 2:
        return {"diff": 0.0, "t": 0.0, "p": 1.0}
    x = np.column_stack([np.ones(n), ind.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    e = y - x @ beta
    s = x * e[:, None]
    L = min(lags, n - 1)
    S = s.T @ s
    for k in range(1, L + 1):
        g = s[k:].T @ s[:-k]
        S += (1.0 - k / (L + 1.0)) * (g + g.T)
    xtx_inv = np.linalg.inv(x.T @ x)
    cov = xtx_inv @ S @ xtx_inv
    var = float(cov[1, 1])
    if not np.isfinite(var) or var <= 0:
        return {"diff": float(beta[1]), "t": 0.0, "p": 1.0}
    t = float(beta[1] / math.sqrt(var))
    return {"diff": float(beta[1]), "t": t, "p": float(stats.norm.sf(t))}


# {
#   "責務": {"candidate_trades": "候補の発見・確認の取引を、段階2bと同じ方法で作り、建てる取引ごとの損益と局面を返す"},
#   "処理": ["段階2bのevaluate_unitと同じ区切り・状態・H足の変化で重ならない取引を選ぶ",
#            "向きは発見の全取引の状態ごとの平均の符号(局面で分けない)。0の状態は建てない",
#            "損益(bp)=向き×損益−往復費用。局面は建てた足までの値だけ(regime_labels)。閾値は発見だけ"],
#   "引数": {"agg": "足の集約", "rep": "持ち方", "H": "保有足", "bounds": "(発見始,発見終,確認始,確認終)ms"},
#   "戻り値": {"res": "dict(disc, conf, years_disc, years_conf)。各々 net(損益bp), lab(局面名→値配列), nominal(建てる前の取引数)"}
# }
def candidate_trades(agg: dict, rep: str, H: int, bounds) -> dict:
    d0, d1, c0, c1 = bounds
    k, t, c, step = agg["k"], agg["t"], agg["c"], agg["step_ms"]
    r = m.log_returns(k, c)
    z = m.standardize(r)
    edges = m.fit_edges(rep, r, z, t + step <= d1)
    K = m.n_states(rep, edges)
    code = m.state_codes(rep, r, z, edges)
    code_b, _ = hold.hold_return_codes(rep, k, c, t, step, H, d1)
    td = hold.select_trades(code, k, t, c, step, H, d0, d1, code_b)
    tc = hold.select_trades(code, k, t, c, step, H, c0, c1, code_b)
    direction, _, _ = hold.fit_directions(td["a"], td["x"], K)
    thr = rg.fit_vol_threshold(agg, d0, d1)
    labels = rg.regime_labels(agg, ASSET, thr)

    # 取引を向きで絞り、損益と局面を取り出す
    def pick(tr):
        d = direction[tr["a"]] if len(tr["a"]) else np.empty(0)
        keep = d != 0
        idx = tr["idx"][keep]
        net = d[keep] * tr["x"][keep] - m.COST_BP
        return {
            "net": net,
            "lab": {f: labels[f][0][idx] for f in rg.FAMILIES},
            "nominal": int(len(tr["a"])),
        }

    return {
        "disc": pick(td),
        "conf": pick(tc),
        "years_disc": (d1 - d0) / YEAR_MS,
        "years_conf": (c1 - c0) / YEAR_MS,
        "vol_threshold": thr,
    }


# {
#   "責務": {"overall_stats": "局面を使わない全体の取引数・平均・円/年を出す(段階2bの再現検査に使う)"},
#   "引数": {"net": "取引ごとの費用の後の損益(bp)", "years": "期間の年数"},
#   "戻り値": {"res": "dict(n_trades, net_bp, yen_per_year)"}
# }
def overall_stats(net, years: float) -> dict:
    n = len(net)
    mean = float(np.mean(net)) if n else 0.0
    return {
        "n_trades": int(n),
        "net_bp": mean,
        "yen_per_year": float(m.RULE_CAPITAL_YEN * mean / 1e4 * n / years) if years > 0 else 0.0,
    }


# {
#   "責務": {"region_units": "1候補について、18の区分ごとの発見の検定(未補正)と確認の参考値を出す"},
#   "処理": ["区分の取引=その局面の値の取引。他=同じ候補の残りの取引", "件数が30未満の区分は検定せずp=1(判定に使えない)",
#            "確認の値は参考。判定に使わない"],
#   "引数": {"tr": "candidate_tradesの結果", "H": "保有足"},
#   "戻り値": {"units": "区分ごとのdictのリスト(18)"}
# }
def region_units(tr: dict, H: int) -> list:
    out = []
    dn = tr["disc"]["net"]
    all_mean = float(dn.mean()) if len(dn) else 0.0
    for fam, v, name in region_list():
        mask = tr["disc"]["lab"][fam] == v
        y = dn[mask]
        n = int(mask.sum())
        mean = float(y.mean()) if n else 0.0
        judged = n >= MIN_N and len(dn) - n >= 2
        if judged:
            mt = mean_test(y, H)
            dt = diff_test(dn, mask, H)
        else:
            mt = {"t": 0.0, "p": 1.0}
            dt = {"diff": mean - all_mean if n else 0.0, "t": 0.0, "p": 1.0}
        cmask = tr["conf"]["lab"][fam] == v
        cy = tr["conf"]["net"][cmask]
        out.append(
            {
                "family": fam,
                "value": v,
                "value_name": name,
                "judged": bool(judged),
                "n_trades": n,
                "mean_bp": mean,
                "all_mean_bp": all_mean,
                "t_mean": float(mt["t"]),
                "p_mean": float(mt["p"]),
                "diff_bp": float(dt["diff"]),
                "t_diff": float(dt["t"]),
                "p_diff": float(dt["p"]),
                "yen_per_year": float(
                    m.RULE_CAPITAL_YEN * mean / 1e4 * n / tr["years_disc"]
                    if tr["years_disc"] > 0
                    else 0.0
                ),
                "ref_conf_n_trades": int(len(cy)),
                "ref_conf_mean_bp": float(cy.mean()) if len(cy) else 0.0,
                "ref_conf_yen_per_year": float(
                    m.RULE_CAPITAL_YEN * (cy.mean() if len(cy) else 0.0) / 1e4 * len(cy)
                    / tr["years_conf"]
                ),
            }
        )  # fmt: skip
    return out


# {
#   "責務": {"finalize_units": "234単位を1つの族としてBH補正し、4条件で判定する"},
#   "処理": ["平均>0のp値と差のp値を、それぞれ族234でBH(FDR5%)にかける(判定に使えない単位はp=1)",
#            "合格=①平均>0かつq_mean<=5% ②区分の平均>全取引の平均かつq_diff<=5% ③取引数>=30 ④円/年>0"],
#   "引数": {"units": "候補×区分のdictのリスト。q_mean・q_diff・conds・verdictを書き足す"},
#   "戻り値": {"summary": "dict(family_size, judged, c1..c4の件数, passed)"}
# }
def finalize_units(units: list) -> dict:
    qm = m.bh_adjust(np.array([u["p_mean"] if u["judged"] else 1.0 for u in units]))
    qd = m.bh_adjust(np.array([u["p_diff"] if u["judged"] else 1.0 for u in units]))
    cnt = [0, 0, 0, 0]
    passed = 0
    for u, a, b in zip(units, qm, qd):
        u["q_mean"] = float(a)
        u["q_diff"] = float(b)
        conds = [
            bool(u["judged"] and u["mean_bp"] > 0 and a <= m.Q_FDR),
            bool(u["judged"] and u["mean_bp"] > u["all_mean_bp"] and b <= m.Q_FDR),
            bool(u["n_trades"] >= MIN_N),
            bool(u["yen_per_year"] > 0),
        ]
        u["conds"] = conds
        for i, ok in enumerate(conds):
            cnt[i] += int(ok)
        u["verdict"] = "pass" if all(conds) else ("fail" if u["judged"] else "reference")
        passed += int(u["verdict"] == "pass")
    return {
        "family_size": len(units),
        "judged": sum(u["judged"] for u in units),
        "cond1_mean_sig": cnt[0],
        "cond2_diff_sig": cnt[1],
        "cond3_n_ge_30": cnt[2],
        "cond4_yen_positive": cnt[3],
        "passed": passed,
    }


# {
#   "責務": {"load_expected": "段階2bのJSONから、候補ごとの確認期間の取引数と純損益(bp)の期待値を読む"},
#   "引数": {"path": "段階2bのJSON"},
#   "戻り値": {"exp": "{(asset,symbol,frame,rep,H): (n_trades, net_bp)}"}
# }
def load_expected(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        (u["asset"], u["symbol"], u["frame"], u["rep"], u["H"]): (u["n_trades"], u["net_bp"])
        for u in d["units"]
    }


# {
#   "責務": {"run": "13候補を評価し、234単位を補正・判定した結果のdictを返す"},
#   "処理": ["銘柄ごとに1分足を読む(確認の終わりは保留以前)", "候補ごとに取引・局面を作り、段階2bの確認期間の値と照合する",
#            "照合が1件でも合わなければ判定を止める(verdictを出さず、差を記録)"],
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"result": "出力JSONにするdict"}
# }
def run(args) -> dict:
    expected = load_expected(args.hold_json)
    db = m.open_readonly(args.db)
    hold_ms = m.to_ms(m.HOLD_OUT)
    c0 = m.to_ms(m.CONF_START)
    c1 = min(m.to_ms(args.conf_end), hold_ms)
    cfg = m.ASSETS[ASSET]
    d0, d1 = m.to_ms(cfg["disc_start"]), m.to_ms(cfg["disc_end"])
    groups = defaultdict(list)
    for cand in CANDIDATES:
        groups[cand[1]].append(cand)
    units, repro = [], []
    max_read = 0
    for sym, items in groups.items():
        t0 = time.time()
        ts, o, h, lo, c = m.load_minutes(db, ASSET, sym, d0, c1)
        max_read = max(max_read, int(ts.max()) if len(ts) else 0)
        print(f"[load] {sym} {len(ts)} rows {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        aggs = {}
        for cand in items:
            _, _, fr, rep, H = cand
            if fr not in aggs:
                aggs[fr] = m.aggregate(ts, o, h, lo, c, m.FRAMES[fr], 0)
            tr = candidate_trades(aggs[fr], rep, H, (d0, d1, c0, c1))
            exp_n, exp_net = expected[cand]
            co = overall_stats(tr["conf"]["net"], tr["years_conf"])
            do = overall_stats(tr["disc"]["net"], tr["years_disc"])
            ok = co["n_trades"] == exp_n and abs(co["net_bp"] - exp_net) <= 1e-9 * max(
                1.0, abs(exp_net)
            )
            key = "/".join(str(x) for x in cand)
            repro.append(
                {
                    "key": key,
                    "match": bool(ok),
                    "expected_n": exp_n,
                    "expected_net_bp": exp_net,
                    "conf_n_trades": co["n_trades"],
                    "conf_net_bp": co["net_bp"],
                    "disc_overall": do,
                    "conf_overall": co,
                    "vol_threshold": tr["vol_threshold"],
                }
            )
            for u in region_units(tr, H):
                u.update(
                    {
                        "candidate": key,
                        "asset": cand[0],
                        "symbol": cand[1],
                        "frame": fr,
                        "rep": rep,
                        "H": H,
                    }
                )
                units.append(u)
            print(f"[cand] {key} match={ok}", file=sys.stderr, flush=True)
    all_match = all(r["match"] for r in repro)
    summary = finalize_units(units) if all_match else None
    pass_list = (
        sorted((u for u in units if u["verdict"] == "pass"), key=lambda u: u["q_mean"])
        if all_match
        else []
    )
    return {
        "design": "docs/verification/20261214-multi-tf-candidate-regime-preregistration.md",
        "holdout_not_read_from": m.HOLD_OUT,
        "max_minute_read_ms": max_read,
        "max_minute_read_utc": (
            pd.Timestamp(max_read, unit="ms", tz="UTC").isoformat() if max_read else None
        ),
        "holdout_not_read": bool(max_read < hold_ms),
        "reproduction_all_match": bool(all_match),
        "reproduction": repro,
        "family_size": len(units),
        "summary": summary,
        "pass_list": pass_list,
        "duplicate_note": "SOL 1分の3値と7値は同じ取引列(両方を族に入れた)",
        "fdr": m.Q_FDR,
        "min_n": MIN_N,
        "cost": f"往復{m.COST_BP}bp、元手{m.RULE_CAPITAL_YEN}円、複利なし。判定は発見期間だけ。確認は参考",
        "units": units,
    }


# {
#   "責務": {"parse_args": "コマンドの引数を読む"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"args": "解析結果"}
# }
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hold-json", default=DEFAULT_HOLD_JSON)
    ap.add_argument("--conf-end", default=m.CONF_END)
    ap.add_argument("--db", default=m.DEFAULT_DB)
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if m.to_ms(a.conf_end) > m.to_ms(m.HOLD_OUT):
        ap.error(f"確認の終わりは{m.HOLD_OUT}以前にしてください(保留は読みません)")
    return a


# {
#   "責務": {"main": "段階2cを実行してJSONを書き出す"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(0=成功、2=既存ファイルあり、3=段階2bの再現が不一致)"},
#   "副作用": ["--out-jsonのファイルを書く(既存なら書かずに失敗する)"]
# }
def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out_json)
    if out.exists():
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    res = run(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res["summary"], ensure_ascii=False))
    return 0 if res["reproduction_all_match"] else 3


if __name__ == "__main__":
    sys.exit(main())
