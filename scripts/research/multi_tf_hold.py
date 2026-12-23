"""多時間足スキャンの保有期間を延ばした規則(段階2b)。

事前登録: docs/verification/20261214-multi-tf-hold-preregistration.md
段階1(循環シフト帰無)で発見の補正後に有意だった177セルに、保有期間 H in {1,5,20}(足の数)を
当て、セル×Hを1単位として全単位を1つのBH族で補正する。建てる時点の状態は判断の時刻(足の終わり)
までの値だけで決め、重ならない取引(閉じた次の判断で再び建てる)で測る。保留(2026-08-29以降)は読まない。
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_tf_scan as m  # noqa: E402

HOLDS = (1, 5, 20)
MIN_N = m.MIN_CELL  # 単位の取引件数がこれ未満なら「参考」(両期間とも)
DEFAULT_SOURCE = "results/discovery/multi_tf_scan_null_shift.json"
DEFAULT_OUT = "results/discovery/multi_tf_hold.json"
YEAR_MS = 365.25 * 86400000


# {
#   "責務": {"is_judged": "単位を判定に使えるかを返す(両期間とも件数がMIN_N以上で、建てた状態が2つ以上)"},
#   "引数": {"n_disc": "発見の取引件数", "n_conf": "確認の取引件数", "K": "状態数",
#            "states_disc": "発見で建てた状態の数", "states_conf": "確認で建てた状態の数"},
#   "戻り値": {"ok": "判定に使えるならTrue"}
# }
def is_judged(n_disc: int, n_conf: int, K: int, states_disc: int, states_conf: int) -> bool:
    return n_disc >= MIN_N and n_conf >= MIN_N and K >= 2 and states_disc >= 2 and states_conf >= 2


# {
#   "責務": {"select_trades": "重ならない取引(損益用)か、終了状態が要る遷移検定の標本を、期間を限って選ぶ"},
#   "処理": ["候補: 状態が有効な足iで、i+Hの足が連続(足の番号の差がH)し、閉じる足の終わりが期間の終わり以前、建てる足の開始が期間の始め以後、終値が正",
#            "損益用(end_code=None)は将来の状態では絞らない。遷移検定の標本(end_code指定)は閉じる足の状態が有効な候補だけ",
#            "候補を時刻順に見て、前の取引が閉じる位置(i+H)以後の最初の候補で建てる(重ならない・閉じた次の判断から建て直す)",
#            "建てる時点の状態は足iまでの値だけ。損益は建てる足の終値から閉じる足の終値までの対数の変化(bp)。向きと費用はここでは掛けない",
#            "H=1でend_codeにcodeを渡すと段階1のtransitionsと同じ遷移になる"],
#   "引数": {"code": "状態", "k": "足の番号", "t": "足の開始ms", "c": "終値", "step_ms": "足の長さ",
#            "H": "保有期間(足の数)", "lo": "期間の始め", "hi": "期間の終わり(含まない)",
#            "end_code": "閉じる足で読む状態(H足の変化の符号化)。Noneなら損益用"},
#   "戻り値": {"trades": "dict(idx=建ての位置, a=建てる時点の状態, x=損益のbp, b=閉じる時の状態(end_code指定時だけ))"}
# }
def select_trades(code, k, t, c, step_ms: int, H: int, lo: int, hi: int, end_code=None) -> dict:
    n = len(code)
    if n <= H:
        out = {"idx": np.empty(0, np.int64), "a": np.empty(0, np.int64), "x": np.empty(0)}
        if end_code is not None:
            out["b"] = np.empty(0, np.int64)
        return out
    i0 = np.arange(n - H)
    ok = (
        (code[:-H] >= 0)
        & ((k[H:] - k[:-H]) == H)
        & (t[:-H] >= lo)
        & (t[H:] + step_ms <= hi)
        & (c[:-H] > 0)
        & (c[H:] > 0)
    )
    if end_code is not None:
        ok &= end_code[H:] >= 0
    cand = i0[ok]
    if H > 1 and len(cand):
        taken = []
        pos = 0
        while pos < len(cand):
            i = int(cand[pos])
            taken.append(i)
            pos = int(np.searchsorted(cand, i + H, side="left"))
        cand = np.array(taken, dtype=np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(c[cand + H] / c[cand]) * 1e4
    out = {"idx": cand.astype(np.int64), "a": code[cand].astype(np.int64), "x": x}
    if end_code is not None:
        out["b"] = end_code[cand + H].astype(np.int64)
    return out


# {
#   "責務": {"hold_return_codes": "H足の対数の変化(建ての足の終値から閉じる足の終値まで)を、発見だけで決めた区切りで符号化する"},
#   "処理": ["r_H[j]=log(c[j]/c[j-H])。足の番号の差がHで終値が正の所だけ有効(H=1はlog_returnsと同じ)",
#            "標準化は直近SIGMA_WINDOW本の1足の標準偏差×sqrt(H)で割る(standardizeと同じ窓・0はNaN。H=1はstandardizeと同じ)",
#            "区切りは発見期間の足(終わりが発見の終わり以前)のr_H・z_Hだけで決め、状態の符号化は値だけで決める(後の足は見ない)"],
#   "引数": {"rep": "持ち方", "k": "足の番号", "c": "終値", "step_ms": "足の長さ", "t": "足の開始ms",
#            "H": "保有期間", "d1": "発見の終わり(ms)"},
#   "戻り値": {"code_b,K_b": "H足の変化の状態と状態数"}
# }
def hold_return_codes(rep: str, k, c, t, step_ms: int, H: int, d1: int):
    r1 = m.log_returns(k, c)
    rH = np.full(len(c), np.nan)
    if len(c) > H:
        ok = ((k[H:] - k[:-H]) == H) & (c[H:] > 0) & (c[:-H] > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.log(c[H:] / c[:-H])
        rH[H:] = np.where(ok, v, np.nan)
    sig = pd.Series(r1).rolling(m.SIGMA_WINDOW, min_periods=m.SIGMA_MIN).std().to_numpy()
    sig = np.where(sig > 0, sig, np.nan) * np.sqrt(H)
    zH = rH / sig
    edges = m.fit_edges(rep, rH, zH, t + step_ms <= d1)
    return m.state_codes(rep, rH, zH, edges), m.n_states(rep, edges)


# {
#   "責務": {"fit_directions": "発見期間の取引から、状態ごとの向き(損益の平均の符号。0なら建てない)を決める"},
#   "引数": {"a": "建てる時点の状態", "x": "損益のbp(向き掛け前)", "K": "状態数"},
#   "戻り値": {"direction": "各状態の向き(-1,0,1)", "mean": "各状態の平均(bp)", "n": "各状態の件数"}
# }
def fit_directions(a, x, K: int):
    cn = np.bincount(a, minlength=K) if len(a) else np.zeros(K, dtype=np.int64)
    cm = np.bincount(a, weights=x, minlength=K) / np.maximum(cn, 1) if len(a) else np.zeros(K)
    return np.sign(cm), cm, cn


# {
#   "責務": {"apply_rule": "決めた向きを取引に当て、往復費用を1取引ごとに引いた損益と年あたりの円を出す"},
#   "処理": ["向きが0の状態は建てない(費用も引かない)", "1取引の損益(bp)=向き×損益 − COST_BP",
#            "1取引の円=元手×net/1万。1年の円=取引数/年数×1取引の円(複利なし。段階1と同じ)"],
#   "引数": {"direction": "状態ごとの向き", "a": "建てる時点の状態", "x": "損益のbp", "years": "期間の年数"},
#   "戻り値": {"res": "dict(n_trades, gross_bp, net_bp, yen_per_trade, yen_per_year)"}
# }
def apply_rule(direction, a, x, years: float) -> dict:
    d = direction[a] if len(a) else np.empty(0)
    traded = d != 0
    nt = int(traded.sum())
    gross = float((d[traded] * x[traded]).mean()) if nt else 0.0
    net = gross - m.COST_BP if nt else 0.0
    ypt = m.RULE_CAPITAL_YEN * net / 1e4
    return {
        "n_trades": nt,
        "gross_bp": gross,
        "net_bp": net,
        "yen_per_trade": float(ypt),
        "yen_per_year": float(ypt * nt / years) if years > 0 else 0.0,
    }


# {
#   "責務": {"evaluate_unit": "1セル・1Hの単位について、発見の検定と確認の損益を出す(BH補正前)"},
#   "処理": ["段階1と同じ区切り(発見だけで決める)で建てる時点の状態を作る", "発見・確認それぞれで重ならない取引を選ぶ(将来の状態では絞らない)",
#            "発見の遷移検定の標本(終了状態が有効なもの)の(建てる時点の状態, H足の変化の状態)で循環シフト帰無のp値を出す(Hごと。H=1は段階1と同じ表)",
#            "向きは事前登録どおり、発見の次の1足の平均の符号(全Hで共通。段階1と同じ)。確認の取引に当てて費用の後を測る",
#            "cond_mean_bp_disc・confはH足の損益の状態ごとの平均(向きの決定には使わない)",
#            "同じ向き=確認の費用前の平均損益(発見の向き掛け)が正"],
#   "引数": {"agg": "aggregate互換のdict(k,t,c,step_ms)", "rep": "持ち方", "bounds": "(発見始,発見終,確認始,確認終)ms",
#            "H": "保有期間(足の数)", "perms": "帰無の回数", "seed": "乱数の種"},
#   "戻り値": {"unit": "単位のdict"}
# }
def evaluate_unit(agg: dict, rep: str, bounds, H: int, perms: int, seed: int) -> dict:
    d0, d1, c0, c1 = bounds
    k, t, c, step = agg["k"], agg["t"], agg["c"], agg["step_ms"]
    r = m.log_returns(k, c)
    z = m.standardize(r)
    edges = m.fit_edges(rep, r, z, t + step <= d1)
    K = m.n_states(rep, edges)
    code = m.state_codes(rep, r, z, edges)
    code_b, K_b = hold_return_codes(rep, k, c, t, step, H, d1)
    td = select_trades(code, k, t, c, step, H, d0, d1)
    tc = select_trades(code, k, t, c, step, H, c0, c1)
    test = select_trades(code, k, t, c, step, H, d0, d1, end_code=code_b)
    idx = m.next_bar_index(code, r, k, t, d0, d1, step)
    nxt = np.r_[r[1:], np.nan] * 1e4
    direction, _, _ = fit_directions(code[idx].astype(np.int64), nxt[idx], K)
    _, cm, cn = fit_directions(td["a"], td["x"], K)
    years = (c1 - c0) / YEAR_MS
    pnl = apply_rule(direction, tc["a"], tc["x"], years)
    mi, p = m.dep_null_test(test["a"], test["b"], max(K, K_b), perms, seed, "shift")
    cm2, cn2 = np.zeros(K), np.bincount(tc["a"], minlength=K)
    if len(tc["a"]):
        cm2 = np.bincount(tc["a"], weights=tc["x"], minlength=K) / np.maximum(cn2, 1)
    judged = is_judged(
        len(td["a"]),
        len(tc["a"]),
        K,
        int(np.sum(direction[np.unique(td["a"])] != 0)) if len(td["a"]) else 0,
        int(np.sum(direction[np.unique(tc["a"])] != 0)) if len(tc["a"]) else 0,
    )
    return {
        "H": H,
        "rep": rep,
        "K": K,
        "judged": judged,
        "n_disc": int(len(td["a"])),
        "n_test_disc": int(len(test["a"])),
        "n_conf": int(len(tc["a"])),
        "mi_disc": mi,
        "p_disc": p,
        "direction": [int(v) for v in direction],
        "cond_mean_bp_disc": [float(v) for v in cm],
        "cond_n_disc": [int(v) for v in cn],
        "cond_mean_bp_conf": [float(v) for v in cm2],
        "cond_n_conf": [int(v) for v in cn2],
        "same_direction": bool(pnl["n_trades"] > 0 and pnl["gross_bp"] > 0),
        **pnl,
    }


# {
#   "責務": {"finalize_hold": "全単位を1つの族としてBH補正し、判定をつける"},
#   "処理": ["判定に使えない単位はp=1として族に入れる(試した数は全単位)", "発見でq<=5%を有意とする",
#            "有意で、同じ向きかつ費用の後がプラスなら合格。有意だが条件を欠けば発見のみ"],
#   "引数": {"units": "各単位のdict(judged, p_disc, same_direction, net_bp)。q_disc・sig_disc・verdictを書き足す"},
#   "戻り値": {"summary": "dict(trials, judged, discovery_significant, passed)"}
# }
def finalize_hold(units: list) -> dict:
    p = np.array([u["p_disc"] if u["judged"] else 1.0 for u in units], dtype=np.float64)
    q = m.bh_adjust(p)
    passed = 0
    for u, qq in zip(units, q):
        u["q_disc"] = float(qq)
        u["sig_disc"] = bool(u["judged"] and qq <= m.Q_FDR)
        if not u["judged"]:
            u["verdict"] = "reference"
        elif not u["sig_disc"]:
            u["verdict"] = "fail"
        elif u["same_direction"] and u["net_bp"] > 0:
            u["verdict"] = "pass"
            passed += 1
        else:
            u["verdict"] = "discovery_only"
    return {
        "trials": len(units),
        "judged": sum(u["judged"] for u in units),
        "discovery_significant": sum(u["sig_disc"] for u in units),
        "passed": passed,
    }


# {
#   "責務": {"load_population": "段階1のJSONから、発見で補正後に有意だったセルの一覧を読む"},
#   "引数": {"path": "段階1のJSON"},
#   "戻り値": {"cells": "[(資産, 銘柄, 足, 持ち方)]の一覧(JSONの順)"}
# }
def load_population(path: str) -> list:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return [(u["asset"], u["symbol"], u["frame"], u["rep"]) for u in d["units"] if u["sig_disc"]]


# {
#   "責務": {"hold_seed": "セル・Hから決まる乱数の種を返す(H=1は段階1と同じ種で、同じ検定を再現する)"},
#   "引数": {"base": "基準の種", "cell_key": "セルの名前", "H": "保有期間"},
#   "戻り値": {"seed": "整数の種"}
# }
def hold_seed(base: int, cell_key: str, H: int) -> int:
    return m.unit_seed(base, cell_key if H == 1 else f"{cell_key}|H{H}")


# {
#   "責務": {"summarize": "Hごとの判定の内訳・費用の後がプラスの件数・年あたりの円の上位を集計する"},
#   "引数": {"units": "finalize_hold後の単位"},
#   "戻り値": {"tables": "dict(by_hold, top_yen)"}
# }
def summarize(units: list) -> dict:
    by = defaultdict(lambda: defaultdict(int))
    for u in units:
        b = by[str(u["H"])]
        b["trials"] += 1
        b["judged"] += int(u["judged"])
        b["discovery_significant"] += int(u["sig_disc"])
        b[u["verdict"]] += 1
        b["net_positive"] += int(u["judged"] and u["net_bp"] > 0)
        b["net_positive_all"] += int(u["n_trades"] > 0 and u["net_bp"] > 0)
    top = sorted(
        (u for u in units if u["n_trades"] > 0), key=lambda u: u["yen_per_year"], reverse=True
    )[:10]
    return {
        "by_hold": {k: dict(v) for k, v in by.items()},
        "top_yen": [
            {
                "key": u["key"],
                "H": u["H"],
                "verdict": u["verdict"],
                "judged": u["judged"],
                "n_conf": u["n_conf"],
                "n_trades": u["n_trades"],
                "net_bp": u["net_bp"],
                "yen_per_year": u["yen_per_year"],
                "q_disc": u["q_disc"],
            }
            for u in top
        ],
    }


# {
#   "責務": {"run": "母集合の全セルを各Hで評価し、BH補正した結果のdictを返す"},
#   "処理": ["銘柄ごとに1分足を読み(確認の終わりは保留以前)、足ごとに集約する", "セル×Hをevaluate_unitで評価", "全単位をfinalize_holdでBH補正する"],
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"result": "出力JSONにするdict"}
# }
def run(args) -> dict:
    cells = load_population(args.source)
    population = len(cells)
    if args.limit_cells:
        cells = cells[: args.limit_cells]
    db = m.open_readonly(args.db)
    hold_ms = m.to_ms(m.HOLD_OUT)
    c0 = m.to_ms(m.CONF_START)
    c1 = min(m.to_ms(args.conf_end), hold_ms)
    groups = defaultdict(list)
    for asset, sym, fr, rep in cells:
        groups[(asset, sym)].append((fr, rep))
    units = []
    max_read = 0
    for (asset, sym), items in groups.items():
        cfg = m.ASSETS[asset]
        d0, d1 = m.to_ms(cfg["disc_start"]), m.to_ms(cfg["disc_end"])
        t0 = time.time()
        ts, o, h, lo, c = m.load_minutes(db, asset, sym, d0, c1)
        max_read = max(max_read, int(ts.max()) if len(ts) else 0)
        print(
            f"[load] {asset}/{sym} {len(ts)} rows {time.time() - t0:.1f}s",
            file=sys.stderr,
            flush=True,
        )
        aggs = {}
        for fr, rep in items:
            if fr not in aggs:
                aggs[fr] = m.aggregate(
                    ts, o, h, lo, c, m.FRAMES[fr], m.DAY_OFFSET_MIN if fr == "1d" else 0
                )
            ckey = f"{asset}/{sym}/{fr}/{rep}"
            for H in HOLDS:
                t1 = time.time()
                u = evaluate_unit(
                    aggs[fr],
                    rep,
                    (d0, d1, c0, c1),
                    H,
                    args.perms,
                    hold_seed(args.seed, ckey, H),
                )
                u.update(
                    {
                        "key": f"{ckey}|H={H}",
                        "cell": ckey,
                        "asset": asset,
                        "symbol": sym,
                        "frame": fr,
                    }
                )
                units.append(u)
                print(f"[unit] {u['key']} {time.time() - t1:.1f}s", file=sys.stderr, flush=True)
    summary = finalize_hold(units)
    tables = summarize(units)
    pass_list = sorted((u for u in units if u["verdict"] == "pass"), key=lambda u: u["q_disc"])
    return {
        "design": "docs/verification/20261214-multi-tf-hold-preregistration.md",
        "source": args.source,
        "holdout_not_read_from": m.HOLD_OUT,
        "max_minute_read_ms": max_read,
        "max_minute_read_utc": (
            pd.Timestamp(max_read, unit="ms", tz="UTC").isoformat() if max_read else None
        ),
        "holdout_not_read": bool(max_read < hold_ms),
        "seed": args.seed,
        "perms": args.perms,
        "null": "発見の取引の(建てる時点の状態, H足の変化の状態)の循環シフト帰無。Hごとに作り直す。H=1は段階1と同じ種",
        "population_cells": population,
        "evaluated_cells": len(cells),
        "holds": list(HOLDS),
        "tried_units": summary["trials"],
        "bh_family_size": summary["trials"],
        "summary": summary,
        "tables": tables,
        "pass_list": pass_list,
        "min_n": MIN_N,
        "fdr": m.Q_FDR,
        "cost": f"往復{m.COST_BP}bp(1取引ごと)、元手{m.RULE_CAPITAL_YEN}円、倍率1、複利なし(段階1と同じ)",
        "units": units,
    }


# {
#   "責務": {"parse_args": "コマンドの引数を読む"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"args": "解析結果"}
# }
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=DEFAULT_SOURCE)
    ap.add_argument("--conf-end", default=m.CONF_END)
    ap.add_argument("--perms", type=int, default=m.DEFAULT_PERMS)
    ap.add_argument("--seed", type=int, default=m.DEFAULT_SEED)
    ap.add_argument("--db", default=m.DEFAULT_DB)
    ap.add_argument("--limit-cells", type=int, default=0, help="試走用。母集合の先頭だけ")
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if m.to_ms(a.conf_end) > m.to_ms(m.HOLD_OUT):
        ap.error(f"確認の終わりは{m.HOLD_OUT}以前にしてください(保留は読みません)")
    return a


# {
#   "責務": {"main": "保有期間の規則を実行してJSONを書き出す"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(0=成功、2=既存ファイルがあり中止)"},
#   "副作用": ["--out-jsonのファイルを書く(既存なら書かずに失敗する)"]
# }
def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.out_json)
    if out.exists():
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    res = run(args)
    if not m.write_new(out, json.dumps(res, ensure_ascii=False)):
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    print(json.dumps(res["summary"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
