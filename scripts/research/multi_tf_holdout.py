"""段階2d: 段階2cの候補1件(SOL・1分・bin3・H=20・区間の位置が下位)を保留期間で1回だけ読む。

事前登録: docs/verification/20261214-multi-tf-holdout-preregistration.md
先に発見期間の再現(426件・平均30.67bp)を保留を読まずに確かめ、一致したときだけ保留を読む。
条件は文書どおり(取引30件以上・平均>0・HAC片側p<0.05・円/年>0)。結果を見て直さない。
読取は出力先と無関係な固定の記録(LEDGER_PATHとSHARED_LEDGER_PATH)で1回に限る。この候補は読取済み。
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import multi_tf_hold as hold  # noqa: E402
import multi_tf_regime as rg  # noqa: E402
import multi_tf_scan as m  # noqa: E402

ASSET, SYMBOL, FRAME, REP, H = "crypto", "SOL", "1m", "bin3", 20
REGION_FAMILY, REGION_VALUE = "range", 0  # 区間の位置・下位
EXPECT_N, EXPECT_MEAN = 426, 30.673513186464653  # 段階2cの発見期間の結果
ALPHA = 0.05
MIN_TRADES = 30
FAR_FUTURE = "2100-01-01"
DEFAULT_OUT = "results/discovery/multi_tf_holdout.json"
# 候補ごとの読取済みの記録。引数では変えられない(出力先を変えた再読取を防ぐ)。消さない
LEDGER_PATH = (
    Path(__file__).resolve().parents[2]
    / "results"
    / "holdout_reads"
    / "crypto_SOL_1m_bin3_H20_range0.json"
)
# データの置き場の記録。同じPCの全作業コピーで共通(コミット前の予約も見える)。--dbでは変わらない
SHARED_LEDGER_PATH = Path(m.DEFAULT_DB).parent / "holdout_reads" / LEDGER_PATH.name


# {
#   "責務": {"holdout_consumed": "読取済みの記録がどちらかにあるかを返す"},
#   "引数": {},
#   "戻り値": {"consumed": "読取済みならTrue"}
# }
def holdout_consumed() -> bool:
    return LEDGER_PATH.exists() or SHARED_LEDGER_PATH.exists()


# {
#   "責務": {"reserve_holdout": "保留を読む前に、読取済みの記録を排他的に作る"},
#   "処理": ["どちらかの記録があれば予約しない", "共通の記録、作業コピーの記録の順に排他的に作る",
#            "記録は読取や保存が失敗しても残す(消費済みのまま)"],
#   "引数": {},
#   "戻り値": {"ok": "予約できたらTrue、読取済みならFalse"},
#   "副作用": ["SHARED_LEDGER_PATHとLEDGER_PATHを作る"]
# }
def reserve_holdout() -> bool:
    note = {
        "candidate": f"{ASSET}/{SYMBOL}/{FRAME}/{REP}/H={H}/{REGION_FAMILY}={REGION_VALUE}",
        "design": "docs/verification/20261214-multi-tf-holdout-preregistration.md",
        "reserved_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    text = json.dumps(note, ensure_ascii=False, indent=1)
    if holdout_consumed():
        return False
    return m.write_new(SHARED_LEDGER_PATH, text) and m.write_new(LEDGER_PATH, text)


# {
#   "責務": {"region_trades": "候補の取引を作り、発見期間と保留期間それぞれの区分(区間の位置・下位)の費用後損益と建て時刻を返す"},
#   "処理": ["区切り・向き・荒れの閾値は発見期間だけで決める", "選び方は段階2cと同じ(全状態で重ならない取引を選び、向き0を除き、局面で絞る)",
#            "保留は建てる足の開始が保留の始め以後、閉じる足の終わりが保留の終わり以前の取引だけ"],
#   "引数": {"agg": "1分足の集約", "bounds": "(発見始,発見終,保留始,保留終)ms"},
#   "戻り値": {"res": "dict(disc_net, hold_net, hold_t: 保留の建て足の開始ms, vol_threshold)"}
# }
def region_trades(agg: dict, bounds) -> dict:
    d0, d1, h0, h1 = bounds
    k, t, c, step = agg["k"], agg["t"], agg["c"], agg["step_ms"]
    r = m.log_returns(k, c)
    z = m.standardize(r)
    edges = m.fit_edges(REP, r, z, t + step <= d1)
    K = m.n_states(REP, edges)
    code = m.state_codes(REP, r, z, edges)
    td = hold.select_trades(code, k, t, c, step, H, d0, d1)
    direction, _, _ = hold.fit_directions(td["a"], td["x"], K)
    thr = rg.fit_vol_threshold(agg, d0, d1)
    lab = rg.regime_labels(agg, ASSET, thr)[REGION_FAMILY][0]

    # 取引を向きと局面で絞る
    def pick(tr):
        d = direction[tr["a"]] if len(tr["a"]) else np.empty(0)
        keep = (d != 0) & (lab[tr["idx"]] == REGION_VALUE)
        return d[keep] * tr["x"][keep] - m.COST_BP, t[tr["idx"][keep]]

    disc_net, _ = pick(td)
    out = {"disc_net": disc_net, "vol_threshold": thr}
    if h1 is not None:
        th = hold.select_trades(code, k, t, c, step, H, h0, h1)
        out["hold_net"], out["hold_t"] = pick(th)
    return out


# {
#   "責務": {"hac_one_sided": "取引ごとの費用後損益の平均が0より大きいかを、HAC(ラグ=H)のt値と片側p値で測る"},
#   "引数": {"y": "損益(bp、時刻順)", "lags": "ラグ"},
#   "戻り値": {"res": "dict(mean, t, p)。pは片側"}
# }
def hac_one_sided(y, lags: int) -> dict:
    from fx_trader.analysis.inference_overfit import hac_tstat

    y = np.asarray(y, dtype=np.float64)
    if len(y) < 2:
        return {"mean": float(y.mean()) if len(y) else 0.0, "t": 0.0, "p": 1.0}
    r = hac_tstat(y, lags)
    return {"mean": r["mean"], "t": r["t"], "p": r["p_one_sided"]}


# {
#   "責務": {"net_pnl_bp": "向きを掛けた変化から往復費用を引いた1取引の損益(bp)を返す"},
#   "引数": {"direction": "向き(-1,0,1)", "move_bp": "建てから閉じまでの対数変化(bp)", "cost_bp": "往復費用(bp)"},
#   "戻り値": {"net": "費用の後の損益(bp)"}
# }
def net_pnl_bp(direction, move_bp, cost_bp: float = m.COST_BP):
    return np.asarray(direction, dtype=np.float64) * np.asarray(move_bp, dtype=np.float64) - cost_bp


# {
#   "責務": {"judge": "保留の損益に事前登録の4条件を当てる"},
#   "引数": {"net": "取引ごとの費用後損益(bp)", "years": "保留期間の年数"},
#   "戻り値": {"res": "dict(n_trades, mean_bp, t, p_one_sided, yen_per_year, conds, passed)"}
# }
def judge(net, years: float) -> dict:
    n = len(net)
    ht = hac_one_sided(net, H)
    yen = float(m.RULE_CAPITAL_YEN * ht["mean"] / 1e4 * n / years) if years > 0 else 0.0
    conds = [n >= MIN_TRADES, ht["mean"] > 0, ht["p"] < ALPHA, yen > 0]
    return {
        "n_trades": int(n),
        "mean_bp": ht["mean"],
        "t": ht["t"],
        "p_one_sided": ht["p"],
        "yen_per_year": yen,
        "conds": [bool(x) for x in conds],
        "passed": bool(all(conds)),
    }


# {
#   "責務": {"run": "再現検査→保留の読み取り→判定を1回だけ行う"},
#   "処理": ["段階1: 保留の始めより前だけを読み、発見の取引数と平均が段階2cと一致するか確かめる(不一致なら保留を読まず止める)",
#            "段階2: 一致したときだけ、読取済みの記録を排他的に作ってから保留の終わりまで読み、保留の取引を判定する(記録があれば読まない)", "保留の取引に保留の始めより前の時刻がないことを確かめる"],
#   "引数": {"args": "解析済みの引数"},
#   "戻り値": {"result": "出力JSONにするdict。再現が不一致ならholdout_readがFalse"}
# }
def run(args) -> dict:
    db = m.open_readonly(args.db)
    d0, d1 = m.to_ms(m.ASSETS[ASSET]["disc_start"]), m.to_ms(m.ASSETS[ASSET]["disc_end"])
    h0 = m.to_ms(m.HOLD_OUT)
    t0 = time.time()
    # 段階1: 保留より前だけ
    ts, o, hi, lo, c = m.load_minutes(db, ASSET, SYMBOL, d0, h0)
    assert int(ts.max()) < h0
    agg = m.aggregate(ts, o, hi, lo, c, m.FRAMES[FRAME], 0)
    pre = region_trades(agg, (d0, d1, h0, None))
    n_d, mean_d = len(pre["disc_net"]), float(np.mean(pre["disc_net"]))
    repro = {
        "disc_n_trades": n_d,
        "disc_mean_bp": mean_d,
        "expected_n": EXPECT_N,
        "expected_mean_bp": EXPECT_MEAN,
        "match": bool(n_d == EXPECT_N and abs(mean_d - EXPECT_MEAN) <= 1e-9 * EXPECT_MEAN),
    }
    print(f"[repro] {repro} {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
    res = {
        "design": "docs/verification/20261214-multi-tf-holdout-preregistration.md",
        "candidate": "crypto/SOL/1m/bin3/20/range=下位",
        "reproduction": repro,
        "holdout_read": False,
    }
    if not repro["match"]:
        return res
    # 段階2: 保留を読む(この1回だけ)。読む前に消費を記録する
    if not reserve_holdout():
        res["refused"] = "保留は読取済みです"
        return res
    ts, o, hi, lo, c = m.load_minutes(db, ASSET, SYMBOL, d0, m.to_ms(FAR_FUTURE))
    max_read = int(ts.max())
    agg = m.aggregate(ts, o, hi, lo, c, m.FRAMES[FRAME], 0)
    h1 = max_read + 60000  # 最後の1分足の終わり
    tr = region_trades(agg, (d0, d1, h0, h1))
    years = (h1 - h0) / hold.YEAR_MS
    first_t = int(tr["hold_t"].min()) if len(tr["hold_t"]) else None
    res.update(
        {
            "holdout_read": True,
            "holdout_start_utc": pd.Timestamp(h0, unit="ms", tz="UTC").isoformat(),
            "max_minute_read_ms": max_read,
            "max_minute_read_utc": pd.Timestamp(max_read, unit="ms", tz="UTC").isoformat(),
            "years_holdout": years,
            "first_hold_trade_utc": (
                pd.Timestamp(first_t, unit="ms", tz="UTC").isoformat() if first_t else None
            ),
            "no_value_before_holdout_in_trades": bool(first_t is None or first_t >= h0),
            "vol_threshold": tr["vol_threshold"],
            "judgement": judge(tr["hold_net"], years),
            "read_count": 1,
            "cost": f"往復{m.COST_BP}bp、元手{m.RULE_CAPITAL_YEN}円、複利なし",
        }
    )
    return res


# {
#   "責務": {"main": "段階2dを実行してJSONを書き出す"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(0=成功、2=既存ファイルあり・読取済み、3=再現が不一致)"},
#   "副作用": ["--out-jsonのファイルを書く(既存か読取済みなら書かず保留も読まない)", "保留を読むときは読取済みの記録を2か所に作る"]
# }
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=m.DEFAULT_DB)
    ap.add_argument("--out-json", default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    out = Path(a.out_json)
    if out.exists():
        print(f"既存のファイルを上書きしません(保留は1回だけ): {out}", file=sys.stderr)
        return 2
    if holdout_consumed():
        print(f"保留は読取済みです: {LEDGER_PATH.name}", file=sys.stderr)
        return 2
    res = run(a)
    # 保存に失敗しても判定が失われないよう、先に表示する
    print(json.dumps(res.get("judgement", res["reproduction"]), ensure_ascii=False), flush=True)
    if res.get("refused"):
        return 2
    if not m.write_new(out, json.dumps(res, ensure_ascii=False, indent=1)):
        print(f"既存のファイルを上書きしません: {out}", file=sys.stderr)
        return 2
    return 0 if res["holdout_read"] else 3


if __name__ == "__main__":
    sys.exit(main())
