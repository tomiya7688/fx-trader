# {
#   "責務": {"main": "日ごとに統合の方式を選ぶ規則(P7)を、事前に固定した物差しで、等配分とtop1常時と同じ日で比べる"},
#   "補足": [
#     "流れの集合は integration_scale_run の realistic(実際に取れない仮定と板貼りを外したもの)を、そのままの表(変動をそろえない)で使う",
#     "確信の判定は過去90日の平均損益だけを使う。第d日の判定は第d日より前の日だけを使い、未来を使わない",
#     "発注はしません。結果のファイルを書きます"
#   ]
# }
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import dsr, hac_tstat, sharpe_ratio
from fx_trader.flows import capital
from fx_trader.integration.combiner import Policy, _finish, run_combiner, weight_matrix
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import Stream, build_book, load_streams

sys.path.insert(0, str(Path(__file__).resolve().parent))
from integration_scale_run import _EXCLUDE  # noqa: E402

# 日×流れの横長の表(streams_integrate の出力)は流れの形式ではないので読みません
_NOT_STREAM = {"integration_daily.csv"}

# 事前に固定した規則の数値。結果を見てから変えない
TRAIL = 90
GAP_BP = 0.5
WINDOWS = (None, 90, 180, 365)
# integration_scale の結果に残る試行の数(DSRの試行の数に含める)
PRIOR_TRIALS = 18


# {
#   "責務": {"_load_streams": "期間内の流れを、integration_scale_run の _load と同じ前置の名前で、流れの形式のファイルから読む"},
#   "処理": ["横長の出力表(_NOT_STREAM)を除き、除外する流れ(_EXCLUDE)を外す"],
#   "引数": {"folder": "流れのフォルダ", "first": "最初の日の番号", "last": "最後の日の番号"},
#   "戻り値": {"streams": "除外後の流れの一覧"}
# }
def _load_streams(folder: Path, first: int, last: int) -> list[Stream]:
    out = []
    for path in sorted(folder.glob("*.csv*")):
        tag = path.name.split(".")[0]
        if path.name in _NOT_STREAM or tag in _EXCLUDE:
            continue
        for s in load_streams(path):
            inside = (s.days >= first) & (s.days <= last)
            if inside.any():
                out.append(
                    Stream(
                        f"{tag}|{s.name}",
                        s.group,
                        s.days[inside],
                        s.pnl_bp[inside],
                        s.trades[inside],
                    )
                )
    return out


# {
#   "責務": {"equal_weights": "全流れに同じ重み(1/流れの数)を、採点の始まる日から毎日置く(等配分の比較用)"},
#   "補足": ["integration の method=equal は、この表では稼働日が0になり比較に使えなかったので、定義どおりの等配分を直接置く"],
#   "引数": {"book": "流れの表", "policy": "方針(暖機の日数を使う)"},
#   "戻り値": {"W": "素の重み(日×流れ)"}
# }
def equal_weights(book, policy) -> np.ndarray:
    t_n, n = book.pnl.shape
    W = np.zeros((t_n, n))
    W[policy.warmup_days :] = 1.0 / n
    return W


# {
#   "責務": {"_trailing_means": "第t日について、直前のTRAIL日の流れごとの平均損益(bp)を出す"},
#   "引数": {"cs": "損益の累積和(先頭に0の行を足したもの)", "t": "日の位置"},
#   "戻り値": {"m": "流れごとの平均損益(bp/日)"}
# }
def _trailing_means(cs: np.ndarray, t: int) -> np.ndarray:
    # 第t日より前のTRAIL日だけを使う(cs[t]-cs[t-TRAIL] は pnl[t-TRAIL:t] の和)
    return (cs[t] - cs[t - TRAIL]) / TRAIL


# {
#   "責務": {"selector_weights": "確信のある日はtop1、それ以外はebtopkの重みを返す(規則P7)"},
#   "処理": [
#     "過去90日の流れごとの平均損益を出し、1位と2位の差が0.5bp以上、かつ1位が正のときだけ確信とする",
#     "確信があれば1位の流れに重み1、なければebtopkの重みを使う"
#   ],
#   "引数": {"book": "流れの表", "w_ebtopk": "ebtopkの素の重み(日×流れ)"},
#   "戻り値": {"W": "規則P7の素の重み", "conf": "日ごとの確信の有無", "top1": "確信があった日の1位の流れ(無ければ-1)"}
# }
def selector_weights(book, w_ebtopk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_n, n = book.pnl.shape
    cs = np.vstack([np.zeros((1, n)), np.cumsum(book.pnl, axis=0)])
    W = w_ebtopk.copy()
    conf = np.zeros(t_n, dtype=bool)
    top1 = np.full(t_n, -1)
    for t in range(TRAIL, t_n):
        m = _trailing_means(cs, t)
        order = np.argsort(-m, kind="stable")
        m1, m2 = m[order[0]], m[order[1]]
        if m1 - m2 >= GAP_BP and m1 > 0:
            conf[t] = True
            top1[t] = order[0]
            W[t] = 0.0
            W[t, order[0]] = 1.0
    return W, conf, top1


# {
#   "責務": {"top1_always_weights": "確信の判定なしで、毎日の過去90日の1位の流れに重み1を置く(比較用)"},
#   "引数": {"book": "流れの表", "w_ebtopk": "ebtopkの素の重み(90日未満の日に使う)"},
#   "戻り値": {"W": "素の重み(日×流れ)"}
# }
def top1_always_weights(book, w_ebtopk: np.ndarray) -> np.ndarray:
    t_n, n = book.pnl.shape
    cs = np.vstack([np.zeros((1, n)), np.cumsum(book.pnl, axis=0)])
    W = w_ebtopk.copy()
    for t in range(TRAIL, t_n):
        W[t] = 0.0
        W[t, int(np.argmax(_trailing_means(cs, t)))] = 1.0
    return W


# {
#   "責務": {"_perf": "採点の日の損益から、円・落ち込み・上位10日の占める割合・日のシャープを出す"},
#   "引数": {"day": "日の番号", "pnl_bp": "日の損益(bp、見送りは0)", "capital_jpy": "元手(円)"},
#   "戻り値": {"found": "成績の辞書"}
# }
def _perf(day: np.ndarray, pnl_bp: np.ndarray, capital_jpy: float) -> dict:
    y = capital.yen_summary(day, pnl_bp, capital_jpy, 1.0)
    yen = pnl_bp / 1e4 * capital_jpy
    total = float(yen.sum())
    top10 = float(np.sort(yen)[::-1][:10].sum())
    sd = float(pnl_bp.std(ddof=1))
    return {
        "days": int(day.size),
        "total_jpy": round(total, 1),
        "worst_day_jpy": round(float(yen.min()), 1),
        "max_drawdown_jpy": round(float(y["max_drawdown_jpy"]), 1),
        "top10_share": round(top10 / total, 4) if total > 0 else None,
        "sharpe_day": round(float(pnl_bp.mean() / sd), 4) if sd > 0 else 0.0,
        "t_hac": round(float(hac_tstat(pnl_bp)["t"]), 3) if day.size > 10 else None,
    }


# {
#   "責務": {"main": "規則P7を、等配分・top1常時・ebtopkと同じ日で比べ、結果のJSONを書く"},
#   "処理": [
#     "realistic の流れを、変動をそろえない表にして作る",
#     "ebtopk・等配分・top1常時・規則P7の素の重みから、同じ採点規則で日損益を出す",
#     "全期間と直近90・180・365日の円の成績、確信の割合、DSRを出す"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["results/integration/p7_selection.json を書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="P7: 確信の有無で方式を選ぶ規則を測ります")
    parser.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    parser.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2025, 1, 1))
    parser.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2025, 12, 1))
    parser.add_argument("--capital", type=float, default=100_000.0)
    parser.add_argument("--out", type=Path, default=Path("results/integration/p7_selection.json"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    first = (args.start - dt.date(1970, 1, 1)).days
    last = (args.end - dt.date(1970, 1, 1)).days
    streams = _load_streams(args.streams_dir, first, last)
    book = build_book(streams)

    base = Policy(warmup_days=20, min_active=10, lookback_days=60, halflife_days=20.0)
    pol_ebt = Policy(**{**base.__dict__, "method": "ebtopk"})
    pol_ebt.validate()
    w_ebt = weight_matrix(book, pol_ebt)
    W_sel, conf, top1 = selector_weights(book, w_ebt)
    arms = {
        "selector_P7": _finish(book, W_sel, pol_ebt),
        "top1_always": _finish(book, top1_always_weights(book, w_ebt), pol_ebt),
        "equal": _finish(book, equal_weights(book, pol_ebt), pol_ebt),
        "ebtopk": _finish(book, w_ebt, pol_ebt),
    }
    # 補足のみ(判定に使わない): 見送りの規則を外した等配分。見送りの規則では稼働日が0になるため
    pol_free = Policy(**{**pol_ebt.__dict__, "abstain_floor_bp": -1e9})
    arms["equal_no_abstain_(補足)"] = _finish(book, equal_weights(book, pol_free), pol_free)

    score = slice(TRAIL, None)
    days = book.days[score]
    out = {
        "規則": {
            "信頼": f"過去{TRAIL}日の平均損益の1位と2位の差が{GAP_BP}bp以上、かつ1位が正",
            "採点の開始": f"取引日の{TRAIL}日目(過去{TRAIL}日がそろう日)から。全方式で同じ日",
            "流れ": "integration_scale_run の realistic、変動をそろえない表",
            "円": "元手10万円×損益bp/1e4(日ごとの円の式)",
        },
        "期間": {"start": args.start.isoformat(), "end": args.end.isoformat()},
        "確信の日の割合": round(float(conf[score].mean()), 4),
        "確信の日の1位の流れ": {
            book.names[k]: int((top1[score] == k).sum()) for k in np.unique(top1[score]) if k >= 0
        },
        "成績": {},
    }
    scored_day = {}
    for name, res in arms.items():
        pnl = res.pnl[score]
        scored_day[name] = pnl
        cell = {}
        for w in WINDOWS:
            key = "full" if w is None else f"last{w}"
            sl = slice(None) if w is None else slice(-w, None)
            cell[key] = _perf(days[sl], pnl[sl], args.capital)
        out["成績"][name] = cell

    # 判定: 規則P7が、同じ日のtop1常時と等配分の両方に勝つか
    verdict = {}
    for key in ("full", "last90", "last180", "last365"):
        s = out["成績"]["selector_P7"][key]["total_jpy"]
        verdict[key] = {
            "vs_top1_always": s > out["成績"]["top1_always"][key]["total_jpy"],
            "vs_equal": s > out["成績"]["equal"][key]["total_jpy"],
        }
    out["判定"] = verdict
    out["合否"] = (
        "合格"
        if all(
            verdict[k]["vs_top1_always"] and verdict[k]["vs_equal"]
            for k in ("full", "last90", "last180")
        )
        else "不合格"
    )

    # 多重性: 規則P7は1件の新しい試行。確認できた試行は integration_scale の18本を加えて数える
    sr = out["成績"]["selector_P7"]["full"]["sharpe_day"]
    prev = json.loads(Path("results/analysis/integration_scale.json").read_text(encoding="utf-8"))
    prev_sr = [
        row["all_days_sharpe"]
        for cell in prev["sets"].values()
        for lab in ("raw", "scaled")
        for row in cell[lab].values()
        if row.get("days")
    ]
    var_sr = float(np.var(prev_sr + [sr], ddof=1))
    p = scored_day["selector_P7"]
    # 日の損益の歪度・尖度はdsrに渡す(0と3を既定)
    mu, sd = p.mean(), p.std(ddof=1)
    skew = float(((p - mu) ** 3).mean() / sd**3) if sd > 0 else 0.0
    kurt = float(((p - mu) ** 4).mean() / sd**4) if sd > 0 else 3.0
    out["多重性"] = {
        "新しい試行": 1,
        "前の試行(integration_scale)": PRIOR_TRIALS,
        "DSR(試行=前の試行+1)": round(
            float(dsr(sharpe_ratio(p), PRIOR_TRIALS + 1, var_sr, p.size, skew, kurt)), 4
        ),
        "注": "variant は作っていません。top1常時と等配分は比較の基準です",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        json.dumps(
            {k: out[k] for k in ("合否", "確信の日の割合", "判定")}, ensure_ascii=False, indent=1
        )
    )


if __name__ == "__main__":
    main()
