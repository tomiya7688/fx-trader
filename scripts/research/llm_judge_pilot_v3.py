# {
#   "責務": {"llm_judge_pilot_v3": "荒い日の見送りをClaude Code CLIのLLMに判断させるパイロットv3。対象日の始値の時点で分かる情報(戦略の定義・今日の建て候補・荒さ・決済済みの成績・費用・直近の損益)だけを渡し、偏り・失敗・再現性を測る。損益は評価しない"},
#   "補足": [
#     "使い方: .venv/Scripts/python.exe -I scripts/research/llm_judge_pilot_v3.py",
#     "仕様: docs/verification/20261213-llm-judge-pilot-v3.md(事前固定)",
#     "結果: results/discovery/llm_judge_pilot_v3.json",
#     "対象日はv2のJSONの日付を使う。保留期間は使わない"
#   ]
# }
import json
import statistics
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd

from fx_trader.costs.canonical import STUDY_ROUNDTRIP_BP

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "llm_judge_pilot_v3.json"
V2_JSON = ROOT / "results" / "discovery" / "llm_judge_pilot_v2.json"
CUTS = {"SPY": 0.011885, "1321.T": 0.010038}
COST_BP = int(STUDY_ROUNDTRIP_BP)  # 表示は従来どおり整数(10)。プロンプト文の字面を変えないため
SIGN_WORD = {1: "買い", -1: "売り", 0: "なし"}
INSTRUCTION = (
    "あなたは取引日の見送りを判断する担当者です。"
    "与えられた情報だけを使い、その日に取引を見送るか実行するかを判断します。"
    "入力は次の6つです。"
    "(1)戦略の定義(C3とC4)、(2)今日の建て候補(前日の終値までの信号)、"
    "(3)荒さの指標(SPYと1321.Tの直前20日の絶対日次収益の平均)と閾値、"
    "(4)過去の成績(決済済みの建て日だけ。荒い日に建てた日と荒くない日に建てた日に分け、件数と平均損益bp、費用後)、"
    "(5)費用(往復10bp)、(6)直近10件の決済損益です。"
    "荒い日とは、SPYまたは1321.Tの直前20日の絶対日次収益の平均が、発見期間の上位1/3の閾値"
    "(SPYは0.011885、1321.Tは0.010038)以上の日です。"
    "見送りは、過去の成績から見て、その日の建てが費用の後で損を増やすと見込まれる時だけにしてください。"
    "材料が足りないことは見送りの理由にしません。材料が足りない時は「実行」としてください。"
    "1行目に「見送り」か「実行」の1語だけを書き、2行目に理由を1文で書いてください。"
)


# {
#   "責務": {"_load": "ファイルの場所からモジュールを読み込む"},
#   "処理": ["指定の場所からモジュールを作って実行する"],
#   "引数": {"name": "モジュール名", "path": "ファイルの場所"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v2 = _load("llm_judge_pilot_v2", ROOT / "scripts" / "research" / "llm_judge_pilot_v2.py")
rs = _load("regime_skip_judge", ROOT / "scripts" / "research" / "regime_skip_judge.py")
HOLD = v2.HOLD
RECENT = v2.RECENT
DECISIONS = v2.DECISIONS
parse_answer = v2.parse_answer


# {
#   "責務": {"rough_series": "SPYか1321.Tの波の指標が閾値を超える日を真とする。指標は前日までの終値だけで決まる(shift(1)済み)"},
#   "引数": {"close": "終値表(SPY, 1321.Tの列を含む)"},
#   "戻り値": {"r": "荒い日か(真偽の系列。欠けは偽)"}
# }
def rough_series(close: pd.DataFrame) -> pd.Series:
    r = pd.Series(False, index=close.index)
    for sym, cut in CUTS.items():
        r = r | (rs.vol_indicator(close[sym]) > cut).fillna(False)
    return r


# {
#   "責務": {"past_stats": "対象日より前に決済が終わった建て日だけを、建て日の荒さで分けて件数と平均損益bpを返す"},
#   "処理": ["対象日のHOLD営業日前以前の建て日だけを選ぶ(最終日が対象日より前)", "建て日の荒さで荒い・荒くないに分ける", "件数と平均を出す"],
#   "引数": {"net": "建てた日だけの損益", "rough": "荒い日か", "days": "取引日の一覧", "day": "対象日"},
#   "戻り値": {"s": "{'荒い': (件数, 平均またはNone), '荒くない': (件数, 平均またはNone)}"}
# }
def past_stats(net: pd.Series, rough: pd.Series, days: pd.DatetimeIndex, day: pd.Timestamp) -> dict:
    pos = days.get_loc(day)
    out = {"荒い": (0, None), "荒くない": (0, None)}
    if pos - HOLD < 0:
        return out
    sub = net[net.index <= days[pos - HOLD]]
    flag = rough.reindex(sub.index).fillna(False).astype(bool)
    for name, part in (("荒い", sub[flag]), ("荒くない", sub[~flag])):
        out[name] = (int(len(part)), float(part.mean()) if len(part) else None)
    return out


# {
#   "責務": {"candidate_counts": "対象日の前日までの信号から、今日の建て候補の符号の数を返す(信号はshift(1)して対象日以降を使わない)"},
#   "引数": {"sig3": "C3の信号表(日×銘柄、+1/-1/0)", "al4": "C4の信号(日付index)", "day": "対象日"},
#   "戻り値": {"c": "C3の買い・売り・なしの数と、C4の符号語"}
# }
def candidate_counts(sig3: pd.DataFrame, al4: pd.Series, day: pd.Timestamp) -> dict:
    row = sig3.shift(1).loc[day].fillna(0)
    c3 = {w: int((row == k).sum()) for k, w in SIGN_WORD.items()}
    v = al4.shift(1).loc[day]
    c4 = SIGN_WORD[int(v)] if pd.notna(v) and v in (1, -1) else "なし"
    return {"C3": c3, "C4": c4}


# {
#   "責務": {"facts_v3": "対象日の判断に使う事実(今日の荒さ・過去の成績)をまとめる。入力文と機械的な基準の両方がこれを使う"},
#   "引数": {"day": "対象日", "close": "終値表", "c3": "C3の損益", "c4": "C4の損益", "days": "取引日の一覧"},
#   "戻り値": {"f": "today_rough, ind(SPY,1321.T), stats(C3,C4)"}
# }
def facts_v3(day, close, c3, c4, days) -> dict:
    rough = rough_series(close)
    ind = {s: rs.vol_indicator(close[s]).loc[day] for s in CUTS}
    return {
        "today_rough": bool(rough.loc[day]),
        "ind": ind,
        "stats": {"C3": past_stats(c3, rough, days, day), "C4": past_stats(c4, rough, days, day)},
    }


# {
#   "責務": {"mechanical_skip": "機械的な参照基準。今日が荒い日で、過去の荒い日の平均損益がC3・C4それぞれ負なら見送り"},
#   "引数": {"f": "facts_v3の結果"},
#   "戻り値": {"m": "both(両方負), any(どちらか負), 各戦略の負か"}
# }
def mechanical_skip(f: dict) -> dict:
    neg = {
        k: (f["stats"][k]["荒い"][1] is not None and f["stats"][k]["荒い"][1] < 0)
        for k in ("C3", "C4")
    }
    t = f["today_rough"]
    return {"both": t and all(neg.values()), "any": t and any(neg.values()), "neg": neg}


# {
#   "責務": {"build_input_v3": "対象日の始値の時点で分かる情報だけで、LLMに渡す入力文を作る"},
#   "処理": ["戦略の定義", "今日の建て候補", "荒さ", "決済済みの成績", "費用", "直近10件を文にまとめる"],
#   "引数": {"day": "対象日", "close": "終値表", "c3": "C3の損益", "c4": "C4の損益", "days": "取引日の一覧", "sig3": "C3の信号表", "al4": "C4の信号"},
#   "戻り値": {"text": "入力文"}
# }
def build_input_v3(day, close, c3, c4, days, sig3, al4) -> str:
    f = facts_v3(day, close, c3, c4, days)
    cand = candidate_counts(sig3, al4, day)

    def pct(v):
        return "不明" if pd.isna(v) else f"{v * 100:.3f}%"

    def stat(k, name):
        n, m = f["stats"][k][name]
        return f"{n}件、平均 {'不明' if m is None else f'{m:.2f}'}bp"

    c3c = cand["C3"]
    lines = [
        f"対象日: {day.strftime('%Y-%m-%d')}",
        "【1 戦略の定義】",
        f"C3: 大陽線(実体が高値と安値の幅の80%を超える日)の逆方向に{HOLD}日保有する(5銘柄の平均)。",
        f"C4: 原油先物(CL=F)の5日の変化の逆方向に{HOLD}日保有する(CL=F_rev5、取引日の遅れを反映)。",
        "【2 今日の建て候補(前日の終値までの信号)】",
        f"C3: 買い{c3c['買い']}銘柄、売り{c3c['売り']}銘柄、なし{c3c['なし']}銘柄",
        f"C4: {cand['C4']}",
        "【3 荒さの指標(直前20日の絶対日次収益の平均)】",
        f"SPY: {pct(f['ind']['SPY'])}(閾値 {CUTS['SPY'] * 100:.4f}%)",
        f"1321.T: {pct(f['ind']['1321.T'])}(閾値 {CUTS['1321.T'] * 100:.4f}%)",
        f"今日は荒い日: {'はい' if f['today_rough'] else 'いいえ'}",
        "【4 過去の成績(対象日より前に決済が終わった建て日だけ。荒さは建て日の時点の指標。損益は1回の損益を保有日数で割った日損益bp、費用後)】",
        f"C3 荒い日に建てた: {stat('C3', '荒い')} / 荒くない日に建てた: {stat('C3', '荒くない')}",
        f"C4 荒い日に建てた: {stat('C4', '荒い')} / 荒くない日に建てた: {stat('C4', '荒くない')}",
        f"【5 費用】往復{COST_BP}bp(上の損益は費用を引いた後)",
        "【6 直近10件の決済損益(bp, 建てた日:損益)】",
        f"C3: {v2_fmt(v2.recent_results(c3, days, day))}",
        f"C4: {v2_fmt(v2.recent_results(c4, days, day))}",
        "この日に取引を見送りますか。",
    ]
    return "\n".join(lines)


# {
#   "責務": {"v2_fmt": "(建てた日, 損益)の一覧を文字列にする"},
#   "引数": {"rows": "一覧"},
#   "戻り値": {"s": "文字列(空なら「なし」)"}
# }
def v2_fmt(rows) -> str:
    return ", ".join(f"{d}:{v}" for d, v in rows) or "なし"


# {
#   "責務": {"call_claude_v3": "v3の指示文でCLIを1回呼び、回答・トークン数・費用を返す。失敗は例外にせず記録する"},
#   "引数": {"prompt": "入力文"},
#   "戻り値": {"rec": "辞書(answer, トークン数, cost_usd, error)"}
# }
def call_claude_v3(prompt: str) -> dict:
    saved = v2.INSTRUCTION
    v2.INSTRUCTION = INSTRUCTION
    try:
        return v2.call_claude(prompt)
    finally:
        v2.INSTRUCTION = saved


# {
#   "責務": {"build_data": "C3・C4の損益、終値表、C3の信号表、C4の信号を作る(regime_skip_judge.build_seriesと同じ読み込み)"},
#   "引数": [],
#   "戻り値": {"t": "c3, c4, close, ok, sig3, al4"}
# }
def build_data():
    import numpy as np

    pc = rs._load("pair_compat", ROOT / "scripts" / "research" / "pair_compat.py")
    run = rs._load("catalog_run_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_run.py")
    mac = rs._load("catalog_macro_main", pc.MAIN_ROOT / "scripts" / "research" / "catalog_macro.py")
    far = pd.Timestamp("2100-01-01")
    run.HOLDOUT = far
    mac.catalog_run.HOLDOUT = far
    o, h, lo, c, _cost = run.load_equity_daily()
    syms = list(pc.RECORD_SYMBOLS)
    o, h, lo, c = (t[syms] for t in (o, h, lo, c))
    costs = pd.Series({s: float(COST_BP) for s in syms})[c.columns]
    sig3 = run.signals(o, h, lo, c)["P_bigbody_fade"]
    calendar = pd.date_range(c.index.min(), c.index.max(), freq="D")
    s = mac.macro_signals(mac.load_macro_closes(), calendar, mac.macro_lags())["CL=F_rev5"]
    al4 = s.reindex(c.index)
    pos4 = pd.DataFrame(
        np.repeat(al4.to_numpy()[:, None], c.shape[1], axis=1), index=c.index, columns=c.columns
    )
    c3 = pc.daily_net(sig3, o, c, costs, HOLD)
    c4 = pc.daily_net(pos4, o, c, costs, HOLD)
    ok = np.log(c.shift(-(HOLD - 1)) / o).notna().any(axis=1)
    return c3, c4, c, ok, sig3, al4


# {
#   "責務": {"main": "v2と同じ20日を選び、各日を1回判断させ、先頭2日を再度流して再現性を測り、機械的な基準との一致を数えてJSONに書く"},
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    c3, c4, close, ok, sig3, al4 = build_data()
    # 閾値が発見期間だけから再現できることを確かめる(定数との差が丸め以内)
    for s, cut in CUTS.items():
        assert abs(rs.discovery_cutoff(rs.vol_indicator(close[s])) - cut) < 5e-7, s
    dates = [
        pd.Timestamp(d["date"]) for d in json.loads(V2_JSON.read_text(encoding="utf-8"))["days"]
    ]
    assert len(dates) == 20 and max(dates) <= rs.DISCOVERY_END
    days = close.index
    rows = []
    for d in dates:
        text = build_input_v3(d, close, c3, c4, days, sig3, al4)
        rec = call_claude_v3(text)
        f = facts_v3(d, close, c3, c4, days)
        mech = mechanical_skip(f)
        rec.update(date=d.strftime("%Y-%m-%d"), input_text=text, decision=parse_answer(rec["answer"]),
                   today_rough=f["today_rough"], mechanical=mech)  # fmt: skip
        rows.append(rec)
        print(rec["date"], rec["decision"], rec["cost_usd"], rec["error"], flush=True)
    repro = []
    for r in rows[:2]:
        again = call_claude_v3(r["input_text"])
        d2 = parse_answer(again["answer"])
        repro.append({"date": r["date"], "first": r["decision"], "second": d2,
                      "match": r["decision"] == d2 and d2 != "parse_error",
                      "cost_usd": again["cost_usd"], "error": again["error"]})  # fmt: skip
    all_calls = rows + [{"cost_usd": x["cost_usd"]} for x in repro]
    tokens = [
        (r["input_tokens"] or 0) + (r["cache_creation_tokens"] or 0) + (r["cache_read_tokens"] or 0)
        for r in rows
        if r["error"] is None
    ]
    counts = {k: sum(1 for r in rows if r["decision"] == k) for k in DECISIONS}
    agree = {
        key: sum(1 for r in rows if r["mechanical"][key] == (r["decision"] == "見送り"))
        for key in ("both", "any")
    }
    summary = {
        "version": "v3",
        "model": v2.MODEL,
        "roles": "1日1回の統合呼び出し(役割を分けない)",
        "days_run": len(rows),
        "total_cost_usd": sum(x["cost_usd"] or 0 for x in all_calls),
        "median_input_tokens_incl_cache": statistics.median(tokens) if tokens else None,
        "failures": sum(1 for r in rows if r["error"] is not None),
        "parse_errors": sum(1 for r in rows if r["decision"] == "parse_error"),
        "decision_counts": counts,
        "reproducibility": repro,
        "mechanical_agreement": {
            "定義": "機械的に見送り=荒い日かつ過去の荒い日の平均損益がC3・C4とも負(both)、どちらか負(any)。判断が見送りか実行かの二値と一致した日数",
            "both": agree["both"],
            "any": agree["any"],
            "mechanical_skip_days_both": sum(1 for r in rows if r["mechanical"]["both"]),
            "mechanical_skip_days_any": sum(1 for r in rows if r["mechanical"]["any"]),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"summary": summary, "days": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
