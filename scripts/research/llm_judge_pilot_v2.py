# {
#   "責務": {"llm_judge_pilot": "荒い日の見送りをClaude Code CLIのLLMに判断させるパイロット。入力の大きさ・費用・失敗率・再現性だけを測り、損益は評価しない"},
#   "補足": [
#     "使い方: python -I scripts/research/llm_judge_pilot_v2.py",
#     "結果: results/discovery/llm_judge_pilot_v2.json",
#     "1日1回の統合呼び出し(役割を分けない)。保留期間は使わない"
#   ]
# }
import json
import statistics
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "discovery" / "llm_judge_pilot_v2.json"
MODEL = "claude-haiku-5-5"
HOLD = 5
N_DAYS = 20
RECENT = 10
WINDOW = 20
TIMEOUT_S = 180
RESOLVER = "E:/projects/.review-tools/Resolve-ClaudeCode.ps1"
DECISIONS = ("見送り", "実行")
INSTRUCTION = (
    "あなたは取引日の見送りを判断する担当者です。"
    "与えられた情報だけを使い、その日に取引を見送るか実行するかを判断します。"
    "荒い日とは、SPYまたは1321.Tの直前20日の絶対日次収益の平均が、発見期間の上位1/3の閾値"
    "(SPYは0.011885、1321.Tは0.010038)以上の日です。"
    "見送りは、その日の取引が損を増やすと見込まれる時だけにしてください。"
    "材料が足りないことは見送りの理由にしません。材料が足りない時は「実行」としてください。"
    "1行目に「見送り」か「実行」の1語だけを書き、2行目に理由を1文で書いてください。"
)
_s = spec_from_file_location(
    "regime_skip_judge", ROOT / "scripts" / "research" / "regime_skip_judge.py"
)
rs = module_from_spec(_s)


# {
#   "責務": {"mean_abs_return": "対象日より前の終値だけで、直近window日の日次リターン絶対値の平均を返す"},
#   "処理": ["対象日以降の終値を捨てる", "欠けを除いて変化率の絶対値の直近平均を取る"],
#   "引数": {"close": "終値の系列", "day": "対象日", "window": "平均を取る日数"},
#   "戻り値": {"m": "平均(データ不足ならNone)"}
# }
def mean_abs_return(close: pd.Series, day: pd.Timestamp, window: int = WINDOW):
    own = close[close.index < day].dropna()
    r = own.pct_change().abs().dropna().tail(window)
    return float(r.mean()) if len(r) >= window else None


# {
#   "責務": {"recent_results": "対象日の時点で決済が確定している日の損益(bp)を、新しい順でなく古い順に直近n件返す"},
#   "処理": ["建てた日がカレンダー上の取引日で対象日のHOLD営業日前以前のものだけを選ぶ", "直近n件を取る"],
#   "引数": {"net": "建てた日だけの損益", "days": "取引日の一覧", "day": "対象日", "n": "件数"},
#   "戻り値": {"r": "(建てた日, 損益bp)の一覧"}
# }
def recent_results(net: pd.Series, days: pd.DatetimeIndex, day: pd.Timestamp, n: int = RECENT):
    pos = days.get_loc(day)
    if pos - HOLD < 0:
        return []
    last_ok = days[pos - HOLD]
    sub = net[net.index <= last_ok].tail(n)
    return [(d.strftime("%Y-%m-%d"), round(float(v), 1)) for d, v in sub.items()]


# {
#   "責務": {"build_input": "対象日より前の情報だけで、LLMに渡す入力文を作る"},
#   "処理": ["SPYと1321.Tの直近の波の指標を出す", "C3・C4の確定済み損益を並べる", "文にまとめる"],
#   "引数": {"day": "対象日", "close": "終値表(SPY, 1321.Tの列を含む)", "c3": "C3の損益", "c4": "C4の損益", "days": "取引日の一覧"},
#   "戻り値": {"text": "入力文"}
# }
def build_input(day, close: pd.DataFrame, c3: pd.Series, c4: pd.Series, days) -> str:
    def pct(sym):
        m = mean_abs_return(close[sym], day)
        return "不明" if m is None else f"{m * 100:.3f}%"

    def fmt(rows):
        return ", ".join(f"{d}:{v}" for d, v in rows) or "なし"

    return (
        f"対象日: {day.strftime('%Y-%m-%d')}\n"
        f"SPYの直近{WINDOW}日の日次リターン絶対値の平均: {pct('SPY')}\n"
        f"1321.Tの直近{WINDOW}日の日次リターン絶対値の平均: {pct('1321.T')}\n"
        f"C3(保有{HOLD}日)の決済済みの日の損益(bp, 建てた日:損益): {fmt(recent_results(c3, days, day))}\n"
        f"C4(保有{HOLD}日)の決済済みの日の損益(bp, 建てた日:損益): {fmt(recent_results(c4, days, day))}\n"
        "この日に取引を見送りますか。"
    )


# {
#   "責務": {"parse_answer": "回答の1行目が「見送り」か「実行」の1語のときだけ判断を返す"},
#   "処理": ["前後の空白を除く", "1行目を取り出し、句読点・括弧を除く", "2語のどちらかと完全一致のときだけ採用"],
#   "引数": {"text": "モデルの回答文"},
#   "戻り値": {"d": "見送り / 実行 / parse_error"}
# }
def parse_answer(text) -> str:
    if not isinstance(text, str) or not text.strip():
        return "parse_error"
    first = text.strip().splitlines()[0].strip().strip("「」『』【】[]。、.,: ")
    return first if first in DECISIONS else "parse_error"


# {
#   "責務": {"build_command": "claude -p の引数リストを作る(--toolsは空、--bareは使わない)"},
#   "引数": {"instruction": "システムプロンプト", "prompt": "入力文"},
#   "戻り値": {"cmd": "引数のリスト"}
# }
def build_command(instruction: str, prompt: str) -> list:
    return [
        "claude", "-p", "--model", MODEL, "--tools", "", "--disable-slash-commands",
        "--strict-mcp-config", "--setting-sources", "", "--output-format", "json",
        "--no-session-persistence", "--system-prompt", instruction, prompt,
    ]  # fmt: skip


# {
#   "責務": {"resolve_claude": "claude実行ファイルの場所を共通の解決スクリプトで求める(cmdラッパーは日本語・空引数が壊れるため使わない)"},
#   "処理": ["Resolve-ClaudeCode.ps1を実行して標準出力の1行目を取る", "失敗時はPATHのclaudeを返す"],
#   "引数": [],
#   "戻り値": {"path": "実行ファイルの場所"}
# }
def resolve_claude() -> str:
    try:
        p = subprocess.run(
            ["powershell.exe", "-NoProfile", "-File", RESOLVER],
            capture_output=True, text=True, timeout=60,
        )  # fmt: skip
        out = p.stdout.strip().splitlines()
        if out and Path(out[0].strip()).exists():
            return out[0].strip()
    except Exception:  # noqa: BLE001
        pass
    return "claude"


# {
#   "責務": {"call_claude": "CLIを1回呼び、回答・トークン数・費用を返す。失敗は例外にせず記録する"},
#   "処理": ["サブプロセスを引数リストで起動", "標準出力のJSONを読む", "usageと費用を取り出す"],
#   "引数": {"prompt": "入力文"},
#   "戻り値": {"rec": "辞書(answer, input_tokens, cache_creation_tokens, output_tokens, cost_usd, error)"}
# }
def call_claude(prompt: str) -> dict:
    rec = {"answer": None, "input_tokens": None, "cache_creation_tokens": None,
           "cache_read_tokens": None, "output_tokens": None, "cost_usd": None, "error": None}  # fmt: skip
    try:
        p = subprocess.run(
            [resolve_claude()] + build_command(INSTRUCTION, prompt)[1:], capture_output=True, text=True,
            encoding="utf-8", timeout=TIMEOUT_S,
        )  # fmt: skip
        j = json.loads(p.stdout)
        u = j.get("usage", {})
        rec.update(
            answer=j.get("result"),
            input_tokens=u.get("input_tokens"),
            cache_creation_tokens=u.get("cache_creation_input_tokens"),
            cache_read_tokens=u.get("cache_read_input_tokens"),
            output_tokens=u.get("output_tokens"),
            cost_usd=j.get("total_cost_usd"),
        )
        if p.returncode != 0 or j.get("is_error"):
            rec["error"] = f"returncode={p.returncode} is_error={j.get('is_error')}"
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


# {
#   "責務": {"main": "発見期間から等間隔に20日を選び、各日を1回判断させ、先頭2日を再度流して再現性を測り、JSONに書く"},
#   "処理": ["rs.build_seriesでC3・C4・終値表を作る", "発見期間の確定日から等間隔に選ぶ", "各日の入力を作って呼ぶ", "再現性を比べて保存"],
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    _s.loader.exec_module(rs)
    c3, c4, close, ok = rs.build_series()
    ok = ok & (ok.index >= rs.DISCOVERY_START) & (ok.index <= rs.DISCOVERY_END)
    disc = ok.index[ok]
    assert disc.max() <= rs.DISCOVERY_END
    idx = [round(i * (len(disc) - 1) / (N_DAYS - 1)) for i in range(N_DAYS)]
    picked = [disc[i] for i in idx]
    all_days = close.index
    rows = []
    for d in picked:
        text = build_input(d, close, c3, c4, all_days)
        rec = call_claude(text)
        rec.update(
            date=d.strftime("%Y-%m-%d"), input_text=text, decision=parse_answer(rec["answer"])
        )
        rows.append(rec)
        print(rec["date"], rec["decision"], rec["cost_usd"], rec["error"], flush=True)
    repro = []
    for r in rows[:2]:
        again = call_claude(r["input_text"])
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
    summary = {
        "version": "v2",
        "model": MODEL,
        "roles": "1日1回の統合呼び出し(市場・強気・弱気・判断者を分けない)",
        "days_run": len(rows),
        "total_cost_usd": sum(x["cost_usd"] or 0 for x in all_calls),
        "median_input_tokens_incl_cache": statistics.median(tokens) if tokens else None,
        "failures": sum(1 for r in rows if r["error"] is not None),
        "parse_errors": sum(1 for r in rows if r["decision"] == "parse_error"),
        "decision_counts": {k: sum(1 for r in rows if r["decision"] == k) for k in DECISIONS},
        "reproducibility": repro,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"summary": summary, "days": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
