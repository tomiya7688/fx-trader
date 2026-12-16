# {
#   "責務": {"claude_predict": "決めた時刻までの日足だけを見せて、Claudeに方向を予想させ、検査してから記録する"},
#   "処理": [
#     "予想の入力は data_through より後の値を含めない(先読みの防止)",
#     "モデルの答えは up か down の JSON だけを受け付け、他は記録しない(既定の値で埋めない)",
#     "記録は claude_arm.add_record を通すので、建てる日の前の時刻を検査する"
#   ],
#   "補足": [
#     "既定のモデルは haiku。呼び出しは claude CLI(-p)で、認証が必要",
#     "使い方: python scripts/ops/claude_predict.py --symbol SPY --day 2026-12-08"
#   ]
# }
import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import importlib.util

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "claude_arm", ROOT / "scripts" / "ops" / "claude_arm.py"
)
claude_arm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(claude_arm)

MODEL = "haiku"
LOOKBACK_DAYS = 20
# 利用者の指示(2026-12-08)で、予想のための検索をHaikuに許可する。
# 検索結果に決めた時刻より後の記事が混ざる危険があるため、記録に検索の有無を残す。
SEARCH_ALLOWED = True
SEARCH_TOOLS = "WebSearch,WebFetch"


# {
#   "責務": {"history_before": "日足のうち、data_through の日までの最後の LOOKBACK_DAYS 本を取る"},
#   "引数": {"bars": "日付→{open, close}", "data_through": "使ってよい最後の日(YYYY-MM-DD)"},
#   "戻り値": {"rows": "日付・始値・終値の一覧(古い順)"}
# }
def history_before(bars: dict[str, dict[str, float]], data_through: str) -> list[tuple]:
    days = sorted(d for d in bars if d <= data_through)[-LOOKBACK_DAYS:]
    return [(d, bars[d]["open"], bars[d]["close"]) for d in days]


# {
#   "責務": {"build_prompt": "予想の依頼文を作る。決めた時刻より後の値・情報は使わせない"},
#   "処理": [
#     "検索を許す時は、建てる時刻より後に公開された情報を使わないこと、使った情報の公開時刻を答えの source_time に書くことを指示する",
#     "検索を許さない時は、日足だけを使うことを指示する"
#   ],
#   "引数": {
#     "symbol": "銘柄",
#     "day": "建てる日",
#     "rows": "history_before の結果",
#     "cutoff": "建てる時刻(UTC, YYYY-MM-DDTHH:MM:SSZ)。これより後に公開された情報は使えない"
#   },
#   "戻り値": {"prompt": "依頼文(日本語)"}
# }
def build_prompt(symbol: str, day: str, rows: list[tuple], cutoff: str) -> str:
    lines = [f"{d} 始値 {o:.4f} 終値 {c:.4f}" for d, o, c in rows]
    head = f"銘柄 {symbol} の {day} の寄り付きから終値までの方向を予想してください。\n"
    head += f"予想を建てる時刻は {cutoff} (UTC)です。\n"
    if SEARCH_ALLOWED:
        head += (
            f"検索してよいですが、{cutoff} より後に公開された情報(その後の値動き、後日の記事、結果)は使わないでください。"
            "使った情報は公開時刻を1つずつ reason に書き、source_time にもUTCのISO形式(例 2026-12-07T21:00:00Z)で並べてください。"
            "公開時刻が分からない情報は使わないでください。検索を使わない時は source_time を空の一覧にしてください。\n"
        )
    else:
        head += "与えるのは下の日足だけです。ほかの情報は使わないでください。\n"
    return (
        head
        + "\n".join(lines)
        + '\n答えは次のJSONだけで返してください: {"direction": "up" または "down", '
        '"reason": "1文の根拠", "source_time": ["使った情報の公開時刻(UTC ISO)", ...]}'
    )


# {
#   "責務": {"_parse_source_time": "source_time の1件を、タイムゾーン付きの時刻として読む"},
#   "引数": {"value": "公開時刻の文字列(UTC ISO)"},
#   "戻り値": {"time": "UTCのdatetime"},
#   "エラー": "文字列でない、読めない、タイムゾーンが無い場合は ValueError(判断しづらい時は記録しない側)"
# }
def _parse_source_time(value) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"source_time が文字列でない: {value!r}")
    try:
        t = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as e:
        raise ValueError(f"source_time を読めない: {value!r}") from e
    if t.tzinfo is None:
        raise ValueError(f"source_time にタイムゾーンが無い: {value!r}")
    return t.astimezone(UTC)


# {
#   "責務": {"parse_answer": "モデルの答えから方向・根拠・公開時刻を取り出し、先読みを検査する。合わなければ例外"},
#   "処理": [
#     "方向が up/down であることを確かめる",
#     "cutoff が与えられた時、source_time のいずれかが cutoff より後なら拒否する",
#     "source_time が無い答えは、検索を使っていない(search が none か allowed_unused)時だけ許す",
#     "検索を使った(used:*)または使用を観測できない(unobserved)のに公開時刻が空なら拒否する"
#   ],
#   "引数": {
#     "text": "モデルの答え",
#     "cutoff": "建てる時刻(UTC ISO)。None なら時刻の検査をしない",
#     "search": "search_label の値。既定は none"
#   },
#   "戻り値": {"answer": "direction・reason・sources(公開時刻のUTC ISO一覧)"},
#   "エラー": "JSONでない、方向が不正、公開時刻が建てる時刻より後・不正・欠落の場合は ValueError"
# }
def parse_answer(text: str, cutoff: str | None = None, search: str = "none") -> dict:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("JSONが見つからない")
    ans = json.loads(text[start : end + 1])
    if ans.get("direction") not in ("up", "down"):
        raise ValueError(f"方向が不正: {ans.get('direction')}")
    raw_sources = ans.get("source_time")
    searched = search not in ("none", "allowed_unused")
    if raw_sources is None:
        if searched:
            raise ValueError("検索を使ったのに source_time が無い")
        raw_sources = []
    if not isinstance(raw_sources, list):
        raise ValueError("source_time が一覧でない")
    times = [_parse_source_time(v) for v in raw_sources]
    if searched and not times:
        raise ValueError("検索を使ったのに公開時刻が空")
    if cutoff is not None:
        limit = _parse_source_time(cutoff)
        late = [t for t in times if t > limit]
        if late:
            raise ValueError(
                f"建てる時刻より後の情報を使っている: {late[0].isoformat()} > {cutoff}"
            )
    return {
        "direction": ans["direction"],
        "reason": str(ans.get("reason", ""))[:200],
        "sources": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in times],
    }


# {
#   "責務": {"claude_command": "PATH上のclaude実行ファイルの呼び出し列を返す。Windowsの.cmdはcmd /c経由にする"},
#   "戻り値": {"argv": "先頭に実行ファイルを持つ呼び出し列"},
#   "エラー": "claudeが見つからない場合は RuntimeError"
# }
def claude_command() -> list[str]:
    # shutil.which は PATHEXT を見て .CMD を見つける。subprocess は .cmd を直接起動できないため cmd /c を挟む
    path = shutil.which("claude")
    if path is None:
        raise RuntimeError("claude が PATH にない")
    if path.lower().endswith((".cmd", ".bat")):
        return ["cmd", "/c", path]
    return [path]


# {
#   "責務": {"Reply": "モデルの答えの本文と、実際に使った検索ツールの名前"},
#   "フィールド": {"text": "最後の答えの本文", "tools": "使ったツールの名前(重複あり)"}
# }
class Reply(NamedTuple):
    text: str
    tools: tuple[str, ...]


# {
#   "責務": {"parse_stream": "claude の stream-json の出力から、答えの本文と使ったツールを取り出す"},
#   "引数": {"output": "stream-json の全文"},
#   "戻り値": {"reply": "答えと使ったツール"},
#   "エラー": "結果の行がない、または is_error の場合は RuntimeError"
# }
def parse_stream(output: str) -> Reply:
    text = None
    tools: list[str] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            # CLI が出す途中のテキスト行は読み飛ばす(答えは result の行にある)
            continue
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tools.append(str(block.get("name", "")))
        elif event.get("type") == "result":
            if event.get("is_error"):
                raise RuntimeError(f"claude が失敗を返した: {str(event.get('result'))[:200]}")
            text = event.get("result")
    if text is None:
        raise RuntimeError("claude の出力に結果の行がない")
    return Reply(str(text), tuple(tools))


# {
#   "責務": {"call_claude": "claude CLI の haiku に依頼文を渡し、答えと使った検索ツールを返す"},
#   "引数": {"prompt": "依頼文"},
#   "戻り値": {"reply": "モデルの答えと使ったツール"},
#   "エラー": "CLIが失敗、または認証が切れている場合は RuntimeError"
# }
def call_claude(prompt: str) -> Reply:
    argv = claude_command() + [
        "-p",
        "--model",
        MODEL,
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if SEARCH_ALLOWED:
        argv += ["--allowedTools", SEARCH_TOOLS]
    proc = subprocess.run(
        argv,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude CLI が失敗: rc={proc.returncode} {proc.stdout[:200]}")
    return parse_stream(proc.stdout)


# {
#   "責務": {"search_label": "検索の許可と実際の使用を、記録に残す1つの文字列にする"},
#   "引数": {"tools": "使ったツール(None は使用を観測できなかった場合)"},
#   "戻り値": {"label": "none、unobserved、allowed_unused、used:<ツール>のいずれか"},
#   "補足": ["検索を許可していない時は none。観測できない依頼文の形は unobserved と記録し、使用0とは扱わない"]
# }
def search_label(tools) -> str:
    if not SEARCH_ALLOWED:
        return "none"
    if tools is None:
        return "unobserved"
    used = sorted({t for t in tools if t in SEARCH_TOOLS.split(",")})
    if not used:
        return "allowed_unused"
    return "used:" + ",".join(used)


# {
#   "責務": {"predict_and_record": "予想を1回作り、検査して記録する。答えが不正なら記録しない"},
#   "処理": [
#     "建てる時刻(cutoff)を依頼の前に1回だけ決め、依頼文と記録の made_at に同じ値を使う",
#     "答えの公開時刻が cutoff より後なら記録しない"
#   ],
#   "引数": {
#     "symbol": "銘柄",
#     "day": "建てる日",
#     "bars": "日足",
#     "call_model": "依頼を送る関数",
#     "now": "建てる時刻(UTC)。None なら現在時刻(テスト用に差し替え可)"
#   },
#   "戻り値": {"rec": "記録した予想(cutoff と sources を含む)"},
#   "エラー": "答えが不正、先読みの検査に失敗した場合は記録せず例外"
# }
def predict_and_record(
    symbol: str, day: str, bars: dict, call_model=call_claude, now: datetime | None = None
) -> dict:
    past = [d for d in bars if d < day]
    if not past:
        # 入力がなければモデルを呼ばず止める(空の入力で予想しない)
        raise ValueError(f"{day} より前の日足がありません")
    data_through = max(past)
    rows = history_before(bars, data_through)
    cutoff = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    prompt = build_prompt(symbol, day, rows, cutoff)
    reply = call_model(prompt)
    if isinstance(reply, Reply):
        raw, tools = reply.text, reply.tools
    else:
        # 文字列だけを返す依頼関数は、使ったツールを観測できない
        raw, tools = str(reply), None
    label = search_label(tools)
    answer = parse_answer(raw, cutoff, label)
    rec = {
        "made_at": cutoff,
        "symbol": symbol,
        "day": day,
        "direction": answer["direction"],
        "data_through": data_through,
        "basis": f"Claude({MODEL}): {answer['reason']}",
        "search": label,
        "cutoff": cutoff,
        "sources": answer["sources"],
        # 後から同じ予想を検算できるよう、依頼文の指紋・モデルの答えの原文・モデルの別名を残す
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "raw_answer": raw[:4000],
        "model_alias": MODEL,
    }
    claude_arm.add_record(rec)
    return rec


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", required=True)
    p.add_argument("--day", required=True)
    args = p.parse_args()
    bars = claude_arm.load_daily_bars(args.symbol)
    rec = predict_and_record(args.symbol, args.day, bars)
    print("記録しました", rec)


if __name__ == "__main__":
    main()
