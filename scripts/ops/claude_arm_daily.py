# {
#   "責務": {"claude_arm_daily": "米国株の次の取引日について、Haikuの予想を1日1回だけ記録する定期の入口"},
#   "処理": [
#     "先に SPY の日足を取り直す(取れなければ止める。古い入力で予想しない)",
#     "次の平日を建てる日にする(土日は建てる日にしない)",
#     "同じ銘柄・同じ日の記録があれば何もしない(二重に数えない)",
#     "claude_predict.predict_and_record で予想して記録する"
#   ],
#   "補足": [
#     "AIを呼ぶため、毎日の前向きの確認(daily_forward.py)とは別のタスクで動かす",
#     "予想の記録は建てる日の 00:00 UTC より前でなければ claude_arm.add_record が拒む"
#   ]
# }
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import holidays

ROOT = Path(__file__).resolve().parents[2]
SYMBOL = "SPY"
# 米国株の通常取引時間(9:30〜16:00 ET = 6.5時間)。日足はこの後に確定したとみなす
US_SESSION_HOURS = 6.5
# 実行の結果を残す場所。pythonw はコンソールを持たないため、タスク側の出力は見えない
LOG = ROOT / "results" / "ops" / "claude_arm_daily.log"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


# {
#   "責務": {"next_entry_day": "今日(UTC)の次の米国株の取引日を建てる日として返す(土日と NYSE の休場日を除く)"},
#   "引数": {"today": "UTCの今日の日付"},
#   "戻り値": {"day": "YYYY-MM-DD の取引日"}
# }
def next_entry_day(today: dt.date) -> str:
    day = today + dt.timedelta(days=1)
    closed = holidays.NYSE(years=range(today.year, today.year + 2))
    while day.weekday() >= 5 or day in closed:
        day += dt.timedelta(days=1)
    return day.isoformat()


# {
#   "責務": {"last_trading_day_before": "指定日より前で最も近い米国株の取引日を返す(土日と NYSE 休場日を除く)。日足の鮮度の基準にする"},
#   "引数": {"today": "UTCの今日の日付"},
#   "戻り値": {"day": "YYYY-MM-DD の取引日"}
# }
def last_trading_day_before(today: dt.date) -> str:
    day = today - dt.timedelta(days=1)
    closed = holidays.NYSE(years=range(today.year - 1, today.year + 1))
    while day.weekday() >= 5 or day in closed:
        day -= dt.timedelta(days=1)
    return day.isoformat()


# {
#   "責務": {"already_recorded": "同じ銘柄・同じ建てる日の予想が既に記録されているかを見る"},
#   "引数": {"path": "予想の記録ファイル", "symbol": "銘柄", "day": "建てる日"},
#   "戻り値": {"found": "あれば True"}
# }
def already_recorded(path: Path, symbol: str, day: str) -> bool:
    if not path.exists():
        return False
    raw = path.read_bytes().decode("utf-8")
    lines = raw.split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            # 改行で終わらない最後の行は途中で切れた追記なので、無視する(claude_arm.read_ledger と同じ扱い)
            if i == len(lines) - 1 and not raw.endswith("\n"):
                break
            raise
        if rec.get("symbol") == symbol and rec.get("day") == day:
            return True
    return False


# {
#   "責務": {"refresh_bars": "SPY の日足を取り直す。失敗した時は理由を返し、予想を止められるようにする"},
#   "戻り値": {"result": "成功なら (True, 空の文字列)。失敗なら (False, 理由。終了コードと標準エラーの末尾)"}
# }
def refresh_bars() -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            [
                PY,
                "-m",
                "fx_trader",
                "backfill-yahoo",
                "--interval",
                "1d",
                "--symbol",
                SYMBOL,
                # 米国株の日足は引け(6.5時間)で確定とみなす。24時間待つと直前の取引日が入らない
                "--settled-hours",
                str(US_SESSION_HOURS),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return False, "取り込みが600秒を超えたため打ち切りました"
    except OSError as exc:
        return False, f"取り込みを起動できません: {exc}"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return False, f"終了コード {proc.returncode}: {' / '.join(tail)}"
    return True, ""


# {
#   "責務": {"note": "時刻つきで1行をログに追記し、同じ内容を標準出力にも出す"},
#   "引数": {"message": "残す内容"},
#   "戻り値": []
# }
def note(message: str) -> None:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {message}"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


# {
#   "責務": {"main": "取り直し、重複の確認、鮮度の確認、予想と記録を順に行う"},
#   "戻り値": {"exit": "成功0、取り込み失敗・予想失敗は1"}
# }
def main() -> int:
    sys.path.insert(0, str(ROOT / "scripts" / "ops"))
    import claude_arm
    import claude_predict

    ok, reason = refresh_bars()
    if not ok:
        note(f"失敗: 日足の取り込みが失敗したため予想しません（古い入力では予想しない）: {reason}")
        return 1
    today = dt.datetime.now(dt.UTC).date()
    day = next_entry_day(today)
    if already_recorded(claude_arm.PREDICTIONS, SYMBOL, day):
        note(f"記録済みのため何もしません: {SYMBOL} {day}")
        return 0
    bars = claude_arm.load_daily_bars(SYMBOL)
    # 終了コードが0でも、建てる日の直前の取引日の足が入っていなければ古い入力として止める
    need = last_trading_day_before(dt.date.fromisoformat(day))
    latest = max(bars) if bars else ""
    if latest < need:
        note(f"失敗: 日足が古いため予想しません（最新 {latest or 'なし'}、必要 {need} 以降）")
        return 1
    try:
        rec = claude_predict.predict_and_record(SYMBOL, day, bars)
    except Exception as exc:  # 予想の失敗は理由を残して終了コード1
        note(f"失敗: 予想 {SYMBOL} {day}: {exc}")
        return 1
    note(f"記録しました: {SYMBOL} {day} {rec['direction']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
