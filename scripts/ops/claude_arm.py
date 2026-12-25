# {
#   "責務": {"claude_arm": "Claudeの日々の方向の予想を、決めた時刻に記録し、寄り付きから引けまでの値で後から費用の後の円で評価する"},
#   "処理": [
#     "予想は建てる日の寄り付きより前に、使った価格の最後の日が建てる日より前だと確かめて記録する(先読みの防止)",
#     "評価は建てる日の始値で建て、同じ日の終値で決済し、往復の費用を引く",
#     "判定は件数が120件に届くまで出さない。届いたら平均の費用後が正で、依存を考えた t(Newey-West)が2以上なら合格とする"
#   ],
#   "補足": [
#     "記録: results/forward/claude_arm_predictions.jsonl(追記のみ)",
#     "結果: results/forward/claude_arm.json",
#     "使い方: python scripts/ops/claude_arm.py add --symbol SPY --day 2026-12-08 --direction up --data-through 2026-12-04 --basis '...'",
#     "使い方: python scripts/ops/claude_arm.py evaluate"
#   ]
# }
import argparse
import json
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from fx_trader.analysis.inference_overfit import hac_tstat
from fx_trader.costs.canonical import STUDY_ROUNDTRIP_BP

ROOT = Path(__file__).resolve().parents[2]
AUX_DB = ROOT / "data" / "yahoo_aux.sqlite3"
PREDICTIONS = ROOT / "results" / "forward" / "claude_arm_predictions.jsonl"
OUT = ROOT / "results" / "forward" / "claude_arm.json"
COST_BP = STUDY_ROUNDTRIP_BP
# この秒数より古いロックファイルは、強制終了の残骸として取り除く
STALE_LOCK_S = 600.0
MIN_TRADES = 120


# {
#   "責務": {"validate_record": "予想の記録が先読みなしで作られたかを確かめる"},
#   "引数": {"rec": "予想の記録(made_at, symbol, day, direction, data_through, basis)"},
#   "戻り値": {"rec": "検査を通った記録"},
#   "エラー": "期限の前後が矛盾する記録、方向が up/down 以外の記録は ValueError"
# }
def validate_record(rec: dict) -> dict:
    made = datetime.fromisoformat(rec["made_at"].replace("Z", "+00:00"))
    # 建てる日と入力の終わりは日付だけ(YYYY-MM-DD)を受け付け、時刻つきの値は拒む
    for key in ("day", "data_through"):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(rec[key])):
            raise ValueError(f"{key} は YYYY-MM-DD の日付: {rec[key]}")
    day = datetime.fromisoformat(rec["day"]).replace(tzinfo=UTC)
    through = datetime.fromisoformat(rec["data_through"]).replace(tzinfo=UTC)
    if rec["direction"] not in ("up", "down"):
        raise ValueError(f"方向は up か down: {rec['direction']}")
    # 寄り付き(14:30 UTC 前後)より前に記録されたことを確かめるため、建てる日の0時より前を要求する
    if made >= day:
        raise ValueError(
            f"記録の時刻が建てる日の前ではない: made_at={rec['made_at']} day={rec['day']}"
        )
    if through >= day:
        raise ValueError(
            f"使った価格が建てる日より後: data_through={rec['data_through']} day={rec['day']}"
        )
    return rec


# {
#   "責務": {"ledger_lock": "予想の記録への書き込みを1つずつにする。ロックファイルを作れた者だけが進む"},
#   "引数": {"timeout_s": "待つ最大の秒数"},
#   "戻り値": [],
#   "エラー": "待ち時間を過ぎてもロックが取れない場合は TimeoutError",
#   "補足": "STALE_LOCK_S 秒より古いロックは強制終了の残骸として取り除いてから取り直す"
# }
@contextmanager
def ledger_lock(timeout_s: float = 30.0):
    lock = PREDICTIONS.with_name(PREDICTIONS.name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            # 強制終了で残った古いロックは取り除く(書き込みは短いので、この秒数を超えたら残骸とみなす)
            try:
                if time.time() - lock.stat().st_mtime > STALE_LOCK_S:
                    lock.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"記録のロックが取れません: {lock}") from None
            time.sleep(0.2)
    try:
        os.write(fd, str(os.getpid()).encode("ascii"))
        os.close(fd)
        yield
    finally:
        os.remove(lock)


# {
#   "責務": {"read_ledger": "予想の記録を読む。書き込みの途中で切れた最後の行は無視し、途中の壊れた行は拒む"},
#   "引数": {"path": "予想の記録ファイル"},
#   "戻り値": {"records": "読んだ記録の一覧", "partial_tail": "途中で切れた最後の行があれば True"},
#   "エラー": "途中の行が壊れている場合は ValueError"
# }
def read_ledger(path: Path | None = None) -> tuple[list[dict], bool]:
    path = PREDICTIONS if path is None else path
    if not path.exists():
        return [], False
    raw = path.read_bytes()
    # 改行で終わらない最後の行は、追記が途中で切れた痕跡として扱う。
    # 復号やJSON解析の前にバイト列で分け、UTF-8の途中で切れた末尾や、改行だけ欠けた末尾を記録に入れない
    cut = raw.rfind(b"\n") + 1
    partial_tail = cut < len(raw)
    records = []
    for i, line in enumerate(raw[:cut].decode("utf-8").split("\n")):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError(f"記録の{i + 1}行目が壊れています: {path}") from None
    return records, partial_tail


# {
#   "責務": {"add_record": "検査した予想を1行ずつ追記する。ロック内で二重記録を確かめ、途中で切れた行は直してから書く"},
#   "引数": {"rec": "予想の記録"},
#   "戻り値": [],
#   "エラー": "検査に通らない、または同じ銘柄・同じ日の記録が既にある場合は ValueError"
# }
def add_record(rec: dict) -> None:
    validate_record(rec)
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with ledger_lock():
        records, partial_tail = read_ledger()
        for old in records:
            if old.get("symbol") == rec["symbol"] and old.get("day") == rec["day"]:
                raise ValueError(
                    f"同じ銘柄・同じ日の予想が既にあります: {rec['symbol']} {rec['day']}"
                )
        if partial_tail:
            # 途中で切れた行を取り除く（改行の直後まで戻す）。完全な行は残る
            raw = PREDICTIONS.read_bytes()
            cut = raw.rfind(b"\n") + 1
            with PREDICTIONS.open("r+b") as f:
                f.truncate(cut)
        line = (json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8")
        with PREDICTIONS.open("ab") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


# {
#   "責務": {"load_daily_bars": "補助DBの日足(yahoo_1d)を、日付ごとの始値と終値にする"},
#   "引数": {"symbol": "銘柄", "db_path": "補助DBの場所"},
#   "戻り値": {"bars": "日付(YYYY-MM-DD)→{open, close}"}
# }
def load_daily_bars(symbol: str, db_path: Path = AUX_DB) -> dict[str, dict[str, float]]:
    con = sqlite3.connect(db_path)
    try:
        rows = con.execute(
            "select start_ms, open, close from bars where source='yahoo_1d' and symbol=? "
            "order by start_ms",
            (symbol,),
        ).fetchall()
    finally:
        con.close()
    bars = {}
    for ms, o, c in rows:
        day = datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")
        # 同じ日の行が2つあると、後の行で黙って上書きされ評価が変わるため止める
        if day in bars:
            raise ValueError(f"日足が重複しています: {symbol} {day}")
        bars[day] = {"open": float(o), "close": float(c)}
    return bars


# {
#   "責務": {"score": "1件の予想を、建てる日の始値から終値までの費用の後の値(bp)にする"},
#   "引数": {"rec": "予想の記録", "bar": "建てる日の始値と終値", "cost_bp": "往復の費用(bp)"},
#   "戻り値": {"net_bp": "費用の後の値(bp)。向きが当たれば正"}
# }
def score(rec: dict, bar: dict[str, float], cost_bp: float = COST_BP) -> float:
    ret_bp = (bar["close"] - bar["open"]) / bar["open"] * 1e4
    sign = 1.0 if rec["direction"] == "up" else -1.0
    return sign * ret_bp - cost_bp


# {
#   "責務": {"summarize": "評価済みの予想を、件数・平均・t値と判定にまとめる"},
#   "引数": {"nets": "費用の後の値(bp)の一覧"},
#   "戻り値": {"summary": "件数、平均、t値、判定(判定待ち/合格/不合格)"}
# }
def summarize(nets: list[float]) -> dict:
    n = len(nets)
    if n < 2:
        return {"n": n, "mean_net_bp": None, "t": None, "t_hac": None, "judgment": "判定待ち"}
    mean = sum(nets) / n
    var = sum((x - mean) ** 2 for x in nets) / (n - 1)
    t = mean / math.sqrt(var / n) if var > 0 else 0.0
    # 判定は依存を考えた t(Newey-West)で行う。日々の損益は独立とは限らないため
    t_hac = float(hac_tstat(nets)["t"])
    if n < MIN_TRADES:
        judgment = "判定待ち"
    else:
        judgment = "合格" if mean > 0 and t_hac >= 2 else "不合格"
    return {"n": n, "mean_net_bp": mean, "t": t, "t_hac": t_hac, "judgment": judgment}


# {
#   "責務": {"evaluate": "記録を読み、建てる日の値が揃ったものを銘柄ごとに評価して結果を書く"},
#   "処理": [
#     "銘柄ごとに日足を1回だけ読み、同じ評価の中で同じ値を使う",
#     "銘柄ごとに別々に件数・平均・t値・判定を出し、銘柄をまたいで合算しない"
#   ],
#   "引数": {},
#   "戻り値": {"by_symbol": "銘柄→件数、平均、t値、判定"}
# }
def evaluate() -> dict:
    recs, _ = read_ledger()
    bars_by_symbol: dict[str, dict] = {}
    nets_by_symbol: dict[str, list[float]] = {}
    rows = []
    for rec in recs:
        validate_record(rec)
        symbol = rec["symbol"]
        # 銘柄の日足は初めて使う時だけ読む(以前は既定値を毎回評価して読み直していた)
        if symbol not in bars_by_symbol:
            bars_by_symbol[symbol] = load_daily_bars(symbol)
        bar = bars_by_symbol[symbol].get(rec["day"])
        if bar is None:
            rows.append({**rec, "status": "未決済"})
            continue
        net = score(rec, bar)
        nets_by_symbol.setdefault(symbol, []).append(net)
        rows.append({**rec, "status": "決済", "net_bp": net})
    by_symbol = {sym: summarize(nets) for sym, nets in sorted(nets_by_symbol.items())}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"cost_bp": COST_BP, "by_symbol": by_symbol, "rows": rows},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return {"by_symbol": by_symbol}


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--symbol", required=True)
    a.add_argument("--day", required=True)
    a.add_argument("--direction", required=True, choices=["up", "down"])
    a.add_argument("--data-through", required=True)
    a.add_argument("--basis", required=True)
    sub.add_parser("evaluate")
    args = p.parse_args()
    if args.cmd == "add":
        rec = {
            "made_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "symbol": args.symbol,
            "day": args.day,
            "direction": args.direction,
            "data_through": args.data_through,
            "basis": args.basis,
        }
        add_record(rec)
        print("記録しました", rec)
    else:
        print(evaluate())


if __name__ == "__main__":
    main()
