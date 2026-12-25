# {
#   "責務": {"fetch_equity_splits": "株・ETFの分割の日と比を、Yahooのchart API(events=split)から銘柄ごとに1回取って保存する"},
#   "処理": [
#     "accumulate.toml の株式の銘柄(jp・us)を読む",
#     "銘柄ごとに1回だけ取得する(間隔は RateLimiter で空ける)",
#     "分割の出来事のうち end より前の日だけを残す(保留期間の分割は保存せず、件数だけ数える)",
#     "config/equity_splits.json に、出典・取得日・銘柄ごとの分割を書く"
#   ],
#   "引数": {"out": "出力先のJSONのパス", "end": "読んでよい最後の日の次の日(既定は 2026-08-29)"},
#   "戻り値": {"exit_code": "成功は0、取得に失敗した銘柄があれば1"},
#   "副作用": ["Yahooの公開APIへ銘柄数分の通信をする", "出力のJSONを書く"],
#   "エラー": {"SourceError": "応答の形が違う時は、その銘柄を失敗として記録し、保存しない"},
#   "補足": [
#     "User-Agentは fx-trader の名前だけ。個人情報はURLにもヘッダにも入れない",
#     "保留期間(2026-08-29以降)の分割は、値を保存せず件数だけ記録する"
#   ]
# }
from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import tomllib  # noqa: E402

from fx_trader.http import RateLimiter, get_json  # noqa: E402
from fx_trader.sources import yahoo  # noqa: E402

# 取得の範囲。株式の日足の保存範囲(2021年12月〜)を覆う長さ
SPLIT_RANGE = "10y"
# 銘柄の間隔(秒)。1銘柄1回の取得で十分なので、間隔は長めに空ける
GAP_S = 4.0
# 測定の終わり。この日以降の分割は保存しない(保留期間)
DEFAULT_END = "2026-08-29"
# 手で足す項目。取得のたびに上書きせず、前回の値を残す（例: 1321.T の調整の倍率）
MANUAL_FIELDS = ("調整の倍率", "調整の倍率の根拠")


# {
#   "責務": {"_equity_symbols": "accumulate.toml から株式・ETFの銘柄を市場ごとに返す"},
#   "処理": ["[markets.jp] と [markets.us] の symbols を読む"],
#   "引数": {"config": "設定ファイルのパス"},
#   "戻り値": {"symbols": "市場名 → 銘柄の一覧"},
#   "エラー": {"KeyError": "設定に市場が無い"}
# }
def _equity_symbols(config: Path) -> dict[str, list[str]]:
    data = tomllib.loads(config.read_text(encoding="utf-8"))
    return {m: list(data["markets"][m]["symbols"]) for m in ("jp", "us")}


# {
#   "責務": {"_splits_before": "チャートの応答から、end より前の分割の一覧を作る"},
#   "処理": [
#     "events.splits の各出来事について、日付と比を取る",
#     "日付が end 以上の出来事は、保存せず件数だけ数える"
#   ],
#   "引数": {"result": "応答の結果の1件", "end": "読んでよい最後の日の次の日(YYYY-MM-DD)"},
#   "戻り値": {"kept": "保存する分割の一覧", "held": "保留期間の分割の件数"},
#   "エラー": {"ValueError": "比が0以下、または日付が読めない出来事は、その件を飛ばす"}
# }
def _splits_before(result: dict, end: str) -> tuple[list[dict], int]:
    events = result.get("events")
    splits = events.get("splits") if isinstance(events, dict) else None
    kept: list[dict] = []
    held = 0
    if not isinstance(splits, dict):
        return kept, held
    end_day = date.fromisoformat(end)
    for event in splits.values():
        try:
            day = datetime.fromtimestamp(int(event["date"]), tz=UTC).date()
            numerator = float(event["numerator"])
            denominator = float(event["denominator"])
        except KeyError, TypeError, ValueError, OverflowError:
            continue
        if numerator <= 0 or denominator <= 0:
            continue
        if day >= end_day:
            held += 1
            continue
        kept.append(
            {
                "date": day.isoformat(),
                "numerator": numerator,
                "denominator": denominator,
                "ratio": numerator / denominator,
            }
        )
    kept.sort(key=lambda row: row["date"])
    return kept, held


# {
#   "責務": {"_keep_manual_fields": "前回の表で手で足した調整の倍率と根拠を、新しい取得結果へ移す"},
#   "処理": [
#     "前回の表の銘柄ごとに、MANUAL_FIELDS の項目（調整の倍率、その根拠）を取り出す",
#     "新しい取得結果に同じ銘柄があり、その項目が無い時だけ移す",
#     "取得した分割・失敗の記録は新しい取得結果のまま残す"
#   ],
#   "引数": {
#     "previous": "前回の config/equity_splits.json の 銘柄 の辞書（無ければ空の辞書）",
#     "fresh": "今回の取得結果（銘柄 → 情報）"
#   },
#   "戻り値": {"merged": "手の項目を移した後の取得結果（fresh を書き換えて返す）"},
#   "副作用": [],
#   "エラー": {}
# }
def _keep_manual_fields(previous: dict, fresh: dict) -> dict:
    for symbol, info in fresh.items():
        old = previous.get(symbol, {})
        for key in MANUAL_FIELDS:
            if key in old and key not in info:
                info[key] = old[key]
    return fresh


# {
#   "責務": {"main": "株式・ETFの分割を銘柄ごとに1回取り、JSONに保存する"},
#   "処理": [
#     "設定から銘柄を読む",
#     "銘柄ごとに chart API を events=split で1回呼ぶ",
#     "end より前の分割だけを残し、結果を書く"
#   ],
#   "引数": {"argv": "コマンドライン引数(--out、--end)"},
#   "戻り値": {"exit_code": "0か1"},
#   "副作用": ["Yahoo へ通信する", "config/equity_splits.json を書く"],
#   "エラー": {"YahooThrottled": "429が続いた銘柄は失敗として記録する"}
# }
def main(argv: list[str]) -> int:
    out = ROOT / "config" / "equity_splits.json"
    end = DEFAULT_END
    args = list(argv)
    while args:
        flag = args.pop(0)
        if flag == "--out":
            out = Path(args.pop(0))
        elif flag == "--end":
            end = args.pop(0)
        else:
            raise SystemExit(f"知らない引数です: {flag}")
    symbols = _equity_symbols(ROOT / "config" / "accumulate.toml")
    get = get_json
    limiter = RateLimiter(GAP_S)
    report: dict[str, dict] = {}
    failed: list[str] = []
    for market, names in symbols.items():
        for symbol in names:
            try:
                payload = get(
                    yahoo.BASE_URL + symbol,
                    {"interval": "1d", "range": SPLIT_RANGE, "events": yahoo.EVENTS},
                    limiter=limiter,
                    user_agent=yahoo.USER_AGENT,
                    retries=0,
                )
                result = yahoo._result(payload, symbol)
            except Exception as error:  # 取得の失敗は銘柄ごとに記録し、他の銘柄は続ける
                failed.append(symbol)
                report[symbol] = {"market": market, "error": type(error).__name__}
                continue
            kept, held = _splits_before(result, end)
            report[symbol] = {"market": market, "splits": kept, "held_after_end": held}
    payload_out = {
        "取得日": datetime.now(tz=UTC).date().isoformat(),
        "出典": "Yahoo Finance chart API(非公式)。events=split、range=" + SPLIT_RANGE,
        "読んでよい最後の日の次の日": end,
        "銘柄": report,
    }
    # 前回の表で手で足した項目（調整の倍率など）を消さないため、保存の前に移す
    if out.exists():
        previous = json.loads(out.read_text(encoding="utf-8")).get("銘柄", {})
        report = _keep_manual_fields(previous, report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"銘柄 {len(report)}件、失敗 {len(failed)}件 → {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
