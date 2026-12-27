"""予想の物差しを実行して、結果を results/scoreboard と設計書の表に積み上げる。

設計は docs/features/prediction-scoreboard.md。注文は送らない。保存データは読むだけ。
実行(共通キューの gpu-training に登録する):
  python scripts/research/scoreboard_run.py --db <保存データ> --cache <作業フォルダ>
"""

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
import tomllib
from dataclasses import fields, replace
from pathlib import Path

import numpy as np

from fx_trader.macro import macro_store, parse_macro
from fx_trader.predict import context, cot, ensemble, meta_gate, regime_parts
from fx_trader.predict import scoreboard as sb
from fx_trader.predict.macro import LEAD_MS, load_macro, macro_matrix
from fx_trader.predict.trend_duration import TrendConfig, trend_columns
from fx_trader.predict.series import (
    Series,
    load_equity_series,
    load_series,
    spread_from_table,
    spread_table,
)
from fx_trader.storage import Store

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "features" / "prediction-scoreboard.md"
DEFAULT_CONFIG = ROOT / "config" / "scoreboard.toml"
BEGIN, END = "<!-- scoreboard:begin -->", "<!-- scoreboard:end -->"
# 控えに入れる配列。関係・局面・局面の部品・外部の日足・BTC・建玉の列は市場や取得元から毎回作るので、控えない
_ARRAYS = [
    f.name
    for f in fields(sb.Rows)
    if f.name
    not in (
        "horizon_min",
        "step_min",
        "cross",
        "regime",
        "macro",
        "btc",
        "cot",
        "trend",
        "regime_parts",
    )
]


# {
#   "責務": {"_ms": "日付の文字列をUTCのミリ秒にする"},
#   "引数": {"day": "YYYY-MM-DD"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"money_interval": "日の損益(bp)の平均と95%区間を、かたまりの再標本化で出す"},
#   "処理": ["有限の日が無ければ空の辞書を返す"],
#   "引数": {"money": "日ごとの損益(bp)"},
#   "戻り値": {"interval": "mean、low、high。日が無ければ空"}
# }
def money_interval(money) -> dict:
    try:
        mean, low, high = sb.paired_block_interval(money)
    except ValueError:
        return {}
    return {"mean": mean, "low": low, "high": high}


# {
#   "責務": {"updates_doc": "実行の結果で、設計書の表と今の版の記録を更新してよいかを返す"},
#   "処理": ["全市場を測り、かつ既定の設定(版の正本)で実行した時だけ更新する。時間幅などの別の設定の比較は、表を上書きしない"],
#   "引数": {"names": "測った市場", "config": "設定", "path": "使った設定のファイル"},
#   "戻り値": {"update": "更新してよければTrue"}
# }
def updates_doc(names: list[str], config: dict, path: Path) -> bool:
    return names == list(config["markets"]) and path.resolve() == DEFAULT_CONFIG.resolve()


# {
#   "責務": {"_require_bars":"銘柄の足が1本もなければ止める(保存データの欠けで組が抜けたまま測らない)"},
#   "引数": {"series": "1分足", "symbol": "銘柄"},
#   "戻り値": {"series": "同じ1分足"},
#   "エラー": ["足がなければValueError"],
#   "補足": ["足があっても抜けが多く、行が1つも作れない銘柄は止めず、行の数を表に出す"]
# }
def _require_bars(series: Series, symbol: str) -> Series:
    if not len(series.ts_ms):
        raise ValueError(f"{symbol} の足がありません。保存データを確かめます")
    return series


# {
#   "責務": {"load_rows": "1銘柄の行を、作業フォルダの控えから読むか、保存データから作る"},
#   "処理": ["条件のハッシュを名前にした、行のある控えがあれば読む", "なければ足を読んで行を作り、控える"],
#   "エラー": ["足が1本もなければValueError(組が欠けたまま測らない)"],
#   "引数": {"config": "条件", "name": "市場の名前", "number": "銘柄の番号", "db": "保存データ", "cache": "作業フォルダ", "weekend_closed": "指標の条件で為替の週末を数えないか"},
#   "戻り値": {"rows": "行"}
# }
def load_rows(
    config: dict, name: str, number: int, db: Path, cache: Path, weekend_closed: bool = False
) -> sb.Rows:
    market = config["markets"][name]
    symbol = market["symbols"][number]
    horizon, step = config["horizon_min"], config["step_min"]
    spec = [market["source"], symbol, market["start"], config["end"], horizon, step, config["groups"],
            market["spread_percentile"], market.get("assumed_spread_rate", 0), weekend_closed]  # fmt: skip
    code = (ROOT / "src/fx_trader/predict/features.py").read_bytes()
    key = hashlib.sha256(json.dumps(spec).encode() + code).hexdigest()[:16]
    path = cache / f"rows-{name}-{symbol}-{key}.npz"
    if path.exists():
        with np.load(path) as saved:
            kept = sb.Rows(**{k: saved[k] for k in _ARRAYS}, horizon_min=horizon, step_min=step)
        # 空の控えは信用せず、保存データから作り直して足の有無を確かめる
        if len(kept.ts_ms):
            return kept
    series = read_series(config, name, number, db)
    rows = sb.make_rows(
        series, horizon, step, config["groups"], name, number, weekend_closed=weekend_closed
    )
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: getattr(rows, k) for k in _ARRAYS})
    return rows


# {
#   "責務": {"read_series": "1銘柄の1分足を、登録した期間だけ保存データから読む"},
#   "処理": ["市場の設定のスプレッドの扱いに合わせて読む"],
#   "エラー": ["足が1本もなければValueError"],
#   "引数": {"config": "条件", "name": "市場の名前", "number": "銘柄の番号", "db": "保存データ"},
#   "戻り値": {"series": "1分足"}
# }
def read_series(config: dict, name: str, number: int, db: Path) -> Series:
    market = config["markets"][name]
    symbol = market["symbols"][number]
    store = Store.read_only(db, busy_timeout_s=60)
    start, end = _ms(market["start"]), _ms(config["end"])
    if market.get("assumed_spread_rate"):
        # 気配の記録がない取得元は、価格に対する割合のスプレッドを仮定する
        series = load_equity_series(
            store, market["source"], symbol, start, end, market["assumed_spread_rate"]
        )
    elif market["spread_percentile"]:
        table = spread_table(store, market["source"], symbol, market["spread_percentile"])
        assumed = spread_from_table(table, f"{market['source']} {symbol}")
        series = load_series(store, market["source"], symbol, start, end, assumed)
    else:
        series = load_series(store, market["source"], symbol, start, end, prefer_quotes=True)
    return _require_bars(series, symbol)


# {
#   "責務": {"add_context": "市場の全銘柄の足から関係と局面の列を作り、行に付ける"},
#   "引数": {"config": "条件", "name": "市場の名前", "db": "保存データ", "parts": "銘柄ごとの行"},
#   "戻り値": {"parts": "列を付けた行"}
# }
def add_context(config: dict, name: str, db: Path, parts: list) -> list:
    symbols = config["markets"][name]["symbols"]
    series = [read_series(config, name, i, db) for i in range(len(symbols))]
    return context.attach(parts, context.market_context(name, symbols, series))


# {
#   "責務": {"add_btc": "版7のBTCの列を、為替の行に付ける"},
#   "処理": ["為替の組の足と、暗号資産の市場のBTC_JPYの足を同じ登録の期間で読み、列を作って付ける"],
#   "引数": {"config": "条件", "db": "保存データ", "parts": "為替の銘柄ごとの行"},
#   "戻り値": {"parts": "btcの列を付けた行"}
# }
def add_btc(config: dict, db: Path, parts: list) -> list:
    symbols = config["markets"]["fx"]["symbols"]
    fx = [read_series(config, "fx", i, db) for i in range(len(symbols))]
    number = config["markets"]["crypto"]["symbols"].index("BTC_JPY")
    btc = read_series(config, "crypto", number, db)
    grid, values, _ = context.btc_columns(symbols, fx, btc)
    return context.attach_btc(parts, grid, values)


# {
#   "責務": {"add_cot": "版8の建玉の偏りの列を、為替の行に付ける"},
#   "処理": [
#     "建玉のCSVから、終わりより前の報告日の行だけを読む",
#     "組ごとに、予測の時刻で利用できる最新の値(cot.pair_values)を1列にする(欠けはnan、行は落とさない)"
#   ],
#   "引数": {"config": "条件(cotの表を含む)", "path": "建玉のCSV", "parts": "為替の銘柄ごとの行"},
#   "戻り値": {"parts": "cotの列を付けた行"},
#   "エラー": {"ValueError": "建玉の行がない"}
# }
def add_cot(config: dict, path: Path, parts: list) -> list:
    rows = cot.load_cot(path, before=dt.date.fromisoformat(config["end"]))
    if not rows:
        raise ValueError(f"建玉の行がありません: {path}")
    spec = config["cot"]
    out = []
    for symbol, part in zip(config["markets"]["fx"]["symbols"], parts, strict=True):
        values = cot.pair_values(
            rows, symbol, part.ts_ms, spec["delays"], max_age_days=spec["max_age_days"]
        )
        out.append(replace(part, cot=values[:, None].astype(np.float32)))
    return out


# {
#   "責務": {"attach_trend": "判断時点ごとの流れの列を、予測の時刻以前の最後の判断時点の値として各銘柄の行へ付ける"},
#   "処理": [
#     "設定の固定値（trendの表）で、判断時点×銘柄×列を作る（trend_columns）",
#     "行の時刻以前の最後の格子の足を求め、その足を含む判断時点（格子の番号を間隔で割った値）の値を使う",
#     "格子より前の行は欠けにし、行は落とさない。銘柄の番号は parts の位置と同じ"
#   ],
#   "引数": {
#     "config": "条件(trendの表を含む)", "grid_ms": "格子の時刻", "close": "格子×銘柄の終値(欠けはNaN)",
#     "parts": "銘柄ごとの行(位置が銘柄の番号)"
#   },
#   "戻り値": {"parts": "trendの列を付けた行"}
# }
def attach_trend(config: dict, grid_ms: np.ndarray, close: np.ndarray, parts: list) -> list:
    spec = config["trend"]
    step = spec["step"]
    cfg = TrendConfig(**{k: v for k, v in spec.items() if k != "step"})
    values = trend_columns(close, cfg, step)
    out = []
    for i, part in enumerate(parts):
        at = np.searchsorted(grid_ms, part.ts_ms, side="right") - 1
        # 判断時点は格子の番号の間隔の倍数の足。その時点の値は、行の時刻までに分かっている
        taken = values[np.maximum(at, 0) // step, i].astype(np.float32).copy()
        taken[at < 0] = np.nan
        out.append(replace(part, trend=taken))
    return out


# {
#   "責務": {"add_trend": "版9の流れの列を、為替の行に付ける（為替の組の1時間足から作る）"},
#   "処理": ["為替の組の足を、設定の登録期間（終わりの前）で読み、1時間の格子の終値を作って attach_trend に渡す"],
#   "引数": {"config": "条件", "db": "保存データ", "parts": "為替の銘柄ごとの行"},
#   "戻り値": {"parts": "trendの列を付けた行"}
# }
def add_trend(config: dict, db: Path, parts: list) -> list:
    symbols = config["markets"]["fx"]["symbols"]
    fx = [read_series(config, "fx", i, db) for i in range(len(symbols))]
    grid, close = context.hourly_closes(fx)
    return attach_trend(config, grid, close, parts)


# {
#   "責務": {"add_regime_parts": "版10の局面の部品の列を、行に付ける"},
#   "処理": [
#     "^VIXと^GSPCの日足を、終わりより前だけ日足の保存先から読む",
#     "銘柄ごとの1分足を登録の期間で読み、regime_parts.regime_part_columnsで列を作る"
#   ],
#   "引数": {
#     "config": "条件(regime_partsとmacroの表を含む)", "name": "市場の名前", "db": "保存データ",
#     "macro_db": "日足の保存先(yahoo_aux)", "parts": "銘柄ごとの行"
#   },
#   "戻り値": {"parts": "regime_partsの列を付けた行"},
#   "エラー": {"ValueError": "日足の保存先がない"}
# }
def add_regime_parts(config: dict, name: str, db: Path, macro_db: Path, parts: list) -> list:
    wanted = {symbol: config["macro"][symbol] for symbol in ("^VIX", "^GSPC")}
    with macro_store(macro_db) as store:
        if store is None:
            raise ValueError(f"外部市場の日足の保存先がありません: {macro_db}")
        daily = load_macro(store, parse_macro(wanted).values(), 0, _ms(config["end"]))
    out = []
    for number, part in enumerate(parts):
        series = read_series(config, name, number, db)
        values = regime_parts.regime_part_columns(series, part.ts_ms, daily, config["regime_parts"])
        out.append(replace(part, regime_parts=values))
    return out


# {
#   "責務": {"add_macro": "外部市場の日足の列(版6のmacro)を、予測の時刻ごとに行へ付ける"},
#   "処理": [
#     "設定の系列を読み、日足の保存先から終わりの前の日足だけを読む",
#     "各行の予測の時刻に確定済みの最新の日足だけで列を作る(欠けはnan、行は落とさない)"
#   ],
#   "引数": {
#     "config": "条件(macroの系列を含む)", "macro_db": "日足の保存先(yahoo_aux)",
#     "parts": "銘柄ごとの行"
#   },
#   "戻り値": {"parts": "macroの列を付けた行"},
#   "エラー": {"ValueError": "保存先に日足がない系列がある"}
# }
def add_macro(config: dict, macro_db: Path, parts: list) -> list:
    specs = list(parse_macro(config["macro"]).values())
    end = _ms(config["end"])
    start = min(_ms(market["start"]) for market in config["markets"].values())
    with macro_store(macro_db) as store:
        if store is None:
            raise ValueError(f"外部市場の日足の保存先がありません: {macro_db}")
        daily = load_macro(store, specs, start - LEAD_MS, end)
    return [replace(part, macro=macro_matrix(daily, part.ts_ms)) for part in parts]


# {
#   "責務": {"judge": "登録順に版を基準と比べ、採否と今の版を決める"},
#   "処理": [
#     "againstがあればその版と、無ければその時点の今の版と比べる",
#     "採用した版を今の版にする(複数なら登録順で後の版)",
#     "取引日がそろわない版は、不採用にして理由を残す"
#   ],
#   "引数": {"specs": "設定の版の一覧(先頭が始まりの今の版)", "daily": "版と市場ごとの日の指標", "names": "市場"},
#   "戻り値": ["判定の一覧", "今の版の名前"]
# }
def judge(specs: list[dict], daily: dict, names: list[str]) -> tuple[list[dict], str]:
    champion = specs[0]["name"]
    decisions = []
    for spec in specs[1:]:
        against = spec.get("against", champion)
        try:
            by_market = {m: sb.compare(daily[against][m], daily[spec["name"]][m]) for m in names}
        except ValueError as error:
            # 版どうしで取引日がそろわない時は、採否を出さず理由を記録して続ける(円と区間は出る)
            decisions.append(
                {"variant": spec["name"], "against": against, "adopted": False,
                 "reasons": [f"比べられません: {error}"], "difference": {}}
            )  # fmt: skip
            print(f"判定 {spec['name']} 対 {against}: 比べられません", flush=True)
            continue
        adopted, reasons = sb.decide(by_market, spec["targets"])
        decisions.append(
            {"variant": spec["name"], "against": against, "adopted": adopted,
             "reasons": reasons, "difference": by_market}
        )  # fmt: skip
        print(f"判定 {spec['name']} 対 {against}: {adopted} {reasons}", flush=True)
        if adopted:
            champion = spec["name"]
    return decisions, champion


# {
#   "責務": {"_symbol_row_lines": "銘柄ごとの作った行の数を、表の前の行にする"},
#   "引数": {"market": "市場の実行の記録"},
#   "戻り値": {"lines": "Markdownの行。記録に数がなければ空"}
# }
def _symbol_row_lines(market: dict) -> list[str]:
    counts = market.get("symbol_rows")
    if not counts:
        return []
    shown = "、".join(f"{symbol} {rows}" for symbol, rows in counts.items())
    return [
        f"作った行: {shown}（学習に使う期間を含む全期間。0は、足の抜けで行が作れない銘柄です）。",
        "",
    ]


# {
#   "責務": {"table_text": "1回の実行の結果を、設計書に入れるMarkdownの表にする"},
#   "引数": {"run": "実行の記録"},
#   "戻り値": {"text": "表"}
# }
def table_text(run: dict) -> str:
    lines = [
        f"最後の実行: {run['logged_at']}（版{run['version']}、コミット `{run['commit']}`、{run['device']}）。",
        "",
    ]
    for name, market in run["markets"].items():
        lines += [
            f"### {name}（{market['from']}から{market['to']}の検証、{market['rows']}行）",
            "",
            *_symbol_row_lines(market),
            "| 版 | 値幅の誤差bp（基準との比） | 範囲の損失bp（被覆） | ブライア（AUC） | 上位10%の正解率 | 日の損益bp（日の勝率、取引） | 直近365日の日の損益bp（勝率） |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for variant, s in market["variants"].items():
            year = s["recent"]["365"]
            lines.append(
                f"| `{variant}` | {s['size_err']:.2f}（{s['size_skill']:+.1%}） "
                f"| {s['pinball']:.2f}（{s['coverage']:.0%}） | {s['brier']:.4f}（{s['auc']:.3f}） "
                f"| {s['top10_accuracy']:.1%} | {s['money_per_day_bp']:+.2f}（{s['win_days']:.1%}、{s['trades']}） "
                f"| {year['money_per_day_bp']:+.2f}（{year['win_days']:.1%}） |"
            )
        lines += [
            "",
            f"元手{run['capital_jpy']:,.0f}円、倍率{market['leverage']:g}倍の建玉で、毎日同じ建玉（複利なし）。",
            "",
            "| 版 | 日の勝率（Wilson下限） | 日シャープ | 最大の下落bp | 直近90/180/365日の日の損益bp | 直近90/180/365日の日の勝率 | 自信の較正のずれ（ECE） | 全期間の円 | 最悪の日の円 | 最大の落ち込みの円 | 直近365日の円 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for variant, s in market["variants"].items():
            r, y = s["recent"], s["yen"]
            lines.append(
                f"| `{variant}` | {s['win_days']:.1%}（{s['win_days_low']:.1%}） | {s['daily_sharpe']:+.3f} "
                f"| {s['max_drawdown_bp']:.0f} "
                f"| {r['90']['money_per_day_bp']:+.2f} / {r['180']['money_per_day_bp']:+.2f} / {r['365']['money_per_day_bp']:+.2f} "
                f"| {r['90']['win_days']:.0%} / {r['180']['win_days']:.0%} / {r['365']['win_days']:.0%} "
                f"| {s['calibration']['ece']:.4f} | {y['all']['total_jpy']:+,.0f} | {y['all']['worst_day_jpy']:+,.0f} "
                f"| {y['all']['max_drawdown_jpy']:,.0f} | {y['365']['total_jpy']:+,.0f} |"
            )
        lines.append("")
    lines += ["### 判定", "", "| 版 | 比べた相手 | 判定 | 理由 |", "| --- | --- | --- | --- |"]
    for item in run["decisions"]:
        word = "採用" if item["adopted"] else "不採用"
        lines.append(
            f"| `{item['variant']}` | `{item['against']}` | {word} | {'、'.join(item['reasons'])} |"
        )
    lines += ["", f"今の版: `{run['champion']}`"]
    return "\n".join(lines)


# {
#   "責務": {"coverage_entry": "行を足す直しの1市場の判定と、元手の円をまとめる"},
#   "引数": {"base": "今の版の予想", "candidate": "行を足した予想", "capital": "元手(円)", "leverage": "物差しの倍率"},
#   "戻り値": {"entry": "report、summary(base、candidate、added)、yen(倍率ごとのbase、candidate、added)"}
# }
def coverage_entry(
    base: sb.Predictions, candidate: sb.Predictions, capital: float, leverage: float
) -> dict:
    added = sb.split_added(base, candidate)[2]
    parts = {"base": base, "candidate": candidate, "added": added}
    daily = {key: sb.daily_metrics(value) for key, value in parts.items()}
    return {
        "report": sb.coverage_report(base, candidate),
        "summary": {key: sb.summarize(value) for key, value in parts.items()},
        "yen": {
            f"{multiple:g}": {
                key: sb.yen_windows(value, capital, multiple) for key, value in daily.items()
            }
            for multiple in sorted({1.0, float(leverage)})
        },
    }


# {
#   "責務": {"run_coverage": "登録した行を足す直しを実行して、判定を記録する"},
#   "処理": ["今の版を、今の数え方の行と週末を数えない行の両方で学び直す", "予想を作業フォルダへ控え、判定と円を結果へ書く"],
#   "引数": {"config": "条件", "name": "直しの名前", "args": "コマンドの引数", "learner": "学習の道具", "record": "実行の記録"},
#   "戻り値": {"path": "結果のファイル"},
#   "エラー": {"KeyError": "登録にない名前"}
# }
def run_coverage(config: dict, name: str, args, learner: sb.Learner, record: dict) -> Path:
    found = {item["name"]: item for item in config["coverage"]}[name]
    spec = {item["name"]: item for item in config["variants"]}[found["base"]]
    variant = sb.variant_from_spec(spec)
    record.update(name=name, base=found["base"], markets={})
    for market_name in found["markets"]:
        market = config["markets"][market_name]
        folds = sb.FoldConfig(market["train_days"], market["calibrate_days"], market["test_days"])
        cost = sb.CostConfig(
            market["fee_per_side"], market["slippage_spreads"], market["holding_per_day"]
        )
        predictions = []
        for label, closed in (("base", False), ("candidate", found["weekend_closed"])):
            started = time.time()
            parts = [
                load_rows(config, market_name, i, args.db, args.cache, closed)
                for i in range(len(market["symbols"]))
            ]
            print(
                f"{market_name} {label}: 行 {sum(len(p.ts_ms) for p in parts)} ({time.time() - started:.0f}秒)",
                flush=True,
            )
            started = time.time()
            predictions.append(
                sb.run_market(parts, variant, folds, _ms(config["end"]), cost, learner)
            )
            sb.save_predictions(
                args.cache / f"pred-{market_name}-{name}-{label}.npz", predictions[-1]
            )
            print(f"{market_name} {label}: 学習と予想 ({time.time() - started:.0f}秒)", flush=True)
        entry = coverage_entry(*predictions, config["capital_jpy"], market["leverage_limit"])
        span = [
            str(np.datetime64(int(t), "ms").astype("datetime64[D]"))
            for t in predictions[1].ts_ms[[0, -1]]
        ]
        entry.update({"from": span[0], "to": span[1]})
        record["markets"][market_name] = entry
        report = entry["report"]
        print(
            f"判定 {name} {market_name}: 足す={report['add_rows']} 建てる={report['trade_added']} {report['reasons']}",
            flush=True,
        )
    path = (
        args.out / "coverage" / f"{name}-{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%SZ')}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    return path


# {
#   "責務": {"main": "全部の版を実行して、記録と表を書く"},
#   "引数": {},
#   "戻り値": []
# }
# {
#   "責務": {"run_meta_gate": "控えた基準の版の予想に見送りの門を重ねて測り、結果を保存する"},
#   "処理": ["市場ごとに控えた予想を読む(無ければ止める)", "終わりの日より後の行があれば止める", "判定と入力のハッシュを書く"],
#   "引数": {"config": "設定", "names": "市場の一覧", "args": "実行の引数"},
#   "戻り値": {"path": "結果のファイル名"}
# }
def run_meta_gate(config: dict, names: list[str], args) -> str:
    section = dict(config["meta_gate"])
    version, base, judged = (section.pop(k) for k in ("version", "base", "judged_market"))
    gate = meta_gate.GateConfig(**section)
    prefix = "pred-ens" if config.get("seeds") else "pred"
    found = {
        "logged_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "version": version,
        "base": base,
        "judged_market": judged,
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "markets": {},
    }
    for name in names:
        market = config["markets"][name]
        kept = args.cache / f"{prefix}-{name}-{base}.npz"
        p = sb.load_predictions(kept)
        if p.ts_ms.max() >= _ms(config["end"]):
            raise SystemExit(f"{kept.name}: 終わりの日より後の行があります")
        entry = meta_gate.evaluate_gate(
            p, config["horizon_min"], gate, config["capital_jpy"], market["leverage_limit"]
        )
        entry["input_sha256"] = hashlib.sha256(kept.read_bytes()).hexdigest()
        daily = sb.daily_metrics(p)
        entry["base_full_yen"] = sb.yen_windows(
            daily, config["capital_jpy"], market["leverage_limit"]
        )["all"]
        found["markets"][name] = entry
    found["passed"] = found["markets"].get(judged, {}).get("passed")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "meta_gate.json"
    path.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return path.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--macro-db",
        type=Path,
        default=None,
        help="外部市場の日足の保存先(yahoo_aux)。macroの版に要る",
    )
    parser.add_argument("--cot", type=Path, default=None, help="建玉のCSV。cotの版に要る")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--markets", default="")
    parser.add_argument("--coverage", default="", help="登録した行を足す直しだけを実行する")
    parser.add_argument(
        "--reuse", action="store_true", help="作業フォルダに控えた予想があれば学ばずに読む"
    )
    parser.add_argument(
        "--meta-gate", action="store_true", help="控えた予想に見送りの門を重ねて測る(学び直さない)"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "scoreboard")
    args = parser.parse_args()
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    names = [m for m in args.markets.split(",") if m] or list(config["markets"])
    if args.meta_gate:
        print(f"done {run_meta_gate(config, names, args)}")
        return
    if args.db is None:
        raise SystemExit("--db が要ります")
    # BTCの列は為替の行だけのものなので、版7は為替に絞って測る(設計書の版7)
    if any(spec.get("btc") for spec in config["variants"]) and not args.coverage:
        if names != ["fx"]:
            raise SystemExit("btcの版は --markets fx で実行します")
    if any(spec.get("cot") for spec in config["variants"]) and not args.coverage:
        if names != ["fx"] or args.cot is None:
            raise SystemExit("cotの版は --markets fx と --cot(建玉のCSV)で実行します")
    if any(spec.get("trend") for spec in config["variants"]) and not args.coverage:
        if names != ["fx"]:
            raise SystemExit("trendの版は --markets fx で実行します")
    learner = sb.Learner(device=args.device)
    # 版4: 学習の道具を固定し、登録した種の予想を平均する(設計書の版4)
    seeds = config.get("seeds", [])
    learners = [sb.Learner(device=args.device, seed=seed) for seed in seeds]
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    run = {
        "logged_at": dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "version": config["version"],
        "capital_jpy": config["capital_jpy"],
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "commit": commit,
        "device": learner.used,
        "seeds": seeds,
        "markets": {},
        "decisions": [],
    }
    if args.coverage:
        del run["markets"], run["decisions"]
        print(f"done {run_coverage(config, args.coverage, args, learner, run).name}")
        return
    daily: dict[str, dict] = {}
    for name in names:
        market = config["markets"][name]
        started = time.time()
        parts = [
            load_rows(config, name, i, args.db, args.cache) for i in range(len(market["symbols"]))
        ]
        print(
            f"{name}: 行 {sum(len(p.ts_ms) for p in parts)} ({time.time() - started:.0f}秒)",
            flush=True,
        )
        folds = sb.FoldConfig(market["train_days"], market["calibrate_days"], market["test_days"])
        cost = sb.CostConfig(
            market["fee_per_side"], market["slippage_spreads"], market["holding_per_day"]
        )
        if any(spec.get("cross") or spec.get("regime") for spec in config["variants"]):
            started = time.time()
            parts = add_context(config, name, args.db, parts)
            print(f"{name}: 関係と局面の列 ({time.time() - started:.0f}秒)", flush=True)
        if any(spec.get("btc") for spec in config["variants"]):
            started = time.time()
            parts = add_btc(config, args.db, parts)
            print(f"{name}: BTCの列 ({time.time() - started:.0f}秒)", flush=True)
        if any(spec.get("cot") for spec in config["variants"]):
            parts = add_cot(config, args.cot, parts)
        if any(spec.get("trend") for spec in config["variants"]):
            started = time.time()
            parts = add_trend(config, args.db, parts)
            print(f"{name}: 流れの列 ({time.time() - started:.0f}秒)", flush=True)
        if any(spec.get("regime_parts") for spec in config["variants"]):
            if args.macro_db is None:
                raise SystemExit("regime_partsの版には --macro-db(yahoo_aux)が要ります")
            started = time.time()
            parts = add_regime_parts(config, name, args.db, args.macro_db, parts)
            print(f"{name}: 局面の部品の列 ({time.time() - started:.0f}秒)", flush=True)
        if any(spec.get("macro") for spec in config["variants"]):
            # 外部の日足は市場によらないので、版に要る時だけ日足の保存先を必須にする
            if args.macro_db is None:
                raise SystemExit("macroの版には --macro-db(yahoo_aux)が要ります")
            started = time.time()
            parts = add_macro(config, args.macro_db, parts)
            print(f"{name}: 外部市場の日足の列 ({time.time() - started:.0f}秒)", flush=True)
        # 抜けの多い銘柄は行が作れないので、銘柄ごとの作った行の数を記録と表に残す
        counts = {s: len(p.ts_ms) for s, p in zip(market["symbols"], parts, strict=True)}
        entry = {"variants": {}, "leverage": market["leverage_limit"], "symbol_rows": counts}
        for spec in config["variants"]:
            variant = sb.variant_from_spec(spec)
            started = time.time()
            # 平均した予想は、1回の学習の控えと混ぜない
            prefix = "pred-ens" if learners else "pred"
            kept = args.cache / f"{prefix}-{name}-{variant.name}.npz"
            if args.reuse and kept.exists():
                found = sb.load_predictions(kept)
            elif learners:
                found = ensemble.run_averaged(
                    parts, variant, folds, _ms(config["end"]), cost, learners, config["learner"]
                )
            else:
                found = sb.run_market(parts, variant, folds, _ms(config["end"]), cost, learner)
            entry["variants"][variant.name] = sb.summarize(found)
            # 分解(恒常の指示21)のために、予想そのものを作業フォルダへ控える
            sb.save_predictions(kept, found)
            daily.setdefault(variant.name, {})[name] = sb.daily_metrics(found)
            # 元手10万円の円。倍率は上限いっぱい(為替20倍、暗号資産2倍。恒常の指示22)
            entry["variants"][variant.name]["yen"] = sb.yen_windows(
                daily[variant.name][name], config["capital_jpy"], market["leverage_limit"]
            )
            entry["variants"][variant.name]["money_interval"] = money_interval(
                daily[variant.name][name]["money"]
            )
            span = [
                str(np.datetime64(int(t), "ms").astype("datetime64[D]"))
                for t in found.ts_ms[[0, -1]]
            ]
            entry.update({"from": span[0], "to": span[1], "rows": int(len(found.ts_ms))})
            s = entry["variants"][variant.name]
            print(
                f"{name} {variant.name}: size_err={s['size_err']:.3f} pinball={s['pinball']:.3f} "
                f"brier={s['brier']:.4f} auc={s['auc']:.3f} money={s['money_per_day_bp']:+.3f} "
                f"win={s['win_days']:.3f} ({time.time() - started:.0f}秒)",
                flush=True,
            )
        run["markets"][name] = entry
    run["decisions"], champion = judge(config["variants"], daily, names)
    run["champion"] = champion
    # 記録は追記だけ。市場を絞った実行は、表と今の版を更新しない
    full = updates_doc(names, config, args.config)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    (args.out / "runs").mkdir(parents=True, exist_ok=True)
    (args.out / "runs" / f"{stamp}.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    brief = {k: run[k] for k in ("logged_at", "version", "commit", "device", "champion")}
    brief.update(run=f"runs/{stamp}.json", full=full,
                 decisions=[{k: d[k] for k in ("variant", "against", "adopted")} for d in run["decisions"]])  # fmt: skip
    with (args.out / "history.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(brief, ensure_ascii=False) + "\n")
    if full:
        (args.out / "champion.json").write_text(
            json.dumps(
                {"champion": champion, "run": f"runs/{stamp}.json",
                 "markets": {m: run["markets"][m]["variants"][champion] for m in names}},
                ensure_ascii=False, indent=1,
            ),
            encoding="utf-8", newline="\n",
        )  # fmt: skip
        text = DOC.read_text(encoding="utf-8")
        head, rest = text.split(BEGIN)
        tail = rest.split(END)[1]
        DOC.write_text(
            f"{head}{BEGIN}\n{table_text(run)}\n{END}{tail}", encoding="utf-8", newline="\n"
        )
    print(f"done champion={champion}")


if __name__ == "__main__":
    main()
