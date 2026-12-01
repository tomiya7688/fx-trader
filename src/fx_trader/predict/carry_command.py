# {
#   "責務": {"carry_command": "carry-research。キャリー戦略が費用を引いて増えるかを測って表示する"},
#   "補足": [
#     "計算は carry にあります。ここは価格の読み込み、日足への集約、引数、表示です",
#     "読む価格は、最終確認の境目より前だけです。境目をまたぐ取引日も使いません",
#     "予測の設定(--predict-config)は、全体の引数を使います",
#     "スワップの値は未確認です。設定が空なら --swap-annual が必要です",
#     "設計は docs/features/carry-research.md です"
#   ]
# }
import argparse
import json
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from fx_trader.predict import carry
from fx_trader.predict.config import CarryConfig, PredictConfig
from fx_trader.storage import Store
from fx_trader.strategies.command import _boundary, _load

# 取得元ごとの日足の元になる足の時間幅(分)。最終確認の境目の取得に使う
_DAY_HORIZON_MIN = 1440
# 記録したスプレッドを使う取得元。fxcmの気配は参考値なので、仮定の割合を使う
_RECORDED_SPREAD_SOURCES = ("gmo_fx",)
_SOURCES = ("gmo_fx", "fxcm")
# 通貨ごとの短期金利の系列(FRED、OECDの月次の短期金利。単位は年率の%)
RATE_SERIES: dict[str, str] = {
    "USD": "IRSTCI01USM156N",
    "JPY": "IRSTCI01JPM156N",
    "EUR": "IRSTCI01EZM156N",
    "GBP": "IRSTCI01GBM156N",
    "AUD": "IRSTCI01AUM156N",
}


# {
#   "責務": {"add_parser": "carry-research のコマンドと引数を登録する"},
#   "引数": {"subparsers": "argparseのサブコマンドの登録先"},
#   "戻り値": {"parser": "登録したコマンドの引数の定義"},
#   "補足": ["--swap-annual は PAIR=LONG:SHORT か PAIR=RATE(買いRATE、売り-RATE)。複数回指定できる"]
# }
def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    parser = subparsers.add_parser(
        "carry-research", help="キャリー戦略(スワップ狙い)が費用を引いて増えるかを日足で測る"
    )
    parser.add_argument("--source", required=True, choices=_SOURCES, help="取得元")
    parser.add_argument(
        "--symbols", default=None, help="銘柄。カンマ区切り。省略は設定のスワップの表の銘柄"
    )
    parser.add_argument("--leverage", type=float, default=None, help="倍率。省略は設定の値")
    parser.add_argument(
        "--swap-annual",
        action="append",
        default=[],
        metavar="PAIR=RATE",
        help="スワップの年率を上書きする。PAIR=LONG:SHORT か PAIR=RATE(買いRATE、売り-RATE)",
    )
    parser.add_argument(
        "--rates-db",
        default=None,
        help="短期金利を読む外部データの保存先(external.sqlite3)。指定すると、日ごとの金利差でスワップを近似する",
    )
    parser.add_argument(
        "--swap-markup",
        type=float,
        default=0.005,
        help="金利差から引く業者の取り分(年率の割合。既定0.005)。--rates-db の時だけ使う",
    )
    parser.add_argument("--json", default=None, help="結果のJSONの書き出し先。-は標準出力")
    parser.set_defaults(run=_carry_research)
    return parser


# {
#   "責務": {"parse_swap_overrides": "--swap-annual の指定を、銘柄ごとの(買い, 売り)の年率にする"},
#   "処理": ["PAIR=LONG:SHORT か PAIR=RATE を読む", "RATEは買いRATE、売り-RATEとする"],
#   "引数": {"items": "指定の文字の一覧"},
#   "戻り値": {"swaps": "銘柄ごとの{long, short}"},
#   "エラー": {"ValueError": "形の違い、数でない、範囲外"}
# }
def parse_swap_overrides(items: list[str]) -> dict[str, dict[str, float]]:
    swaps: dict[str, dict[str, float]] = {}
    for item in items:
        pair, separator, text = item.partition("=")
        if not separator or not pair.strip() or not text.strip():
            raise ValueError(f"--swap-annual は PAIR=RATE の形にします: {item!r}")
        first, colon, second = text.partition(":")
        try:
            long = float(first)
            short = float(second) if colon else -long
        except ValueError as error:
            raise ValueError(f"--swap-annual の値が数ではありません: {item!r}") from error
        if not all(abs(rate) < 1 for rate in (long, short)):
            raise ValueError(f"--swap-annual は年率の割合(-1より大きく1未満)にします: {item!r}")
        swaps[pair.strip()] = {"long": long, "short": short}
    return swaps


# {
#   "責務": {"merge_swaps": "設定のスワップの表に、指定の上書きを重ねる"},
#   "引数": {"table": "設定の表", "overrides": "上書き"},
#   "戻り値": {"swaps": "銘柄ごとの(買い, 売り)の年率"}
# }
def merge_swaps(
    table: dict[str, dict[str, float]], overrides: dict[str, dict[str, float]]
) -> dict[str, tuple[float, float]]:
    merged = {**table, **overrides}
    return {pair: (row["long"], row["short"]) for pair, row in merged.items()}


# {
#   "責務": {"load_daily": "銘柄の価格を境目より前だけ読み、日足(終値とスプレッドの割合)にする"},
#   "処理": [
#     "境目より前の1分足を読む",
#     "日本時間7時の区切りの日足にし、境目をまたぐ日を捨てる",
#     "スプレッドは、記録のある取得元は日の中央値÷終値、他と欠けは設定の仮定の割合"
#   ],
#   "引数": {
#     "store": "保存先", "source": "取得元", "symbol": "銘柄", "end_ms": "読む終わり(含まない)",
#     "config": "予測の設定"
#   },
#   "戻り値": {"daily": "(日の番号, 終値, スプレッドの割合)。足がなければ長さ0"}
# }
def load_daily(
    store: Store, source: str, symbol: str, end_ms: int, config: PredictConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    series = _load(store, source, symbol, 0, end_ms, end_ms, config)
    days, close, spread = carry.daily_from_minutes(series.ts_ms, series.close, series.spread)
    keep = carry.complete_days_mask(days, end_ms)
    days, close, spread = days[keep], close[keep], spread[keep]
    assumed = config.carry.assumed_spread_rate
    if source in _RECORDED_SPREAD_SOURCES:
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = spread / close
        rate = np.where(np.isfinite(rate) & (rate > 0), rate, assumed)
    else:
        rate = np.full(len(days), assumed)
    return days, close, rate


# {
#   "責務": {"align_days": "銘柄ごとの日足を、全銘柄がそろう日だけにそろえる"},
#   "引数": {"daily": "銘柄ごとの(日の番号, 終値, スプレッドの割合)"},
#   "戻り値": {"aligned": "(共通の日の番号, 銘柄ごとの終値, 銘柄ごとのスプレッドの割合)"}
# }
def align_days(
    daily: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    common = None
    for days, _, _ in daily.values():
        common = days if common is None else np.intersect1d(common, days)
    if common is None:
        common = np.zeros(0, dtype=np.int64)
    closes, rates = {}, {}
    for pair, (days, close, rate) in daily.items():
        index = np.searchsorted(days, common)
        closes[pair], rates[pair] = close[index], rate[index]
    return common, closes, rates


# {
#   "責務": {"run_carry_research": "価格を読んで、3戦略を測り、結果の表を返す"},
#   "処理": [
#     "設定と上書きからスワップの表を作り、対象の銘柄を決める",
#     "最終確認の境目(銘柄のうち最も早い)より前の日足を読み、共通の日にそろえる",
#     "carry.evaluateで測る"
#   ],
#   "引数": {
#     "store": "保存先", "config": "予測の設定", "source": "取得元", "symbols": "銘柄かNone",
#     "leverage": "倍率かNone", "overrides": "スワップの上書き", "now_ms": "現在"
#   },
#   "戻り値": {"result": "carry.evaluateの結果に、条件を足した表"},
#   "エラー": {"ValueError": "スワップがない、価格がない、前半の最後の日がない"}
# }
def run_carry_research(
    store: Store,
    config: PredictConfig,
    *,
    source: str,
    symbols: list[str] | None,
    leverage: float | None,
    overrides: dict[str, dict[str, float]],
    now_ms: int,
    rates: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    markup: float = 0.005,
) -> dict:
    settings = _with_leverage(config.carry, leverage)
    swaps: dict = merge_swaps(settings.swap_annual, overrides)
    if rates is not None:
        if not symbols:
            raise ValueError("金利差で測る時は --symbols で銘柄を指定してください")
        swaps = {pair: (0.0, 0.0) for pair in symbols}
    pairs = symbols if symbols else sorted(swaps)
    missing = [pair for pair in pairs if pair not in swaps]
    if not pairs or missing:
        raise ValueError(
            f"スワップの年率がありません: {missing or '(銘柄なし)'}。"
            "設定の carry.swap_annual か --swap-annual で渡してください"
        )
    if source not in settings.first_half_end:
        raise ValueError(f"前半の最後の日の設定がありません: carry.first_half_end.{source}")
    end_ms = min(_boundary(store, pair, _DAY_HORIZON_MIN, config, now_ms) for pair in pairs)
    daily = {pair: load_daily(store, source, pair, end_ms, config) for pair in pairs}
    empty = [pair for pair, (days, _, _) in daily.items() if not len(days)]
    if empty:
        raise ValueError(f"価格がありません: {source} {empty}")
    days, closes, spread_rates = align_days(daily)
    if rates is not None:
        swaps = carry.rate_swaps(days, rates, pairs, markup)
    first_end = carry.day_of(date.fromisoformat(settings.first_half_end[source]))
    result = carry.evaluate(
        days,
        closes,
        spread_rates,
        swaps,
        settings,
        first_end,
        config.guard.alpha,
        config.guard.correction,
        config.adopt_win_day_ratio,
    )
    result["conditions"] = {
        "source": source,
        "symbols": pairs,
        "leverage": settings.leverage,
        "margin_yen": settings.margin_yen,
        "swap_annual": (
            {pair: "金利差から日ごとに近似" for pair in pairs}
            if rates is not None
            else {pair: list(swaps[pair]) for pair in pairs}
        ),
        "swap_markup": markup if rates is not None else None,
        "swap_verified": settings.verified and not overrides and rates is None,
        "first_day": carry.day_to_text(int(days[0])) if len(days) else None,
        "last_day": carry.day_to_text(int(days[-1])) if len(days) else None,
        "first_half_end": settings.first_half_end[source],
        "boundary_ms": end_ms,
        "spread": "記録" if source in _RECORDED_SPREAD_SOURCES else "仮定",
    }
    return result


# {
#   "責務": {"_with_leverage": "倍率を指定されたら、設定の倍率だけを差し替える"},
#   "引数": {"config": "キャリーの設定", "leverage": "倍率かNone"},
#   "戻り値": {"config": "キャリーの設定"},
#   "エラー": {"ValueError": "倍率が正でないか10を超える"}
# }
def _with_leverage(config: CarryConfig, leverage: float | None) -> CarryConfig:
    if leverage is None:
        return config
    if not 0 < leverage <= 10:
        raise ValueError("--leverage は0より大きく10以下にします")
    return replace(config, leverage=leverage)


# {
#   "責務": {"_yen": "円の値を、桁区切りの文字にする"},
#   "引数": {"value": "円"},
#   "戻り値": {"text": "表示する文字"}
# }
def _yen(value: float) -> str:
    return f"{value:+,.0f}円"


# {
#   "責務": {"_fmt": "値を書式にして表示し、ない値は「なし」にする"},
#   "引数": {"value": "値かNone", "spec": "書式"},
#   "戻り値": {"text": "表示する文字"}
# }
def _fmt(value: float | None, spec: str) -> str:
    return "なし" if value is None else f"{value:{spec}}"


# {
#   "責務": {"render": "測った結果を、戦略ごとの表の文にする"},
#   "処理": ["条件と注意を書く", "戦略ごとに全体、前後半、年ごと、判定を並べる"],
#   "引数": {"result": "run_carry_researchの結果"},
#   "戻り値": {"text": "表示する文"}
# }
def render(result: dict) -> str:
    cond = result["conditions"]
    lines = [
        f"キャリーの研究: {cond['source']} {','.join(cond['symbols'])}"
        f" 倍率{cond['leverage']:g} 担保{cond['margin_yen']:,.0f}円"
        f" 期間 {cond['first_day']} から {cond['last_day']} まで(最終確認の境目より前)",
        f"前半の最後の日: {cond['first_half_end']}  スプレッド: {cond['spread']}",
        f"試した数 {result['trials']}、tの下限 {result['t_min']:.2f}(補正後)",
    ]
    if not cond["swap_verified"]:
        lines.append(
            "注意: スワップの値は未確認です。結果は仮定の値での試算で、採用の根拠にしません"
        )
    for name, body in result["strategies"].items():
        whole, verdict = body["whole"], body["verdict"]
        lines.append(f"[{name}]")
        if not whole.get("days"):
            lines.append("  測る日がありません")
            continue
        lines.append(
            f"  年換算の収益 {whole['annual_return']:+.2%} ボラ {whole['annual_vol']:.2%}"
            f" シャープ {_fmt(whole['sharpe'], '.2f')} 最大の落ち込み {whole['max_drawdown']:.2%}"
            f" 最悪の日 {whole['worst_day']:+.2%} 勝ちの日 {whole['win_day_ratio']:.1%}"
        )
        lines.append(
            f"  損益 {_yen(whole['net_yen'])} = 価格 {_yen(whole['price_yen'])}"
            f" + スワップ {_yen(whole['swap_yen'])} - 費用 {whole['cost_yen']:,.0f}円"
            f"  t {_fmt(whole['t'], '.2f')}  損益が0になるスワップの年率"
            f" {_fmt(whole['break_even_swap_annual'], '.2%')}"
        )
        for label, key in (("前半", "first_half"), ("後半", "second_half")):
            part = body[key]
            lines.append(
                f"  {label}: {part.get('days', 0)}日 損益 {_yen(part.get('net_yen', 0.0))}"
                f" t {_fmt(part.get('t'), '.2f')}"
            )
        for row in body["yearly"]:
            lines.append(
                f"  {row['year']}: {row['days']}日 損益 {_yen(row['net_yen'])}"
                f" (価格 {_yen(row['price_yen'])} スワップ {_yen(row['swap_yen'])}"
                f" 費用 {row['cost_yen']:,.0f}円)"
            )
        lines.append(
            f"  判定: お金 {'合格' if verdict['money_ok'] else '不合格'}"
            f"(前後半とも正 {verdict['both_halves_positive']}、t {verdict['t_ok']})"
            f" / 勝ちの日 {'合格' if verdict['win_day_ok'] else '不合格'}"
        )
    return "\n".join(lines)


# {
#   "責務": {"_carry_research": "carry-research を実行し、表を表示して、--jsonがあればJSONを書く"},
#   "処理": ["設定を読む", "価格を読んで測る", "表を表示し、JSONを書く(-は標準出力)"],
#   "引数": {"context": "実行の情報", "args": "取得元、銘柄、倍率、スワップの上書きなどを含む引数"},
#   "戻り値": {"code": "成功は0、測れなければ1"},
#   "副作用": {"ファイル": "--jsonのファイルを書く"},
#   "エラー": {"ConfigError": "予測の設定が読めないか不正"}
# }
def _carry_research(context: Any, args: argparse.Namespace) -> int:
    from fx_trader.predict.config import load_predict_config

    config = load_predict_config(args.predict_config)
    symbols = [name.strip() for name in args.symbols.split(",")] if args.symbols else None
    try:
        overrides = parse_swap_overrides(args.swap_annual)
        rates = load_rates(Path(args.rates_db)) if args.rates_db else None
        with Store(context.config.db_path) as store:
            result = run_carry_research(
                store,
                config,
                source=args.source,
                symbols=symbols,
                leverage=args.leverage,
                overrides=overrides,
                now_ms=context.now_ms(),
                rates=rates,
                markup=args.swap_markup,
            )
    except ValueError as error:
        print(f"測れません: {error}", file=sys.stderr)
        return 1
    print(render(result))
    text = json.dumps(result, ensure_ascii=False, indent=2, default=_plain)
    if args.json == "-":
        print(text)
    elif args.json:
        Path(args.json).write_text(text, encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


# {
#   "責務": {"load_rates": "外部データの保存先から、通貨ごとの短期金利の月の値を読む"},
#   "処理": ["RATE_SERIESの系列を日付の順に読む", "%を割合にし、日付を日の番号にする"],
#   "引数": {"path": "external.sqlite3の場所"},
#   "戻り値": {"rates": "通貨ごとの(月の始めの日の番号, 年率の割合)の配列。値のない通貨は入らない"},
#   "エラー": {"ValueError": "保存先がない"}
# }
def load_rates(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    import sqlite3

    if not path.exists():
        raise ValueError(f"外部データの保存先がありません: {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rates = {}
        for currency, series_id in RATE_SERIES.items():
            rows = conn.execute(
                "SELECT date, value FROM series WHERE source='fred' AND series_id=? ORDER BY date",
                (series_id,),
            ).fetchall()
            if rows:
                days = np.array([carry.day_of(date.fromisoformat(d)) for d, _ in rows])
                values = np.array([v / 100 for _, v in rows], dtype=np.float64)
                rates[currency] = (days, values)
    finally:
        conn.close()
    return rates


# {
#   "責務": {"_plain": "JSONにできないnumpyの値を、Pythonの値にする"},
#   "引数": {"value": "値"},
#   "戻り値": {"plain": "Pythonの値"},
#   "エラー": {"TypeError": "変換できない型"}
# }
def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"JSONにできません: {type(value)}")
