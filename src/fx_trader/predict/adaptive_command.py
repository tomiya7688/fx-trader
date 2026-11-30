# {
#   "責務": {"adaptive_command": "従来の適応と、階層的な縮めの新しい適応を、同じ手続きで比べる"},
#   "補足": [
#     "行と前向きの予測は diagnose と同じ(make_folds、score_method)。従来は adaptive_run です",
#     "新しい適応は、複数銘柄をまたいで縮め、半減期、z、n0を内側の前向き検証で選びます",
#     "選ぶ候補の数は、試した数(guard.required_z)に数えます",
#     "暗号資産の証拠金の持ち越し費用は、従来と新しい適応の両方の費用に同じだけ足します",
#     "読む価格は、最終確認の境目より前だけです。--record の時だけ試行を書きます",
#     "設計は docs/features/adaptive-weighting.md です"
#   ]
# }
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from fx_trader.equities import trading_venue
from fx_trader.market_hours import Exchange
from fx_trader.predict.adaptive import (
    AdaptiveSettings,
    Panel,
    abstain_summary,
    margin_carry_bp,
    run_adaptive,
)
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import AdaptiveConfig, GuardConfig, PredictConfig, rate_of
from fx_trader.predict.diagnose import KEY_PREFIX, DiagnoseOptions, planned_keys
from fx_trader.predict.diagnose_command import _year_start, prior_diagnose_keys
from fx_trader.predict.diagnose_frame import Frame, build_frame
from fx_trader.predict.diagnose_methods import (
    DEFAULT_METHODS,
    MethodRegistry,
    default_registry,
    resolve_names,
)
from fx_trader.predict.diagnose_stages import (
    Judge,
    Scored,
    _active,
    _by_year,
    adaptive_run,
    is_edge,
    make_folds,
    scene_codes,
    score_method,
    summarize,
)
from fx_trader.predict.guard import DIAGNOSE_KIND
from fx_trader.predict.sessions import rule_of, venue_market
from fx_trader.storage import Store
from fx_trader.strategies.command import _boundary, _load

_DAY_MS = 86_400_000
_LEAD_DAYS = 45


# {
#   "責務": {"settings_from": "適応の設定から、AdaptiveSettingsを作る"},
#   "引数": {"config": "適応の設定", "select_z": "候補の成績の下限に使う倍率"},
#   "戻り値": {"settings": "AdaptiveSettings"}
# }
def settings_from(config: AdaptiveConfig, select_z: float) -> AdaptiveSettings:
    return AdaptiveSettings(
        hl_days=config.hl_days, z=config.z, n0=config.n0,
        select_half_life_days=config.select_half_life_days, select_z=select_z,
        select_min_rows=config.select_min_rows, min_weight=config.min_weight,
        warmup_days=config.warmup_days,
    )  # fmt: skip


# {
#   "責務": {"pool_keys": "新しい適応が検定する鍵(候補ごと)を、実行の前に並べる"},
#   "引数": {
#     "frame": "行(時間幅と間隔の鍵用)", "symbols": "銘柄", "methods": "手法",
#     "settings": "設定", "options": "診断の設定"
#   },
#   "戻り値": {"keys": "鍵の並び。同じ条件なら同じ鍵"}
# }
def pool_keys(frame, symbols, methods, settings: AdaptiveSettings, options) -> list[str]:
    suffix = f"{frame.horizon_min}|{frame.step_min}|{options.condition()}"
    pool = "+".join(methods)
    book = "+".join(symbols)
    return [
        f"{KEY_PREFIX}|adaptive_pool|{book}:{pool}:hl{c.hl_days:g}:z{c.z:g}:n0{c.n0:g}|{suffix}"
        for c in settings.combos()
    ]


# {
#   "責務": {"with_carry": "暗号資産の証拠金の取引先なら、持ち越し費用を行の費用に足す"},
#   "処理": ["取引先が持ち越し費用の対象なら、決済が日本時間の区切りをまたぐ行の費用に足す"],
#   "引数": {"frame": "行", "config": "適応の設定", "venue": "取引先", "enabled": "引くか"},
#   "戻り値": {"frame": "費用を足した行。対象でなければ同じ行", "mean_bp": "足した費用の平均(bp)"}
# }
def with_carry(frame: Frame, config: AdaptiveConfig, venue: str, enabled: bool):
    if not enabled or venue not in config.margin_carry_venues or not len(frame.ts_ms):
        return frame, 0.0
    extra = margin_carry_bp(
        frame.ts_ms,
        frame.avail_ms,
        rate=config.margin_carry_rate,
        hour_jst=config.margin_carry_hour_jst,
    )
    return replace(frame, cost_bp=frame.cost_bp + extra), float(extra.mean())


# {
#   "責務": {"_parts": "選んだ手法ごとの取引の損益、費用、年月、年を、行ごとに集める"},
#   "引数": {"frame": "行", "items": "手法の予測", "choice": "行ごとの手法の番号。-1は建てない"},
#   "戻り値": {"parts": "gross、cost、month、year、method"}
# }
def _parts(frame: Frame, items: Sequence[Scored], choice: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.flatnonzero((choice >= 0) & np.isfinite(frame.ret_bp))
    gross = np.array([np.sign(items[choice[i]].score[i]) * frame.ret_bp[i] for i in rows])
    return {
        "gross": gross, "cost": frame.cost_bp[rows], "month": frame.month[rows],
        "year": frame.year[rows], "method": choice[rows],
    }  # fmt: skip


# {
#   "責務": {"_row": "取引をまとめて、取引数、見送り、費用後の成績、年ごとの値にする"},
#   "引数": {
#     "parts": "_partsの結果の並び(銘柄ごと)", "candidates": "候補の行の数", "judge": "判定",
#     "options": "診断の設定", "names": "手法の名前"
#   },
#   "戻り値": {"row": "trades、candidates、abstained、abstain_share、summary、by_year、edge"}
# }
def _row(parts, candidates, judge, options, names) -> dict[str, Any]:
    merged = {
        key: np.concatenate([p[key] for p in parts]) if parts else np.zeros(0)
        for key in ("gross", "cost", "month", "year", "method")
    }
    count = int(len(merged["gross"]))
    row: dict[str, Any] = {
        "trades": count, "candidates": int(candidates), "abstained": int(candidates - count),
        "abstain_share": (candidates - count) / candidates if candidates else 0.0,
        "summary": None, "by_year": {}, "edge": False, "years": 0, "years_positive": 0,
        "share_by_method": {},
    }  # fmt: skip
    if not count:
        return row
    row["summary"] = summarize(
        merged["gross"], merged["cost"], merged["month"], judge, options.min_months
    )
    net = merged["gross"] - merged["cost"]
    row["by_year"] = _by_year(merged["year"], net, options.min_year_trades)
    row["years"] = len(row["by_year"])
    row["years_positive"] = sum(1 for v in row["by_year"].values() if v["net_bp"] > 0)
    row["edge"] = is_edge(row["summary"], options.min_trades)
    row["share_by_method"] = {
        name: int((merged["method"] == m).sum()) for m, name in enumerate(names)
    }
    return row


# {
#   "責務": {"compare_adaptive": "複数銘柄の行で、従来の適応と新しい適応を同じ手続きで比べる"},
#   "処理": [
#     "銘柄ごとに、前向きの手法の予測を作る",
#     "従来: 銘柄ごとに adaptive_run(固定の半減期とn0、zごと)を回し、銘柄を合わせた成績も出す",
#     "新しい: 銘柄をまたぐ階層的な縮めと、候補の内側の検証で、建てる手法と見送りの理由を出す",
#     "候補の数と鍵を試した数に数え、補正の水準で判定する"
#   ],
#   "引数": {
#     "frames": "銘柄から行の表", "methods": "手法の名前。なければ組み込みの全部",
#     "options": "診断の設定", "registry": "手法の登録", "prior_keys": "記録済みの鍵",
#     "guard": "関門の設定", "adaptive": "適応の設定", "progress": "進み具合の関数"
#   },
#   "戻り値": {"result": "old、new、comparison、trial_keys、trial_count、z、symbols、methods"},
#   "エラー": {"ValueError": "行がない、使える手法がない"}
# }
def compare_adaptive(
    frames: Mapping[str, Frame],
    *,
    methods: Sequence[str] | None = None,
    options: DiagnoseOptions | None = None,
    registry: MethodRegistry | None = None,
    prior_keys: Sequence[str] = (),
    guard: GuardConfig | None = None,
    adaptive: AdaptiveConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    options = options or DiagnoseOptions()
    guard = guard or GuardConfig()
    adaptive = adaptive or AdaptiveConfig()
    registry = registry or default_registry()
    if not frames or not all(len(f.ts_ms) for f in frames.values()):
        raise ValueError("行がありません")
    symbols = list(frames)
    names = list(DEFAULT_METHODS if methods is None else methods)
    built = {s: registry.build(f, names) for s, f in frames.items()}
    used = [n for n in names if all(n in built[s][0] for s in symbols)]
    if not used:
        raise ValueError("全銘柄で使える手法がありません")
    first = frames[symbols[0]]
    base_settings = settings_from(adaptive, adaptive.select_z)
    keys = list(
        dict.fromkeys(
            [*planned_keys(first, used, ["adaptive"], options),
             *pool_keys(first, symbols, used, base_settings, options)]
        )
    )  # fmt: skip
    trials = len(set(prior_keys) | set(keys))
    judge = Judge(guard, max(1, trials))
    settings = settings_from(adaptive, max(adaptive.select_z, judge.z))
    folds, scored = {}, {}
    for symbol, frame in frames.items():
        folds[symbol] = make_folds(frame, options)
        scored[symbol] = {}
        for name in used:
            say(f"前向きの予測 {symbol} {name}")
            scored[symbol][name] = score_method(frame, folds[symbol], built[symbol][0][name])
    items = {s: list(scored[s].values()) for s in symbols}
    ok = {s: bool(folds[s]) for s in symbols}
    result: dict[str, Any] = {
        "symbols": symbols, "methods": used,
        "rows": {s: int(len(frames[s].ts_ms)) for s in symbols},
        "trial_keys": keys, "trial_count": int(judge.trials), "z": judge.z,
        "alpha": guard.alpha, "correction": guard.correction,
        "candidates": settings.trial_count(), "select_z": settings.select_z,
        "cost": {s: float(frames[s].cost_bp.mean()) for s in symbols},
        "horizon_min": first.horizon_min, "step_min": first.step_min, "old": {}, "new": {},
        "comparison": {}, "note": None,
    }  # fmt: skip
    if not any(ok.values()):
        result["note"] = (
            f"データ不足: 学習{options.min_train_rows}行と"
            f"検証{options.min_test_rows}行がそろう年がありません"
        )
        return result
    say("従来の適応")
    old_rows = []
    for z in options.adaptive_z:
        parts, candidates = [], 0
        for s in symbols:
            if not ok[s]:
                continue
            choice, cand = adaptive_run(frames[s], scored[s], folds[s], options, z)
            parts.append(_parts(frames[s], items[s], choice))
            candidates += int(cand.sum())
        row = _row(parts, candidates, judge, options, used)
        old_rows.append({"z": float(z)} | row)
    result["old"] = {"hl_days": options.hl_days, "n0": options.n0, "runs": old_rows}
    say("新しい適応")
    panels, maps = [], {}
    for s in symbols:
        if not ok[s]:
            continue
        frame = frames[s]
        scene = scene_codes(frame, folds[s])
        keep = np.flatnonzero(scene >= 0)
        active = np.stack([_active(frame, item, options)[keep] for item in items[s]])
        sign = np.stack([np.sign(item.score)[keep] for item in items[s]])
        net = sign * frame.ret_bp[keep][None, :] - frame.cost_bp[keep][None, :]
        panels.append(
            Panel(
                s, frame.ts_ms[keep], frame.avail_ms[keep], scene[keep], active, net,
                frame.ret_bp[keep],
            )
        )  # fmt: skip
        maps[s] = keep
    run = run_adaptive(panels, settings)
    parts, by_symbol = [], {}
    for k, panel in enumerate(panels):
        choice = np.full(len(frames[panel.symbol].ts_ms), -1, dtype=int)
        choice[maps[panel.symbol]] = run.choice[k]
        parts.append(_parts(frames[panel.symbol], items[panel.symbol], choice))
        one = abstain_summary(replace_result(run, k))
        by_symbol[panel.symbol] = {"trades": one["trades"], "abstain_share": one["share"]}
    summary = abstain_summary(run)
    row = _row(parts, summary["candidates"], judge, options, used)
    row["abstain_by_reason"] = summary["by_reason"]
    row["by_symbol"] = by_symbol
    row["combo_use"] = _combo_use(run, settings)
    result["new"] = row
    base = [r["summary"]["net_bp"] if r["summary"] else 0.0 for r in old_rows]
    new_net = row["summary"]["net_bp"] if row["summary"] else 0.0
    result["comparison"] = {
        "new_net_bp": new_net, "old_net_bp": base,
        "delta_net_bp": [new_net - b for b in base],
        "new_abstain_share": row["abstain_share"],
        "old_abstain_share": [r["abstain_share"] for r in old_rows],
        "new_years_positive": f"{row['years_positive']}/{row['years']}",
        "old_years_positive": [f"{r['years_positive']}/{r['years']}" for r in old_rows],
        "edge": bool(row["edge"]),
    }  # fmt: skip
    return result


# {
#   "責務": {"replace_result": "銘柄1つ分だけの結果にする(銘柄ごとの見送りの数を数えるため)"},
#   "引数": {"run": "結果", "k": "銘柄の番号"},
#   "戻り値": {"result": "1銘柄の結果"}
# }
def replace_result(run, k):
    return type(run)([run.choice[k]], [run.state[k]], [run.combo[k]], run.combos)


# {
#   "責務": {"_combo_use": "選ばれた候補の使われた回数を、半減期、z、n0の組ごとに数える"},
#   "引数": {"run": "結果", "settings": "設定"},
#   "戻り値": {"table": "候補の名前から回数"}
# }
def _combo_use(run, settings: AdaptiveSettings) -> dict[str, int]:
    chosen = np.concatenate(run.combo) if run.combo else np.zeros(0, dtype=int)
    table = {}
    for number, c in enumerate(settings.combos()):
        count = int((chosen == number).sum())
        if count:
            table[f"hl{c.hl_days:g}/z{c.z:g}/n0{c.n0:g}"] = count
    return table


# {
#   "責務": {"run_compare_adaptive": "価格を読んで従来と新しい適応を比べ、記録する"},
#   "処理": [
#     "最終確認の境目より前の足を読み、銘柄ごとに行を作る",
#     "持ち越し費用(暗号資産の証拠金の取引先)を、行の費用に足す",
#     "記録済みの鍵と合わせて試した数を決め、比べる",
#     "record=Trueなら、試した数と要約を試行に保存する"
#   ],
#   "引数": {
#     "store": "価格と記録の保存先", "config": "予測の設定", "source": "取得元", "symbols": "銘柄",
#     "horizon_min": "時間幅", "now_ms": "現在", "from_year": "行の開始の年",
#     "methods": "追加の手法",
#     "max_rows": "行数の上限", "carry": "持ち越し費用を引くか", "record": "保存するか",
#     "exchanges": "取引所の表", "progress": "進み具合の関数", "feature_groups": "特徴の群",
#     "options": "診断の設定", "hl_days": "従来の半減期"
#   },
#   "戻り値": {"result": "compare_adaptiveの結果に、取得元と費用の条件を足したもの"},
#   "副作用": {"データベース": "recordの時だけ、試行を1件追加する"},
#   "エラー": {"ValueError": "足がない、手数料や時間幅の設定がない"}
# }
def run_compare_adaptive(
    store: Store,
    config: PredictConfig,
    *,
    source: str,
    symbols: Sequence[str],
    horizon_min: int,
    now_ms: int,
    from_year: int | None = None,
    hl_days: float = 60.0,
    methods: Sequence[str] = (),
    max_rows: int | None = None,
    carry: bool = True,
    record: bool = False,
    exchanges: Mapping[str, Exchange] | None = None,
    progress: Callable[[str], None] | None = None,
    feature_groups: Sequence[str] | None = None,
    options: DiagnoseOptions | None = None,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    if not symbols:
        raise ValueError("銘柄がありません")
    names = [*DEFAULT_METHODS, *(n for n in resolve_names(methods) if n not in DEFAULT_METHODS)]
    if horizon_min not in config.step_minutes:
        raise ValueError(f"時間幅の設定がありません: {horizon_min}")
    first_ms = 0 if from_year is None else _year_start(from_year)
    options = replace(
        options or DiagnoseOptions(), hl_days=hl_days, from_year=from_year, max_rows=max_rows
    )
    frames, carried = {}, {}
    for symbol in symbols:
        venue = trading_venue(source, symbol)
        if venue not in config.fee_rates:
            raise ValueError(f"手数料の設定がありません: {venue}")
        end_ms = _boundary(store, symbol, horizon_min, config, now_ms)
        say(f"価格の読み込み {symbol}")
        series = _load(
            store, source, symbol, max(0, first_ms - _LEAD_DAYS * _DAY_MS), end_ms, end_ms, config
        )
        if not len(series.ts_ms):
            raise ValueError(f"価格がありません: {source} {symbol}")
        rule = rule_of(source, symbol, exchanges, config.sessions)
        costs = Costs(
            rate_of(config.fee_rates, config.fx_conversion_rates, venue), config.slippage_spreads
        )
        frame = build_frame(
            series, horizon_min=horizon_min, step_min=config.step_minutes[horizon_min],
            costs=costs,
            groups=tuple(feature_groups) if feature_groups is not None else config.feature_groups,
            rule=rule, market=venue_market(venue) if rule.exchange is None else None,
            from_ms=first_ms, end_ms=end_ms, max_rows=max_rows, atr_multiple=config.atr_multiple,
        )  # fmt: skip
        frames[symbol], carried[symbol] = with_carry(frame, config.adaptive, venue, carry)
    prior: set[str] = set()
    for symbol in symbols:
        prior |= prior_diagnose_keys(store.trials(), symbol=symbol, horizon_min=horizon_min)
    result = compare_adaptive(
        frames, methods=names, options=options, registry=default_registry(),
        prior_keys=sorted(prior), guard=config.guard, adaptive=config.adaptive, progress=progress,
    )  # fmt: skip
    result |= {
        "source": source, "carry_bp_mean": carried, "carry_enabled": bool(carry),
        "confirm_used": False, "holdout_used": False,
    }  # fmt: skip
    if record:
        last = max((int(f.ts_ms[-1]) for f in frames.values()), default=0)
        low = min((int(f.ts_ms[0]) for f in frames.values()), default=0)
        store.save_trial(
            {
                "kind": DIAGNOSE_KIND, "status": "ok", "reason": None, "now_ms": now_ms,
                "source": source, "symbol": symbols[0], "horizon_min": horizon_min,
                "step_min": config.step_minutes[horizon_min], "tried": result["trial_count"],
                "trial_keys": result["trial_keys"],
                "periods": {"test_first_ms": low, "test_last_ms": last},
                "conditions": {
                    "stages": ["adaptive_pool"], "methods": result["methods"],
                    "symbols": list(symbols), "from_year": from_year, "max_rows": max_rows,
                    "hl_days": hl_days, "carry": bool(carry), "candidates": result["candidates"],
                    "alpha": result["alpha"], "correction": result["correction"],
                },
                "summary": {"edge": result["comparison"].get("edge", False),
                            "comparison": result["comparison"]},
                "confirm_used": False, "holdout_used": False,
            }
        )  # fmt: skip
    return result


# {
#   "責務": {"_f": "数値を表示用の文字にする"},
#   "引数": {"value": "値かNone", "digits": "小数の桁", "sign": "符号を付けるか"},
#   "戻り値": {"text": "文字。Noneは-"}
# }
def _f(value, digits: int = 2, sign: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


# {
#   "責務": {"_line": "1行の成績を、表示の文にする"},
#   "引数": {"label": "名前", "row": "_rowの結果"},
#   "戻り値": {"text": "文"}
# }
def _line(label: str, row: Mapping[str, Any]) -> str:
    s = row["summary"]
    body = (
        "取引なし"
        if s is None
        else f"費用前 {_f(s['gross_bp'], 2, True)} 費用 {_f(s['cost_bp'])} 差引 "
        f"{_f(s['net_bp'], 2, True)}bp 月別t {_f(s['t'], 1, True)} "
        f"下限 {_f(s['lower_bp'], 2, True)}"
    )
    return (
        f"  {label}: 取引 {row['trades']} (見送り {row['abstained']}/{row['candidates']}"
        f"={row['abstain_share']:.0%}) {body} プラスの年 {row['years_positive']}/{row['years']}"
        f"{' 優位あり' if row['edge'] else ''}"
    )


# {
#   "責務": {"render_compare": "比較の結果を、画面に出す表にする"},
#   "処理": ["従来(zごと)と新しい適応の成績、見送りの割合と理由、年ごとの差引を表にする"],
#   "引数": {"result": "compare_adaptiveの結果"},
#   "戻り値": {"text": "複数行の文"}
# }
def render_compare(result: Mapping[str, Any]) -> str:
    lines = [
        f"銘柄 {', '.join(result['symbols'])}、時間幅 {result['horizon_min']}分、手法 "
        f"{', '.join(result['methods'])}",
        f"試した数 {result['trial_count']}(うち選ぶ候補 {result['candidates']})、補正の倍率z "
        f"{result['z']:.2f}、候補選びの下限z {result['select_z']:.2f}",
    ]
    if result.get("carry_enabled") is not None:
        mean = ", ".join(f"{k} {v:.2f}bp" for k, v in result.get("carry_bp_mean", {}).items())
        lines.append(
            f"持ち越し費用: {'引く' if result['carry_enabled'] else '引かない'}"
            f"(平均の足した費用 {mean or '-'})"
        )
    if result["note"]:
        lines.append(result["note"])
        return "\n".join(lines)
    old = result["old"]
    lines.append(f"== 従来(半減期{old['hl_days']:g}日、n0={old['n0']:g}を固定)")
    lines += [_line(f"z={r['z']:g}", r) for r in old["runs"]]
    new = result["new"]
    lines.append("== 新しい適応(階層的な縮め、半減期・z・n0を内側の前向き検証で選ぶ)")
    lines.append(_line("新しい", new))
    lines += [f"    見送りの理由 {why}: {count}" for why, count in new["abstain_by_reason"].items()]
    lines.append("    選ばれた候補: " + ", ".join(f"{k} {v}" for k, v in new["combo_use"].items()))
    for symbol, one in new["by_symbol"].items():
        lines.append(f"    {symbol}: 取引 {one['trades']} 見送りの割合 {one['abstain_share']:.0%}")
    years = sorted({y for r in [*old["runs"], new] for y in r["by_year"]})
    if years:
        lines.append("== 年ごとの差引(bp、取引数)")
        for label, row in [*((f"従来z={r['z']:g}", r) for r in old["runs"]), ("新しい", new)]:
            cells = " ".join(
                f"{y}:{row['by_year'][y]['net_bp']:+.2f}({row['by_year'][y]['n']})"
                for y in years
                if y in row["by_year"]
            )
            lines.append(f"  {label}: {cells}")
    cmp = result["comparison"]
    lines.append(
        f"差(新しい−従来、bp): {', '.join(_f(d, 2, True) for d in cmp['delta_net_bp'])}"
        f"、新しい: {'優位あり' if cmp['edge'] else '優位なし'}"
    )
    return "\n".join(lines)
