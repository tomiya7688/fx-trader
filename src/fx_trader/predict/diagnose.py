# {
#   "責務": {"diagnose": "診断の4段階を行にかけ、優位の有無と試した数をまとめる"},
#   "補足": [
#     "行は diagnose_frame.build_frame が作ります。この段階では価格を読みません",
#     "試した数は、今回の鍵と記録済みの鍵の重複を除いた数です。判定の前に予定の鍵で数えます",
#     "優位ありは、費用後の損益(または偏り)が、試した数で補正した水準を超えた時だけです",
#     "設計は docs/features/diagnose.md です"
#   ]
# }
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

import numpy as np

from fx_trader.predict.config import GuardConfig
from fx_trader.predict.diagnose_frame import Frame
from fx_trader.predict.diagnose_methods import (
    ABSTAINING_METHODS,
    DEFAULT_METHODS,
    PROBABILITY_METHODS,
    MethodRegistry,
    default_registry,
)
from fx_trader.predict.diagnose_stages import (
    SCENE_COUNT,
    DiagnoseOptions,
    Judge,
    adaptive_stage,
    decile_stage,
    ic_stage,
    make_folds,
    scene_stage,
    score_method,
)

STAGES = ("ic", "decile", "scene", "adaptive")
# 鍵の先頭と、試行の種類
KEY_PREFIX = "diagnose"

__all__ = [
    "DEFAULT_METHODS",
    "STAGES",
    "DiagnoseOptions",
    "diagnose",
    "planned_keys",
    "render",
    "to_json",
    "trial_keys_for",
]


# {
#   "責務": {"planned_keys": "今回の実行で検定する対象の鍵を、実行の前に並べる"},
#   "処理": [
#     "icは特徴ごとと、日本時間の24の時ごと",
#     "decileは手法×両端の割合、sceneは手法×場面、adaptiveは倍率ごと"
#   ],
#   "引数": {"frame": "行", "methods": "使う手法の名前", "stages": "段階", "options": "設定"},
#   "戻り値": {"keys": "鍵の並び。同じ条件なら同じ鍵"},
#   "補足": ["鍵には、時間幅、予測の間隔、行と学習の条件を含めます。条件が違えば別の検定です"]
# }
def planned_keys(
    frame: Frame, methods: Sequence[str], stages: Iterable[str], options: DiagnoseOptions
) -> list[str]:
    suffix = f"{frame.horizon_min}|{frame.step_min}|{options.condition()}"
    chosen = set(stages)
    keys: list[str] = []

    def add(stage: str, item: str) -> None:
        keys.append(f"{KEY_PREFIX}|{stage}|{item}|{suffix}")

    if "ic" in chosen:
        for name in frame.names:
            add("ic", f"feature:{name}")
        for hour in range(24):
            add("ic", f"hour:{hour}")
    if "decile" in chosen:
        for method in methods:
            for share in options.shares:
                add("decile", f"{method}:{share:g}")
    if "scene" in chosen:
        for method in methods:
            for code in range(SCENE_COUNT):
                add("scene", f"{method}:{code}")
    if "adaptive" in chosen:
        pool = "+".join(methods)
        for z in options.adaptive_z:
            add("adaptive", f"{pool}:hl{options.hl_days:g}:z{z:g}")
    return keys


# {
#   "責務": {"trial_keys_for": "planned_keysの別名。結果と試行の記録に使う鍵を返す"},
#   "引数": {"frame": "行", "methods": "手法", "stages": "段階", "options": "設定"},
#   "戻り値": {"keys": "鍵の並び"}
# }
def trial_keys_for(frame, methods, stages, options: DiagnoseOptions) -> list[str]:
    return planned_keys(frame, methods, stages, options)


# {
#   "責務": {"diagnose": "指定の段階を行にかけ、結果の辞書を返す"},
#   "処理": [
#     "手法を登録から作り、必要な列がない手法は理由つきで飛ばす",
#     "今回検定する鍵と記録済みの鍵から試した数Nを決め、補正の水準を求める",
#     "検証の年ごとに手法を前向きに学習し、段階ごとに結果と優位の有無を求める"
#   ],
#   "引数": {
#     "frame": "行", "methods": "使う手法の名前。なければ組み込みの全部", "stages": "段階",
#     "options": "設定", "registry": "手法の登録。なければ標準", "prior_keys": "記録済みの鍵",
#     "guard": "関門の設定(αと補正の方法)", "progress": "進み具合の文を受け取る関数",
#     "return_scores": "Trueなら、予測と分け方を_scores、_foldsに入れる(テスト用)"
#   },
#   "戻り値": {"result": "stages、methods、各段階、verdict、trial_keys、trial_count、z"},
#   "エラー": {"ValueError": "知らない段階か手法"}
# }
def diagnose(
    frame: Frame,
    *,
    methods: Sequence[str] | None = None,
    stages: Sequence[str] = STAGES,
    options: DiagnoseOptions | None = None,
    registry: MethodRegistry | None = None,
    prior_keys: Iterable[str] = (),
    guard: GuardConfig | None = None,
    progress: Callable[[str], None] | None = None,
    return_scores: bool = False,
) -> dict[str, Any]:
    say = progress or (lambda _: None)
    options = options or DiagnoseOptions()
    guard = guard or GuardConfig()
    registry = registry or default_registry()
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:
        raise ValueError(f"知らない段階です: {unknown}。使える段階: {', '.join(STAGES)}")
    chosen = [stage for stage in STAGES if stage in stages]
    names = list(DEFAULT_METHODS if methods is None else methods)
    needs_methods = any(stage != "ic" for stage in chosen)
    used, skipped = registry.build(frame, names) if needs_methods else ({}, {})
    keys = planned_keys(frame, list(used) if needs_methods else names, chosen, options)
    trials = len(set(prior_keys) | set(keys))
    judge = Judge(guard, max(1, trials))
    result: dict[str, Any] = {
        "stages": chosen,
        "methods": {"used": list(used), "skipped": skipped},
        "options": asdict(options),
        "rows": int(len(frame.ts_ms)),
        "valid_rows": int(np.isfinite(frame.ret_bp).sum()),
        "period": {
            "first_ms": int(frame.ts_ms[0]) if len(frame.ts_ms) else None,
            "last_ms": int(frame.ts_ms[-1]) if len(frame.ts_ms) else None,
        },
        "horizon_min": frame.horizon_min,
        "step_min": frame.step_min,
        "cost": {"mean_bp": float(frame.cost_bp.mean()) if len(frame.cost_bp) else None},
        "trial_keys": keys,
        "trial_count": int(judge.trials),
        "z": judge.z,
        "alpha": guard.alpha,
        "correction": guard.correction,
    }
    if "ic" in chosen:
        say("段階 ic")
        result["ic"] = ic_stage(frame, options, judge)
    folds, scored = [], {}
    if needs_methods:
        folds = make_folds(frame, options)
        for name, fit in used.items():
            say(f"前向きの予測 {name}")
            scored[name] = score_method(frame, folds, fit, name in ABSTAINING_METHODS)
    for stage, run in (
        ("decile", decile_stage),
        ("scene", scene_stage),
        ("adaptive", adaptive_stage),
    ):
        if stage in chosen:
            say(f"段階 {stage}")
            result[stage] = run(frame, scored, folds, options, judge)
    edges = {stage: bool(result[stage]["edge"]) for stage in chosen}
    result["verdict"] = {"stages": edges, "any_edge": any(edges.values())}
    result = _clean(result)
    if return_scores:
        result["_scores"], result["_folds"] = scored, folds
    return result


# {
#   "責務": {"_clean": "結果の中のnumpyの値を、Pythonの値に直す(JSONにできる形にする)"},
#   "引数": {"value": "辞書、並び、値"},
#   "戻り値": {"clean": "同じ形のPythonの値"}
# }
def _clean(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


# {
#   "責務": {"to_json": "結果をJSONの文字列にする"},
#   "処理": ["先頭が_の項目(内部用)を除く", "numpyの値をPythonの値にする"],
#   "引数": {"result": "diagnoseの結果"},
#   "戻り値": {"text": "JSON"}
# }
def to_json(result: Mapping[str, Any]) -> str:
    return json.dumps(
        {key: value for key, value in result.items() if not key.startswith("_")},
        default=_plain,
        ensure_ascii=False,
        indent=2,
    )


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
    raise TypeError(f"JSONにできない値です: {type(value).__name__}")


# {
#   "責務": {"render": "結果を、画面に出す表にする"},
#   "引数": {"result": "diagnoseの結果"},
#   "戻り値": {"text": "複数行の文"}
# }
def render(result: Mapping[str, Any]) -> str:
    lines = [
        f"時間幅 {result['horizon_min']}分、予測の間隔 {result['step_min']}分、"
        f"行 {result['rows']}(結果あり {result['valid_rows']})、"
        f"試した数 {result['trial_count']}、補正の倍率z {result['z']:.2f}"
        f"({result['correction']}、alpha {result['alpha']})、"
        f"平均の費用 {_f(result['cost']['mean_bp'])}bp"
    ]
    methods = result["methods"]
    if methods["used"] or methods["skipped"]:
        lines.append(f"手法: {', '.join(methods['used']) or '-'}")
        lines += [f"  飛ばした手法 {name}: {why}" for name, why in methods["skipped"].items()]
    if "ic" in result:
        lines += _render_ic(result["ic"])
    if "decile" in result:
        lines += _render_decile(result["decile"])
    if "scene" in result:
        lines += _render_scene(result["scene"])
    if "adaptive" in result:
        lines += _render_adaptive(result["adaptive"])
    verdict = result["verdict"]
    lines.append(
        "判定: "
        + " ".join(
            f"{stage}={'優位あり' if edge else 'なし'}" for stage, edge in verdict["stages"].items()
        )
    )
    return "\n".join(lines)


# {
#   "責務": {"_f": "値を表示の文字にする"},
#   "引数": {"value": "値かNone", "digits": "小数の桁", "sign": "符号を付けるか"},
#   "戻り値": {"text": "文字。Noneは-"}
# }
def _f(value: float | None, digits: int = 2, sign: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"


# {
#   "責務": {"_render_ic": "icの段階を表にする"},
#   "引数": {"stage": "icの結果"},
#   "戻り値": {"lines": "行の並び"}
# }
def _render_ic(stage: Mapping[str, Any]) -> list[str]:
    lines = ["", f"== ic(特徴のIC、時間帯) {'優位あり' if stage['edge'] else '優位なし'}"]
    if stage["note"]:
        lines.append(f"  {stage['note']}")
    for row in stage["features"][:12]:
        lines.append(
            f"  {row['name']:14s} IC平均 {_f(row['ic_mean'], 4, True)} t={_f(row['t'], 2, True)} "
            f"同符号 {_f(row['same_sign'], 2)} ({row['years']}年)"
            f"{' 優位あり' if row['edge'] else ''}"
        )
    lines.append("  時間帯(日本時間): 平均bp t 費用bp スプレッドbp |ret|bp")
    for row in stage["hours"]:
        lines.append(
            f"  {row['hour']:2d}時 {_f(row['mean_bp'], 2, True)} t={_f(row['t'], 2, True)} "
            f"費用 {_f(row['cost_bp'])} スプレッド {_f(row['spread_bp'])} "
            f"|ret| {_f(row['abs_ret_bp'], 1)}"
            f"{' 優位あり' if row['edge'] else ''}"
        )
    return lines


# {
#   "責務": {"_render_decile": "decileの段階を表にする"},
#   "引数": {"stage": "decileの結果"},
#   "戻り値": {"lines": "行の並び"}
# }
def _render_decile(stage: Mapping[str, Any]) -> list[str]:
    lines = ["", f"== decile(前向きの十分位) {'優位あり' if stage['edge'] else '優位なし'}"]
    if stage["note"]:
        lines.append(f"  {stage['note']}")
    for name, row in stage["methods"].items():
        lines.append(
            f"  [{name}] 年別IC平均 {_f(row['ic_mean'], 4, True)} t={_f(row['t'], 2, True)}"
        )
        lines.append(
            "    十分位別の先リターン(bp): "
            + " ".join(_f(d["mean_bp"], 1, True) for d in row["deciles"])
        )
        if name in PROBABILITY_METHODS:
            lines.append(
                f"    正解率(全体) {_f(row.get('accuracy'), 4)} 基準の上げ率 "
                f"{_f(row.get('base_up_rate'), 4)}"
            )
            lines.append(
                "    較正(予測の上げ確率→実際の上げ率): "
                + " ".join(
                    f"{d['score_mean'] + 0.5:.3f}→{d['up_rate']:.3f}"
                    for d in row["deciles"]
                    if d.get("score_mean") is not None
                )
            )
        for share, edge in row["edges"].items():
            for delay, late in edge.get("delayed", {}).items():
                lines.append(
                    f"      約定が{delay}分遅れ(両端{float(share):.0%}): n={late['n']} "
                    f"費用前 {_f(late['gross_bp'], 2, True)} 差引 {_f(late['net_bp'], 2, True)} "
                    f"下限 {_f(late['lower_bp'], 2, True)}"
                )
            lines.append(
                f"    両端{float(share):.0%}: n={edge['n']} 的中 {_f(edge['hit'])} "
                f"費用前 {_f(edge['gross_bp'], 2, True)} "
                f"費用 {_f(edge['cost_bp'])} 差引 {_f(edge['net_bp'], 2, True)} "
                f"下限 {_f(edge['lower_bp'], 2, True)}"
                f"{' 優位あり' if edge['edge'] else ''}"
            )
            lines += _render_recency(edge.get("recency"))
    return lines


# {
#   "責務": {"_render_recency": "全期間・直近の窓・減衰つきの日勝率・日平均と、日勝率の変化点を1〜2行にする"},
#   "引数": {"r": "timeweight.recency_reportの辞書。なければNone"},
#   "戻り値": {"lines": "行の並び"}
# }
def _render_recency(r: Mapping[str, Any] | None) -> list[str]:
    if not r or not r.get("full", {}).get("days"):
        return []
    parts = [f"全期間 日勝率{_f(r['full']['win_rate'], 3)} 日平均{_f(r['full']['mean'], 2, True)}"]
    parts += [
        f"直近{w}日 {_f(x['win_rate'], 3)}/{_f(x['mean'], 2, True)}"
        for w, x in r["windows"].items()
    ]
    parts.append(
        f"減衰(半減期{r['halflife_days']:g}日) {_f(r['decayed']['win_rate'], 3)}/"
        f"{_f(r['decayed']['mean'], 2, True)}"
    )
    cp = r["win_change"]
    tail = "継続" if r["still_holds"] else "最近は続いていない"
    if cp["index"] is not None and cp["changed"]:
        tail += f"、日勝率の変化点 {cp['index']}日目 {_f(cp['before'], 3)}→{_f(cp['after'], 3)}"
    return ["      最近の窓(日勝率/日平均bp): " + " | ".join(parts) + f"({tail})"]


# {
#   "責務": {"_render_scene": "sceneの段階を表にする"},
#   "引数": {"stage": "sceneの結果"},
#   "戻り値": {"lines": "行の並び"}
# }
def _render_scene(stage: Mapping[str, Any]) -> list[str]:
    lines = ["", f"== scene(手法×場面) {'優位あり' if stage['edge'] else '優位なし'}"]
    if stage["note"]:
        lines.append(f"  {stage['note']}")
        return lines
    lines.append(
        f"  選択期間 {stage['select_years']} 確認期間 {stage['eval_years']}、"
        f"検定した組 {stage['tested']}、選んだ組 {len(stage['chosen'])}"
    )
    for row in stage["chosen"][:10]:
        sel, ev = row["select"], row["eval"]
        later = (
            "確認期間 取引少"
            if ev is None
            else f"確認 n={ev['n']} 差引 {_f(ev['net_bp'], 2, True)}bp"
        )
        lines.append(
            f"  {row['scene_name']:22s} {row['method']:14s} 選択 n={sel['n']} "
            f"差引 {_f(sel['net_bp'], 2, True)}bp t={_f(sel['t'], 1, True)} | {later}"
        )
    total = stage["eval_total"]
    if total:
        lines.append(
            f"  選んだ組の確認期間 n={total['n']} 差引 {_f(total['net_bp'], 3, True)}bp "
            f"下限 {_f(total['lower_bp'], 2, True)}bp "
            f"プラスの組 {total['pairs_positive']}/{total['pairs']}"
        )
    return lines


# {
#   "責務": {"_render_adaptive": "adaptiveの段階を表にする"},
#   "引数": {"stage": "adaptiveの結果"},
#   "戻り値": {"lines": "行の並び"}
# }
def _render_adaptive(stage: Mapping[str, Any]) -> list[str]:
    lines = [
        "",
        f"== adaptive(結果の確定した成績で更新、半減期{stage['hl_days']:g}日) "
        f"{'優位あり' if stage['edge'] else '優位なし'}",
    ]
    if stage["note"]:
        lines.append(f"  {stage['note']}")
    for row in stage["runs"]:
        summary = row["summary"]
        body = (
            "取引なし"
            if summary is None
            else f"費用前 {_f(summary['gross_bp'], 2, True)} 費用 {_f(summary['cost_bp'])} 差引 "
            f"{_f(summary['net_bp'], 2, True)}bp 月別t {_f(summary['t'], 1, True)} "
            f"下限 {_f(summary['lower_bp'], 2, True)}"
        )
        lines.append(
            f"  z={row['z']:g}: 取引 {row['trades']} "
            f"(建てなかった候補 {row['abstained']}/{row['candidates']}) "
            f"{body}{' 優位あり' if row['edge'] else ''}"
        )
    return lines
