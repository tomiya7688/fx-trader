# ruff: noqa: E501
# {
#   "責務": {"settle_early": "決済日の売りを早く建てる版を、固定した件数で1回だけ判定する部品"},
#   "補足": ["設計は docs/features/flow-windows.md と config/settle_early.toml。発注はしません"]
# }
import json
from pathlib import Path

import numpy as np

STATES = ("通過", "棄却", "確かめられない")


# {
#   "責務": {"paired_days": "早い版・元の版・遅い版がそろう日の、組の平均の表を作る"},
#   "処理": ["初日より前と、別の遅れの行は使いません", "3つの版の全部の組がそろう日だけを残します"],
#   "引数": {"records": "前向きの記録の行", "cfg": "固定値の[judge]"},
#   "戻り値": {"days": "日の昇順の列", "matrix": "日×(早い, 元, 遅い)の費用後bp"}
# }
def paired_days(records: list[dict], cfg: dict) -> tuple[list[str], np.ndarray]:
    names = [cfg[k] for k in ("early", "base", "late")]
    pairs = set(cfg["pairs"])
    held: dict = {}
    for row in records:
        if row["name"] not in names or row["latency_ms"] != cfg["latency_ms"]:
            continue
        if row["day"] < cfg["first_day"] or row["pair"] not in pairs:
            continue
        # 同じ日・版・組の行が重なっても、後の1件だけを使います
        held.setdefault(row["day"], {})[(row["name"], row["pair"])] = row["net_bp"]
    days = sorted(d for d, got in held.items() if len(got) == len(names) * len(pairs))
    matrix = np.array(
        [[np.mean([held[d][(n, p)] for p in pairs]) for n in names] for d in days], dtype=float
    ).reshape(len(days), len(names))
    return days, matrix


# {
#   "責務": {"_states": "日×(早い, 元, 遅い)の束ごとに、判定を番号で返す"},
#   "引数": {"samples": "束×日×3", "t_pass": "通過のt値"},
#   "戻り値": {"found": "束ごとのSTATESの番号"}
# }
def _states(samples: np.ndarray, t_pass: float) -> np.ndarray:
    early = samples[:, :, 0]
    gap = early - samples[:, :, 2]
    mean = gap.mean(axis=1)
    sd = gap.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(sd > 0, mean / (sd / np.sqrt(gap.shape[1])), np.sign(mean) * np.inf)
    level = early.mean(axis=1)
    rejected = (mean <= 0) | (level <= 0)
    passed = ~rejected & (t >= t_pass)
    return np.where(passed, 0, np.where(rejected, 1, 2))


# {
#   "責務": {"judge": "固定した件数がそろった時に、先頭のその件数だけで1回判定する"},
#   "処理": ["件数が足りない間は、平均もt値も出しません(途中で見て止めないため)", "後の日が増えても判定は変わりません"],
#   "引数": {"records": "前向きの記録の行", "cfg": "固定値の[judge]"},
#   "戻り値": {"found": "state、days、判定の時は期間、平均、t値、早い版−元の版、遅れる確率の分岐点(合否に使わない)"}
# }
def judge(records: list[dict], cfg: dict) -> dict:
    days, matrix = paired_days(records, cfg)
    need = cfg["days"]
    if len(days) < need:
        return {"state": "未判定", "days": len(days), "need": need}
    used = matrix[:need]
    gap = used[:, 0] - used[:, 2]
    sd = gap.std(ddof=1)
    means = used.mean(axis=0).tolist()
    return {
        "state": STATES[int(_states(used[None], cfg["t_pass"])[0])],
        "days": need,
        "need": need,
        "first": days[0],
        "last": days[need - 1],
        "mean_bp": dict(zip(("early", "base", "late"), means, strict=True)),
        # 合否には使わない値です。行動は config/settle_early.toml の[action]で読みます
        "early_minus_base_bp": float(means[0] - means[1]),
        "break_even_late_share": break_even_late_share(*means),
        "gap_mean_bp": float(gap.mean()),
        "gap_t": float(gap.mean() / (sd / np.sqrt(need))) if sd > 0 else None,
    }


# {
#   "責務": {"keep_first": "最初の確定した判定を保存し、後の作り直しでは保存した値を返す"},
#   "処理": ["保存に確定した判定があれば、それを返して書き換えません", "無ければ今の結果を書いて返します"],
#   "引数": {"path": "判定の保存先", "found": "judgeの結果", "states": "確定とみなす状態の組"},
#   "戻り値": {"kept": "固定された判定、まだ確定が無ければfound"},
#   "副作用": ["保存先を書きます"],
#   "エラー": {"ValueError": "保存が読めないか知らない状態の時は上書きしません"}
# }
def keep_first(path: Path, found: dict, states: tuple = STATES) -> dict:
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("state") in states:
            return saved
        if saved.get("state") != "未判定":
            raise ValueError(f"知らない状態の判定の保存は上書きしません: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return found


# {
#   "責務": {"operating": "過去の日の表を引き直し、判定が通る・棄てる・決まらない割合を出す"},
#   "処理": [
#     "早い版と遅い版の差の平均を、指定の倍率と0に置き換えた3版の表を作ります(散らばりは過去のまま)",
#     "判定の件数だけ日を独立に引き直し、前向きと同じ決まりを当てます(決済日は数営業日おきです)"
#   ],
#   "引数": {"history": "日×(早い, 元, 遅い)", "cfg": "固定値の[judge]", "scales": "差の平均の倍率の列", "draws": "引き直しの回数", "seed": "乱数の種"},
#   "戻り値": {"found": "場合の名前→判定→割合"}
# }
def operating(history: np.ndarray, cfg: dict, scales, draws: int, seed: int) -> dict:
    history = np.asarray(history, dtype=float)
    gap = history[:, 0] - history[:, 2]
    index = np.random.default_rng(seed).integers(0, len(history), (draws, cfg["days"]))
    found = {}
    for name, scale in [("no_difference", 0.0)] + [(f"scale_{s}", s) for s in scales]:
        moved = history.copy()
        # 早い版の水準は過去のままにし、遅い版を動かして差の平均を作ります
        moved[:, 2] += (1.0 - scale) * gap.mean()
        states = _states(moved[index], cfg["t_pass"])
        found[name] = {s: float((states == i).mean()) for i, s in enumerate(STATES)}
    return found


# {
#   "責務": {"break_even_late_share": "元の時刻を狙うより早い時刻を狙う方が良くなる、遅れる確率の分岐点を返す"},
#   "処理": ["元を狙うと確率pで遅い版の値、残りで元の版の値。早くを狙うと早い版の値、という単純な比較です"],
#   "引数": {"early": "早い版の平均", "base": "元の版の平均", "late": "遅い版の平均"},
#   "戻り値": {"share": "分岐点の確率。どの確率でも早い方が良くなければNone、常に良ければ0"}
# }
def break_even_late_share(early: float, base: float, late: float) -> float | None:
    if early >= base:
        return 0.0
    if base <= late:
        return None
    share = (base - early) / (base - late)
    return float(share) if share <= 1 else None
