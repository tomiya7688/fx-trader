# {
#   "責務": {"meta_gate": "保存した前進検証の予想に、二段目の模型(metalabel)の見送りの門を重ねる"},
#   "補足": [
#     "二段目は、その区切りより前に正解が確定した一段目の建玉だけで学ぶ(拡大窓)",
#     "門は見送りだけをする。一段目が建てない行を建てることはない",
#     "設計と事前登録は docs/features/prediction-scoreboard.md の「見送りの門(版1)」"
#   ]
# }
from dataclasses import dataclass, replace

import numpy as np

from fx_trader.predict import scoreboard as sb
from fx_trader.predict.metalabel import MetaLabeler

_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
_JST_MS = 9 * _HOUR_MS


# {
#   "責務": {"GateConfig": "見送りの門の固定値"},
#   "フィールド": {
#     "min_history_days": "最初の区切りまでに要る予想の日数", "block_days": "学び直す間隔の日数",
#     "embargo_days": "正解の確定を待つ日数", "min_train_rows": "学ぶのに要る建玉の数",
#     "c": "ロジスティック回帰の正則化の強さ"
#   }
# }
@dataclass(frozen=True)
class GateConfig:
    min_history_days: int = 365
    block_days: int = 90
    embargo_days: int = 7
    min_train_rows: int = 1000
    c: float = 1.0


# {
#   "責務": {"Gated": "門を重ねた結果"},
#   "フィールド": {
#     "predictions": "見送った行の確率を0.5にした予想",
#     "evaluated": "二段目が学べた区切りの行はTrue",
#     "block": "行ごとの区切りの番号(区切りより前は-1)"
#   }
# }
@dataclass(frozen=True, eq=False)
class Gated:
    predictions: sb.Predictions
    evaluated: np.ndarray
    block: np.ndarray


# {
#   "責務": {"peer_agreement": "同じ時刻の他の銘柄の予想が、この行の向きをどれだけ支えるかを返す"},
#   "処理": [
#     "同じ時刻の他の行の(確率-0.5)の平均に、この行の向きの符号を掛ける", "他の行が無ければ0"
#   ],
#   "引数": {"ts_ms": "予測の時刻", "p_up": "上がる確率"},
#   "戻り値": {"agreement": "行ごとの値"}
# }
def peer_agreement(ts_ms: np.ndarray, p_up: np.ndarray) -> np.ndarray:
    _, at = np.unique(ts_ms, return_inverse=True)
    lean = p_up - 0.5
    others = np.bincount(at)[at] - 1
    total = np.bincount(at, lean)[at] - lean
    return np.sign(lean) * total / np.maximum(others, 1)


# {
#   "責務": {"aux_columns": "二段目の補助の列を、その行の予測の時刻に分かる値だけで作る"},
#   "処理": [
#     "予想の値幅と費用の比、予想の値幅と基準の値幅の比(値動きの波の見積もり)、費用を作る",
#     "日本時間の時刻(局面)と、他の銘柄の予想の支え(銘柄の間の関係)を足す"
#   ],
#   "引数": {"p": "予想"},
#   "戻り値": {"aux": "行×6"}
# }
def aux_columns(p: sb.Predictions) -> np.ndarray:
    hour = ((p.ts_ms + _JST_MS) % _DAY_MS) / _DAY_MS * 2 * np.pi
    cost = np.maximum(p.cost, 1e-12)
    return np.column_stack(
        [
            np.log(np.maximum(p.size / p.close, 1e-12) / cost),
            p.size / np.maximum(p.base_size, 1e-12),
            np.log(cost),
            np.sin(hour),
            np.cos(hour),
            peer_agreement(p.ts_ms, p.p_up),
        ]
    )


# {
#   "責務": {"apply_gate": "区切りごとに過去の建玉で二段目を学び、当たる確率が低い建玉を見送る"},
#   "処理": [
#     "区切りの始めより、時間幅と待ちの日数だけ前までに予測した一段目の建玉を学習の行にする",
#     "向きが当たったかを学び、(2q-1)×予想の値幅が費用を超えない建玉は確率を0.5にする",
#     "学習の行が足りないか片方の結果しか無い区切りは、評価に入れない"
#   ],
#   "引数": {"p": "一段目の前進検証の予想", "horizon_min": "時間幅(分)", "config": "固定値"},
#   "戻り値": {"gated": "門を重ねた結果"}
# }
def apply_gate(p: sb.Predictions, horizon_min: int, config: GateConfig) -> Gated:
    _, traded = sb.trade_pnl_bp(p.p_up, p.size / p.close, p.change / p.close, p.cost, p.overlap)
    aux = aux_columns(p)
    score = p.p_up - 0.5
    right = (p.change > 0) == (p.p_up > 0.5)
    learnable = traded & (p.change != 0)
    p_up = p.p_up.copy()
    evaluated = np.zeros(len(p_up), bool)
    block = np.full(len(p_up), -1)
    start = int(p.ts_ms.min()) + config.min_history_days * _DAY_MS
    width = config.block_days * _DAY_MS
    wait = horizon_min * 60_000 + config.embargo_days * _DAY_MS
    number = 0
    while start <= p.ts_ms.max():
        test = (p.ts_ms >= start) & (p.ts_ms < start + width)
        train = learnable & (p.ts_ms + wait <= start)
        enough = train.sum() >= config.min_train_rows and 0 < right[train].sum() < train.sum()
        if test.any() and enough:
            # fitの3番目は実際に上がったか。当たりの判定は部品の中で行う
            model = MetaLabeler.fit(score[train], aux[train], p.change[train] > 0, config.c)
            at = np.flatnonzero(test & traded)
            if len(at):
                q = model.confidence(score[at], aux[at])
                edge = (2 * q - 1) * p.size[at] / p.close[at]
                p_up[at[edge <= p.cost[at]]] = 0.5
            evaluated[test] = True
            block[test] = number
        start += width
        number += 1
    return Gated(replace(p, p_up=p_up), evaluated, block)


# {
#   "責務": {"gross_gap": "残した建玉と見送った建玉の、1取引の費用の前の損益の差と95%区間を出す"},
#   "処理": ["日のかたまりを再標本化して、2群の平均の差を作り直す"],
#   "引数": {
#     "ts_ms": "建玉の時刻", "gross": "費用の前の損益(bp)", "kept": "残した建玉はTrue",
#     "block": "かたまりの日数", "draws": "回数", "seed": "乱数の種"
#   },
#   "戻り値": {"found": "kept_bp、vetoed_bp、diff、low、high。片方が空ならNone"}
# }
def gross_gap(ts_ms, gross, kept, block: int = 20, draws: int = 2000, seed: int = 0):
    if not kept.any() or kept.all():
        return None
    _, at = np.unique(ts_ms // _DAY_MS, return_inverse=True)
    days = int(at.max()) + 1
    sums = np.stack(
        [
            np.bincount(at, np.where(mask, value, 0.0), minlength=days)
            for mask, value in ((kept, gross), (kept, 1.0), (~kept, gross), (~kept, 1.0))
        ]
    )
    block = min(block, days)
    ring = np.concatenate([sums, sums[:, : block - 1]], axis=1)
    totals = np.stack([np.convolve(row, np.ones(block), "valid") for row in ring])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, days, (draws, int(np.ceil(days / block))))
    a, n, b, m = totals[:, picks].sum(axis=2)
    ok = (n > 0) & (m > 0)
    low, high = np.quantile(a[ok] / n[ok] - b[ok] / m[ok], (0.025, 0.975))
    kept_bp, vetoed_bp = float(gross[kept].mean()), float(gross[~kept].mean())
    return {
        "kept_bp": kept_bp,
        "vetoed_bp": vetoed_bp,
        "diff": kept_bp - vetoed_bp,
        "low": float(low),
        "high": float(high),
    }


# {
#   "責務": {"evaluate_gate": "門なしと門ありを、同じ行で円にして比べ、事前登録の判定を出す"},
#   "処理": [
#     "二段目が学べた区切りの行だけで、日の損益を作る",
#     "区切りごとに同じ割合だけ無作為に建玉を減らした場合の期待値(対照)を作る",
#     "門-門なし、門-対照の差の区間の下限が両方0より上なら合格"
#   ],
#   "引数": {
#     "p": "一段目の予想", "horizon_min": "時間幅(分)", "config": "固定値",
#     "capital_jpy": "元手(円)", "multiple": "建玉÷元手"
#   },
#   "戻り値": {"found": "件数、円、差の区間、費用の前の差、passed"}
# }
def evaluate_gate(
    p: sb.Predictions, horizon_min: int, config: GateConfig, capital_jpy: float, multiple: float
) -> dict:
    gated = apply_gate(p, horizon_min, config)
    keep = gated.evaluated
    base = sb._subset(p, keep)
    after = sb._subset(gated.predictions, keep)
    base_daily, after_daily = sb.daily_metrics(base), sb.daily_metrics(after)
    ret = base.change / base.close
    size = base.size / base.close
    _, traded = sb.trade_pnl_bp(base.p_up, size, ret, base.cost, base.overlap)
    _, kept = sb.trade_pnl_bp(after.p_up, size, ret, after.cost, after.overlap)
    # 対照: 区切りごとに、残した割合を日の損益に掛ける(無作為に減らした場合の期待値)
    blocks = gated.block[keep]
    day = base.ts_ms // _DAY_MS
    rate = np.zeros(len(base_daily["day"]))
    share = np.zeros(int(blocks.max()) + 1)
    for number in np.unique(blocks):
        inside = blocks == number
        share[number] = kept[inside].sum() / max(traded[inside].sum(), 1)
    # 区切りの境の日は、その日の行の割合の平均にする
    at = np.searchsorted(base_daily["day"], day)
    rate = np.bincount(at, share[blocks]) / np.bincount(at)
    thinned = base_daily["money"] * rate

    # {
    #   "責務": {"interval": "日の値の平均と95%区間を返す"},
    #   "引数": {"values": "日ごとの値"},
    #   "戻り値": {"found": "mean、low、high"}
    # }
    def interval(values):
        mean, low, high = sb.paired_block_interval(values)
        return {"mean": mean, "low": low, "high": high}

    # {
    #   "責務": {"yen": "日の損益を円の成績にして、建てた回数を足す"},
    #   "引数": {"daily_money": "日ごとの損益(bp)", "trades": "建てた回数"},
    #   "戻り値": {"found": "窓ごとの円の成績とtrades"}
    # }
    def yen(daily_money, trades):
        daily = {"day": base_daily["day"], "money": daily_money}
        found = sb.yen_windows(daily, capital_jpy, multiple)
        found["trades"] = int(trades)
        return found

    over_base = interval(after_daily["money"] - base_daily["money"])
    over_thinned = interval(after_daily["money"] - thinned)
    gross = np.where(base.p_up > 0.5, 1.0, -1.0)[traded] * ret[traded] * 1e4
    days = base_daily["day"]
    return {
        "from": str(np.datetime64(int(days[0]), "D")),
        "to": str(np.datetime64(int(days[-1]), "D")),
        "rows": int(keep.sum()),
        "days": int(len(days)),
        "base": yen(base_daily["money"], traded.sum()),
        "gated": yen(after_daily["money"], kept.sum()),
        "thinned": yen(thinned, kept.sum()),
        "gated_minus_base_bp": over_base,
        "gated_minus_thinned_bp": over_thinned,
        "gated_money_bp": interval(after_daily["money"]),
        "cost_bp": float(base.cost[traded].mean() * 1e4),
        "gross_gap": gross_gap(base.ts_ms[traded], gross, kept[traded]),
        "passed": bool(over_base["low"] > 0 and over_thinned["low"] > 0),
    }
