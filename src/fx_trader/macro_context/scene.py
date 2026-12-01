# {
#   "責務": {"scene": "歩進で得た『荒い日の確率』を、統合器(hier/ctx/multi)の場面(整数)にする部品。市場側の場面(market_context)と同じ形で渡せる"},
#   "補足": [
#     "確率の3分位の境目は、その日より前の予測だけで決める(過去365日)。当日の予測自体は、前日までの確定情報だけから作られている",
#     "0=不明(予測が無い・過去が足りない)、1=静かと予想、2=普通と予想、3=荒いと予想"
#   ]
# }
import numpy as np


# {
#   "責務": {"predicted_level": "予測確率を、過去だけの3分位で3段階の場面にする"},
#   "引数": {"p": "日ごとの荒い日の確率(NaNは不明)", "history": "分位を求める過去の日数", "min_days": "最低の過去日数"},
#   "戻り値": {"level": "0〜3の整数配列"}
# }
def predicted_level(p, history: int = 365, min_days: int = 60):
    p = np.asarray(p, dtype=float)
    out = np.zeros(len(p), dtype=int)
    for t in range(len(p)):
        if not np.isfinite(p[t]):
            continue
        past = p[max(0, t - history) : t]
        past = past[np.isfinite(past)]
        if len(past) < min_days:
            continue
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        out[t] = 1 if p[t] <= q1 else (2 if p[t] <= q2 else 3)
    return out


# {
#   "責務": {"scene_from_features": "特徴の表から、歩進で『荒い日の確率』を予測し、統合器へ渡す場面にする(1つの対象の資産について)"},
#   "引数": {"X": "日×特徴", "level": "対象の荒さ(0不明,1〜3)", "days": "取引日", "half_life": "半減期", "min_train": "最低の学習日数"},
#   "戻り値": {"p": "荒い日の確率", "scene": "場面(0〜3)"}
# }
def scene_from_features(X, level, days, half_life: float = 180.0, min_train: int = 250):
    from fx_trader.macro_context.walkforward import walk_forward_logit

    y = np.where(np.asarray(level) > 0, (np.asarray(level) == 3).astype(float), np.nan)
    p = walk_forward_logit(X, y, days, half_life=half_life, min_train=min_train)
    return p, predicted_level(p)
