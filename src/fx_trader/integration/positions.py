# {
#   "責務": {
#     "positions": "持ち高の段階の統合。複数の手法の目標を銘柄ごとに1つにまとめ、費用に見合う分だけ動かす"
#   },
#   "補足": [
#     "目標と持ち高は、-1(1単位の売り)から1(1単位の買い)の値です",
#     "流れの損益を足す統合(combiner)と違い、反対向きの目標は打ち消し合い、残りの変化だけが費用を払います",
#     "動かさない幅(follow_band)は、費用が量に比例する時の、動かさない範囲の考え方です",
#     "少しずつ近づける形(follow_partial)は、目標へ毎回一定の割合だけ寄せます",
#     "どの関数も、その行までの値だけで決まります(未来を使いません)"
#   ]
# }
import numpy as np


# {
#   "責務": {"blend_targets": "手法ごとの目標を、行ごとに重み付きの平均で1つにする"},
#   "処理": ["目標がない(nan)手法は、その行の平均から外す", "どの手法にも目標がない行は0にする"],
#   "引数": {"targets": "手法×行の目標", "weights": "手法ごとの重み(0以上)。省略は同じ重み"},
#   "戻り値": {"aim": "行ごとの目標"},
#   "エラー": {"ValueError": "targetsが2次元でない時と、重みが負・有限でない・手法の数と合わない時"}
# }
def blend_targets(targets: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    targets = np.asarray(targets, dtype=float)
    if weights is None:
        weights = np.ones(len(targets))
    weights = np.asarray(weights, dtype=float)
    if targets.ndim != 2:
        raise ValueError("targetsは手法×行の2次元です")
    if weights.shape != (len(targets),) or not (np.isfinite(weights) & (weights >= 0)).all():
        raise ValueError("weightsは手法の数と同じ長さの、有限の0以上の値です")
    known = np.isfinite(targets)
    total = weights @ known
    summed = weights @ np.where(known, targets, 0.0)
    return np.where(total > 0, summed / np.where(total > 0, total, 1.0), 0.0)


# {
#   "責務": {"_aim": "目標を1次元の配列にして、無限大がないことを確かめる"},
#   "引数": {"aim": "行ごとの目標(nanはその行の目標がないこと)"},
#   "戻り値": {"aim": "目標の配列"},
#   "エラー": {"ValueError": "1次元でない時と、無限大がある時"}
# }
def _aim(aim: np.ndarray) -> np.ndarray:
    aim = np.asarray(aim, dtype=float)
    if aim.ndim != 1 or np.isinf(aim).any():
        raise ValueError("aimは1次元で、有限の値かnanです")
    return aim


# {
#   "責務": {"follow_band": "目標との差が幅を超えた時に、幅の端まで動かす持ち高を返す"},
#   "処理": [
#     "最初の持ち高は0",
#     "目標との差が幅以内の行と、目標がない(nan)行は動かさない",
#     "超えたら目標から幅だけ手前まで動かす"
#   ],
#   "引数": {"aim": "行ごとの目標", "band": "動かさない幅(0以上)。1つの値か行ごとの値"},
#   "戻り値": {"position": "行ごとの持ち高"},
#   "エラー": {"ValueError": "幅が負かnanの時と、目標が1次元でないか無限大の時"}
# }
def follow_band(aim: np.ndarray, band: float | np.ndarray) -> np.ndarray:
    aim = _aim(aim)
    widths = np.broadcast_to(np.asarray(band, dtype=float), aim.shape)
    if not (widths >= 0).all():
        raise ValueError("bandは0以上です")
    position = np.zeros(len(aim))
    held = 0.0
    for row, (goal, width) in enumerate(zip(aim.tolist(), widths.tolist(), strict=True)):
        if goal - held > width:
            held = goal - width
        elif held - goal > width:
            held = goal + width
        position[row] = held
    return position


# {
#   "責務": {"follow_partial": "毎回、目標との差の一定の割合だけ寄せる持ち高を返す"},
#   "引数": {"aim": "行ごとの目標", "rate": "寄せる割合(0より大きく1以下)"},
#   "処理": ["最初の持ち高は0", "目標がない(nan)行は動かさない"],
#   "戻り値": {"position": "行ごとの持ち高"},
#   "エラー": {"ValueError": "割合が範囲外の時と、目標が1次元でないか無限大の時"}
# }
def follow_partial(aim: np.ndarray, rate: float) -> np.ndarray:
    if not 0 < rate <= 1:
        raise ValueError("rateは0より大きく1以下です")
    aim = _aim(aim)
    position = np.zeros(len(aim))
    held = 0.0
    for row, goal in enumerate(aim.tolist()):
        if goal == goal:  # nanの行は持ち高を変えない
            held += rate * (goal - held)
        position[row] = held
    return position


# {
#   "責務": {"position_returns": "持ち高の列から、費用の前の損益と費用を行ごとに返す"},
#   "処理": [
#     "行tの持ち高は、行tの約定の価格から行t+1の約定の価格まで持つ量",
#     "費用の前の損益は、持ち高×move(行tの約定の価格から次の行の約定の価格までの値動き)",
#     "費用は、持ち高の変化の大きさ×量1あたりの費用に、持っている向きの持ち越し費用×越えた日の数を足し、行tに数える",
#     "最後の行の持ち高を閉じる費用は数えない"
#   ],
#   "引数": {
#     "position": "行ごとの持ち高。行tの値は、行tの約定より前に分かる情報だけで決めたもの(この関数では確かめられない)",
#     "move": "次の行までの値動き(割合)。次の価格がない最後の行は0を渡す",
#     "change_cost": "量1の変化の費用(割合、0以上)。1つの値か行ごとの値",
#     "nights": "次の行までに越える日の数(0以上)。省略は持ち越し費用を数えない",
#     "carry_long": "買いの1日の費用(負は受け取り)", "carry_short": "売りの1日の費用(負は受け取り)"
#   },
#   "戻り値": ["費用の前の損益", "費用(受け取りが勝つ行は負)"],
#   "エラー": {"ValueError": "長さが合わない時、有限でない値がある時、change_costかnightsが負の時"}
# }
def position_returns(
    position: np.ndarray,
    move: np.ndarray,
    change_cost: float | np.ndarray,
    nights: np.ndarray | None = None,
    carry_long: float = 0.0,
    carry_short: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(position, dtype=float)
    move = np.asarray(move, dtype=float)
    change_cost = np.asarray(change_cost, dtype=float)
    if position.ndim != 1 or move.shape != position.shape:
        raise ValueError("positionとmoveは同じ長さの1次元です")
    if not (np.isfinite(position).all() and np.isfinite(move).all()):
        raise ValueError("positionとmoveは有限の値です")
    if (
        change_cost.shape not in ((), position.shape)
        or not (np.isfinite(change_cost) & (change_cost >= 0)).all()
    ):
        raise ValueError("change_costは有限の0以上の値を、1つか行の数だけ渡します")
    cost = np.abs(np.diff(position, prepend=0.0)) * change_cost
    if nights is not None:
        nights = np.asarray(nights, dtype=float)
        if nights.shape != position.shape or not (np.isfinite(nights) & (nights >= 0)).all():
            raise ValueError("nightsは行の数と同じ長さの、有限の0以上の値です")
        if not (np.isfinite(carry_long) and np.isfinite(carry_short)):
            raise ValueError("持ち越しの費用は有限の値です")
        rate = np.where(position > 0, position * carry_long, -position * carry_short)
        cost = cost + rate * nights
    return position * move, cost
