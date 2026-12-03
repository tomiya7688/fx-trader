"""遅れに強い3規則(discovery-log.md)の判断・損益・局面別の表を、GMOの5分足から再計算する(発注はしない)。

規則は未来を使わない版: 分位は各銘柄の直前90日(毎時の判断で2160行)、zは直前30日(720行)。
入力の契約: 配列は1銘柄・時刻順・重複なし・5分格子(欠けはNaN)で、呼出し側(disc3_forward_run.py)が銘柄ごとに作る。
判断は5分足の確定後で、ゼロ遅延は同じ終値で入る扱い。実際の評価は遅れ1本(5分)以上で行う。
"""

import numpy as np
import pandas as pd

BIN_MS = 300_000
T0_MS = 1_618_434_000_000
STEP = 12  # 判断は毎時(5分の12本)
WIN_90D = 2160
WIN_30D = 720
COST_BP = 2.0
HOUR_MS = 3_600_000
CROWD_MAX_AGE_MS = 2 * HOUR_MS  # 比率の時間が終わってから、値を使ってよい長さ


# {
#   "責務": {"latest_closed": "判断時点ごとに、直前に終わった1時間の値を返す。古すぎる値は前の値で埋めずに欠けにする"},
#   "引数": {"hourly": "時間の開始(UTCミリ秒)を添字にした値", "ts_ms": "判断時点", "max_age_ms": "時間が終わってから使ってよい長さ"},
#   "戻り値": ["判断時点ごとの値(無い・古い場合はNaN)"]
# }
def latest_closed(
    hourly: pd.Series, ts_ms: np.ndarray, max_age_ms: int = CROWD_MAX_AGE_MS
) -> np.ndarray:
    if hourly.empty:
        return np.full(ts_ms.size, np.nan)
    ended = hourly.index.to_numpy() + HOUR_MS
    k = np.searchsorted(ended, ts_ms, side="right") - 1
    j = np.maximum(k, 0)
    ok = (k >= 0) & (ts_ms - ended[j] <= max_age_ms)
    return np.where(ok, hourly.to_numpy()[j], np.nan)


# {
#   "責務": {"trailing_threshold": "判断の行ごとに、直前(その行を含まない)の窓の分位を返す"},
#   "引数": {"x": "特徴(判断の行の並び)", "q": "分位(0〜1)", "win": "窓の行数", "minp": "最小の行数"},
#   "戻り値": ["各行の閾値。足りない所はNaN"]
# }
def trailing_threshold(x: np.ndarray, q: float, win: int = WIN_90D, minp: int = 500) -> np.ndarray:
    return pd.Series(x).shift(1).rolling(win, min_periods=minp).quantile(q).to_numpy()


# {
#   "責務": {"trailing_z": "判断の行ごとに、直前の窓の平均・標準偏差でzにする(その行を含まない)"},
#   "引数": {"x": "特徴", "win": "窓の行数", "minp": "最小の行数"},
#   "戻り値": ["z。足りない所はNaN"]
# }
def trailing_z(x: np.ndarray, win: int = WIN_30D, minp: int = 300) -> np.ndarray:
    s = pd.Series(x)
    mu = s.rolling(win, min_periods=minp).mean().shift(1)
    sd = s.rolling(win, min_periods=minp).std().shift(1)
    return ((s - mu) / sd).to_numpy()


# {
#   "責務": {"symbol_features": "1銘柄の5分の格子から、3規則に要る特徴を5分ごとに作る(その5分の終わりまでの値だけ)"},
#   "処理": ["GMO終値を前の値で穴埋めして対数にする", "出来高の対数の24本平均(lvol24)", "1時間の動きの合計(rg12)", "8時間の動きの標準偏差(std96)", "価格の8時間の安値からの高さ(up96)"],
#   "引数": {"close": "GMOの終値(欠けはNaN)", "vol": "GMOの出来高(欠けはNaN)"},
#   "戻り値": ["{lvol24, rg12, std96, up96, filled}(filledは穴埋めした終値)"]
# }
def symbol_features(close: np.ndarray, vol: np.ndarray) -> dict:
    gc = pd.Series(close).ffill()
    lg = np.log(gc)
    r = lg.diff().fillna(0.0) * 1e4
    lvol = pd.Series(np.log1p(np.nan_to_num(vol)))

    def roll(s, w, how):
        return getattr(s.rolling(w, min_periods=max(1, int(w * 0.8))), how)().to_numpy(dtype=float)

    cl = lg * 1e4
    return {
        "lvol24": roll(lvol, 24, "mean"),
        "rg12": roll(r, 12, "sum"),
        "std96": roll(r, 96, "std"),
        "up96": cl.to_numpy() - roll(cl, 96, "min"),
        "filled": gc.to_numpy(),
    }


# {
#   "責務": {"positions": "毎時の判断の行で、3規則の向き(+1買い・-1売り・0なし)を返す"},
#   "処理": [
#     "出来高の異常の逆張り: lvol24が直前90日の上位2%超なら、直近1時間の動きの逆",
#     "高ボラ×安値圏の買い: std96が上位20%超かつup96が下位20%未満なら買い",
#     "買い偏りの逆張り: 全体のロング/ショート比のzが+1以上なら売り、-1以下なら買い"
#   ],
#   "引数": {"feat": "判断の行に絞った特徴(lvol24, rg12, std96, up96)", "crowd_z": "判断の行ごとのz(無ければNaN)"},
#   "戻り値": ["{規則名: 向きの配列}"]
# }
def positions(feat: dict, crowd_z: np.ndarray | None = None) -> dict:
    lv, d = feat["lvol24"], feat["rg12"]
    spike = (lv > trailing_threshold(lv, 0.98)) & np.isfinite(d)
    hi = feat["std96"] > trailing_threshold(feat["std96"], 0.8)
    lo = feat["up96"] < trailing_threshold(feat["up96"], 0.2)
    out = {
        "disc_spike60": np.where(spike, -np.sign(d), 0.0),
        "disc_bounce60": np.where(hi & lo, 1.0, 0.0),
    }
    if crowd_z is not None:
        out["disc_crowd240"] = np.where(crowd_z >= 1.0, -1.0, np.where(crowd_z <= -1.0, 1.0, 0.0))
    return out


# {
#   "責務": {"forward_return": "判断の5分の終わりからdelay本あとに入り、hold本持った時の対数収益(bp)"},
#   "引数": {"filled": "穴埋めした終値", "idx": "判断の5分の番号", "hold": "保有の5分の本数", "delay": "入りの遅れ(5分の本数)"},
#   "戻り値": ["収益(bp)。足りない所はNaN"]
# }
def forward_return(filled: np.ndarray, idx: np.ndarray, hold: int, delay: int) -> np.ndarray:
    e, x = idx + delay, idx + delay + hold
    ok = x < filled.size
    out = np.full(idx.size, np.nan)
    out[ok] = np.log(filled[x[ok]] / filled[e[ok]]) * 1e4
    return out


# {
#   "責務": {"forward_path": "判断の5分の終わりからdelay本あとに入り、保有の間の各5分の終わりまでの対数収益(bp)の経路を返す"},
#   "引数": {"filled": "穴埋めした終値", "idx": "判断の5分の番号", "hold": "保有の5分の本数", "delay": "入りの遅れ(5分の本数)"},
#   "戻り値": ["(判断数, hold)の経路(向きは掛けない)。足りない所はNaN"]
# }
def forward_path(filled: np.ndarray, idx: np.ndarray, hold: int, delay: int) -> np.ndarray:
    e = idx + delay
    steps = e[:, None] + np.arange(1, hold + 1)[None, :]
    ok = steps[:, -1] < filled.size
    out = np.full((idx.size, hold), np.nan)
    out[ok] = np.log(filled[steps[ok]] / filled[e[ok]][:, None]) * 1e4
    return out


# {
#   "責務": {"strengths": "判断の行ごとに、3規則の信号の強さ(閾値からの超過)を返す。自信の軸の入力で、向きは含まない(0以上)"},
#   "処理": [
#     "出来高の異常: lvol24が直前90日の上位2%の閾値をどれだけ超えたか",
#     "高ボラ×安値圏: 荒さ(std96)が閾値を超えた比と、安値圏の深さ(閾値-up96)の合計を、それぞれ閾値で割った値",
#     "買い偏り: zの絶対値"
#   ],
#   "引数": {"feat": "判断の行に絞った特徴", "crowd_z": "zまたはNone"},
#   "戻り値": ["{規則名: 強さの配列(信号の無い行は0)}"]
# }
def strengths(feat: dict, crowd_z: np.ndarray | None = None) -> dict:
    lv = feat["lvol24"]
    thr_v = trailing_threshold(lv, 0.98)
    thr_s = trailing_threshold(feat["std96"], 0.8)
    thr_u = trailing_threshold(feat["up96"], 0.2)
    out = {
        "disc_spike60": np.nan_to_num(np.clip(lv - thr_v, 0, None)),
        "disc_bounce60": np.nan_to_num(
            np.clip(feat["std96"] / thr_s - 1, 0, None)
            + np.clip((thr_u - feat["up96"]) / np.abs(thr_u), 0, None)
        ),
    }
    if crowd_z is not None:
        out["disc_crowd240"] = np.nan_to_num(np.abs(crowd_z))
    return out
