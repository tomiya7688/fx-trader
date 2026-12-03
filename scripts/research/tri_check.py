# {
#   "責務": {"tri_check": "EUR/JPY・USD/JPY・EUR/USDの三角関係の残差(中値)の戻りが、実行可能な価格(買いはask・売りはbid)で取れるかを1時間足で確かめる"},
#   "補足": ["残差=log(EURJPY)-log(USDJPY)-log(EURUSD)(bp)。直近240足の平均と標準偏差で標準化し、|z|>k の次の足の終値で決済。使い方: PYTHONPATH=scripts/research .venv/Scripts/python.exe scripts/research/tri_check.py"]
# }
import numpy as np, pandas as pd
from catalog_run import CACHE


def px(s, side):
    b = np.load(CACHE / f"fxcm_{s}_{side}_1h.npz")
    x = pd.Series(b["c"], index=pd.to_datetime(b["t"], unit="ms"))
    return x[~x.index.duplicated()]


S = {"e": "EUR_JPY", "u": "USD_JPY", "x": "EUR_USD"}
bid = {k: px(v, "bid") for k, v in S.items()}
ask = {k: px(v, "ask") for k, v in S.items()}
D = pd.concat(
    {**{f"b{k}": v for k, v in bid.items()}, **{f"a{k}": v for k, v in ask.items()}}, axis=1
).dropna()
L = np.log(D)
mid = (L[["be", "bu", "bx"]].to_numpy() + L[["ae", "au", "ax"]].to_numpy()) / 2
r = pd.Series((mid[:, 0] - mid[:, 1] - mid[:, 2]) * 1e4, index=D.index)
z = (r - r.rolling(240).mean().shift(1)) / r.rolling(240).std().shift(1)
# 次の足の終値で決済。ロング残差=EURJPY買い・USDJPY売り・EURUSD売り(逆はその反対)。実行可能な価格(買いはask・売りはbid)
nx = L.shift(-1)


def pnl(sign):
    if sign > 0:  # 買い e / 売り u,x
        return ((nx["be"] - L["ae"]) + (L["bu"] - nx["au"]) + (L["bx"] - nx["ax"])) * 1e4
    return ((L["be"] - nx["ae"]) + (nx["bu"] - L["au"]) + (nx["bx"] - L["ax"])) * 1e4


pl, ps = pnl(1), pnl(-1)
for per, (a, b) in {
    "disc": ("2012", "2018"),
    "conf": ("2019", "2022"),
    "rec": ("2023", "2026-08"),
}.items():
    for k in (2, 3):
        zz = z.loc[a:b]
        g = pd.concat([pl.loc[a:b][zz < -k], ps.loc[a:b][zz > k]]).dropna()
        print(per, k, len(g), round(g.mean(), 3), round(g.mean() / g.std() * np.sqrt(len(g)), 1))
