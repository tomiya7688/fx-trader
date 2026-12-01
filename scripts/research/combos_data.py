# 組み合わせ探索の入力を作る。evalm.pyと同じ行(5分格子、6本おき、特徴が全部そろう行)の特徴・先リターン・歩進の予測を1つのnpzに保存する
# 使い方: python combos_data.py cr|fx
import sys

KIND = sys.argv[1]
sys.argv = ["evalm", KIND]
import numpy as np

sys.path.insert(0, "/home/user/fx-trader/scripts/research")
import evalm

H = 12 if KIND == "cr" else 48
D = evalm.D
data = evalm.build(evalm.SYMS)
rows = [(s, Fs, ts, fw) for s, hh, Fs, ts, fw in data if hh == H]
X, Y, T, S = [], [], [], []
for s, Fs, ts, fw in rows:
    idx = np.arange(300, len(fw) - H, evalm.STEP)
    f = Fs.iloc[idx]
    ok = f.notna().all(axis=1).values & np.isfinite(fw[idx])
    idx = idx[ok]
    X.append(Fs.iloc[idx].values)
    Y.append(fw[idx])
    T.append(ts[idx])
    S += [s] * len(idx)
X = np.vstack(X)
Y = np.concatenate(Y)
T = np.concatenate(T)
S = np.array(S)
names = list(rows[0][1].columns)
z = np.load(D + f"pred_{KIND}_{H}.npz")
assert (z["T"] == T).all() and (z["S"] == S).all(), "行が一致しません"
np.savez(
    D.replace("scan/", "combo/") + f"rows_{KIND}.npz",
    X=X,
    Y=Y,
    T=T,
    S=S,
    names=np.array(names),
    logit=z["logit"],
    gbm=z["gbm"],
    H=H,
)
print(KIND, X.shape, np.isfinite(z["gbm"]).sum())
