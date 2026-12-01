# 保存した予測(pred_{kind}_{H}.npz)から、手法×銘柄の日の損益の流れのCSVを作る
# 使い方: python streams_from_npz.py 研究フォルダ 出力CSV
# 取引: 予測の自信(|p-0.5|)が上位10%の行を、1本遅れで入り、H本後に出る。費用は暗号資産2bp、為替1bp
import sys

import numpy as np

from fx_trader.integration.streams import save_streams, streams_from_trades

D, OUT = sys.argv[1].rstrip("/") + "/", sys.argv[2]
B = 300_000
streams = []
for kind, cost in (("cr", 2.0), ("fx", 1.0)):
    for H in (12, 48):
        z = np.load(D + f"pred_{kind}_{H}.npz", allow_pickle=True)
        Y, T, S = z["Y"], z["T"], z["S"]
        p = (z["logit"] + z["gbm"]) / 2
        ok = np.isfinite(p)
        T, S, p = T[ok], S[ok], p[ok]
        conf = np.abs(p - 0.5)
        sg = np.where(p > 0.5, 1, -1)
        m = conf >= np.quantile(conf, 0.90)
        for s in sorted(set(S)):
            sel = m & (S == s)
            zz = np.load(D + f"{s}.npz")
            lc = np.log(zz["close"])
            i = ((T[sel] - int(zz["t0"])) // B).astype(int) + 1
            good = i + H < len(lc)
            net = (lc[i[good] + H] - lc[i[good]]) * sg[sel][good] * 1e4 - cost
            ts = T[sel][good] + (H + 1) * B
            fin = np.isfinite(net)
            streams.append(streams_from_trades(f"{kind}{H * 5}m:{s}", kind, ts[fin], net[fin]))
save_streams(streams, OUT)
print(len(streams), "本の流れを保存しました:", OUT)
