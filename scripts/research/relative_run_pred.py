# ruff: noqa: E501
# {
#   "責務": {"relative_run_pred": "円クロス6本(fx)か暗号資産6銘柄(cr)の1時間・4時間・1日先を、基準の特徴(B)と基準+相対値の特徴(BR)で四半期ごとの歩進で予測し、歩進の確率を保存する"},
#   "補足": ["使い方: relative_run_pred.py fx|cr データのフォルダ 出力フォルダ", "重みの半減期は 均等・365日・120日 の3通りを全部保存し、選択は評価側で未来を使わずに行う"]
# }
import os
import sys
import time
from pathlib import Path

import numpy as np
from relative_lib import (
    CRYPTO,
    GMO_CRYPTO,
    JPY_PAIRS,
    PAIRS,
    T0_CR,
    T0_FX,
    BAR,
    crypto_relative_block,
    crypto_target_features,
    fx_relative_block,
    fx_target_features,
    hour_rows,
    load_crypto,
    load_fx,
)

from fx_trader.relative.evaluate import walk_forward_logit

HORIZONS = {"1h": 12, "4h": 48, "1d": 288}
ONLY = [x for x in os.environ.get("VARIANTS", "").split(",") if x] or None
HALF_LIVES = {"eq": None, "hl365": 365.0, "hl120": 120.0}


# {
#   "責務": {"make_variants": "モデルの種類ごとの(特徴, L2の強さの逆数c)を作る。B=基準、BR=基準+相対値、BRs=BRを強く縮める(c=0.005)、BC=基準+その銘柄に関係する相対値だけ(為替のみ)"},
#   "引数": {"tag": "対象名", "xb": "基準", "xr": "相対値", "nr": "相対値の列名", "kind": "fx|cr"},
#   "戻り値": {"v": "名前→(x, c)"}
# }
def make_variants(tag, xb, xr, nr, kind):
    full = np.concatenate([xb, xr], axis=1)
    v = {"B": (xb, 0.05), "BR": (full, 0.05), "BRs": (full, 0.005)}
    if kind == "fx":
        base = tag[:3]
        keep = [
            i
            for i, n in enumerate(nr)
            if n.startswith(("rank_", "resid_", "disp_", "tri"))
            or (n.startswith("s_") and (f"_{base}_" in n or "_JPY_" in n))
        ]
        v["BC"] = (np.concatenate([xb, xr[:, keep]], axis=1), 0.05)
    return v


# {
#   "責務": {"run_one": "1つの対象について、モデルを、半減期ごとに歩進で予測して保存する"},
#   "引数": {"tag": "名前", "variants": "make_variantsの結果", "ts": "決定時刻", "fwd": "先の収益(bp)の辞書(horizon→配列)", "out": "出力フォルダ", "first": "予測の開始時刻", "stride": "学習の間引き", "only": "作るモデル名(Noneで全部)"}
# }
def run_one(tag, variants, ts, fwd, out: Path, first, stride, only=None):
    for hn, f in fwd.items():
        y = np.where(
            np.isnan(f) | (f == 0), np.nan, (f > 0).astype(float)
        )  # 変化の無い行(休場・閑散)は方向が無いので除く
        hms = HORIZONS[hn] * BAR
        for mname, (x, c) in variants.items():
            if only and mname not in only:
                continue
            for hl_name, hl in HALF_LIVES.items():
                t = time.time()
                p = walk_forward_logit(
                    x, y, ts, hms, hl, c=c, first_ts_ms=first, train_stride=stride[hn]
                )
                np.save(out / f"p_{tag}_{hn}_{mname}_{hl_name}.npy", p.astype(np.float32))
                print(tag, hn, mname, hl_name, f"{time.time() - t:.0f}s", flush=True)
    np.savez_compressed(out / f"meta_{tag}.npz", ts=ts, **{f"fwd_{k}": v for k, v in fwd.items()})


if __name__ == "__main__":
    kind, data, outd = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    outd.mkdir(parents=True, exist_ok=True)
    stride = {"1h": 5, "4h": 8, "1d": 24}
    if kind == "fx":
        t0, logp, n = load_fx(data)
        rows = hour_rows(t0, n)
        rows = rows[(rows >= 1000) & (rows + 288 < n)]
        ts = t0 + (rows + 1) * BAR
        blk = fx_relative_block(logp, rows)
        print("block done", flush=True)
        for pair in JPY_PAIRS:
            j = PAIRS.index(pair)
            xb, xr, nb, nr = fx_target_features(j, logp, rows, blk, ts)
            fwd = {
                hn: np.where(
                    np.isfinite(logp[rows + h, j] - logp[rows, j]),
                    1e4 * (logp[rows + h, j] - logp[rows, j]),
                    np.nan,
                )
                for hn, h in HORIZONS.items()
            }
            if pair == JPY_PAIRS[0]:
                (outd / "names.txt").write_text(",".join(nb) + "\n" + ",".join(nr))
            first = int(np.datetime64("2016-01-01", "ms").astype(np.int64))
            run_one(pair, make_variants(pair, xb, xr, nr, kind), ts, fwd, outd, first, stride, ONLY)
    else:
        logp, n = load_crypto(data, Path(sys.argv[4]))
        rows = hour_rows(T0_CR, n)
        rows = rows[(rows >= 1000) & (rows + 288 < n)]
        ts = T0_CR + (rows + 1) * BAR
        blk = crypto_relative_block(logp, rows)
        print("block done", flush=True)
        jpy = None
        if len(sys.argv) > 5:  # 為替のデータのフォルダがあれば、円の強弱の変化を足す
            from fx_trader.relative.strength import pair_index, strength_changes

            t0, lfx, nfx = load_fx(Path(sys.argv[5]))
            kfx = (ts - t0) // BAR - 1
            b, q = pair_index(PAIRS)
            ch = strength_changes(lfx, b, q, 8, (1, 3, 12, 48, 288), kfx)
            jpy = np.stack([ch["change"][w][:, 3] * 1e4 for w in (1, 3, 12, 48, 288)], axis=1)
        for c in GMO_CRYPTO:
            j = CRYPTO.index(c)
            xb, xr, nb, nr = crypto_target_features(j, logp, rows, blk, ts, jpy)
            fwd = {
                hn: np.where(
                    np.isfinite(logp[rows + h, j] - logp[rows, j]),
                    1e4 * (logp[rows + h, j] - logp[rows, j]),
                    np.nan,
                )
                for hn, h in HORIZONS.items()
            }
            first = int(np.datetime64("2023-06-01", "ms").astype(np.int64))
            run_one(
                c,
                make_variants(c, xb, xr, nr, kind),
                ts,
                fwd,
                outd,
                first,
                {"1h": 2, "4h": 3, "1d": 9},
                ONLY,
            )
