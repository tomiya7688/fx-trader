# 探索スクリプトの共通の読込。data/discovery/ds.npz を Dataset に戻す
from pathlib import Path

import numpy as np

from fx_trader.discovery.dataset import Dataset

ROOT = Path(__file__).resolve().parents[2]


def load_ds() -> Dataset:
    z = np.load(ROOT / "data" / "discovery" / "ds.npz", allow_pickle=False)
    y = {}
    for k in z.files:
        if k.startswith("y_"):
            _, h, d = k.split("_")
            y[(int(h), int(d))] = z[k]
    return Dataset(z["X"], list(z["names"]), z["sym"], z["idx"], z["ts"], z["day"], y)
