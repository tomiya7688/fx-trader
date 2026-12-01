# 既存の流れ(板貼り・遅い先行遅行・週末ギャップ・文献の手法)の弱点を、日の損益の分布・曜日・窓・歪みで分解する
# 使い方: python scripts/research/impA_streams_weakness.py results/streams/mm_streams.csv [...]
# 流れの形式: stream,group,day,pnl_bp,trades (dayは日本時間7:00区切りの日番号)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/../src")
from fx_trader.predict.error_decomp import window_stats  # noqa: E402


# {
#   "責務": {"describe": "1本の流れの日の損益を、窓別の指標・歪み・損失の集中・曜日別で要約する"},
#   "引数": {"d": "index=日番号の日の損益"},
#   "戻り値": {"row": "辞書"}
# }
def describe(d: pd.Series) -> dict:
    ws = window_stats(d)
    loss = d[d < 0].sort_values()
    top = max(1, int(round(len(d) * 0.05)))
    gain_tot = d[d > 0].sum()
    dow = d.groupby((d.index + 3) % 7).mean()
    return dict(
        days=len(d),
        win=ws["全期間"]["win"],
        wilson=ws["全期間"]["wilson"],
        sh=ws["全期間"]["sharpe"],
        sh90=ws["90"]["sharpe"],
        sh180=ws["180"]["sharpe"],
        sh365=ws["365"]["sharpe"],
        skew=ws["全期間"]["skew"],
        mean=ws["全期間"]["mean"],
        median=ws["全期間"]["median"],
        # 最悪の5%の日の損失が、総利益の何割を食うか
        tail_loss_over_gain=float(-loss.iloc[:top].sum() / gain_tot) if gain_tot > 0 else np.nan,
        best_dow=int(dow.idxmax()),
        worst_dow=int(dow.idxmin()),
    )


# {
#   "責務": {"main": "引数の流れのファイルごとに、流れの要約と、グループ内の分布を表示する"},
#   "引数": {},
#   "戻り値": []
# }
def main():
    pd.set_option("display.width", 250)
    for path in sys.argv[1:]:
        df = pd.read_csv(path)
        print(f"\n## {path} ({df.stream.nunique()}本)")
        rows = {
            s: describe(g.groupby("day")["pnl_bp"].sum())
            for s, g in df.groupby("stream")
            if g.day.nunique() >= 30
        }
        t = pd.DataFrame(rows).T.astype(float)
        print(
            t.describe()
            .loc[["mean", "50%", "min", "max"]]
            .to_string(float_format=lambda v: f"{v:.3f}")
        )
        if len(t) <= 12:
            print(t.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
