# {
#   "責務": {"breadth": "指数の動きを、構成銘柄(大型上位)の寄与に分解し、散らばり・上昇した割合・上位3の寄与の割合(集中度)・上位3−残りを日ごとに出す(指数の動きが少数の大型株か、広いかを測る)"},
#   "補足": [
#     "時価総額の重みは無料では取れないので、大型上位の等重みを代用にします。『集中度』は、上位3銘柄の収益の合計÷全銘柄の収益の合計の絶対値(全体が小さい日は不安定なので、上限を付けて使う)",
#     "日付は米国の現地日付。取引日への割り当ては timing.asof_value で『前日まで』にします"
#   ]
# }
import numpy as np

from fx_trader.macro_context.universe import US_TOP

MEGA = ("NVDA", "MSFT", "AAPL")


# {
#   "責務": {"return_matrix": "大型株の対数収益を、日付×銘柄の行列にそろえる(その日に無い銘柄はNaN)"},
#   "引数": {"panel": "記号→(日の番号, 終値)", "names": "銘柄(既定は米大型上位)"},
#   "戻り値": {"days": "日の番号", "m": "日×銘柄の収益", "names": "使えた銘柄"}
# }
def return_matrix(panel, names=US_TOP):
    names = [s for s in names if s in panel]
    if not names:
        return np.array([], dtype=np.int64), np.zeros((0, 0)), []
    all_d = np.unique(np.concatenate([panel[s][0] for s in names]))
    m = np.full((len(all_d), len(names)), np.nan)
    for j, s in enumerate(names):
        c = panel[s][1]
        r = np.r_[np.nan, np.diff(np.log(np.where(c > 0, c, np.nan)))]
        m[np.searchsorted(all_d, panel[s][0]), j] = r
    return all_d, m, names


# {
#   "責務": {"breadth_stats": "収益の行列から、散らばり・上昇割合・上位3−残り・上位3の寄与の割合を日ごとに出す"},
#   "引数": {"m": "日×銘柄", "names": "銘柄名", "min_names": "最低の銘柄数(未満の日はNaN)"},
#   "戻り値": {"stats": "名前→日の配列(disp, up, mega_minus_rest, eq, top3_share)"}
# }
def breadth_stats(m, names, min_names: int = 6):
    n_ok = np.isfinite(m).sum(1)
    good = n_ok >= min_names
    mi = [names.index(s) for s in MEGA if s in names]
    ri = [j for j in range(len(names)) if j not in mi]
    with np.errstate(all="ignore"):
        disp = np.where(good, np.nanstd(m, axis=1), np.nan)
        up = np.where(good, np.nanmean(m > 0, axis=1), np.nan)
        eq = np.where(good, np.nanmean(m, axis=1), np.nan)
        mega = np.nanmean(m[:, mi], axis=1) if mi else np.full(len(m), np.nan)
        rest = np.nanmean(m[:, ri], axis=1)
        tot = np.nansum(m, axis=1)
        share = (
            np.where(
                good & (np.abs(tot) > 1e-9),
                np.clip(np.nansum(m[:, mi], axis=1) / tot, -3, 3),
                np.nan,
            )
            if mi
            else np.full(len(m), np.nan)
        )
    return {
        "disp": disp,
        "up": up,
        "mega_minus_rest": np.where(good, mega - rest, np.nan),
        "eq": eq,
        "top3_share": share,
    }


# {
#   "責務": {"narrow_label": "日ごとに『狭い上昇(指数が上がったが半分未満の銘柄しか上がらない)』『狭い下落』『広い』『小動き』を判定する(0=不明,1=小動き,2=広い上昇,3=広い下落,4=狭い上昇,5=狭い下落)"},
#   "引数": {"eq": "等重み平均収益", "up": "上昇割合", "thr": "動きの大きさの閾値(収益の絶対値)"},
#   "戻り値": {"label": "0〜5の整数"}
# }
def narrow_label(eq, up, thr: float = 0.004):
    eq, up = np.asarray(eq), np.asarray(up)
    out = np.zeros(len(eq), dtype=int)
    ok = np.isfinite(eq) & np.isfinite(up)
    small = ok & (np.abs(eq) < thr)
    out[small] = 1
    big = ok & ~small
    out[big & (eq > 0) & (up >= 0.6)] = 2
    out[big & (eq < 0) & (up <= 0.4)] = 3
    out[big & (eq > 0) & (up < 0.6)] = 4
    out[big & (eq < 0) & (up > 0.4)] = 5
    return out
