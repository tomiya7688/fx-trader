"""多数の流れ(results/streams)を、軸で自動調整する統合が等配分に勝つかを歩進で測る(探索)。

- 入力: results/streams/*.csv(.gz)の長い形(stream,group,day,pnl_bp,trades)。stream_cluster.load_matrix で日x流れにする(控えは入力の流れのファイルの名前・大きさ・更新時刻ごと)。
- 歩進: 第t日の重みは、第t-1日までの直近250稼働日だけから作る(行をずらして未来を使わない)。
- 方式: A等配分 / B下限(平均-標準誤差)が正の流れだけ等配分 / F平均の正の部分 / G平均÷大失敗(下位5%) / H=G×劣化(直近60日が窓の平均より悪ければ半減)。
- 予算: その日に稼働している流れに合計1を配る。見送り(全部0)の日は0。
- 版: 既定は clean。流れの台帳(fx_trader.integration.admissibility)で外す。過去の記録の再現は --pool all。
- 注意: results/streams の流れは、過去に有望として作られた選択の偏りがある。等配分との差を見る比較としてのみ読む。
"""

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.admissibility import POOLS, apply_pool

WIN = 250
MINP = 60


def _load_matrix_mod():
    spec = importlib.util.spec_from_file_location(
        "sc", Path(__file__).with_name("stream_cluster.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"matrix_cache": "日x流れの行列の控えの場所を、入力の流れの中身から決める"},
#   "処理": ["フォルダ、最小の日数、流れのファイルの名前・大きさ・更新時刻を要約した名前にする", "出力の表(integration_で始まる)は入力に数えない"],
#   "引数": {"folder": "流れのフォルダ", "min_days": "稼働の最小の日数"},
#   "戻り値": {"path": "控えのファイル"}
# }
def matrix_cache(folder: Path, min_days: int) -> Path:
    parts = [str(folder.resolve()), str(min_days)]
    for f in sorted(folder.glob("*.csv*")):
        if not f.name.startswith("integration_"):
            stat = f.stat()
            parts.append(f"{f.name}:{stat.st_size}:{stat.st_mtime_ns}")
    key = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]
    return Path(f"E:/program_files/soft/claude/tmp/streams_matrix_{key}.pkl")


# {
#   "責務": {"output_csv": "日の損益表の出力先を、入力の流れのフォルダの中に決める"},
#   "処理": ["all 以外の版は pool_版 の下に置く(流れを読む道具に出力を流れと取り違えさせない)"],
#   "引数": {"folder": "流れのフォルダ", "extra_cost": "追加の費用(bp)", "pool": "流れの版"},
#   "戻り値": {"path": "出力のファイル"}
# }
def output_csv(folder: Path, extra_cost: float, pool: str = "all") -> Path:
    suffix = "" if extra_cost == 0 else f"_cost{extra_cost:g}"
    base = folder if pool == "all" else folder / f"pool_{pool}"
    return base / f"integration_daily{suffix}.csv"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("results/streams"))
    ap.add_argument(
        "--cache", type=Path, default=None, help="行列の控え。省くと入力の中身から決める"
    )
    ap.add_argument("--min-days", type=int, default=200)
    ap.add_argument("--extra-cost", type=float, default=0.0, help="取引1回あたりの追加費用(bp)")
    ap.add_argument("--start", type=int, default=19600, help="評価の開始日(日番号)")
    ap.add_argument(
        "--shift-null",
        type=int,
        default=None,
        help="流れごとに日をランダムに円環でずらす帰無(選択の偏りと時間の持続を切り分ける)の乱数の種",
    )
    ap.add_argument(
        "--fast", action="store_true", help="独立性・束の方式(I,J,K,L)を作らない(帰無の反復用)"
    )
    ap.add_argument(
        "--pool-split",
        type=int,
        default=None,
        help="日番号。この日より前の平均が正の流れだけをプールに残し、この日以降を評価する(流れの選択を事前にする)",
    )
    ap.add_argument(
        "--pool",
        choices=POOLS,
        default="clean",
        help="流れの版(fx_trader.integration.admissibility)",
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    args.cache = args.cache or matrix_cache(args.folder, args.min_days)
    if args.cache.exists():
        m = pd.read_pickle(args.cache)
    else:
        m = _load_matrix_mod().load_matrix(args.folder, args.min_days)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        m.to_pickle(args.cache)
    m = m.sort_index()
    total = m.shape[1]
    if args.extra_cost > 0:  # 取引1回あたりの追加費用(bp)を、取引数に掛けて引く
        tc = args.cache.with_name(f"{args.cache.stem}_trades.pkl")
        if tc.exists():
            tr = pd.read_pickle(tc)
        else:
            tr = _load_matrix_mod().load_matrix(args.folder, args.min_days, value="trades")
            tr.to_pickle(tc)
        tr = tr.reindex(index=m.index, columns=m.columns)
        m = m - args.extra_cost * tr.fillna(0.0).where(m.notna())
    # 追加の費用を引いた後に版を当てる(建玉を縮める流れは、費用も同じ割合で縮める)
    m = apply_pool(m, args.pool)
    print(f"流れの版 {args.pool}: {m.shape[1]} / {total} 本")
    if (
        args.shift_null is not None
    ):  # 各流れの稼働窓ごと日の並びをずらす。流れの周辺分布(選択の偏り)は残る
        rng = np.random.default_rng(args.shift_null)
        arr = m.to_numpy().copy()
        for j in range(arr.shape[1]):
            arr[:, j] = np.roll(arr[:, j], int(rng.integers(0, arr.shape[0])))
        m = pd.DataFrame(arr, index=m.index, columns=m.columns)
    if (
        args.pool_split is not None
    ):  # プールの採否を分割日より前の成績だけで決める(事後の選択を除く)
        early = m[m.index < args.pool_split]
        if early.empty:  # 分割日が行列の日番号の範囲より前なら、プールを決められない
            raise SystemExit(
                f"分割日 {args.pool_split} より前の行がありません(日番号 {m.index.min()}〜)"
            )
        keep = (early.mean() > 0) & (early.count() >= 60)  # 稼働日が60日以上で平均が正
        m = m.loc[:, keep]
        args.start = args.pool_split
        print(f"事前プール: 分割日 {args.pool_split}、残した流れ {int(keep.sum())} / {len(keep)}")
    act = m.notna()
    x = m.fillna(0.0)
    # 稼働日だけの直近窓の統計(その日を含まないよう1日ずらす)
    r = m.rolling(WIN, min_periods=MINP)
    mu = r.mean().shift(1)
    sd = r.std().shift(1)
    n = r.count().shift(1)
    q05 = r.quantile(0.05).shift(1)
    mu60 = m.rolling(60, min_periods=20).mean().shift(1)
    lcb = mu - sd / np.sqrt(n)
    tail = q05.abs() + 1e-9
    score = {
        "B": (lcb > 0).astype(float),
        "F": mu.clip(lower=0).fillna(0.0),
        "G": (mu.clip(lower=0) / tail).fillna(0.0),
        "H": (mu.clip(lower=0) / tail * np.where(mu60 < mu, 0.5, 1.0)).fillna(0.0),
    }
    if not args.fast:
        # 独立性: 20日ごとに直近250日の相関を作り、似た流れの数(正の相関の合計)で割る
        xa = x.to_numpy()
        red = np.zeros(xa.shape)
        lab = np.tile(np.arange(xa.shape[1]), (len(m), 1))  # 束の番号(既定は1流れ1束)
        gsc = (mu.clip(lower=0) / tail).fillna(0.0).to_numpy()
        for t in range(WIN, len(m), 20):
            c = np.nan_to_num(np.corrcoef(xa[t - WIN : t].T))
            np.fill_diagonal(c, 0.0)
            red[t : t + 20] = np.clip(c, 0, None).sum(axis=1)
            # 束: 直近の質(G)が高い順に、相関0.5以上の未割当の流れを束ねる
            near = c >= 0.5
            cl = -np.ones(xa.shape[1], dtype=int)
            for i in np.argsort(-gsc[min(t, len(m) - 1)]):
                if cl[i] < 0:
                    mem = np.nonzero(near[i] & (cl < 0))[0]
                    cl[mem] = i
                    cl[i] = i
            lab[t : t + 20] = cl
        indep = pd.DataFrame(1.0 / (1.0 + red), index=m.index, columns=m.columns)
        score["I"] = score["G"] * indep
        score["J"] = score["H"] * indep
        two = {"K": np.zeros(xa.shape), "L": np.zeros(xa.shape)}
        g_all = (score["G"].where(act, 0.0)).to_numpy()
        for t in range(len(m)):
            g, lb = g_all[t], lab[t]
            sums = np.bincount(lb, weights=g, minlength=xa.shape[1])
            cnt = np.bincount(lb, weights=(g > 0).astype(float), minlength=xa.shape[1])
            inside = np.divide(g, sums[lb], out=np.zeros_like(g), where=sums[lb] > 0)
            two["K"][t] = inside * (sums[lb] > 0)  # 束ごとに予算1
            mean_sc = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0)
            two["L"][t] = inside * mean_sc[lb]  # 束の予算は束の平均の質に比例
        for key, w in two.items():
            score[key] = pd.DataFrame(w, index=m.index, columns=m.columns)
    cut = m.index >= args.start
    res = {}
    k = act.sum(axis=1).replace(0, np.nan)
    res["A"] = (x.where(act, 0.0).sum(axis=1) / k).fillna(0.0)
    for name, sc in score.items():
        w = sc.where(act, 0.0)
        tot = w.sum(axis=1).replace(0, np.nan)
        res[name] = ((w * x).sum(axis=1) / tot).fillna(0.0)
        res[name + "_used"] = (tot.notna()).astype(float)
    df = pd.DataFrame(res)[cut]
    if args.pool_split is not None:
        out_csv = Path(
            f"E:/program_files/soft/claude/tmp/streams_pool{args.pool_split}_{args.pool}.csv"
        )
    elif args.shift_null is not None:  # 帰無の出力は結果の表と別に置く(コミット対象にしない)
        out_csv = Path(
            f"E:/program_files/soft/claude/tmp/streams_shift{args.shift_null}_{args.pool}.csv"
        )
    else:
        out_csv = output_csv(args.folder, args.extra_cost, args.pool)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df[[c for c in df.columns if not c.endswith("_used")]].to_csv(out_csv)  # 検定・資本曲線の入力
    names = {
        "A": "等配分",
        "B": "下限が正だけ等配分",
        "F": "平均の正の部分",
        "G": "平均÷大失敗",
        "H": "平均÷大失敗×劣化",
        "I": "G×独立性",
        "J": "H×独立性",
        "K": "束ごとに予算1・束内は質",
        "L": "束の予算は質に比例・束内は質",
    }
    print(f"流れ数 {m.shape[1]}、評価日数 {len(df)}、稼働流れの中央 {int(k[cut].median())}")
    names = {k: v for k, v in names.items() if k in df.columns}
    for key, label in names.items():
        s = df[key]
        trade = s[df.get(key + "_used", 1.0) > 0] if key != "A" else s
        print(
            f"{key} {label:14s} 日平均{s.mean():+7.2f}bp 日勝率(建てた日){(trade > 0).mean():.2f} 最悪日{s.min():+8.0f}"
            f" 総{s.sum():+9.0f} 日シャープ{s.mean() / s.std():+.3f}"
        )
    for key in [k for k in ("B", "F", "G", "H", "I", "J", "K", "L") if k in df.columns]:
        d = df[key] - df["A"]
        print(f"{key}-A 日差 平均{d.mean():+.3f}bp t={d.mean() / (d.std() / np.sqrt(len(d))):+.2f}")


if __name__ == "__main__":
    main()
