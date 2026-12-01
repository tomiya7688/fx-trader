# ruff: noqa: E501
# 走査結果(slow_scan.pyのpickle)から、追随側の集合ごとの日損益の流れを作り、複数の指標で並べる
# 使い方: python slow_eval.py dev scan.pickle 開始日 終了日   (開発期間の表。構成の選択に使う)
#         python slow_eval.py spec scan.pickle spec.json 開始日 終了日 (凍結した仕様の別期間の測定)
import json
import pickle  # 自分で書いた出力だけを読む(外部のpickleは読まない)
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_lib as sl  # noqa: E402

ALTS = ["XRP", "DOGE", "LTC", "ADA", "DOT", "LINK", "ATOM", "BCH", "XLM"]
SETS = {
    "lev_alts": [(s, "JPY") for s in ALTS if s != "XLM"],
    "lev_alts+SOL": [(s, "JPY") for s in ALTS if s != "XLM"] + [("SOL", "JPY")],
    "lev_fee3": [(s, "JPY") for s in ("DOGE", "ADA", "DOT", "LINK", "ATOM", "SOL")],
    "spot_major": [("BTC", "S"), ("ETH", "S"), ("XRP", "S")],
    "spot_small": [
        (s, "S") for s in ("DOGE", "ADA", "DOT", "LINK", "ATOM", "LTC", "BCH", "XLM", "SOL")
    ],
    "lev_free": [(s, "JPY") for s in ("XRP", "LTC", "BCH")],
    "spot_alts": [(s, "S") for s in ALTS] + [("SOL", "S")],
    "lev_BTCETH": [("BTC", "JPY"), ("ETH", "JPY")],
    "lev_XRP_DOGE": [("XRP", "JPY"), ("DOGE", "JPY")],
}


# {
#   "責務": {"stream": "1つの構成・追随側の集合・費用の仮定について、取引日ごとの(取引数, 費用後の損益合計bp)を返す"},
#   "引数": {"cache": "scanのpickleの中身", "dates": "使う日付", "cfg": "(先行元,W,A,遅れ,保有)", "fset": "[(銘柄,種別)]", "slip": "入りの不利(bp)", "feemul": "手数料の倍率(0なら手数料なし)", "exclude": "除く(銘柄,種別)の集合"},
#   "戻り値": "{取引日: [取引数, 損益合計]}"
# }
def stream(cache, dates, cfg, fset, slip=0.0, feemul=1.0):
    out = defaultdict(lambda: [0, 0.0])
    for d in dates:
        r = cache.get(d, {})
        for sym, kind in fset:
            rec = r.get((*cfg, sym, kind))
            if not rec:
                continue
            c = 2 * sl.fee_one_way(sym, kind) * feemul + slip
            for di, (n, s) in rec.items():
                o = out[di]
                o[0] += n
                o[1] += s - n * c
    return out


# {
#   "責務": {"metrics": "日ごとの流れから、1回bp・日勝率と下限・日シャープ・ソルティノ・最悪の日・取引/日・前半後半の日勝率を返す。取引の無い日は0として数える"},
#   "引数": {"st": "streamの戻り値", "ndays": "期間の日数(取引日の数。サンプルの日の数)"},
#   "戻り値": "辞書"
# }
def metrics(st, all_days):
    pos = {d: i for i, d in enumerate(all_days)}
    nd = len(all_days)
    daily = np.zeros(nd)
    n = 0
    for d, (k, v) in st.items():
        if d in pos:
            daily[pos[d]] += v
            n += k
    if n == 0:
        return dict(
            n=0,
            per=0.0,
            daywin=0.0,
            lo=0.0,
            sharpe=0.0,
            sortino=0.0,
            worst=0.0,
            tpd=0.0,
            h1=0.0,
            h2=0.0,
        )
    sd = daily.std(ddof=1)
    dn = np.sqrt(np.mean(np.minimum(daily, 0) ** 2))
    k = int((daily > 0).sum())
    act = np.zeros(nd, bool)
    for d, (kk, _) in st.items():
        if d in pos and kk > 0:
            act[pos[d]] = True
    na = int(act.sum())
    ka = int((daily[act] > 0).sum()) if na else 0
    half = nd // 2
    return dict(
        n=n,
        per=float(daily.sum() / n),
        daywin=k / nd,
        lo=sl.wilson_lo(k, nd),
        sharpe=float(daily.mean() / sd) if sd > 0 else 0.0,
        sortino=float(daily.mean() / dn) if dn > 0 else 0.0,
        worst=float(daily.min()),
        tpd=n / nd,
        active=na / nd,
        daywin_a=ka / max(na, 1),
        lo_a=sl.wilson_lo(ka, na),
        h1=float((daily[:half] > 0).mean()) if half else 0.0,
        h2=float((daily[half:] > 0).mean()),
        daily=daily,
    )


# {
#   "責務": {"trading_days": "走査の結果に出てくる取引日の番号の集合を、期間の日付から作る(取引日=日本時間7時区切り)"},
#   "戻り値": "昇順の取引日の番号"
# }
def trading_days(cache, dates):
    s = set()
    for d in dates:
        for rec in cache.get(d, {}).values():
            s.update(rec.keys())
    # 各UTC日のnpzが主に覆う取引日を使う: 両端の欠けた取引日(半日しか無い)は除く
    cnt = defaultdict(int)
    for d in dates:
        import datetime as dt

        t0 = dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp()
        cnt[int(sl.day_index(t0 + 3600))] += 1  # UTC0時-22時は同じ取引日
    return sorted(k for k, v in cnt.items() if v >= 1)


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    cache = pickle.load(open(path, "rb"))
    if mode == "dev":
        d0, d1 = sys.argv[3], sys.argv[4]
        dates = [d for d in sorted(cache) if d0 <= d <= d1]
        days = trading_days(cache, dates)
        cfgs = sorted({k[:5] for d in dates for k in cache[d]})
        rows = []
        for cfg in cfgs:
            for sn, fs in SETS.items():
                m = metrics(stream(cache, dates, cfg, fs), days)
                rows.append((cfg, sn, m))
        json.dump(
            [(list(c), s, {k: v for k, v in m.items() if k != "daily"}) for c, s, m in rows],
            open("/tmp/slow_dev_rows.json", "w"),
        )
        print(len(rows), "rows,", len(days), "days")
