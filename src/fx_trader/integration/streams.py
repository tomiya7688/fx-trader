# {
#   "責務": {
#     "streams": "手法×銘柄ごとの日の損益(流れ)と、日付をそろえた表(StreamBook)を持つ"
#   },
#   "補足": [
#     "日の番号は、日本時間7:00を境にした取引日の番号(1970-01-01を0とする整数)です",
#     "損益の単位は、1単位を建てた時の費用後のbpです。取引の無い日は0で、稼働の印(active)がFalseです",
#     "CSVの列は stream,group,day,pnl_bp,trades です"
#   ]
# }
import csv
import gzip
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# 取引日の境界(日本時間7:00)を、UTCの+2時間ずらして日に割る時の値
_DAY_SHIFT_MS = 2 * 3_600_000
_DAY_MS = 86_400_000
# 1本の流れの1日の損益の上限(bp)。超える値は価格か単位の欠陥として読み込みを止める。
# 保存済みの実在の急変の最大は19,477bp(2023-07-13のXRP)、過去の分割の欠陥は95,000bp以上。
# これより小さい欠陥(分割の日の-90%など)は大きさでは見分けられない
STREAM_DAY_CAP_BP = 30_000.0


# {
#   "責務": {"check_day_pnl": "日の損益に、数でない値と上限を超える値がないことを確かめる"},
#   "引数": {"source": "読んだ場所の名前", "names": "行ごとの流れ名", "days": "行ごとの日の番号", "pnl_bp": "行ごとの日の損益(bp)"},
#   "戻り値": [],
#   "エラー": {"ValueError": "数でないか、絶対値がSTREAM_DAY_CAP_BPを超える行がある時"}
# }
def check_day_pnl(source: str, names, days, pnl_bp) -> None:
    value = np.asarray(pnl_bp, dtype=float)
    bad = np.flatnonzero(~(np.abs(value) <= STREAM_DAY_CAP_BP))
    if len(bad):
        i = int(bad[0])
        raise ValueError(
            f"流れの日の損益が壊れています({source}): {np.asarray(names)[i]} 日{int(np.asarray(days)[i])} "
            f"{value[i]:.0f}bp、上限{STREAM_DAY_CAP_BP:.0f}bp、該当{len(bad)}行"
        )


# {
#   "責務": {"trading_day": "UTCミリ秒を、日本時間7:00境の取引日の番号に直す"},
#   "引数": {"ts_ms": "UTCミリ秒(整数か配列)"},
#   "戻り値": {"day": "取引日の番号"}
# }
def trading_day(ts_ms):
    return (np.asarray(ts_ms, dtype=np.int64) + _DAY_SHIFT_MS) // _DAY_MS


# {
#   "責務": {"Stream": "1つの手法×銘柄の、取引日ごとの費用後の損益"},
#   "フィールド": {
#     "name": "流れの名前", "group": "相関の強い仲間の名前(上限を共有する)",
#     "days": "取引日の番号(昇順、重複なし)", "pnl_bp": "日ごとの損益(bp)", "trades": "日ごとの取引数"
#   }
# }
@dataclass(frozen=True)
class Stream:
    name: str
    group: str
    days: np.ndarray
    pnl_bp: np.ndarray
    trades: np.ndarray


# {
#   "責務": {"StreamBook": "流れを同じ日付の表にそろえたもの"},
#   "フィールド": {
#     "days": "全期間の日の番号(連続)", "names": "流れの名前", "groups": "仲間の名前",
#     "pnl": "日×流れの損益。取引の無い日は0", "active": "日×流れ。取引があった日がTrue", "context": "日ごとの場面の番号(任意)。重みの方式ctxが使う", "meta": "流れごとの手法・銘柄・商品群の名前の配列(任意)。方式poolが、銘柄ごと・手法ごと・群ごとの信頼度の情報を貸し借りするのに使う",
#     "trades": "日×流れの取引数(任意)。期待損益の層が、取引数×1回の費用を引くのに使う", "cost_bp": "流れごとの、損益に含まれていない1回(往復)の追加費用(bp、任意)", "symbols": "流れごとの銘柄(任意)。最小注文の判定に使う"
#   }
# }
@dataclass(frozen=True)
class StreamBook:
    days: np.ndarray
    names: tuple[str, ...]
    groups: tuple[str, ...]
    pnl: np.ndarray
    active: np.ndarray
    context: np.ndarray | None = None
    meta: dict | None = None
    trades: np.ndarray | None = None
    cost_bp: np.ndarray | None = None
    symbols: tuple[str | None, ...] | None = None


# {
#   "責務": {"build_book": "流れの一覧を、日付をそろえた表にする"},
#   "引数": {"streams": "流れ(1つ以上)"},
#   "戻り値": {"book": "StreamBook"},
#   "エラー": {"ValueError": "流れが空、名前の重複、日の重複の時"}
# }
def build_book(streams: Sequence[Stream]) -> StreamBook:
    if not streams:
        raise ValueError("流れが空です")
    names = [s.name for s in streams]
    if len(set(names)) != len(names):
        raise ValueError("流れの名前が重複しています")
    first = min(int(s.days[0]) for s in streams if len(s.days))
    last = max(int(s.days[-1]) for s in streams if len(s.days))
    days = np.arange(first, last + 1)
    pnl = np.zeros((len(days), len(streams)))
    active = np.zeros(pnl.shape, dtype=bool)
    trades = np.zeros(pnl.shape)
    for j, s in enumerate(streams):
        if len(np.unique(s.days)) != len(s.days):
            raise ValueError(f"{s.name}: 日が重複しています")
        idx = s.days - first
        pnl[idx, j] = s.pnl_bp
        active[idx, j] = np.asarray(s.trades) > 0
        trades[idx, j] = np.asarray(s.trades, dtype=float)
    return StreamBook(
        days, tuple(names), tuple(s.group for s in streams), pnl, active, trades=trades
    )


# {
#   "責務": {"streams_from_trades": "取引の一覧(時刻と損益)から、日ごとに足した流れを作る"},
#   "引数": {"name": "名前", "group": "仲間", "ts_ms": "約定の時刻(UTCミリ秒)", "pnl_bp": "取引ごとの費用後の損益(bp)"},
#   "戻り値": {"stream": "Stream"}
# }
def streams_from_trades(name: str, group: str, ts_ms, pnl_bp) -> Stream:
    day = trading_day(ts_ms)
    ud, inv = np.unique(day, return_inverse=True)
    return Stream(
        name, group, ud, np.bincount(inv, np.asarray(pnl_bp, dtype=float)), np.bincount(inv)
    )


# {
#   "責務": {"save_streams": "流れをCSVに保存する"},
#   "引数": {"streams": "流れ", "path": "保存先"},
#   "副作用": {"ファイル": "CSVを書く"}
# }
def save_streams(streams: Sequence[Stream], path: Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stream", "group", "day", "pnl_bp", "trades"])
        for s in streams:
            for d, p, n in zip(s.days, s.pnl_bp, s.trades, strict=True):
                w.writerow([s.name, s.group, int(d), f"{p:.6f}", int(n)])


# {
#   "責務": {"load_streams": "CSV(.gz圧縮も可)から流れを読む"},
#   "引数": {"path": "CSVのパス"},
#   "戻り値": {"streams": "Streamの一覧(出現順)"},
#   "エラー": {"ValueError": "列が足りない時と、日の損益が壊れている時"}
# }
def load_streams(path: Path) -> list[Stream]:
    rows: dict[str, tuple[str, list]] = {}
    path = Path(path)
    # .gz(圧縮CSV)もそのまま読む
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        need = {"stream", "group", "day", "pnl_bp", "trades"}
        if not need <= set(reader.fieldnames or ()):
            raise ValueError(f"列が足りません: {sorted(need)}")
        for r in reader:
            rows.setdefault(r["stream"], (r["group"], []))[1].append(
                (int(r["day"]), float(r["pnl_bp"]), int(r["trades"]))
            )
    out = []
    for name, (group, items) in rows.items():
        items.sort()
        a = np.array(items, dtype=float)
        # 足すと打ち消し合う壊れた行を逃さないように、行ごとにも確かめる
        check_day_pnl(path.name, [name] * len(a), a[:, 0], a[:, 1])
        days, inv = np.unique(a[:, 0].astype(np.int64), return_inverse=True)
        pnl, trades = np.bincount(inv, a[:, 1]), np.bincount(inv, a[:, 2]).astype(np.int64)
        check_day_pnl(path.name, [name] * len(days), days, pnl)
        out.append(Stream(name, group, days, pnl, trades))
    return out


# {
#   "責務": {"with_vol_regime": "全流れの等配分の日損益の、直前window日の標準偏差を3分位に分けた場面を付けた表を返す(その日より前だけを使う)"},
#   "引数": {"book": "StreamBook", "window": "日数", "history": "3分位の境目を求める過去の日数"},
#   "戻り値": {"book": "contextを付けたStreamBook"}
# }
def with_vol_regime(book: StreamBook, window: int = 20, history: int = 250) -> StreamBook:
    from dataclasses import replace

    n_act = np.maximum(book.active.sum(1), 1)
    eq = book.pnl.sum(1) / n_act
    vol = np.full(len(eq), np.nan)
    for t in range(window, len(eq)):
        vol[t] = eq[t - window : t].std()
    ctx = np.zeros(len(eq), dtype=int)
    for t in range(len(eq)):
        past = vol[max(0, t - history) : t]
        past = past[np.isfinite(past)]
        if len(past) < 30 or not np.isfinite(vol[t]):
            continue
        q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
        ctx[t] = 0 if vol[t] <= q1 else (1 if vol[t] <= q2 else 2)
    return replace(book, context=ctx)


# {
#   "責務": {"regroup": "流れの仲間(予算を共有する単位)を、名前から決め直す(商品の種類ごとの予算に使う)"},
#   "引数": {"streams": "流れ", "fn": "名前→仲間の関数"},
#   "戻り値": {"streams": "仲間を付け替えた流れ"}
# }
def regroup(streams: Sequence[Stream], fn) -> list[Stream]:
    from dataclasses import replace

    return [replace(s, group=fn(s.name)) for s in streams]


# {
#   "責務": {"with_context": "市場から判定した場面(日の番号→場面)を、表の日付に合わせて付ける(場面が無い日は0=不明)"},
#   "引数": {"book": "StreamBook", "days": "場面の日の番号", "label": "場面の番号"},
#   "戻り値": {"book": "contextを付けたStreamBook"}
# }
def with_context(book: StreamBook, days, label) -> StreamBook:
    from dataclasses import replace

    ctx = np.zeros(len(book.days), dtype=int)
    pos = np.searchsorted(days, book.days)
    ok = (pos < len(days)) & (days[np.minimum(pos, len(days) - 1)] == book.days)
    ctx[ok] = np.asarray(label)[pos[ok]]
    return replace(book, context=ctx)


# {
#   "責務": {"with_meta": "流れの名前から、手法・銘柄・商品群を決めて付ける(信頼度を、銘柄・手法・群の層で貸し借りするため)"},
#   "引数": {"book": "StreamBook", "fn": "名前→(手法, 銘柄, 商品群)の関数"},
#   "戻り値": {"book": "metaを付けたStreamBook"}
# }
def with_meta(book: StreamBook, fn) -> StreamBook:
    from dataclasses import replace

    parts = [fn(n) for n in book.names]
    meta = {
        "method": np.array([p[0] for p in parts]),
        "symbol": np.array([p[1] for p in parts]),
        "asset": np.array([p[2] for p in parts]),
    }
    return replace(book, meta=meta)
