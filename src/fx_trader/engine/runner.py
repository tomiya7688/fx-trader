# {
#   "責務": {"runner": "エンジンの前半(取り込み→日足の保存→特徴・目的変数の生成)。新しいデータの分だけ差分で更新する"},
#   "補足": [
#     "系列ごとに最終日と行数を state に持ち、変わった系列(と、その系列を含む組み合わせ)の特徴だけ作り直します",
#     "暦の格子は 2012-01-01 から、BTCの最後の確定日の翌日まで(最後の1行は『明日の予測』用で、目的変数はNaN)"
#   ]
# }
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.engine import features as F
from fx_trader.engine.catalog import (
    Paths,
    SeriesSpec,
    build_catalog,
    find_scratch,
    load_daily,
    load_events,
    load_stream_table,
)
from fx_trader.engine.store import EngineStore
from fx_trader.engine.targets import build_targets

START_DAY = 15340  # 2012-01-01
REFRESH_OVERLAP = 5
REF_SERIES = "crypto:BTC"


# {
#   "責務": {"default_paths": "既定のデータの置き場所(リポジトリの data と、見つかった作業用の場所)を返す"},
#   "引数": {"root": "リポジトリの根"}, "戻り値": {"paths": "Paths"}
# }
def default_paths(root: Path | None = None) -> Paths:
    root = root or Path(__file__).resolve().parents[3]
    sc = find_scratch()
    return Paths(root / "data", sc[0] if sc else None)


# {
#   "責務": {"_now": "現在時刻(UTC)の文字列"}, "戻り値": {"s": "ISO文字列"}
# }
def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# {
#   "責務": {"Engine": "取り込みと特徴生成。refresh→build_features の順に呼ぶ"},
#   "フィールド": {"paths": "Paths", "store": "EngineStore", "specs": "登録した系列(usableのみ)", "log": "進捗の出力先(関数)"}
# }
class Engine:
    # {
    #   "責務": {"__init__": "目録を作り、保存先を開く"},
    #   "引数": {"paths": "Paths", "store_path": "sqlite3のパス", "max_streams": "損益の流れの上限", "sample": "系列を間引く間隔(動作確認用。1は全部)", "log": "進捗関数"}
    # }
    def __init__(
        self,
        paths: Paths,
        store_path: Path | None = None,
        max_streams: int = 80,
        sample: int = 1,
        log=print,
    ):
        self.paths = paths
        self.store = EngineStore(store_path or paths.data / "engine" / "engine.sqlite3")
        self.log = log
        allspecs = build_catalog(paths, max_streams)
        self.all_specs = allspecs
        specs = [s for s in allspecs if s.usable]
        if sample > 1:
            keep = {s.name for s in specs if s.name in F.CORE_PAIRS}
            specs = [s for i, s in enumerate(specs) if i % sample == 0 or s.name in keep]
        self.specs = specs

    # {
    #   "責務": {"refresh": "各系列を読み直し、日足をsqliteに保存し、状態を更新する。新しい日がある系列だけ『変わった』とする"},
    #   "処理": ["既に保存済みの系列は、最終日の少し前から読み直す(差分)", "最終日・行数が前回と同じなら変わらない扱い"],
    #   "戻り値": {"changed": "変わった系列名の集合"}, "副作用": {"daily・series_state": "更新"}
    # }
    def refresh(self) -> set[str]:
        old = self.store.series_state()
        changed: set[str] = set()
        stream_table = None
        if any(s.source == "stream" for s in self.specs):
            stream_table = load_stream_table(self.paths)
        for sp in self.specs:
            t = time.time()
            prev = old.get(sp.name)
            since = None
            if prev and sp.source in ("bars", "bn_klines", "bn_metrics") and prev[0]:
                since = prev[0] - REFRESH_OVERLAP
            try:
                df = load_daily(sp, self.paths, since, stream_table)
            except Exception as exc:  # 1系列の失敗で全体を止めない
                self.log(f"[refresh] {sp.name}: 失敗 {exc!r}")
                continue
            if df.empty:
                continue
            self.store.upsert_daily(sp.name, df)
            full = self.store.con.execute(
                "select min(day), max(day), count(*) from daily where name=?", (sp.name,)
            ).fetchone()
            self.store.con.execute(
                "insert or replace into series_state values(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    sp.name,
                    sp.group,
                    sp.freq,
                    sp.kind,
                    sp.extra_lag,
                    sp.confirm,
                    1,
                    full[0],
                    full[1],
                    full[2],
                    _now(),
                ),
            )
            if not prev or prev != (full[1], full[2]):
                changed.add(sp.name)
            self.log(f"[refresh] {sp.name} {full[2]}行 {full[0]}..{full[1]} {time.time() - t:.1f}s")
        # 目録に載るが日の格子で使わない系列も、状態の表に載せる
        for sp in self.all_specs:
            if not sp.usable:
                self.store.con.execute(
                    "insert or replace into series_state values(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        sp.name,
                        sp.group,
                        sp.freq,
                        sp.kind,
                        sp.extra_lag,
                        sp.confirm,
                        0,
                        None,
                        None,
                        0,
                        _now(),
                    ),
                )
        self.store.con.commit()
        return changed

    # {
    #   "責務": {"calendar": "暦の日の格子(START_DAY〜BTCの最後の確定日+1)を返す"}, "戻り値": {"cal": "日の番号の配列"}
    # }
    def calendar(self) -> np.ndarray:
        r = self.store.con.execute(
            "select last_day from series_state where name=?", (REF_SERIES,)
        ).fetchone()
        end = r[0] if r and r[0] else max(v[0] for v in self.store.series_state().values() if v[0])
        return np.arange(START_DAY, end + 2, dtype=np.int64)

    # {
    #   "責務": {"build_features": "変わった系列(初回は全部)の特徴と、組み合わせ・季節性・イベントの特徴を作って保存する。目的変数も作り直す"},
    #   "引数": {"changed": "変わった系列名(Noneは全部)"},
    #   "戻り値": {"n_features": "保存した特徴の総数", "n_targets": "目的変数の数"},
    #   "副作用": {"feature_blob・feature_meta・target_blob": "更新"}
    # }
    def build_features(self, changed: set[str] | None = None) -> tuple[int, int]:
        cal = self.calendar()
        daily = {sp.name: self.store.read_daily(sp.name) for sp in self.specs}
        daily = {k: v for k, v in daily.items() if len(v)}
        have = {r[0] for r in self.store.con.execute("select distinct series from feature_meta")}
        todo = {n for n in daily if changed is None or n in changed or n not in have}
        meta: list[tuple] = []
        t0 = time.time()
        for sp in self.specs:
            if sp.name not in todo or sp.name not in daily:
                continue
            self.store.con.execute("delete from feature_meta where series=?", (sp.name,))
            feats = F.series_features(sp, daily[sp.name])
            if feats.empty:
                continue
            arr = F.to_calendar(feats, cal, sp.extra_lag)
            for j, col in enumerate(feats.columns):
                self._put_feature(f"{sp.name}|{col}", sp.name, col, cal, arr[:, j], meta)
        core = [n for n in F.CORE_PAIRS if n in daily]
        specs_by = {s.name: s for s in self.specs}
        for i, a in enumerate(core):
            for b in core[i + 1 :]:
                if a not in todo and b not in todo and have:
                    continue
                pf = F.pair_features(daily[a], daily[b])
                if pf.empty:
                    continue
                lag = max(specs_by[a].extra_lag, specs_by[b].extra_lag)
                arr = F.to_calendar(pf, cal, lag)
                self.store.con.execute(
                    "delete from feature_meta where series=?", (f"pair:{a}~{b}",)
                )
                for j, col in enumerate(pf.columns):
                    self._put_feature(
                        f"pair:{a}~{b}|{col}", f"pair:{a}~{b}", col, cal, arr[:, j], meta
                    )
        for name, arr in {
            **F.seasonal_features(cal),
            **F.event_features(cal, load_events(self.paths)),
        }.items():
            self._put_feature(name, name.split("|")[0], name.split("|")[1], cal, arr, meta)
        self.store.con.executemany("insert or replace into feature_meta values(?,?,?,?,?,?)", meta)
        targets = build_targets(self.specs, daily, cal)
        for name, arr in targets.items():
            self.store.put_blob("target_blob", name, cal[0], arr)
        self.store.con.commit()
        nfeat = self.store.con.execute("select count(*) from feature_meta").fetchone()[0]
        self.log(
            f"[features] 今回 {len(meta)} 特徴を作成、合計 {nfeat}、目的変数 {len(targets)}、{time.time() - t0:.0f}s"
        )
        return nfeat, len(targets)

    # {
    #   "責務": {"_put_feature": "特徴1列を保存し、メタ情報の行を追加する(有効な値が少ない・分散0の列は保存しない)"},
    #   "引数": {"name": "特徴名", "series": "元の系列", "family": "特徴の種類", "cal": "日の格子", "arr": "値", "meta": "メタの行の一覧"}
    # }
    def _put_feature(self, name, series, family, cal, arr, meta):
        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        ok = np.isfinite(arr)
        if ok.sum() < F.MIN_VALID or np.nanstd(arr) < 1e-12:
            return
        self.store.put_blob("feature_blob", name, cal[0], arr)
        idx = np.flatnonzero(ok)
        meta.append((name, series, family, int(ok.sum()), int(cal[idx[0]]), int(cal[idx[-1]])))

    # {
    #   "責務": {"load_matrices": "保存した特徴と目的変数を、暦の格子の行列で読む"},
    #   "戻り値": {"cal": "日の配列", "fnames": "特徴名", "X": "特徴行列", "tnames": "目的変数名", "Y": "目的変数行列"}
    # }
    def load_matrices(self):
        cal = self.calendar()
        fnames, X = self.store.read_blobs("feature_blob", cal)
        tnames, Y = self.store.read_blobs("target_blob", cal)
        return cal, fnames, X, tnames, Y


# {
#   "責務": {"run_screen": "関連の走査(1段目→候補→2段目→採点→保存)を実行する"},
#   "処理": ["特徴・目的変数を読み、有効な行が少ない目的変数は外す", "目的変数を max_targets 個に絞る場合は、有効な行が多い順", "結果をsqliteの pair_stats・scores に保存し、辞書で返す"],
#   "引数": {"eng": "Engine", "k": "目的変数ごとの2段目の候補数", "fast": "軽い設定(動作確認)", "max_targets": "目的変数の上限(Noneは全部)", "seed": "乱数の種"},
#   "戻り値": {"out": "{cal, fnames, tnames, X, Y, s1, rows, n_pairs}"}
# }
def run_screen(
    eng: Engine, k: int = 40, fast: bool = False, max_targets: int | None = None, seed: int = 0
):
    from fx_trader.engine import screen as S

    cal, fnames, X, tnames, Y = eng.load_matrices()
    cnt = np.isfinite(Y).sum(0)
    order = [j for j in np.argsort(-cnt) if cnt[j] >= S.MIN_TARGET_ROWS]
    if max_targets:
        order = order[:max_targets]
    tnames = [tnames[j] for j in order]
    Y = Y[:, order]
    eng.log(f"[screen] 特徴 {len(fnames)}、目的変数 {len(tnames)}、行 {len(cal)}")
    s1 = S.stage1(cal, X, Y, eng.log)
    n_pairs = int(np.isfinite(s1.arrays["sp"]).sum())
    eng.log(f"[screen] 1段目: 試した対 {n_pairs}")
    cands = S.pick_candidates(s1, k)
    res = S.stage2(X, Y, cands, seed, eng.log, fast)
    rows = S.score_pairs(s1, res, n_pairs)
    S.save_results(eng.store, s1, fnames, tnames, rows, n_pairs)
    eng.store.state_set("screen_last_day", int(cal[-2]))
    return {
        "cal": cal,
        "fnames": fnames,
        "tnames": tnames,
        "X": X,
        "Y": Y,
        "s1": s1,
        "rows": rows,
        "n_pairs": n_pairs,
    }
