# {
#   "責務": {"main": "分割の二重調整で壊れた日本のETFの流れを、直した日足から作り直して差し替える"},
#   "補足": [
#     "対象は文献の流れ(literature_26plus)と、その変動目標版(impA_lit_vt)の2銘柄です",
#     "差し替えるのは分割の日の7日前からの行だけで、それより前は保存済みの値と一致することを確かめます",
#     "先に backfill-yahoo --interval 1d で 1306.T と 1321.T を取り直します",
#     "成績の計算はしません。発注はしません"
#   ]
# }
import argparse
import datetime as dt
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.integration.streams import load_streams, streams_from_trades
from fx_trader.predict.stream_sizing import vol_target, vol_target_full_median
from fx_trader.strategies.literature import literature_positions, position_pnl_bp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import literature_streams as literature  # noqa: E402

# 分割の日。この7日前からの行を差し替える
SPLITS = {"1306.T": dt.date(2026, 3, 30), "1321.T": dt.date(2026, 10, 5)}
# 手法の指標が日足の最初の部分に左右される日数。これより後で一致を確かめる
WARMUP_DAYS = 400
# 一致とみなす差(bp)
TOLERANCE_BP = 1.0
# 取得元の小さな訂正で一致しない行の、許す割合
MISMATCH_RATE = 0.01
VT_LOOKBACK = 60
# 保存済みの変動目標版(旧尺度)を、保存元の流れから再現して照合する時の許す差(bp)。小数6桁の丸めだけを許す
LEGACY_TOLERANCE_BP = 1e-3


# {
#   "責務": {"rebuild": "1銘柄の文献の流れを、取り直した日足から作る"},
#   "引数": {"symbol": "銘柄", "methods": "手法の名前"},
#   "戻り値": {"frames": "流れの名前から、日を索引にした pnl_bp と trades の表"}
# }
def rebuild(symbol: str, methods: list[str]) -> dict[str, pd.DataFrame]:
    series = literature.to_series(literature.yahoo_daily(symbol))
    out = {}
    for name, position in literature_positions(series, methods).items():
        stream_name = f"lit:{name}:{symbol}"
        pnl = position_pnl_bp(series.close, position, literature.COST_BP)
        stream = streams_from_trades(stream_name, f"lit:{name}", series.ts_ms, pnl)
        held = np.concatenate([[0.0], position[:-1]])
        shifted = series.ts_ms + literature._DAY_SHIFT
        _, index = np.unique(shifted // literature._DAY, return_inverse=True)
        active = np.bincount(index, (held != 0).astype(float)).astype(int)
        out[stream_name] = pd.DataFrame(
            {"pnl_bp": stream.pnl_bp, "trades": active}, index=stream.days
        )
    return out


# {
#   "責務": {"merge": "境の日より前の一致を確かめ、境の日からの行を新しい値にする"},
#   "引数": {"saved": "保存済みの表", "fresh": "作り直した表", "cut": "境の日番号", "label": "流れの名前"},
#   "戻り値": {"merged": "差し替え後の表", "changed": "値が変わった行の数"},
#   "エラー": ["境の日より前で一致しない行が多ければ止めます"]
# }
def merge(saved: pd.DataFrame, fresh: pd.DataFrame, cut: int, label: str):
    common = saved.index.intersection(fresh.index)
    check = common[(common >= fresh.index[0] + WARMUP_DAYS) & (common < cut)]
    gap = (saved.loc[check, "pnl_bp"] - fresh.loc[check, "pnl_bp"]).abs()
    wrong = int((gap > TOLERANCE_BP).sum())
    if len(check) == 0 or wrong > MISMATCH_RATE * len(check):
        raise SystemExit(f"{label}: 境の前の{len(check)}行のうち{wrong}行が一致しません")
    target = common[common >= cut]
    merged = saved.copy()
    changed = int(((saved.loc[target, "pnl_bp"] - fresh.loc[target, "pnl_bp"]).abs() > 1e-5).sum())
    merged.loc[target, ["pnl_bp", "trades"]] = fresh.loc[target, ["pnl_bp", "trades"]].to_numpy()
    return merged, changed


# {
#   "責務": {"scale_vt": "変動目標版の表を、新しい尺度(判断の時点までの中央値)で流れ全体を作り直す。作り直す前に、保存済みの表が旧尺度で保存元の流れから再現できることを確かめる"},
#   "処理": [
#     "保存済みの流れの損益から旧尺度(全期間の中央値)の量を再現し、保存済みの変動目標版と照合する。差が丸め誤差を超える行があれば止める",
#     "差し替え後の流れの損益から新尺度の量を作る。日の索引が保存済みと一致しなければ止める",
#     "新尺度の損益と取引数の表を返す。新旧の表を同じ行に混ぜない"
#   ],
#   "引数": {
#     "saved_base": "保存済みの流れの表(pnl_bp, trades)",
#     "merged_base": "境の日より後を差し替えた流れの表(pnl_bp, trades)",
#     "saved_vt": "保存済みの変動目標版の表(pnl_bp, trades)",
#     "label": "流れの名前"
#   },
#   "戻り値": {"table": "新尺度の変動目標版の表(pnl_bp, trades)"},
#   "エラー": ["保存済みの変動目標版が旧尺度の計算と一致しない時", "日の索引が保存済みと違う時"]
# }
def scale_vt(
    saved_base: pd.DataFrame, merged_base: pd.DataFrame, saved_vt: pd.DataFrame, label: str
):
    legacy, _ = vol_target_full_median(saved_base["pnl_bp"], lookback=VT_LOOKBACK)
    if not saved_vt.index.sort_values().equals(legacy.index.sort_values()):
        raise SystemExit(f"{label}: 保存済みの日の索引が旧尺度の再現と違います")
    gap = (saved_vt.loc[legacy.index, "pnl_bp"] - legacy).abs()
    wrong = int((gap > LEGACY_TOLERANCE_BP).sum())
    if wrong:
        raise SystemExit(f"{label}: 保存済みの{wrong}行が旧尺度の再現と一致しません")
    scaled, _ = vol_target(merged_base["pnl_bp"], lookback=VT_LOOKBACK)
    if not saved_vt.index.sort_values().equals(scaled.index.sort_values()):
        raise SystemExit(f"{label}: 新尺度の日の索引が保存済みと違います")
    return pd.DataFrame({"pnl_bp": scaled, "trades": merged_base["trades"].reindex(scaled.index)})


# {
#   "責務": {"rewrite": "対象の流れの行だけを書き換え、他の行は文字のまま残す"},
#   "引数": {"path": "流れの表(.csv.gz)", "tables": "流れの名前から差し替え後の表"},
#   "戻り値": [],
#   "副作用": {"ファイル": "流れの表を書き換えます"}
# }
def rewrite(path: Path, tables: dict[str, pd.DataFrame]) -> None:
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        lines = f.read().splitlines(keepends=True)
    for i, line in enumerate(lines[1:], 1):
        name = line.split(",", 1)[0]
        if name not in tables:
            continue
        body = line.rstrip("\r\n")
        _, group, day, pnl, trades = body.split(",")
        if int(day) not in tables[name].index:
            raise SystemExit(f"{name}: 日{day}が差し替えの表にありません。途中で止めます")
        row = tables[name].loc[int(day)]
        if abs(float(pnl) - row["pnl_bp"]) <= 1e-5 and int(float(trades)) == int(row["trades"]):
            continue
        lines[i] = (
            f"{name},{group},{day},{row['pnl_bp']:.6f},{int(row['trades'])}" + line[len(body) :]
        )
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        f.write("".join(lines).encode("utf-8"))


# {
#   "責務": {"main": "2銘柄の文献の流れと変動目標版を作り直し、2つの表を書き換える"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"ファイル": "指定のフォルダの literature_26plus と impA_lit_vt を書き換えます"}
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="分割で壊れた流れを作り直します")
    parser.add_argument("--streams-dir", type=Path, default=Path("results/streams"))
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base_path = args.streams_dir / "literature_26plus.csv.gz"
    vt_path = args.streams_dir / "impA_lit_vt.csv.gz"
    saved = {s.name: s for s in load_streams(base_path)}
    saved_vt = {s.name: s for s in load_streams(vt_path)}
    base_tables, vt_tables = {}, {}
    for symbol, split in SPLITS.items():
        cut = (split - dt.date(1970, 1, 1)).days - 7
        names = [n for n in saved if n.endswith(":" + symbol)]
        for name, fresh in rebuild(symbol, [n.split(":")[1] for n in names]).items():
            old = saved[name]
            table = pd.DataFrame({"pnl_bp": old.pnl_bp, "trades": old.trades}, index=old.days)
            merged, changed = merge(table, fresh, cut, name)
            base_tables[name] = merged
            print(
                f"{name}: {changed}行を差し替え、差し替え後の最悪の日 {merged.pnl_bp.min():.0f}bp"
            )
            vt_name = name + "_vt"
            if vt_name not in saved_vt:
                continue
            old_vt = saved_vt[vt_name]
            vt_table = pd.DataFrame(
                {"pnl_bp": old_vt.pnl_bp, "trades": old_vt.trades}, index=old_vt.days
            )
            new_vt = scale_vt(table, merged, vt_table, vt_name)
            changed = int(
                (new_vt.loc[vt_table.index, "pnl_bp"] - vt_table["pnl_bp"]).abs().gt(1e-5).sum()
            )
            vt_tables[vt_name] = new_vt
            print(
                f"{vt_name}: {changed}行を新尺度で作り直し、作り直し後の最悪の日 {new_vt.pnl_bp.min():.0f}bp"
            )
    rewrite(base_path, base_tables)
    rewrite(vt_path, vt_tables)


if __name__ == "__main__":
    main()
