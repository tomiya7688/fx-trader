# {
#   "責務": "分割修復の照合が、新旧の変動目標の尺度を取り違えず、価格の不一致は止める",
#   "補足": ["実データは読まず、合成の流れだけで試す"]
# }
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_p = Path(__file__).resolve().parents[2] / "scripts" / "research" / "repair_split_streams.py"
_spec = importlib.util.spec_from_file_location("repair_split_streams", _p)
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


# {
#   "責務": {"make_table": "日の索引つきの流れの表(pnl_bp, trades)を作る"},
#   "引数": {"pnl": "日の損益", "trades": "取引の数"},
#   "戻り値": {"table": "日の索引つきの表"}
# }
def make_table(pnl: np.ndarray, trades: np.ndarray, index=None) -> pd.DataFrame:
    index = np.arange(len(pnl)) if index is None else index
    return pd.DataFrame({"pnl_bp": pnl, "trades": trades}, index=index)


# {
#   "責務": {"fixture": "保存済みの流れ、価格が正しい再作成、旧尺度で保存した変動目標版を作る"},
#   "引数": [],
#   "戻り値": {
#     "saved": "保存済みの流れ",
#     "fresh": "境より後だけ値が変わった再作成の流れ",
#     "saved_vt": "旧尺度で保存した変動目標版",
#     "cut": "境の日番号"
#   }
# }
def fixture():
    rng = np.random.default_rng(7)
    n, cut = 900, 500
    # 荒さが時間とともに上がる流れにする(全期間の中央値と判断時点の中央値が大きく違う、実データの形)
    pnl = rng.normal(0.0, 1.0 + np.arange(n) / 100.0)
    trades = np.ones(n, dtype=int)
    saved = make_table(pnl, trades)
    fresh_pnl = pnl.copy()
    # 境より後だけ価格が直り、損益が変わる(全期間の中央値の尺度が動く)
    fresh_pnl[cut:] = fresh_pnl[cut:] * 0.5 + 3.0
    fresh = make_table(fresh_pnl, trades)
    legacy, _ = R.vol_target_full_median(saved["pnl_bp"], lookback=R.VT_LOOKBACK)
    saved_vt = make_table(legacy.to_numpy(), trades[legacy.index.to_numpy()], legacy.index)
    return saved, fresh, saved_vt, cut


# {
#   "責務": {"test_old_comparison_refuses_new_scale": "旧い照合は新尺度を拒否する(不具合の記録)"},
#   "引数": [],
#   "戻り値": []
# }
def test_old_comparison_refuses_new_scale():
    saved, fresh, saved_vt, cut = fixture()
    fresh_vt, _ = R.vol_target(fresh["pnl_bp"], lookback=R.VT_LOOKBACK)
    fresh_vt_table = make_table(
        fresh_vt.to_numpy(), fresh["trades"].reindex(fresh_vt.index).to_numpy(), fresh_vt.index
    )
    with pytest.raises(SystemExit):
        R.merge(saved_vt, fresh_vt_table, cut, "vt")


# {
#   "責務": {"test_scale_vt_accepts_correct_prices": "尺度だけ違う正しい価格で作れる"},
#   "引数": [],
#   "戻り値": []
# }
def test_scale_vt_accepts_correct_prices():
    saved, fresh, saved_vt, cut = fixture()
    table = R.scale_vt(saved, fresh, saved_vt, "vt")
    expected, _ = R.vol_target(fresh["pnl_bp"], lookback=R.VT_LOOKBACK)
    assert np.allclose(table.loc[expected.index, "pnl_bp"].to_numpy(), expected.to_numpy())
    assert table.index.sort_values().equals(saved_vt.index.sort_values())


# {
#   "責務": {
#     "test_scale_vt_refuses_inconsistent_saved": "保存済みの版が旧尺度と合わない時は止める"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_scale_vt_refuses_inconsistent_saved():
    saved, fresh, saved_vt, _ = fixture()
    broken = saved_vt.copy()
    broken.iloc[100, 0] += 0.5
    with pytest.raises(SystemExit):
        R.scale_vt(saved, fresh, broken, "vt")


# {
#   "責務": {"test_merge_still_refuses_wrong_prices": "境より前の価格の不一致は止まる"},
#   "引数": [],
#   "戻り値": []
# }
def test_merge_still_refuses_wrong_prices():
    saved, fresh, _, cut = fixture()
    wrong = fresh.copy()
    # 照合の範囲は境の前の400日以降なので、その中の日を狂わせる
    wrong.iloc[420:480, 0] += 50.0
    with pytest.raises(SystemExit):
        R.merge(saved, wrong, cut, "base")


# {
#   "責務": {"test_rewrite_refuses_missing_day": "書き換えの表に無い日は止まる"},
#   "引数": [],
#   "戻り値": []
# }
def test_rewrite_refuses_missing_day(tmp_path):
    import gzip

    path = tmp_path / "t.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        f.write("name,group,day,pnl_bp,trades\nx:a,g,1,2.000000,1\nx:a,g,2,3.000000,1\n")
    table = make_table(np.array([5.0]), np.array([1]))
    with pytest.raises(SystemExit):
        R.render(path, {"x:a": table})


# {
#   "責務": {"gz": "文字列をgzip圧縮したバイト列にする(テストの保存用)"},
#   "引数": {"text": "中身の文字列"},
#   "戻り値": {"data": "圧縮したバイト列"}
# }
def gz(text: str) -> bytes:
    import gzip

    return gzip.compress(text.encode("utf-8"), mtime=0)


# {
#   "責務": {"read_gz": "gzipのファイルを文字列として読む(テストの確認用)"},
#   "引数": {"path": "ファイル"},
#   "戻り値": {"text": "中身の文字列"}
# }
def read_gz(path):
    import gzip

    return gzip.decompress(path.read_bytes()).decode("utf-8")


# {
#   "責務": {"two_files": "修復の対象の2ファイルと、元の内容・新しい内容を作る"},
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": {"files": "(基礎表, 変動目標版, 元の基礎, 元の変動目標, 新しい基礎, 新しい変動目標)"}
# }
def two_files(tmp_path):
    base = tmp_path / "literature_26plus.csv.gz"
    vt = tmp_path / "impA_lit_vt.csv.gz"
    old_base = "stream,day,pnl_bp,trades\nx:a,1,2.000000,1\n"
    old_vt = "stream,day,pnl_bp,trades\nx:a_vt,1,9.000000,1\n"
    new_base = "stream,day,pnl_bp,trades\nx:a,1,3.000000,1\n"
    new_vt = "stream,day,pnl_bp,trades\nx:a_vt,1,8.000000,1\n"
    base.write_bytes(gz(old_base))
    vt.write_bytes(gz(old_vt))
    return base, vt, old_base, old_vt, new_base, new_vt


# {
#   "責務": {
#     "test_commit_interrupt_then_restore_and_retry": "中断後も復旧して、やり直しで両方が新しくなる"
#   },
#   "引数": {"stop_at": "何回目のファイル操作で中断するか"},
#   "戻り値": []
# }
@pytest.mark.parametrize("stop_at", [1, 2, 3, 4])
def test_commit_interrupt_then_restore_and_retry(tmp_path, monkeypatch, stop_at):
    base, vt, old_base, old_vt, new_base, new_vt = two_files(tmp_path)
    payloads = {base: gz(new_base), vt: gz(new_vt)}
    real_replace = R.os.replace
    calls = {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] == stop_at:
            raise OSError("中断")
        real_replace(src, dst)

    monkeypatch.setattr(R.os, "replace", flaky)
    with pytest.raises(OSError):
        R.commit(payloads)
    monkeypatch.undo()
    R.restore([base, vt])
    assert read_gz(base) == old_base and read_gz(vt) == old_vt
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([base.name, vt.name])
    R.commit(payloads)
    assert read_gz(base) == new_base and read_gz(vt) == new_vt
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([base.name, vt.name])


# {
#   "責務": {
#     "test_interrupt_after_all_replaced_keeps_new": "置き換え後の中断は復旧で新しい内容を残す"
#   },
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_interrupt_after_all_replaced_keeps_new(tmp_path, monkeypatch):
    base, vt, _, _, new_base, new_vt = two_files(tmp_path)
    payloads = {base: gz(new_base), vt: gz(new_vt)}
    real_unlink = R.Path.unlink
    calls = {"n": 0}

    def flaky(self, missing_ok=False):
        if self.name.endswith(R.BACKUP_SUFFIX):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("中断")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(R.Path, "unlink", flaky)
    with pytest.raises(OSError):
        R.commit(payloads)
    monkeypatch.undo()
    R.restore([base, vt])
    assert read_gz(base) == new_base and read_gz(vt) == new_vt
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([base.name, vt.name])


# {
#   "責務": {"repaired_fixture": "修復後の基礎表と、それから新尺度で作った変動目標版の表を作る"},
#   "引数": [],
#   "戻り値": {"base": "修復後の基礎表", "vt": "新尺度の変動目標版の表"}
# }
def repaired_fixture():
    rng = np.random.default_rng(11)
    n, cut = 900, 500
    pnl = rng.normal(0.0, 1.0 + np.arange(n) / 100.0)
    trades = np.ones(n, dtype=int)
    fixed = pnl.copy()
    fixed[cut:] = fixed[cut:] * 0.5 + 3.0
    base = make_table(fixed, trades)
    scaled, _ = R.vol_target(base["pnl_bp"], lookback=R.VT_LOOKBACK)
    vt = make_table(scaled.to_numpy(), trades[scaled.index.to_numpy()], scaled.index)
    return base, vt


# {
#   "責務": {
#     "write_streams": "流れの表を、保存形式(stream,group,day,pnl_bp,trades)のgzipで書く"
#   },
#   "引数": {"path": "書くファイル", "streams": "流れの名前から(グループ名, 表)"},
#   "戻り値": []
# }
def write_streams(path, streams):
    lines = ["stream,group,day,pnl_bp,trades"]
    for name, (group, table) in streams.items():
        for day, row in table.sort_index().iterrows():
            lines.append(f"{name},{group},{int(day)},{row['pnl_bp']:.6f},{int(row['trades'])}")
    path.write_bytes(gz("\n".join(lines) + "\n"))


# {
#   "責務": {"repaired_dir": "修復後の2表を置いたフォルダと、main を走らせる準備をする"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": {"files": "(基礎表のパス, 変動目標版のパス)"}
# }
def repaired_dir(tmp_path, monkeypatch):
    import datetime as dt

    base, vt = repaired_fixture()
    base_path = tmp_path / "literature_26plus.csv.gz"
    vt_path = tmp_path / "impA_lit_vt.csv.gz"
    write_streams(base_path, {"lit:m:T": ("g", base)})
    write_streams(vt_path, {"lit:m:T_vt": ("g", vt)})
    # 境の日番号が500になるように分割の日を決める(境の前に400日の照合の範囲を持たせる)
    monkeypatch.setattr(R, "SPLITS", {"T": dt.date(1970, 1, 1) + dt.timedelta(days=507)})
    monkeypatch.setattr(R, "rebuild", lambda symbol, methods: {"lit:m:T": base})
    monkeypatch.setattr(sys, "argv", ["repair", "--streams-dir", str(tmp_path)])
    return base_path, vt_path


# {
#   "責務": {
#     "test_scale_vt_accepts_already_repaired": "保存済みの変動目標版が新尺度と一致すれば受け入れる"
#   },
#   "引数": [],
#   "戻り値": []
# }
def test_scale_vt_accepts_already_repaired():
    base, vt = repaired_fixture()
    table = R.scale_vt(base, base, vt, "vt")
    assert np.allclose(table.loc[vt.index, "pnl_bp"].to_numpy(), vt["pnl_bp"].to_numpy())
    assert table.index.sort_values().equals(vt.index.sort_values())


# {
#   "責務": {
#     "test_main_rerun_after_repair_is_normal": "修復済みの2表で再実行すると、書かずに終わる"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_main_rerun_after_repair_is_normal(tmp_path, monkeypatch):
    base_path, vt_path = repaired_dir(tmp_path, monkeypatch)
    before = (base_path.read_bytes(), vt_path.read_bytes())
    R.main()
    assert (base_path.read_bytes(), vt_path.read_bytes()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([base_path.name, vt_path.name])


# {
#   "責務": {
#     "test_main_rerun_after_backup_removal": "完了印の後の中断跡があっても、再実行は終わり跡を消す"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_main_rerun_after_backup_removal(tmp_path, monkeypatch):
    base_path, vt_path = repaired_dir(tmp_path, monkeypatch)
    before = (base_path.read_bytes(), vt_path.read_bytes())
    # 完了印と、消し残した控え(元の内容)を再現する
    R.sibling(base_path, R.BACKUP_SUFFIX).write_bytes(gz("stream,day,pnl_bp,trades\n"))
    R.sibling(vt_path, R.BACKUP_SUFFIX).write_bytes(gz("stream,day,pnl_bp,trades\n"))
    (tmp_path / R.COMMIT_MARK).write_text("done\n", encoding="utf-8")
    R.main()
    assert (base_path.read_bytes(), vt_path.read_bytes()) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([base_path.name, vt_path.name])


# {
#   "責務": {
#     "test_main_refuses_inconsistent_vt": "変動目標版が新旧どちらとも合わなければ止まり書かない"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_main_refuses_inconsistent_vt(tmp_path, monkeypatch):
    base_path, vt_path = repaired_dir(tmp_path, monkeypatch)
    _, vt = repaired_fixture()
    vt.iloc[100, 0] += 0.5
    write_streams(vt_path, {"lit:m:T_vt": ("g", vt)})
    before = (base_path.read_bytes(), vt_path.read_bytes())
    with pytest.raises(SystemExit):
        R.main()
    assert (base_path.read_bytes(), vt_path.read_bytes()) == before


# {
#   "責務": {
#     "test_commit_syncs_before_replacing": "対象の置き換えの前に、新内容と控えを実体へ送っている"
#   },
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "差し替えの道具"},
#   "戻り値": []
# }
def test_commit_syncs_before_replacing(tmp_path, monkeypatch):
    base, vt, _, _, new_base, new_vt = two_files(tmp_path)
    events = []
    real_fsync, real_replace = R.os.fsync, R.os.replace

    def rec_fsync(fd):
        events.append("fsync")
        real_fsync(fd)

    def rec_replace(src, dst):
        events.append(("replace", Path(dst).name))
        real_replace(src, dst)

    monkeypatch.setattr(R.os, "fsync", rec_fsync)
    monkeypatch.setattr(R.os, "replace", rec_replace)
    R.commit({base: gz(new_base), vt: gz(new_vt)})
    # 対象ファイルへの最初の置き換えより前に、新しい内容2つと控え2つを送っている
    first = events.index(("replace", base.name))
    assert events[:first].count("fsync") >= 4
    # 新しい内容2・控え2・完了印1の計5回
    assert events.count("fsync") == 5
    assert read_gz(base) == new_base and read_gz(vt) == new_vt
