"""テストの作業フォルダが、実行ごとに分かれることを調べます。"""

from pathlib import Path


# {
#   "責務": {"test_basetemp_is_per_run": "この実行の作業フォルダが、共有の親そのものでない"},
#   "引数": {"tmp_path_factory": "pytestの作業フォルダ", "request": "pytestの要求"},
#   "戻り値": []
# }
def test_basetemp_is_per_run(tmp_path_factory, request):
    base = Path(tmp_path_factory.getbasetemp())
    assert base.name != ".pytest-tmp"
    own = getattr(request.config, "_own_basetemp", None)
    if own is not None:
        assert base == own.resolve() and base.name.startswith("run-")


# {
#   "責務": {"test_old_run_folders_are_removed": "古い回だけを消し、他は残す"},
#   "引数": {"tmp_path": "作業フォルダ", "request": "pytestの要求"},
#   "戻り値": []
# }
def test_old_run_folders_are_removed(tmp_path, request):
    plugins = request.config.pluginmanager.get_plugins()
    own_basetemp = next(p.own_basetemp for p in plugins if hasattr(p, "own_basetemp"))
    now = 1_000_000.0
    for name in ("run-100-1", "run-999999-2", "other"):
        (tmp_path / name).mkdir()
    made = own_basetemp(tmp_path, 7, now)
    assert made == tmp_path / "run-1000000-7"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["other", "run-999999-2"]
