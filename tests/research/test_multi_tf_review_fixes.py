import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_dir = Path(__file__).resolve().parents[2] / "scripts" / "research"
sys.path.insert(0, str(_dir))


# {
#   "責務": {"_load": "スクリプトをファイルから読み込む"},
#   "引数": {"name": "モジュール名"},
#   "戻り値": {"mod": "読み込んだモジュール"}
# }
def _load(name):
    s = importlib.util.spec_from_file_location(name, _dir / f"{name}.py")
    mod = importlib.util.module_from_spec(s)
    sys.modules[name] = mod
    s.loader.exec_module(mod)
    return mod


scan = _load("multi_tf_scan")
rg = _load("multi_tf_regime")
hold = _load("multi_tf_hold")
cr = _load("multi_tf_candidate_regime")
ho = _load("multi_tf_holdout")

MIN = 60000
T0 = scan.to_ms("2024-01-01")


# {
#   "責務": {"_series": "終値の列から、連続する足の番号・開始時刻・終値を作る"},
#   "引数": {"close": "終値の列"},
#   "戻り値": {"k,t,c": "足の番号・開始ms・終値"}
# }
def _series(close):
    k = np.arange(len(close), dtype=np.int64) + T0 // MIN
    return k, k * MIN, np.asarray(close, dtype=np.float64)


# {
#   "責務": {"test_zero_hold_move_trade_is_kept": "H足の変化が0でも取引と費用は残る"},
#   "引数": {},
#   "戻り値": []
# }
def test_zero_hold_move_trade_is_kept():
    k, t, c = _series([100, 101, 102, 103, 104, 100, 101])
    code = scan.state_codes("bin2", scan.log_returns(k, c), np.full(len(c), np.nan), np.empty(0))
    code_b, _ = hold.hold_return_codes("bin2", k, c, t, MIN, 5, T0 + 10**12)
    assert code_b[6] == -1
    tr = hold.select_trades(code, k, t, c, MIN, 5, T0, T0 + 10**12)
    assert list(tr["idx"]) == [1]
    res = hold.apply_rule(np.array([-1.0, 1.0]), tr["a"], tr["x"], 1.0)
    assert res["n_trades"] == 1
    assert res["net_bp"] == pytest.approx(-scan.COST_BP)
    # 遷移検定の標本(終了状態が必要)には入らない
    test = hold.select_trades(code, k, t, c, MIN, 5, T0, T0 + 10**12, end_code=code_b)
    assert len(test["idx"]) == 0


# {
#   "責務": {"test_trade_positions_do_not_depend_on_later_close": "後の終値で建て位置が変わらない"},
#   "引数": {},
#   "戻り値": []
# }
def test_trade_positions_do_not_depend_on_later_close():
    base = [100, 101, 102, 103, 104, 100, 101]
    out = []
    for last in (101, 102):
        k, t, c = _series(base[:-1] + [last])
        code = np.array([-1, 1, -1, -1, -1, -1, -1], dtype=np.int8)
        out.append(hold.select_trades(code, k, t, c, MIN, 5, T0, T0 + 10**12)["idx"])
    assert np.array_equal(out[0], out[1])


# {
#   "責務": {"test_stage1_rule_keeps_zero_next_move": "次の足の変化が0の取引も数える"},
#   "引数": {},
#   "戻り値": []
# }
def test_stage1_rule_keeps_zero_next_move():
    k, t, c = _series([100, 101, 102, 102, 103, 104, 104, 105])
    r = scan.log_returns(k, c)
    code = scan.state_codes("bin2", r, np.full(len(c), np.nan), np.empty(0))
    mid = T0 + 4 * MIN
    res = scan.rule_pnl(code, r, k, t, 2, (T0, mid), (mid, T0 + 8 * MIN), MIN)
    # 確認の建ては位置4と5(位置6は今の足の変化が0で状態が無効)。位置5は次の足の変化が0でも数える
    assert res["n_trades"] == 2
    up = np.log(104 / 103) * 1e4
    assert res["gross_bp"] == pytest.approx(up / 2)


# {
#   "責務": {"test_hold_direction_is_next_bar_for_all_holds": "全保有期間の向きは次の1足の符号"},
#   "引数": {},
#   "戻り値": []
# }
def test_hold_direction_is_next_bar_for_all_holds():
    # 次の足は反転し、数十足先では順張りになる系列
    rng = np.random.default_rng(3)
    n = 40000
    drift = np.repeat(rng.choice([-3e-4, 3e-4], size=n // 300 + 1), 300)[:n]
    noise = rng.normal(0, 5e-4, n + 1)
    r = drift + noise[1:] - 0.9 * noise[:-1]
    k = np.arange(n, dtype=np.int64) + T0 // MIN
    agg = {"k": k, "t": k * MIN, "c": 100 * np.exp(np.cumsum(r)), "step_ms": MIN}
    bounds = (T0, T0 + 20000 * MIN, T0 + 20000 * MIN, T0 + n * MIN)
    units = [hold.evaluate_unit(agg, "bin2", bounds, H, 100, 21) for H in (1, 5, 20)]
    stage1 = scan.scan_series(agg, "bin2", bounds, 100, 21, "shift")["rule"]["direction"]
    assert [u["direction"] for u in units] == [stage1] * 3


# {
#   "責務": {"test_enumeration_count_excludes_early_stop": "早期打ち切りを全列挙に数えない"},
#   "引数": {},
#   "戻り値": []
# }
def test_enumeration_count_excludes_early_stop():
    assert scan.all_shifts_done(100, 81, 5000)  # 100-2*10+1=81通りを全部
    assert not scan.all_shifts_done(100, 40, 5000)
    assert not scan.all_shifts_done(6937, 400, 5000)  # 早期打ち切り


# {
#   "責務": {"test_scan_records_start_and_handles_no_units": "発見開始日の記録と単位0件"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_scan_records_start_and_handles_no_units(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "open_readonly", lambda p: None)
    monkeypatch.setattr(scan, "load_minutes", lambda *a: tuple(np.empty(0) for _ in range(5)))
    out, page = tmp_path / "o.json", tmp_path / "o.html"
    argv = ["--assets", "crypto", "--null", "shift", "--crypto-disc-start", "2023-01-01"]
    assert scan.main([*argv, "--out-json", str(out), "--out-html", str(page)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["periods"]["crypto"]["discovery"][0] == "2023-01-01"
    assert res["comparison"]["cells_fully_enumerated"] == 0
    text = page.read_text(encoding="utf-8")
    assert "段階1では出していません" not in text
    assert "rule" in text


# {
#   "責務": {"test_write_new_is_exclusive": "既存の出力を上書きしない"},
#   "引数": {"tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_write_new_is_exclusive(tmp_path):
    p = tmp_path / "a" / "x.json"
    assert scan.write_new(p, "first")
    assert not scan.write_new(p, "second")
    assert p.read_text(encoding="utf-8") == "first"


# {
#   "責務": {"test_outputs_created_during_run_are_not_overwritten": "計算中の出力は守り終了2"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_outputs_created_during_run_are_not_overwritten(monkeypatch, tmp_path):
    for mod in (rg, hold, cr):
        out = tmp_path / f"{mod.__name__}.json"

        # 計算の途中で別の実行が出力を作ったことを模す
        def fake(args, path=out):
            path.write_text("other", encoding="utf-8")
            return {"summary": {}, "reproduction_all_match": True}

        monkeypatch.setattr(mod, "run", fake)
        assert mod.main(["--out-json", str(out)]) == 2
        assert out.read_text(encoding="utf-8") == "other"


# {
#   "責務": {"_fake_holdout": "保留の読み取りを偽物に差し替え、読んだ終端を記録する"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ", "match": "再現が一致するか"},
#   "戻り値": {"ends": "読み取りの終端msの記録"}
# }
def _fake_holdout(monkeypatch, tmp_path, match=True):
    ends = []

    # 要求された終端を記録して1本だけ返す
    def load(db, asset, symbol, start, end):
        ends.append(end)
        ts = np.array([min(end, scan.to_ms("2026-10-01")) - MIN])
        return (ts, *(np.ones(1) for _ in range(4)))

    # 保留の始めより後の固定の損益を返す
    def trades(agg, bounds):
        n = ho.EXPECT_N if match else 1
        out = {"disc_net": np.full(n, ho.EXPECT_MEAN), "vol_threshold": 0.0}
        if bounds[3] is not None:
            out["hold_net"] = np.full(40, 20.0)
            out["hold_t"] = bounds[2] + np.arange(40) * MIN
        return out

    monkeypatch.setattr(ho, "LEDGER_PATH", tmp_path / "ledger" / "cand.json")
    monkeypatch.setattr(ho, "SHARED_LEDGER_PATH", tmp_path / "shared" / "cand.json")
    monkeypatch.setattr(ho.m, "open_readonly", lambda p: None)
    monkeypatch.setattr(ho.m, "load_minutes", load)
    monkeypatch.setattr(ho, "region_trades", trades)
    return ends


# {
#   "責務": {"test_holdout_is_read_only_once_regardless_of_output": "出力先を変えても再読取しない"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_holdout_is_read_only_once_regardless_of_output(monkeypatch, tmp_path):
    ends = _fake_holdout(monkeypatch, tmp_path)
    assert ho.main(["--out-json", str(tmp_path / "1.json")]) == 0
    assert ho.LEDGER_PATH.exists()
    ends.clear()
    assert ho.main(["--out-json", str(tmp_path / "2.json")]) == 2
    assert ends == []
    assert not ho.reserve_holdout()


# {
#   "責務": {"test_reservation_is_shared_between_checkouts": "別の作業コピーからも再読取しない"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_reservation_is_shared_between_checkouts(monkeypatch, tmp_path):
    ends = _fake_holdout(monkeypatch, tmp_path)
    assert ho.main(["--out-json", str(tmp_path / "1.json")]) == 0
    # 記録がまだコミットされていない別の作業コピーを模す
    monkeypatch.setattr(ho, "LEDGER_PATH", tmp_path / "other_checkout" / "cand.json")
    ends.clear()
    assert ho.main(["--db", "x.sqlite3", "--out-json", str(tmp_path / "2.json")]) == 2
    assert ends == []
    assert not ho.reserve_holdout()


# {
#   "責務": {"test_holdout_mismatch_does_not_consume": "不一致なら保留を読まない"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_holdout_mismatch_does_not_consume(monkeypatch, tmp_path):
    ends = _fake_holdout(monkeypatch, tmp_path, match=False)
    assert ho.main(["--out-json", str(tmp_path / "1.json")]) == 3
    assert ends == [scan.to_ms(scan.HOLD_OUT)]
    assert not ho.LEDGER_PATH.exists()


# {
#   "責務": {"test_holdout_failure_after_read_stays_consumed": "読取後に失敗しても読取済みが残る"},
#   "引数": {"monkeypatch": "pytest", "tmp_path": "一時ディレクトリ"},
#   "戻り値": []
# }
def test_holdout_failure_after_read_stays_consumed(monkeypatch, tmp_path):
    _fake_holdout(monkeypatch, tmp_path)

    # 判定中の失敗を模す
    def boom(net, years):
        raise OSError("boom")

    monkeypatch.setattr(ho, "judge", boom)
    with pytest.raises(OSError):
        ho.main(["--out-json", str(tmp_path / "1.json")])
    assert ho.LEDGER_PATH.exists()


# {
#   "責務": {"test_committed_ledger_marks_consumed_candidate": "読取済みの記録がある"},
#   "引数": {},
#   "戻り値": []
# }
def test_committed_ledger_marks_consumed_candidate():
    real = _load("multi_tf_holdout")
    assert real.LEDGER_PATH.exists()
