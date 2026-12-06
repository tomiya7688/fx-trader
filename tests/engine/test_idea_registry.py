# 再検討の登録簿のテスト: 検査・事前登録の強制・再検定の対象の通知・補正・書き出し
import json

import pytest

from fx_trader.engine import registry as R


# {"責務": {"_idea": "テスト用の案を作る"}, "引数": {"i": "id", "n": "未試行の数"}, "戻り値": {"d": "案の辞書"}}
def _idea(i="A", n=3):
    return {
        "id": i,
        "name": "n",
        "src": "s",
        "tried": "t",
        "result": "r",
        "why": "w",
        "cat": ["費用"],
        "untried": ["a"] * n,
        "revisit": "常時",
        "status": "未再検討",
        "exp": ["T1"],
    }


# {"責務": {"_pre": "テスト用の事前登録を作る"}, "引数": {"date": "事前登録の日付"}, "戻り値": {"p": "辞書"}}
def _pre(date="2026-12-01"):
    return {"T1": {"exp": "T1", "ideas": ["A"], "date": date, "spec": "x", "spec_hash": "h"}}


# 実在の登録簿が検査に通り、案が100件以上ある
def test_real_registry_is_valid():
    ideas, pre = R.load_ideas(), R.load_prereg()
    assert len(ideas) >= 100
    assert R.validate_ideas(ideas, pre) == []


# 未試行が3つ未満・重複・分析の空欄を検出する
def test_validate_catches_problems():
    bad = [_idea("A", 2), _idea("A", 3)]
    bad[1]["why"] = ""
    p = R.validate_ideas(bad, _pre())
    assert (
        any("3つ未満" in x for x in p)
        and any("重複" in x for x in p)
        and any("why" in x for x in p)
    )


# 事前登録が無い・日付が後の結果は追記できず、正しければ追記される
def test_append_run_enforces_prereg(tmp_path):
    f = tmp_path / "r.jsonl"
    with pytest.raises(ValueError):
        R.append_run({"exp": "T9", "date": "2026-12-02"}, _pre(), f)
    with pytest.raises(ValueError):
        R.append_run({"exp": "T1", "date": "2026-11-30"}, _pre("2026-12-01"), f)
    R.append_run({"exp": "T1", "date": "2026-12-02", "data": {"n": 5}}, _pre(), f)
    assert R.read_runs(f)[0]["spec_hash"] == "h"


# データが閾値以上に増えた試験と、未実行の試験だけを知らせる(関数の無い試験は挙げない)
def test_due_flags_new_data():
    pre = {"T1": {"ideas": ["A"]}, "T2": {"ideas": ["A"]}, "T3": {"ideas": ["A"]}}
    days = {"bn:BTCUSDT": {f"d{i}" for i in range(20)}, "gmo:BTC_JPY": {f"d{i}" for i in range(20)}}
    runs = [{"exp": "T1", "data": {"n": 10}}, {"exp": "T2", "data": {"n": 18}}]
    f = {"T1": 1, "T2": 1, "T3": 1}
    out = {x["exp"]: x["reason"] for x in R.due(pre, runs, days, 0, min_new=7, funcs=f)}
    assert set(out) == {"T1", "T3"} and out["T3"] == "未実行"
    assert R.due(pre, runs, days, 0, min_new=7, funcs={"T9": 1}) == []


# manifestの完了日から、共通日数を数える
def test_manifest_days_and_state(tmp_path):
    (tmp_path / "manifest_bn.jsonl").write_text(
        '{"sym":"BTCUSDT","day":"2025-01-01","n":1}\n{"sym":"BTCUSDT","day":"2025-01-02","n":1}\n'
    )
    (tmp_path / "manifest_gmo.jsonl").write_text('{"sym":"BTC_JPY","day":"2025-01-02","n":1}\n')
    d = R.manifest_days(tmp_path)
    assert R.data_state("T5", d, 0) == {"n": 1, "last": "2025-01-02"}
    assert R.data_state("S2", d, 123)["n"] == 123


# BH補正は単調で、入力順を保ち、1を超えない
def test_fdr_bh():
    q = R.fdr_bh([0.01, 0.04, 0.03, 0.5])
    assert (
        q[0] == pytest.approx(0.04)
        and q[2] == pytest.approx(0.16 / 3)
        and q[3] == 0.5
        and max(q) <= 1
    )


# 平均が正の系列は小さいp、負は大きいp
def test_one_sided_p():
    assert R.one_sided_p([1.0, 2.0, 1.5, 2.5, 1.0]) < 0.01
    assert R.one_sided_p([-1.0, -2.0, -1.5, -2.5, -1.0]) > 0.99


# 書き出しは、事前登録の試験が全て実行済みの案だけ『再検討済み』にする
def test_export_status(tmp_path):
    doc = R.export_json([_idea("A")], _pre(), [{"exp": "T1", "summary": "ok"}], tmp_path / "i.json")
    assert doc["ideas"][0]["status"] == "再検討済み"
    doc = R.export_json([_idea("A")], _pre(), [], tmp_path / "i.json")
    assert doc["ideas"][0]["status"] == "未再検討"
    assert json.loads((tmp_path / "i.json").read_text(encoding="utf-8"))["n_ideas"] == 1


# {
#   "責務": {"test_read_runs_reads_utf8": "日本語の記録を、端末の既定の文字コードに頼らず読む"},
#   "引数": {"tmp_path": "一時フォルダ", "monkeypatch": "既定の文字コードを差し替える道具"},
#   "戻り値": []
# }
def test_read_runs_reads_utf8(tmp_path, monkeypatch):
    f = tmp_path / "r.jsonl"
    f.write_text('{"exp": "T1", "note": "再検定の記録"}', encoding="utf-8")
    original = type(f).read_text

    def cp932_default(self, encoding=None, errors=None, newline=None):
        return original(self, encoding=encoding or "cp932", errors=errors)

    monkeypatch.setattr(type(f), "read_text", cp932_default)
    assert R.read_runs(f)[0]["note"] == "再検定の記録"
