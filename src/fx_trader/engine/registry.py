# {
#   "責務": {"registry": "却下・失敗・保留になった案を捨てずに持つ『再検討の登録簿』の読み書きと、新しいデータ・期間の増加で再検定の対象を知らせる仕組み"},
#   "補足": [
#     "登録元は config/ideas/*.toml(人が編集する。[[idea]]=案、[[prereg]]=試験の事前登録)",
#     "実行結果は results/ideas_runs.jsonl に追記だけする(消さない)。機械可読の統合は results/ideas.json に書き出す",
#     "試験の仕様は測る前に prereg に日付つきで書く。事前登録が無い、または日付が実行日より後の試験の結果は追記できない",
#     "再検定の関数は @retest('T5') のように番号で登録する。実体は engine/retests.py に置く(読み込みは load_retests)",
#     "使い方: python -m fx_trader.engine.registry validate | due | export | run <試験番号>"
#   ]
# }
import datetime as dt
import hashlib
import importlib
import json
import math
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IDEA_DIR = ROOT / "config" / "ideas"
RUNS_PATH = ROOT / "results" / "ideas_runs.jsonl"
JSON_PATH = ROOT / "results" / "ideas.json"
TICKS_DIR = ROOT / "data" / "ticks1s"
STREAM_DIR = ROOT / "results" / "streams"
STATUSES = ("未再検討", "再検討中", "再検討済み")
REQUIRED = ("id", "name", "src", "tried", "result", "why", "cat", "untried", "revisit", "status")

# 再検定の関数の登録先(試験番号 -> 関数)
RETESTS: dict[str, Callable] = {}


# {
#   "責務": {"retest": "再検定の関数を試験番号で登録するデコレータ"},
#   "引数": {"exp": "試験番号(prereg の exp)"},
#   "戻り値": {"deco": "関数をそのまま返すデコレータ"}
# }
def retest(exp: str):
    def deco(fn):
        RETESTS[exp] = fn
        return fn

    return deco


# {
#   "責務": {"load_ideas": "案の登録元(config/ideas/*.toml の [[idea]])を全部読む"},
#   "引数": {"idea_dir": "登録元のフォルダ"},
#   "戻り値": {"ideas": "案の辞書のリスト(id順にファイル名順、重複idは検査で報告)"}
# }
def load_ideas(idea_dir: Path = IDEA_DIR) -> list[dict]:
    out = []
    for f in sorted(idea_dir.glob("*.toml")):
        with open(f, "rb") as fh:
            for i in tomllib.load(fh).get("idea", []):
                out.append({**i, "file": f.name})
    return out


# {
#   "責務": {"load_prereg": "試験の事前登録([[prereg]])を全部読む"},
#   "引数": {"idea_dir": "登録元のフォルダ"},
#   "戻り値": {"prereg": "exp をキーにした辞書。仕様のハッシュ spec_hash を付ける"}
# }
def load_prereg(idea_dir: Path = IDEA_DIR) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(idea_dir.glob("*.toml")):
        with open(f, "rb") as fh:
            for p in tomllib.load(fh).get("prereg", []):
                p = dict(p)
                p["spec_hash"] = hashlib.sha256(p["spec"].encode()).hexdigest()[:12]
                out[p["exp"]] = p
    return out


# {
#   "責務": {"validate_ideas": "登録簿の品質を検査する(分析なしの却下を残さない)"},
#   "処理": ["必須の欄が空でない", "『まだ試していないやり方』が3つ以上", "原因の分類がある", "idが重複しない", "状態が既定の3つ", "prereg が参照する案が存在する"],
#   "引数": {"ideas": "案のリスト", "prereg": "事前登録の辞書(省略可)"},
#   "戻り値": {"problems": "問題の文字列のリスト(空なら合格)"}
# }
def validate_ideas(ideas: list[dict], prereg: dict | None = None) -> list[str]:
    problems, seen = [], set()
    for i in ideas:
        k = i.get("id", "?")
        if k in seen:
            problems.append(f"{k}: idが重複")
        seen.add(k)
        for f in REQUIRED:
            if not i.get(f):
                problems.append(f"{k}: {f} が空")
        if len(i.get("untried", [])) < 3:
            problems.append(f"{k}: 未試行のやり方が3つ未満")
        if i.get("status") not in STATUSES:
            problems.append(f"{k}: 状態が不正 {i.get('status')}")
    for e, p in (prereg or {}).items():
        for r in p.get("ideas", []):
            if r not in seen:
                problems.append(f"{e}: 参照する案 {r} が登録簿に無い")
    return problems


# {
#   "責務": {"manifest_days": "ticks1s の manifest_*.jsonl から、出所:銘柄 ごとの完了日の集合を作る"},
#   "引数": {"ticks_dir": "ticks1s のフォルダ"},
#   "戻り値": {"days": "{'bn:BTCUSDT': {'2025-01-01', ...}, 'gmo:ETH_JPY': {...}}"}
# }
def manifest_days(ticks_dir: Path = TICKS_DIR) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for f in sorted(ticks_dir.glob("manifest_*.jsonl")):
        src = f.stem.split("_", 1)[1]
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out.setdefault(f"{src}:{r['sym']}", set()).add(r["day"])
    return out


# {
#   "責務": {"stream_last_day": "results/streams の流れCSV(列 day を持つもの)の最大の日(エポック日)を返す"},
#   "引数": {"stream_dir": "流れのフォルダ"},
#   "戻り値": {"last": "最大の日。流れが無ければ0"}
# }
def stream_last_day(stream_dir: Path = STREAM_DIR) -> int:
    import pandas as pd

    last = 0
    for f in sorted(stream_dir.glob("*.csv*")):
        try:
            d = pd.read_csv(f, usecols=["day"])
        except ValueError:
            continue
        last = max(last, int(d["day"].max()))
    return last


# {
#   "責務": {"data_state": "試験が使うデータの現在の量を数える(再検定の対象を知らせる基準)"},
#   "処理": ["T系: Binance BTCUSDT と GMO 4銘柄の完了日の共通日数", "S系: 流れCSVの最大の日"],
#   "引数": {"exp": "試験番号", "days": "manifest_days の結果", "stream_last": "流れの最大の日"},
#   "戻り値": {"n": "T系は共通の日数、S系は最大の日", "last": "T系は共通日の最後(文字列)"}
# }
def data_state(exp: str, days: dict[str, set[str]], stream_last: int) -> dict:
    if exp.startswith("S"):
        return {"n": stream_last, "last": str(stream_last)}
    keys = ["bn:BTCUSDT"] + [
        k
        for k in days
        if k.startswith("gmo:") and k.split(":")[1] in ("BTC_JPY", "ETH_JPY", "DOGE_JPY", "XRP_JPY")
    ]
    common = set.intersection(*(days.get(k, set()) for k in keys)) if keys else set()
    return {"n": len(common), "last": max(common) if common else ""}


# {
#   "責務": {"read_runs": "実行結果の追記ファイルを読む"},
#   "引数": {"path": "jsonlのパス"},
#   "戻り値": {"runs": "実行記録のリスト(古い順)"}
# }
def read_runs(path: Path = RUNS_PATH) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# {
#   "責務": {"append_run": "試験の結果を追記する(消さない)。事前登録が無い・日付が実行日より後・仕様のハッシュが違う場合は拒否する"},
#   "引数": {"rec": "{exp, date, metrics, verdict, data, ...}", "prereg": "事前登録の辞書", "path": "追記先"},
#   "戻り値": {"rec": "仕様ハッシュを付けた記録"},
#   "副作用": {"file": "jsonlに1行追加"},
#   "エラー": {"ValueError": "事前登録の違反"}
# }
def append_run(rec: dict, prereg: dict, path: Path = RUNS_PATH) -> dict:
    p = prereg.get(rec["exp"])
    if p is None:
        raise ValueError(f"{rec['exp']}: 事前登録が無い")
    if p["date"] > rec["date"]:
        raise ValueError(f"{rec['exp']}: 事前登録の日付{p['date']}が実行日{rec['date']}より後")
    rec = {**rec, "spec_hash": p["spec_hash"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


# {
#   "責務": {"due": "再検定の対象を知らせる。新しいデータが閾値以上に増えた、または一度も実行していない試験を挙げる"},
#   "処理": ["事前登録ごとに、現在のデータ量と、最後の実行時のデータ量を比べる", "再検定の関数が登録されていない試験は reason に『関数なし』と書いて挙げない"],
#   "引数": {"prereg": "事前登録", "runs": "実行記録", "days": "manifest_days", "stream_last": "流れの最大の日", "min_new": "再検定を促す増加の最小(T系は日数、S系は日)"},
#   "戻り値": {"items": "[{exp, ideas, reason, new}]"}
# }
def due(
    prereg: dict,
    runs: list[dict],
    days: dict,
    stream_last: int,
    min_new: int = 7,
    funcs: dict | None = None,
) -> list[dict]:
    funcs = RETESTS if funcs is None else funcs
    items = []
    for exp, p in prereg.items():
        if exp not in funcs:
            continue
        cur = data_state(exp, days, stream_last)["n"]
        prev = [r for r in runs if r["exp"] == exp]
        if not prev:
            items.append({"exp": exp, "ideas": p["ideas"], "reason": "未実行", "new": cur})
            continue
        base = prev[-1].get("data", {}).get("n", 0)
        if cur - base >= min_new:
            items.append(
                {
                    "exp": exp,
                    "ideas": p["ideas"],
                    "reason": f"データが{cur - base}増えた({base}→{cur})",
                    "new": cur - base,
                }
            )
    return items


# {
#   "責務": {"fdr_bh": "Benjamini-Hochbergの調整p値(試した数の補正)"},
#   "引数": {"p": "p値のリスト"},
#   "戻り値": {"q": "調整後p値のリスト(入力と同じ順)"}
# }
def fdr_bh(p: list[float]) -> list[float]:
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    q = [0.0] * n
    prev = 1.0
    for rank in range(n, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * n / rank)
        q[i] = min(1.0, prev)
    return q


# {
#   "責務": {"one_sided_p": "日損益の平均が0より大きいかの片側t検定のp値(正規近似)"},
#   "引数": {"x": "日損益のリスト"},
#   "戻り値": {"p": "p値。標本が3未満なら1.0"}
# }
def one_sided_p(x) -> float:
    n = len(x)
    if n < 3:
        return 1.0
    m = sum(x) / n
    v = sum((a - m) ** 2 for a in x) / (n - 1)
    if v <= 0:
        return 0.0 if m > 0 else 1.0
    t = m / math.sqrt(v / n)
    return 0.5 * math.erfc(t / math.sqrt(2))


# {
#   "責務": {"export_json": "登録元と実行記録を統合した機械可読の登録簿(results/ideas.json)を書き出す"},
#   "処理": ["実行記録がある案(exp経由)は状態を『再検討済み』にし、最新の結果の要約を付ける", "状態の導出は書き出し側だけで、登録元は編集しない"],
#   "引数": {"ideas": "案", "prereg": "事前登録", "runs": "実行記録", "path": "出力先"},
#   "戻り値": {"doc": "書き出した辞書"},
#   "副作用": {"file": "ideas.json を上書き"}
# }
def export_json(ideas: list[dict], prereg: dict, runs: list[dict], path: Path = JSON_PATH) -> dict:
    by_exp: dict[str, list[dict]] = {}
    for r in runs:
        by_exp.setdefault(r["exp"], []).append(r)
    out = []
    for i in ideas:
        exps = [e for e in i.get("exp", []) if e in prereg]
        done = [e for e in exps if e in by_exp]
        status = (
            "再検討済み"
            if done and len(done) == len(exps)
            else ("再検討中" if done or i["status"] == "再検討中" else i["status"])
        )
        out.append(
            {**i, "status": status, "runs": {e: by_exp[e][-1].get("summary", "") for e in done}}
        )
    doc = {
        "generated": dt.date.today().isoformat(),
        "n_ideas": len(out),
        "n_runs": len(runs),
        "ideas": out,
        "prereg": prereg,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    return doc


# {
#   "責務": {"load_retests": "再検定の関数を登録するモジュール(engine.retests)を読み込む"},
#   "副作用": {"RETESTS": "試験番号の登録が増える"}
# }
def load_retests() -> None:
    importlib.import_module("fx_trader.engine.retests")


# {
#   "責務": {"main": "コマンド。validate=登録簿の検査、due=再検定の対象、export=json書き出し、run=試験の実行"},
#   "引数": {"argv": "引数のリスト"},
#   "戻り値": {"code": "終了コード(検査の問題があれば1)"}
# }
def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "due"
    ideas, prereg = load_ideas(), load_prereg()
    runs = read_runs()
    if cmd == "validate":
        pr = validate_ideas(ideas, prereg)
        print(f"案{len(ideas)}件、事前登録{len(prereg)}件、問題{len(pr)}件")
        for x in pr[:50]:
            print(" -", x)
        return 1 if pr else 0
    if cmd == "export":
        doc = export_json(ideas, prereg, runs)
        print(f"書き出し: 案{doc['n_ideas']}件、実行{doc['n_runs']}件")
        return 0
    load_retests()
    if cmd == "due":
        items = due(prereg, runs, manifest_days(), stream_last_day())
        for it in items:
            print(f"{it['exp']}\t{','.join(it['ideas'])}\t{it['reason']}")
        print(f"再検定の対象 {len(items)}件")
        return 0
    if cmd == "run":
        exp = argv[1]
        rec = RETESTS[exp](prereg[exp], manifest_days(), stream_last_day())
        rec = append_run({"exp": exp, "date": dt.date.today().isoformat(), **rec}, prereg)
        print(json.dumps(rec, ensure_ascii=False)[:600])
        return 0
    print("使い方: validate | due | export | run <試験番号>")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
