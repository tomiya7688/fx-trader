# {
#   "責務": {"idea_registry_doc": "再検討の登録簿(config/ideas/*.toml)と実行記録(results/ideas_runs.jsonl)から、設計書 docs/features/idea-registry.md の案の表と結果の表を作る"},
#   "補足": ["本文(要約・方針・結論)は config/ideas/doc_head.md に手で書き、この表を後ろに足して出力する", "使い方: python scripts/research/idea_registry_doc.py"]
# }
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fx_trader.engine import registry as R  # noqa: E402

HEAD = ROOT / "config" / "ideas" / "doc_head.md"
OUT = ROOT / "docs" / "features" / "idea-registry.md"
FDR = ROOT / "results" / "ideas" / "fdr.csv"


# {"責務": {"esc": "表のセルで壊れる文字を置き換える"}, "引数": {"s": "文字列"}, "戻り値": {"s": "整えた文字列"}}
def esc(s: str) -> str:
    return str(s).replace("|", "／").replace("\n", " ")


# {
#   "責務": {"row": "案1件の表の行を作る"},
#   "引数": {"i": "案", "after": "試験番号→再検討の結果の要約"}, "戻り値": {"line": "表の行"}
# }
def row(i: dict, after: dict) -> str:
    untried = "<br>".join(f"({n}) {esc(u)}" for n, u in enumerate(i["untried"], 1))
    st = i["status"]
    res = " / ".join(f"{e}: {esc(after[e])}" for e in i.get("exp", []) if e in after)
    stcell = st + (f"<br>試験 {', '.join(i.get('exp', []))}" if i.get("exp") else "")
    if res:
        stcell += f"<br>結果: {res}"
    return (
        f"| **{i['id']}** {esc(i['name'])}<br>{esc(i['src'])} | {esc(i['tried'])} | {esc(i['result'])} | {esc(i['why'])}（{'・'.join(i['cat'])}） | "
        f"{untried} | {esc(i['revisit'])} | {stcell} |"
    )


# {
#   "責務": {"main": "設計書を書き出す"}, "副作用": {"file": "docs/features/idea-registry.md を上書き"}
# }
def main() -> None:
    ideas, pre, runs = R.load_ideas(), R.load_prereg(), R.read_runs()
    doc = R.export_json(ideas, pre, runs)
    concl = json.loads(
        (ROOT / "results" / "ideas" / "conclusions.json").read_text(encoding="utf-8")
    )
    after = {e: c["after"][:260] + ("…" if len(c["after"]) > 260 else "") for e, c in concl.items()}
    byfile: dict[str, list] = {}
    for i in doc["ideas"]:
        byfile.setdefault(i["file"], []).append(i)
    titles = {
        "core_leadlag.toml": "A. 先行遅行・執行・費用",
        "core_regime_groups.toml": "B. 場面・グループ・相対値・関係・エンジン発見",
        "survey_discovery.toml": "C. 世の中の手法・データ探索・組み合わせ",
        "spot_cost_misc.toml": "D. 費用・金額・遅延・走査の家族",
        "granular.toml": "E. 個別の手法と関係",
    }
    cats = Counter(c for i in doc["ideas"] for c in i["cat"])
    st = Counter(i["status"] for i in doc["ideas"])
    out = [
        HEAD.read_text(encoding="utf-8").rstrip(),
        "",
        "## 原因の分類の集計",
        "",
        "| 原因 | 案の数 |",
        "| --- | --- |",
    ]
    out += [f"| {k} | {v} |" for k, v in cats.most_common()]
    out += [
        "",
        f"状態の内訳: {', '.join(f'{k} {v}件' for k, v in st.items())}（登録 {len(doc['ideas'])} 件、試験 {len(pre)} 件、実行記録 {len(runs)} 件）。",
        "",
    ]
    out += [
        "## 優先度（期待される上積み×試しやすさ）の上位",
        "",
        "| 順位 | 案 | 上積み | 試しやすさ | 積 | 試験 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    top = sorted(doc["ideas"], key=lambda i: -i["ua"] * i["ez"])[:40]
    out += [
        f"| {n} | {i['id']} {esc(i['name'])} | {i['ua']} | {i['ez']} | {i['ua'] * i['ez']} | {', '.join(i.get('exp', [])) or '-'} |"
        for n, i in enumerate(top, 1)
    ]
    out += [
        "",
        "## 再検討の結果（before→after）",
        "",
        "before は登録簿に書いていた従来の結果、after は今回の新しい仕様・期間での結果。数値の全指標は `results/ideas/metrics.csv`、補正（FDR）は `results/ideas/fdr.csv`、実行記録は `results/ideas_runs.jsonl`。",
        "",
        "| 試験 | 対象の案 | before | after | 結論は変わったか |",
        "| --- | --- | --- | --- | --- |",
    ]
    for e in sorted(concl, key=lambda x: (x[0], int(x[1:]))):
        c = concl[e]
        out.append(
            f"| {e} | {', '.join(pre[e]['ideas']) if e in pre else ''} | {esc(c['before'])} | {esc(c['after'])} | {esc(c['changed'])} |"
        )
    out += [
        "",
        "## 登録簿（全件）",
        "",
        "列: 案と出典／試した内容／結果／なぜ勝てなかったか（原因の分類）／まだ試していないやり方／再検討の条件／状態（試験の結果）。",
    ]
    for f, items in byfile.items():
        out += [
            "",
            f"### {titles.get(f, f)}",
            "",
            "| 案と出典 | 試した内容 | 結果 | なぜ勝てなかったか | まだ試していないやり方 | 再検討の条件 | 状態 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        out += [row(i, after) for i in items]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", OUT, len(doc["ideas"]))


if __name__ == "__main__":
    main()
