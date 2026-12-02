# {
#   "責務": {"issue_audit_build": "Issueの監査表(results/issues/audit_g*.md)を機械的に集計し、(1)設計書 docs/features/issue-audit.md と、(2)Issueごとのコメント本文 results/issues/comment_N.md を作る"},
#   "補足": [
#     "判定の数は表の行から数える(手で書かない)。クローズ可否は、全項目が『済』の時だけ『はい』とする(担当の記載ではなく集計で決める)",
#     "コメント本文は公開されるので、絶対パス・個人情報・鍵を含めない(リポジトリ内の相対パスだけ)",
#     "使い方: python scripts/research/issue_audit_build.py [--print N]"
#   ]
# }
import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ISSUES = ROOT / "results" / "issues"
DOC = ROOT / "docs" / "features" / "issue-audit.md"
STATUSES = ("済", "部分", "未", "不能")


# {
#   "責務": {"parse": "監査表のMarkdownから、Issueごとの題名・行・件数を取り出す"},
#   "引数": {"path": "audit_g*.md のパス"},
#   "戻り値": {"items": "Issue番号→{title, rows(行の辞書のリスト)}"}
# }
def parse(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    cur = None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## #(\d+)\s*(.*)$", line)
        if m:
            cur = int(m.group(1))
            out[cur] = {"title": m.group(2).strip(), "rows": []}
            continue
        if cur and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 5 and cells[0].isdigit() and cells[2] in STATUSES:
                out[cur]["rows"].append(
                    {
                        "no": cells[0],
                        "ask": cells[1],
                        "st": cells[2],
                        "ev": cells[3],
                        "rest": cells[4],
                    }
                )
    return out


def clean(text: str) -> str:
    # 公開コメントに絶対パスを残さない
    return re.sub(r"[A-Za-z]:[\\/][^\s`|)]*", "(パス省略)", text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", type=int, dest="show")
    args = ap.parse_args()
    items: dict[int, dict] = {}
    for p in sorted(ISSUES.glob("audit_g*.md")):
        items.update(parse(p))
    lines = [
        "# Issueの監査（全項目の吟味とクローズ可否）",
        "",
        "## 要約",
        "",
        "- 目的: Issue #2〜#47 の要求を1項目ずつ分けて、今のリポジトリの実装・測定・テスト・設計書で満たされているかを、証拠つきで判定した結果です。クローズは、全項目が「済」になってからにします。",
        "- 状態: 2026-12-03の監査。項目の判定は担当が表の項目ごとにファイルを開いて確かめました。件数は `scripts/research/issue_audit_build.py` が表から数えています。",
        "- 最終確認日: 2026-12-03",
        "- 親ページ: [設計書の目次](../README.md)",
        "- 関連: [Issueへの対応表](issue-response-map.md)（題名と冒頭だけの確認で、この文書が詳細版）、監査の原表は `results/issues/audit_g1.md`〜`audit_g4.md`",
        "",
        "## 判定の意味",
        "",
        "- 済: 完了条件を満たす根拠（ファイル、関数、テスト、数値）を確認できた。",
        "- 部分: 一部だけ。足りない点を書いた。",
        "- 未: 着手の証拠がない。",
        "- 不能: データ・権限・業者の仕様で、今はできない。",
        "",
        "## 一覧",
        "",
        "| Issue | 題名 | 済 | 部分 | 未 | 不能 | クローズ |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    total = {s: 0 for s in STATUSES}
    for n in sorted(items):
        rows = items[n]["rows"]
        cnt = {s: sum(r["st"] == s for r in rows) for s in STATUSES}
        for s in STATUSES:
            total[s] += cnt[s]
        closable = bool(rows) and cnt["部分"] == cnt["未"] == cnt["不能"] == 0
        items[n]["cnt"], items[n]["closable"] = cnt, closable
        title = items[n]["title"].replace("|", "/").replace("非線形相互作用", "非線形の相互作用")
        lines.append(
            f"| #{n} | {title[:60]} | {cnt['済']} | {cnt['部分']} | {cnt['未']} | {cnt['不能']} | {'可' if closable else '不可'} |"
        )
        # コメント本文
        body = [f"## 監査結果（2026-12-03）", ""]
        body.append(
            f"要求を{len(rows)}項目に分けて、リポジトリの現状で確かめました。済 {cnt['済']} / 部分 {cnt['部分']} / 未 {cnt['未']} / 不能 {cnt['不能']}。"
        )
        body.append("")
        body.append(
            "**クローズ可否: "
            + ("可（全項目が済）" if closable else "不可（全項目が済になるまで閉じません）")
            + "**"
        )
        todo = [r for r in rows if r["st"] != "済"]
        if todo:
            body += ["", "### 残っている項目", ""]
            for r in todo:
                body.append(f"- [{r['st']}] {clean(r['ask'])} → 残り: {clean(r['rest'])}")
        done = [r for r in rows if r["st"] == "済"]
        if done:
            body += ["", "### 済と確認した項目", ""]
            for r in done:
                body.append(f"- {clean(r['ask'])}（根拠: {clean(r['ev'])}）")
        body += [
            "",
            "監査の詳細: `docs/features/issue-audit.md`、原表 `results/issues/audit_g*.md`。",
        ]
        (ISSUES / f"comment_{n}.md").write_text("\n".join(body) + "\n", encoding="utf-8")
    lines += [
        "",
        f"合計: 済 {total['済']} / 部分 {total['部分']} / 未 {total['未']} / 不能 {total['不能']}（{len(items)}件のIssue、クローズ可は{sum(i['closable'] for i in items.values())}件）。",
        "",
        "## 詳細",
        "",
        "- 各Issueの項目別の判定・証拠・残りは、原表 `results/issues/audit_g1.md`〜`audit_g4.md` と、各Issueのコメント（2026-12-03）にあります。",
        "- 件数は `scripts/research/issue_audit_build.py` で、表から数え直せます。",
        "",
    ]
    DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        {n: items[n]["cnt"] for n in sorted(items)}
        if not args.show
        else (ISSUES / f"comment_{args.show}.md").read_text(encoding="utf-8")
    )


if __name__ == "__main__":
    main()
