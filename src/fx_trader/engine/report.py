# {
#   "責務": {"report": "エンジンの結果を、設計書の自動の表(docs/features/engine-findings.md)と、人が読む提案(proposals.md の自動ブロック)に書き出す"},
#   "補足": ["proposals.md は他の担当も編集するので、マーカー(<!-- engine:auto:start/end -->)の間だけを置き換え、他の行は触りません"]
# }
import json
import re
from datetime import date
from pathlib import Path

from fx_trader.engine.screen import METHODS

START, END = "<!-- engine:auto:start -->", "<!-- engine:auto:end -->"


# {
#   "責務": {"_c": "表のセルに入れる文字列から、表を壊す縦線をエスケープする"}, "引数": {"s": "文字列"}, "戻り値": {"s": "エスケープ後"}
# }
def _c(s) -> str:
    return str(s).replace("|", "\\|")


# {
#   "責務": {"_fmt": "数値を短く表示する"}, "引数": {"v": "値"}, "戻り値": {"s": "文字列"}
# }
def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


VOL_FAMILY = ("lrv", "hl", "vol", "maxabs", "dstd", "std", "retz", "dist_", "rank", "z")


# {
#   "責務": {"is_trivial": "自明な関連か。実現変動の目的変数に、同じ資産(または同じ円クロス群)の変動の特徴が効く、変動の持続を指す"},
#   "引数": {"target": "目的変数名(T:fx:USD_JPY:lrv)", "feature": "特徴名(fx:USD_JPY|lrv5)"}, "戻り値": {"b": "真偽"}
# }
def is_trivial(target: str, feature: str) -> bool:
    if not target.endswith(":lrv"):
        return False
    asset = target[2:-4]
    series, _, fam = feature.partition("|")
    if not fam.startswith(("lrv", "hl", "vol", "maxabs", "dstd", "retz")):
        return False
    return series == asset or (series.startswith("fx:") and asset.startswith("fx:"))


# {
#   "責務": {"top_findings": "採点表から、手法一致数・時間の頑健性・多重検定の補正を満たす上位を取り出す"},
#   "引数": {"store": "EngineStore", "limit": "件数", "min_agree": "手法一致の下限"}, "戻り値": {"rows": "辞書の一覧(score降順)"}
# }
def top_findings(store, limit=40, min_agree=3):
    out = []
    for t, f, rk, sc, ag, det in store.con.execute(
        "select target, feature, rank, score, agreement, detail from scores order by score desc, agreement desc"
    ):
        d = json.loads(det)
        if ag < min_agree or not d["flags"]["fdr"]:
            continue
        out.append(
            {
                "target": t,
                "feature": f,
                "rank": rk,
                "score": sc,
                "agreement": ag,
                "trivial": is_trivial(t, f),
                **d,
            }
        )
        if len(out) >= limit:
            break
    return out


# {
#   "責務": {"write_findings": "engine-findings.md を自動で書き出す(要約・件数・上位の関連・相互作用・ルール・影響の向き)"},
#   "引数": {"store": "EngineStore", "path": "出力先", "meta": "{series, features, targets, n_pairs, n_stage2, last_day} など", "limit": "上位の件数"},
#   "戻り値": {"top": "上位の一覧"}, "副作用": {"md": "ファイル全体を置換"}
# }
def write_findings(store, path: Path, meta: dict, limit: int = 40):
    allf = top_findings(store, 100000)
    top = [r for r in allf if not r["trivial"]][:limit]
    triv = [r for r in allf if r["trivial"]]
    L = []
    L.append("# エンジンの発見（自動で書き出す表）\n")
    L.append("## 要約\n")
    L.append(
        "- 目的: 手元の全系列を横断して自動で測った関連のうち、複数の手法・前半後半・直近・時間減衰・多重検定の補正を通ったものを、上位から並べる。人が読む提案は [提案書](proposals.md) の自動ブロックに出る。"
    )
    L.append("- 状態: 自動生成（`python -m fx_trader engine run` が書き換える。手で編集しない）。")
    L.append(f"- 最終確認日: {date.today().isoformat()}")
    L.append("- 親ページ: [設計書の目次](../README.md)")
    L.append(
        "- 関連: [エンジンの設計](engine-design.md)、[エンジンの検証](engine-validation.md)、[統計・数値分析の手法](statistical-methods.md)\n"
    )
    L.append("## 規模\n")
    L.append("| 項目 | 値 |\n| --- | --- |")
    for k, v in meta.items():
        L.append(f"| {k} | {v} |")
    L.append(
        "\n注意: ここに並ぶのは、全期間を使った**探索の結果**で、そのまま採用ではない。採用は、`engine validate` の未来を使わない逐次の検証（[エンジンの検証](engine-validation.md)）と、既存の仮説→検証→採用の流れ（[提案書](proposals.md)）を通ってからである。\n"
    )
    L.append(f"## 上位の関連（自明を除く。手法一致3以上、FDR通過、score順）\n")
    L.append(
        f"自明な関連（実現変動の持続: 同じ資産・同じ円クロス群の変動の特徴が次の日の変動を説明する）は {len(triv)} 件あり、下の「自明な関連」に分けた。\n"
    )
    L.append(
        "手法は "
        + "・".join(METHODS)
        + f"（{len(METHODS)}個）。前半/後半・直近・減衰は、それぞれ同じ符号で続いているか。Bonfはp×全対数<0.05。\n"
    )
    L.append(
        "| 順位 | 目的変数 | 特徴 | 点 | 一致/11 | ρ全 | ρ前半 | ρ後半 | ρ直近 | ρ減衰 | 前後 | 直近 | 減衰 | Bonf |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for i, r in enumerate(top, 1):
        fl = r["flags"]
        mk = lambda b: "○" if b else "×"  # noqa: E731
        L.append(
            f"| {i} | {_c(r['target'])} | {_c(r['feature'])} | {r['score']:.0f} | {r['agreement']} | {_fmt(r['r_spearman'])} | {_fmt(r['r_first'])} | {_fmt(r['r_second'])} | {_fmt(r['r_recent'])} | {_fmt(r['r_decay'])} | {mk(fl['halves'])} | {mk(fl['recent'])} | {mk(fl['decay'])} | {mk(fl['bonferroni'])} |"
        )
    if not top:
        L.append("| - | （条件を満たす関連はありません） | | | | | | | | | | | | |")
    L.append("\n## 自明な関連（変動の持続。参考）\n")
    L.append("| 目的変数 | 特徴 | 点 | 一致/11 | ρ全 |\n| --- | --- | --- | --- | --- |")
    for r in triv[:8]:
        L.append(
            f"| {_c(r['target'])} | {_c(r['feature'])} | {r['score']:.0f} | {r['agreement']} | {_fmt(r['r_spearman'])} |"
        )
    L.append("\n## 非線形・相互作用\n")
    L.append(
        "積は、片方ずつの効果を除いた偏相関（BHで補正）。joint_topは『両方が上位3分位の日』の平均の差のt値。\n"
    )
    L.append(
        "| 種類 | 目的変数 | 特徴A | 特徴B | 統計量 | q | 前半 | 後半 |\n| --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    q = store.con.execute(
        "select target, kind, a, b, stat, p, q, detail from interactions where kind in ('product','joint_top') and q is not null order by q limit 15"
    ).fetchall()
    for t, kind, a, b, stat, p, qq, det in q:
        d = json.loads(det)
        L.append(
            f"| {kind} | {_c(t)} | {_c(a)} | {_c(b)} | {_fmt(stat)} | {qq:.3g} | {_fmt(d.get('r_first'))} | {_fmt(d.get('r_second'))} |"
        )
    L.append("\n### 浅い木のルール（前70%で作り、後30%で確認）\n")
    L.append(
        "| 目的変数 | 条件 | 前の平均 | 後の平均 | 後の件数 | 同符号 |\n| --- | --- | --- | --- | --- | --- |"
    )
    for t, a, stat, det in store.con.execute(
        "select target, a, stat, detail from interactions where kind='rule' order by abs(stat) desc limit 12"
    ):
        d = json.loads(det)
        L.append(
            f"| {_c(t)} | {_c(a)} | {_fmt(d['mean_train'], 5)} | {_fmt(d['mean_test'], 5)} | {d['n_test']} | {'○' if d['same_sign'] else '×'} |"
        )
    L.append("\n### GBMの相互作用（Friedman H。大きいほど強い）\n")
    L.append("| 目的変数 | 特徴A | 特徴B | H |\n| --- | --- | --- | --- |")
    for t, a, b, stat in store.con.execute(
        "select target, a, b, stat from interactions where kind='gbm_h' order by stat desc limit 10"
    ):
        L.append(f"| {_c(t)} | {_c(a)} | {_c(b)} | {_fmt(stat)} |")
    L.append("\n## 資産間の影響の向き（近似）\n")
    L.append(
        "グレンジャー=前日までのaの動きがbの動きを説明（BH補正済み）。pc_v=PCの近似でv字構造から決めた向き。lingam=非ガウス性で決めた向き。向きの図は仮説で、介入の証拠ではない。\n"
    )
    L.append("| 種類 | 原因側 | 結果側 | 統計量 | 直近でも有意 |\n| --- | --- | --- | --- | --- |")
    for s, d_, kind, stat, det in store.con.execute(
        "select src, dst, kind, stat, detail from causal_edges order by case kind when 'granger' then 0 else 1 end, stat desc limit 40"
    ):
        dd = json.loads(det)
        L.append(
            f"| {kind} | {_c(s)} | {_c(d_)} | {_fmt(stat)} | {('○' if dd.get('recent_same') else '×') if kind == 'granger' else '-'} |"
        )
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return top


# {
#   "責務": {"write_proposals": "proposals.md の自動ブロック(マーカーの間)を、上位の関連の提案(E1〜)に置き換える。マーカーが無ければ末尾に追加する"},
#   "引数": {"top": "top_findingsの結果", "path": "proposals.md", "n": "提案にする件数"}, "副作用": {"proposals.md": "自動ブロックだけ更新"}
# }
def write_proposals(top, path: Path, n: int = 6):
    seen, rows = set(), []
    for r in top:
        key = (
            r["target"].split(":")[1] if r["target"].count(":") >= 2 else r["target"],
            r["feature"],
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(r)
        if len(rows) >= n:
            break
    B = [
        START,
        "",
        "### 追加の提案（エンジンの自動発見。人が読む形。毎回の実行で入れ替わる）",
        "",
        "| 番号 | 案 | 仮説 | 検証 | 状態 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(rows, 1):
        sign = "正" if r["r_spearman"] > 0 else "負"
        B.append(
            f"| E{i} | {_c(r['feature'])} を、{_c(r['target'])} の予測・場面の特徴に渡す | 翌日の {_c(r['target'])} と{sign}の関連（ρ={r['r_spearman']:.3f}、手法一致{r['agreement']}/11、前半{r['r_first']:.3f}・後半{r['r_second']:.3f}・直近{r['r_recent']:.3f}） | `engine validate` の未来を使わない逐次で、before→after（正解率・自信別・較正・費用後・日勝率・日シャープ・最悪の日・直近）を測る | 探索で発見（未検証。[発見の表](engine-findings.md)） |"
        )
    if not rows:
        B.append("| - | （今回の実行で、条件を満たす発見はありません） | | | |")
    B += ["", END]
    block = "\n".join(B)
    text = path.read_text(encoding="utf-8")
    if START in text and END in text:
        text = re.sub(
            re.escape(START) + r".*?" + re.escape(END), lambda _m: block, text, flags=re.S
        )
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")
