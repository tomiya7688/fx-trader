"""UserPromptSubmitフック: 「次」に読み替えの指示と毎回の設計の手順を添える（個人情報なし）。"""

import json
import sys

# 1行目がこれらのどれかなら、続きの指示とみなす(2行目以降の追加の指示があってもよい)
NEXT_WORDS = {"次", "つぎ", "次へ", "next", "n", "続き", "設計者"}
NEXT_TEXT = (
    "[自動読み替え] ユーザーの「次」は次の指示を意味する: 現在の目標・Issue・設計書に沿う次の一巡を確認なしで進める。"
    "対象があるものは言われなくても毎回すべて行う: 調査・収集・分析・提案・選択・新規・設計・実装・修正・改善・調整・強化・統合。"
    "案の選択は根拠で自分で決め、区切りのよい所(関連テスト通過・設計書更新済み・コミット可能な単位)まで進める。"
    "一巡ごとにcommit・push・PR作成を行い、必須レビュー(7者、PRではCopilotとCodeRabbitも)を依頼し、CIと必須チェックが通ってからマージする。--adminや必須チェックの迂回はしない。迷う時は進める。完了後は結果と次の候補を1回だけ短く報告する。"
    "破壊的操作・課金・秘密・必須レビュー/CIの迂回は従来どおり確認する。実注文と送金はしない。"
    "収集はサーバーに負荷をかけず、大きなダウンロードは取得元と大きさを示して許可を得る。"
    "\n[毎回の設計] 言われなくても skill designer-cycle を1周行う"
    "(手順は docs/workflow/designer.md)。設計を進め、新しい機能・分析・改善を提案する。"
    "調べる作業はサブエージェントに任せる(基本はhaikuの design-scout、"
    "案作りはsonnetの design-proposer、難しい判定はopusの design-critic)。"
)


# {"責務":{"main":"「次」だけの入力に読み替え指示を添える"},
#  "処理":["入力JSONを読む","1行目が続きの言葉なら一巡と毎回の設計の指示を出力する"],
#  "引数":[],"戻り値":[],"副作用":{"stdout":"追加文脈のJSON"}}
def main():
    try:
        data = json.loads(sys.stdin.buffer.read().decode("utf-8", "replace"))
    except ValueError:
        return
    lines = str(data.get("prompt", "")).strip().splitlines()
    if lines and lines[0].strip().lower() in NEXT_WORDS:
        out = {
            "hookSpecificOutput": {
                "hookEventName": "UserPromptSubmit",
                "additionalContext": NEXT_TEXT,
            }
        }
        # 既定の文字コードに左右されないように、ASCIIの表記で出力する
        print(json.dumps(out))


main()
