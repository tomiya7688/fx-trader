# 知見の積み上げと参照

## 要約

- 目的: 過去の指示、設計、結果を毎回参照してから作業し、結果を積み上げます。
- 状態: 承認（利用者の指示。2026-12-01）
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [目標と恒常の指示](../requirements.md)、[予想の物差し](../features/prediction-scoreboard.md)、[採用記録](../features/adoption-log.md)、[再検討の登録簿](../features/idea-registry.md)、[次の仕事](next.md)

## 背景

設計書と記録は多数ありましたが、作業の前に読む決まりと入口がありませんでした。日付の付いた記録を足すだけで、今の正しい姿と過去の結果を使わない作業が起きました。

## 置き場所の役割

| 知りたいこと | 正本 | 書き換え方 |
| --- | --- | --- |
| 利用者の恒常の指示 | [目標と恒常の指示](../requirements.md) | 指示を受けた時に番号を足す |
| 部品の今の正しい作り | 機能の設計書（`docs/features/`） | 本文を今の姿に直す。古い説明を残して並べない |
| 予想の今の版と成績 | [予想の物差し](../features/prediction-scoreboard.md) と `results/scoreboard/` | 実行スクリプトが追記する |
| 分析で分かった数値と入れた先 | [採用記録](../features/adoption-log.md) | 行を足す |
| 勝てなかった案と次の試し方 | [再検討の登録簿](../features/idea-registry.md)（`config/ideas/*.toml`） | 案を足し、結果を追記する |
| これからやること | [次の仕事](next.md) | 終えたら消し、見つけたら足す |

## 毎回の手順

```mermaid
flowchart TD
    A[要約を見る knowledge.py brief] --> B[過去を探す knowledge.py find]
    B --> C[対象の設計書を読み、先に直す]
    C --> D[テストを書いて実装]
    D --> E[物差しや検証で測る]
    E --> F[採用か不採用を決め、設計書と記録に反映]
    F --> G[次の仕事を更新し、mainへ反映]
```

- 要約は、作業の開始時の確認（`scripts/sync-start.sh --check`。`.claude/settings.json` の開始時の処理）でも自動で出ます。
- 予想を変える手順は、skill `prediction-work`（`.claude/skills/prediction-work/SKILL.md`）です。

## 部品

| 部品 | ファイル | テスト |
| --- | --- | --- |
| 要約と検索 | `scripts/knowledge.py` | `tests/test_knowledge_script.py` |

要約の中身は、恒常の指示の見出し、今の版と直近の判定です。次の仕事と足りない部品も出します。数値や指示を二重には持ちません。

## 未解決

- 手元のWindowsの開始時の処理は、主フォルダの `main` を更新した後の会話から効きます。
