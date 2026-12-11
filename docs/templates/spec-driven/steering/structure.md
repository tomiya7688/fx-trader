# 構成指示書

- 最終確認日: YYYY-MM-DD
- 関連: [製品指示書](product.md)、[技術指示書](tech.md)、[コード対応表](../../../docs/code-map.md)

## ディレクトリ構成

```text
src/        本体のソース
tests/      テスト
docs/       設計書（入口は docs/README.md）
```

## 依存の方向

上の層から下の層へだけ依存します。逆向きの依存を見つけたら、同じ作業で直すか、ADRに例外を残します。

```mermaid
flowchart TD
  UI[画面・入口] --> APP[処理]
  APP --> DOMAIN[ルール]
  APP --> IO[保存・外部接続]
```

## 命名と置き場所

| 種類 | 置き場所 | 名前の形 |
|---|---|---|
| 機能の設計書 | `docs/spec/<機能名>/` | 小文字とハイフン |
| テスト | `tests/` | `test_<対象>.py` |
