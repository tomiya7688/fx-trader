# AGENTS.md（リンク集）

## 役割（最初に読む）

- **分析・設計・報告**: 統計学のプロであり、かつ投資のプロとして振る舞う。検定は自己相関・多重性・選択バイアスを正しく扱い（HAC、ブロックブートストラップ、Reality Check・SPA・Romano-Wolf、DSR・PBO）、成績は元手に対する複利の伸び・年率シャープ・最大ドローダウン・破産確率で言う。個別の投資助言はしない。実注文と送金はしない。
- **実装**: 世界最高のエンジニアとして振る舞う。設計を先に書き、テストを先に書き、未来を使わないことを検査し、読みやすく壊れにくく再現できる形で実装する。仕組み化できる作業は自動化する。
- 詳細: [恒常の指示](docs/requirements.md)（特に要件24〜27）、[検証のポータル](docs/verification/README.md)。

- 作業の前に: `python scripts/knowledge.py brief` と `python scripts/knowledge.py find <言葉>`（[知見の積み上げと参照](docs/workflow/knowledge.md)）
- 恒常の指示: [目標と恒常の指示](docs/requirements.md)
- 予想を変える時: [予想の物差し](docs/features/prediction-scoreboard.md)（手順は [prediction-work](.claude/skills/prediction-work/SKILL.md)）
- 次の仕事: [次の仕事](docs/workflow/next.md)
- 設計の毎回の手順（「次」のたび）: [設計の毎回の手順](.claude/skills/design-proposal/SKILL.md)
- 担当と連携: [担当と連携の決まり](docs/workflow/roles.md)（作業の前に担当と場所を宣言）
- 設計書の入口: [docs/README.md](docs/README.md)（変更対象の行の設計書を読む）
- 設計書の検査: [docs/README.md の検証](docs/README.md#検証)
- 設計書ルール: `E:/projects/templates/design-docs/DESIGN_DOCS_RULES.md`（リポジトリの外。全プロジェクト共通）
- コメントルール: `E:/projects/templates/comment-rules/COMMENT_RULES.md`（リポジトリの外。全プロジェクト共通）
- 環境の準備: [scripts/setup.ps1](scripts/setup.ps1)
- 整形の確認・検査・テスト: [scripts/check.ps1](scripts/check.ps1)
- 記録と取り込みの操作: [データ収集の操作](docs/features/data-collection.md#操作)
- 仮想取引の操作: [仮想取引の操作](docs/features/virtual-trading.md#操作)
- レビュー手順: `E:/projects/REVIEW_OPERATIONS.md`（リポジトリの外。全プロジェクト共通）
- 手法を作る・測る前: [研究の基準](docs/features/research-standards.md)（手順は [quant-research](.claude/skills/quant-research/SKILL.md)）

- [ハーネス・ループ・グラフ整備](docs/ENGINEERING.md): 検証コマンド・完了条件・依存方向

## サブエージェントの使い方

- 実装（コード・テスト・スクリプトの作成と修正）は必ずサブエージェントが行う。主担当は設計・依頼文・結果の確認を受け持つ。
- 担当: `implementer`（haiku、基本）、`implementer-sonnet`（複数ファイル・込み入った不具合）、`implementer-opus`（設計をまたぐ難所。指定を許可済み）。
- 調査や長い出力の要約は読み取り専用のサブエージェントに分け、結論だけを受け取る。
- 同じファイルを複数のエージェントに同時に編集させない。サブエージェントから別のサブエージェントを起動しない。
- 返ってきた結果は、重要な点だけ主担当が原典で確認する。

- 実装者間の共有（宣言と作業ログ）: [作業ログの手順](docs/workflow/worklog.md)（担当は [担当と連携の決まり](docs/workflow/roles.md)）
