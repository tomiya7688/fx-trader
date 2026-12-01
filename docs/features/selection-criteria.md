# 選択・採用・重み付けの指標一覧

## 要約

- 目的: 手法・版・銘柄・流れ・取引を「選ぶ・採用する・順位を付ける・重みを付ける・止める」全箇所について、使っている指標を一覧にし、1つの指標だけで決めている箇所を複数指標に直します。
- 状態: 提案（実装は一部。下の表の「状態」列）
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連機能・ADR: [要件(項9)](../requirements.md)、[全体の判定](portfolio-selection.md)、[場面に応じた合算](adaptive-weighting.md)、[過学習の防止](overfitting-guard.md)、[ストリームの統合](stream-integration.md)

## 背景と範囲

- 解決する問題: 利用者の繰り返しの指摘(要件の項9)。日勝率だけ、損益だけ、シャープだけで決めると、少ない標本の偶然や、片側の弱点(最悪の日、較正、費用への弱さ)を見落とします。
- 対象: 上記の選択・採用・重み付けのコード。対象外: 取引の執行と注文。

## 共通部品 `predict/criteria.py`

| 区分 | 関数 | 内容 |
| --- | --- | --- |
| 指標 | `pnl_metrics` | 期待値、日勝率とWilson下限、日シャープ、ソルティノ、CVaR、最大DD、損益の比、前半後半と直近の窓の一致、標本数(`integration/metrics.py` の `daily_metrics`・`extended_metrics` を再利用) |
| 指標 | `calibration_metrics` | Brier、ECE、較正の傾き(ロジスティック回帰)、正解率、自信別の正解率 |
| 指標 | `max_abs_correlation`、`cost_sensitivity`、`mean_significance` | 他の流れとの相関、費用・遅れへの感度、検定数で補正した有意性 |
| 足切り | `passes_gate` | 標本数の下限と補正後の有意性。満たさない候補は選ばない |
| 集約 | `pareto_front`、`borda_score`、`geometric_rank_score`、`weighted_composite`、`select_multi` | パレート前線、順位の集約(Borda・幾何平均)、重み付き合成。`select_multi`は足切り→パレート前線→Borda順位の順 |

指標の行列は「行=候補、列=指標」で、全て大きいほど良い向きにそろえます(最大DDやCVaRは符号を反転)。nanは最下位です。順位に直して合成するので、単位の違う指標や外れ値でも、1つが他を押しつぶしません。

## 箇所×使う指標×足りない指標

「前」は変更前、「後」は変更後です。状態: 済=複数指標に変更、既=元から複数、未=今回は未対応(理由つき)。

| 箇所 | 何を決めるか | 前の指標 | 後の指標 | 足りない指標 | 状態 |
| --- | --- | --- | --- | --- | --- |
| `portfolio.choose_options` | 版の約定・決済・取引額の条件 | 1日の平均損益のみ | 平均、日勝率の下限、日シャープ、ソルティノ、CVaR、最大DD(パレート→Borda。平均が正の条件を優先) | 較正、前半後半の一致、費用感度 | 済 |
| `portfolio._assess`/`_rank_eligible` | 候補の上限での切り捨て順 | 1日の平均損益のみ | 同上の6指標のBorda | 相関 | 済 |
| `portfolio.select` の貪欲追加 | 組み合わせに足す版 | `objective`(日勝率の頭打ち、最悪の日、平均、負けの平均の辞書順) | `objective`が改善する追加だけを残し、日勝率・最悪の日・平均・シャープ・ソルティノ・CVaR・最大DDで集約 | 版間の相関(追加の重複) | 済 |
| `portfolio.objective` | 組み合わせの良し悪し | 辞書順の4指標 | 変更なし(停止判定に使う) | ソルティノ、CVaR | 既 |
| `portfolio.confirm_criteria`、`predict/guard.py` | 確かめる期間の採用 | 日勝率下限、平均の補正下限、乱数基準、安定性、シャッフル | 変更なし | 較正、ソルティノ、CVaR | 既 |
| `predict/adaptive._select` | 内側の前向き検証で選ぶ設定 | 平均−z×標準誤差(下限)のみ | 下限、平均、取引ごとのシャープ、標本の重み(足切りは下限>0) | 日勝率、DD | 済 |
| `predict/adaptive._decide` | 予想役の選択(行ごと) | 縮めた平均の信頼下限のみ | 変更なし(行列計算が重く、次の作業) | 日勝率、DD、較正 | 未 |
| `predict/combos.walk_forward_pick` | 期間ごとに選ぶ流れ | 日シャープのみ | 日シャープ、平均、日勝率のWilson下限 | DD、CVaR | 済 |
| `predict/combos.forward_select` | 足す流れ | 日勝率のWilson下限のみ | 下限、合計の日シャープ、平均(個数の決定は下限) | 相関、DD | 済 |
| `predict/diagnose_stages.scene_stage` | 手法×場面の採用は費用後平均>0かつt値、並びはt値のみ | t値のみ(並び) | 並びを t値、費用後平均、正解率、補正下限のBorda。採用の条件は変更なし | 正解率の下限、DD | 済(並び) |
| `predict/orchestrate._Ledger.weights`、`blend._score` | 予想役の重み | 平均÷ばらつきのみ | 変更なし。`blend.py`は別の担当が編集中のため触らない | 日勝率、DD、較正 | 未 |
| `predict/meta.gate` | 二段目で建てるかの確率 | 勝つ見込みの閾値のみ | 変更なし | 較正(`calibration_metrics`で見込みを点検) | 未 |
| `predict/report._judge` | 銘柄の段階の代表の版 | 段階の順位と平均 | 変更なし(表示用) | - | 未 |
| `predict/eligibility.judge` | 株の取引の可否 | 予算、損失、粒度の条件(複数) | 変更なし(成績ではなく資金の条件) | - | 既 |
| `modes/promotion.evaluate_candidate` | 昇格・再開 | 日数、件数、日勝率下限、合計、PF、DD、停止ルール | 変更なし(別の担当が編集中) | ソルティノ、CVaR、前半後半の一致、較正 | 既 |
| `modes/rules.py` | 停止 | 日勝率のWilson上限、連続損失、正解率 | 変更なし(別の担当が編集中) | CVaR、DD | 既 |
| `allocation/scoring.py` | 商品の信頼度と順位 | 損益と正解率の2つのedge | 変更なし(別の担当が編集中) | 下限、DD、標本数の足切り | 既 |
| `runtime/entry._rank_key`、`paper/account.py`(期待値÷費用) | 同時刻の合図の順 | 期待値÷費用 | 変更なし(別の担当が編集中) | - | 未 |

## 前後の差

- `choose_options`と`select`の順位・追加は、既存のテスト(`tests/predict/test_portfolio.py` 全件、`test_adaptive.py`、`test_combos.py`)で採用された版・条件が変わらないことを確認しました。実データでの再計算はしていません。実データでの差(採用された手法・成績)は、次の再実行で、この表の下に追記します。
- 挙動が変わる可能性のある場面: 平均が同程度で、片方が最悪の日やDDで劣る条件。変更後はその条件が選ばれにくくなります。

## テスト

- `tests/predict/test_criteria.py`: 指標の出力、較正の傾き、パレート前線、Borda、足切り。
