# 手法の棚卸しと流れ化（method-inventory）

## 要約

- 目的: 統合システムは日損益の流れ（day, stream, group, pnl_bp, trades）しか受け取れません。これまでに作った手法のうち、流れになっていないものを洗い出し、未来を使わない前向きの日損益の流れに変換して、統合の候補に入れます。利用者の方針（弱くても捨てず参照にする、選択は統合システムが決める、強い場面で使う量を決める）に従います。
- 状態: 棚卸しと流れ化は完了（2026-12-01）。測定結果は後半の表にあります。
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [目標と恒常の指示](../requirements.md)、[流れの統合](stream-integration.md)、[提案書](proposals.md)、[手法の組み合わせ](method-combinations.md)
- 適用範囲: `docs/features/*.md` と `src/fx_trader` の手法。対象外: ゲート工場（`integration/gating*`、[ゲートつきの流れ](gated-streams.md)）と期待損益（`integration/expected_profit*`、[期待損益の層](expected-profit.md)）は別の担当です。

## 1. 棚卸しの結果（件数）

| 区分 | 件数 | 内容 |
| --- | --- | --- |
| 設計書 `docs/features/*.md` | 64 | 手法・分析・運用の文書（この文書を含む） |
| `src/fx_trader` の手法の部品 | 158ファイル | predict 58、strategies 25、engine 13、integration 17、relative 6、groups 5、macro_context 9、analysis 19、discovery 6。手法に当たるものを下の表にまとめました（口座・記録・運用の部品は対象外） |
| 提案書の案 | 107行（P 85、PL 9、PR 7、E 6。重複する番号を含む） | 未検証 33、却下 26、採用 7、探索で発見 6、補強 3、測定済み・その他 32 |
| 既存の流れ（`results/streams/`、今回より前） | 15ファイル・約 560本（先行遅行の72本を含む） | 下の表の「済」 |
| 今回の流れ（`results/streams/flow_*.csv.gz`） | 9ファイル・1302本 | 下の表の「新」 |

流れの凡例: 済=既存のファイルで流れ化済み、新=今回流れ化、部=一部だけ流れ化、統=流れではなく統合側の部品、不=流れ化できない（理由を書く）、未=未着手（作業を書く）。

## 2. 手法の一覧

### 2.1 予測（`predict/`）

| 手法 | 場所 | 入力→出力 | 流れ | 流れ化に必要な作業・理由 |
| --- | --- | --- | --- | --- |
| ロジット・分位のロジット | `predict/linear.py` | 特徴→向きの確率 | 済・新 | `base_cr_fx_20`、`flow_pm_models`（pm0:logit、logit_qt）。歩進のリッジを `flow_pred` に追加 |
| 勾配ブースティング | `predict/models.py` | 特徴→向き | 済 | `ml_walkforward`、`survey_all`（cr/fx 60分・240分）、`combo_*`（ml_gbm） |
| 期待値の順位（ev、ev_et） | `predict/expected_value.py` | 特徴→期待値 | 済 | `flow_pm_models`（pm1:ev、ev_et、logit_qt の高自信だけ） |
| 反転 | `predict/diagnose_methods.py` | 直前の動き→逆向き | 済 | `flow_pm_models`（pm0:reversal） |
| 系列ネット（tcn） | `predict/sequence.py` | 1分足の並び→向き | 部 | `combo_*` の stack_nn のみ。単体の日損益は未作成。GPUでの歩進学習が要る（未） |
| 類似場面 | `predict/analog.py` | 類似の過去場面→向き | 未 | 歩進の最近傍で向きを出し、日損益にする。部品はあるが流れ化していない |
| メタラベル・メタ判定 | `predict/metalabel.py`、`meta.py` | 合図→採るか | 部 | `combo_*` の x:meta のみ。取引単位のメタラベル（P7、P61）は未検証 |
| 適応・合算 | `predict/adaptive.py`、`blend.py`、`orchestrate*.py` | 予想役→合算 | 統 | 予想役の合算で、単独の流れではない。ゲートとして `integration/gating*` が担当 |
| 指標の予想役 | `predict/experts.py`、`indicators.py` | 指標→期待値 | 新 | 技術指標の規則を `flow_tech`（204本）にした。指標→期待値の学習版は `flow_pm_models` が近い |
| COT（CFTC建玉） | `predict/cot.py` | 週次建玉→向き | 未 | `external.sqlite3` の cot 表から、週次の偏り→為替の向きを歩進にする |
| 外部市場の特徴 | `predict/macro.py` | 日足8系列→翌日の向き | 新 | `flow_macro`（320本） |
| 時間幅・時間帯・時間減衰 | `predict/sessions.py`、`timeweight.py` | 取引日の区切り・重み | 統 | 他の手法の部品。学習の重みとして全流れで使用 |
| 追加特徴 | `predict/extra_features.py` | 特徴の追加 | 統 | 特徴の部品。歩進のリッジ（`flow_pred`）で一部を使用 |
| 急落後の反発 | `predict/diagnose_capitulation.py` | 急落→反発 | 済 | `survey_all` の S06、`discovery_rules` の bounce60 |

### 2.2 相対値・群・場面（`relative/`、`groups/`、`macro_context/`）

| 手法 | 場所 | 入力→出力 | 流れ | 流れ化に必要な作業・理由 |
| --- | --- | --- | --- | --- |
| 通貨強弱 | `relative/strength.py` | 全ペア→通貨ごとの強弱 | 部 | 円相手の6ペアしか無く、強弱の分解が退化します。代わりに横断面（下）で6ペアの相対強弱を流れ化 |
| 横断面（市場因子・固有の動き・順位） | `relative/cross_section.py` | 暗号6・円クロス6→順位の得点 | 新 | `flow_rel` の rel:xsmom・rel:xsrev（72本） |
| 三角の乖離 | `relative/triangle.py` | 3ペアの合成レート→乖離 | 不 | 円以外のペア（EUR_USD等）の1分足が無く、為替の三角が作れません。暗号の三角には ETHBTC の時間足（`data/relcat` にある）と BTCUSDT が要ります（未） |
| 暗号の対のスプレッド回帰 | `relative/`（部品を使用） | 2銘柄の対数価格比→平均回帰 | 新 | `flow_rel` の rel:pair（30本） |
| 資産間の先行（HY・リスク指標） | `relative/cross_asset.py` | 円の強弱×リスク資産 | 部 | `relationships`（R18等）に一部。リスクオンオフの流れは未 |
| 群の分類・動的な群・プール | `groups/taxonomy.py`、`dynamic.py`、`pooling.py`、`features.py` | 銘柄→群・信頼度の貸し借り | 統 | 統合の方式 `pool`・`hier` の部品で、流れではありません |
| 群の先行遅行（群の動き→構成員） | `groups/dynamic.py`（lead_scores の考え） | 先行側の動き→遅行側 | 新 | `flow_grp`（176本。BTC・ETH・暗号の平均・円クロスの平均→各銘柄、順張りと逆張り） |
| 季節性（時刻・曜日・月内の日） | `groups/seasonality.py` | 区分ごとの過去の平均→向き | 新 | `flow_season`（144本。時刻・週内の時刻・月内の日、減衰つき） |
| 場面（荒い日の確率） | `macro_context/scene.py`、`walkforward.py` | 前日の特徴→荒い日 | 統 | 統合の場面（`ctx`・`multi`）へ渡す。流れではありません。今回は前日のBTC変動の三分位を場面として使用 |
| 国別の大型株→通貨・暗号 | `macro_context/country.py`、`breadth.py` | 日足→翌日の向き | 部 | 指数・金利・ドル・商品・変動指数の8系列は `flow_macro`。国別の大型株は未 |

### 2.3 手法（`strategies/`、`analysis/`、`engine/`、`discovery/`）

| 手法 | 場所 | 入力→出力 | 流れ | 流れ化に必要な作業・理由 |
| --- | --- | --- | --- | --- |
| 文献の売買ルール | `strategies/literature.py` | 足→持つ向き | 済 | `literature_26plus`（78本） |
| 調査で見つけた手法 | `strategies/survey_fx.py`、`survey_perp.py`、`survey_gbdt.py` | 為替・先物の公開データ→向き | 済 | `survey_all`、`survey_S01_S07`（86本） |
| 先行遅行（秒足） | `strategies/leadlag*.py`、`leadlag_ticks1s.py`、`leadlag_multi.py` | Binance→GMO | 済 | `ll25_*`（レバ・現物、費用別）、`crypto_leadlag_multi_fee0` |
| 遅延に強い先行遅行（数秒〜数分） | `strategies/slow_leadlag_engine.py` | 先行側→遅行側 | 部 | `results/slow_leadlag/st_S*`（採取日のみで日数が少ない）。通年の流れは未 |
| 分足の先行遅行 | `strategies/slow_leadlag_engine.py` の考え | BTC・ETHの分足→他の銘柄 | 新 | `flow_minll`（80本、遅れ1分、保有5・15分） |
| 週末ギャップ | `strategies/weekend_gap.py` | 休場中の暗号の動き→再開時のギャップ | 新・済 | `flow_gap`（円クロス×BTC・ETH・暗号平均、72本）。商品トークン版は `gap_streams` |
| 関係の走査 | `strategies/relationship_scan.py` | 関係→取引 | 済 | `relationships`（R17〜R22の5本） |
| ルール探索の発見 | `strategies/rule_scan.py`、`discovered_crowd.py`、`discovery/*.py` | 特徴の両端→規則 | 済 | `discovery_rules`（3規則×4） |
| 板貼り（メイカー） | `strategies/mm_engine.py`、`mm_sim.py` | 板→指値 | 済 | `mm_streams`、`mm_hedged_streams` |
| 生成戦略（乱数・定石） | `strategies/signals.py`、`experts.py` | 合図→取引 | 統 | 基準線（偶然でも出る成績）のためで、流れにしません |
| 商品トークンの先行遅行 | `analysis/token_basis.py` | 金・原油トークン→元の相場 | 済 | `commodity_streams` |
| 統計・時系列（HMM、GARCH、重要度、頑健性） | `analysis/*.py` | 分析 | 統 | 分析の部品。HMMの見送りは `stat_methods` の実験（ゲート担当の領域） |
| 自動の関連探索 | `engine/*.py` | 全系列の関連→発見 | 済 | 補正後に残る規則は0件。通った3規則が `discovery_rules` |
| 再検討の登録簿の案 | `engine/registry.py`、`config/ideas/*.toml` | 案→再検定 | 部 | `ideas_tick_streams`（7本）。ティックの期間が限られる案は流れが短い |
| 技術指標（モメンタム・反転・ドンチャン・RSI・ボリンジャー・移動平均・低変動の反転） | `predict/indicators.py` の考え | 価格→向き | 新 | `flow_tech`（204本）。低変動の反転は、先行遅行が負ける動きの小さい日の補い合い候補 |
| 組み合わせ（合意・条件・スタッキング） | `predict/combos.py` | 手法→合成 | 済 | `combo_*`（4ファイル、164本、重複あり） |
| キャリー（スワップ） | [キャリーの研究](carry-research.md) | 金利差→保有 | 不 | 金利の日次・月次の系列が `external.sqlite3` に無い（ECBの金利のみ）ため、流れにできません。取得すれば流れ化できます |

### 2.4 提案書の案（`docs/features/proposals.md`）

| 区分 | 件数 | 流れ化の状態 |
| --- | --- | --- |
| 採用・測定済みで流れがあるもの | 約 40 | 上の表の「済」の流れに含まれます（先行遅行 P15〜P25、遅延に強い先行遅行、相対値 PR、関係 PL など） |
| 未検証（33件。P2、P3、P6〜P13、P16、P34、P45〜P47、P52、P85、P39、PL2、PL4、PL5、PL9、P60〜P63、P65、P66、P99〜P101、P92） | 33 | 多くは板・秒の約定の記録が要る（P2、P12、P45、P52、P85、P92）、または流れではなく統合・執行の改善（P11、P13、P16、P34、P62、P63、P99〜P101）です。流れにできるのは、P10（仲値・五十日。`survey_all` の S09 に一部）、P8・P9（`survey_all` の S01・S02 に一部）、PL4（日足のADR連鎖。`flow_macro` の考えで可能）、P3（保有を変えた先行遅行。`ll25_*` に含まれる）です |
| 却下・補強・探索で発見・その他 | 約 34 | 結果を台帳に残し、強い案は流れ化済み |

## 3. 流れ化の方法（今回）

- 時間格子: 毎時。時刻Hの判断は H までの価格だけを使い、約定は H+1分の価格です。保有はその1時間（ポジションが続けば次の時間も持つ）。部品は `src/fx_trader/integration/method_flows.py`、実行は `scripts/research/method_flows_run.py` です。
- 費用: ポジションの変化量×往復費用/2 を引きます。往復費用（bp）は、BTC 2.7、ETH 5.7、XRP 4.1、SOL 5.1+6、DOGE 2.1+6（GMOレバレッジの手数料は BTC・ETH・XRP が0、SOL・DOGE が片道3bp、スプレッドは実測）、為替 1、LTC は実測が無く SOL 並みの 11 を仮置きです。
- 前向き: 学習のある手法（リッジ）は四半期ごとの再学習と半減期つきの時間減衰、季節性・マクロの回帰は直前までの減衰つき平均、週末ギャップは過去の休場明けだけから学ぶ回帰です。固定の規則（技術指標・群の先行遅行・横断面）はパラメータの学習が無いため、全期間と前向きが同じです。したがって、`flow_*` の成績は全て未来を使わない前向きの値です（全期間で当てはめた成績は作っていません）。
- 日: 日本時間7:00境の取引日。2024-01-01〜2025-12-01 を保存し、データの無い日は行を作りません。データがあって建てなかった日は損益0・取引0です。
- 保存: `results/streams/flow_<群>.csv.gz`（各1MB以下）。

| ファイル | 流れの数 | 内容 |
| --- | --- | --- |
| `flow_tech` | 204 | 技術指標 7種×銘柄12 |
| `flow_season` | 144 | 時刻・週内の時刻・月内の日の季節性（全部と、強い区分だけ） |
| `flow_rel` | 102 | 横断面の順張り・逆張り 72、暗号の対のスプレッド回帰 30 |
| `flow_grp` | 176 | 群の先行遅行（順張り・逆張り） |
| `flow_pred` | 96 | 歩進のリッジ（先読み1・4時間、半減期60・240日、全部と高自信20%） |
| `flow_gap` | 72 | 週末ギャップ（円クロス6×BTC・ETH・暗号平均×しきい値×保有） |
| `flow_macro` | 320 | 日足の外部系列8×対象10×半減期2×全部/大きい日 |
| `flow_minll` | 80 | 分足の先行遅行（BTC・ETH→他） |
| `flow_pm_models` | 108 | 手法の比較で作られ、保存されていなかった予測モデルの流れ（pm0 60本、pm1 48本） |
