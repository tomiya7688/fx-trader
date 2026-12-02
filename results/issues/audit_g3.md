# Issue #24〜#31 監査(担当G3)

監査日: 2026-12-03。読み取り専用。判定: 済 / 部分 / 未 / 不能。
共通の確認事項: `docs/features/issue-response-map.md` は結論に使っていない。各Issueのコメントは0件(全てbodyのみ)。
Issue本文末尾の「共通方針」「利用者の追加指示: 仮想取引を積極的に使う」節は、#24〜#28に共通の横断要求(下の「共通」行)として扱った。

## #24 全金融商品の研究対象を拡大し、取引許可とは独立した商品台帳を作る

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 現状75エントリ(FX21/暗号33/bitFlyer9/Yahoo日本6・米国6)の確認 | 済 | `config/default.toml` の gmo_fx_symbols=21、gmo_crypto_symbols=33、bitflyer_products=9、yahoo_jp_symbols=6、yahoo_us_symbols=6(tomllibで数えて計75、FX/暗号63) | なし |
| 2 | 利用者の「62」との差が集計時点/定義の違いかを確認 | 未 | docs内に62と63の差を扱う記述なし(grepで該当なし) | 差の原因の記録 |
| 3 | 原資産・商品種別・取引所・決済通貨・取引先・限月を別IDで管理し重複を明示 | 未 | 該当するコード・設定・文書なし。`src/fx_trader/engine/catalog.py` は時系列の目録(SeriesSpec)で、商品台帳ではない | 商品台帳の設計と実装 |
| 4 | 対象は日本/米国/欧州/アジア株、ETF/ETN/REIT、指数先物/CFD、商品、債券・金利、オプション、追加FX/暗号等 | 未 | 記録対象は日本株6・米国株6のみ(`config/default.toml`)。他の種別は目録化されていない | 全種別の候補目録 |
| 5 | 現物債券・投信等は日中売買・流動性・決済制約を調べ、適さなくても研究用に分類 | 部分 | `docs/features/portfolio-selection.md` §対象の拡張: 投資信託を「対象外」と判断(理由は価格が1日1回)。債券の調査なし。「適さなくても研究用に分類」は未実装 | 債券、研究用分類 |
| 6 | 商品種別に上限を設けず追加可能な目録にする | 未 | 目録自体がない | 同上 |
| 7 | 観測専用/データ不足/研究/仮想評価/取引候補/承認済み/停止の状態を区別 | 部分 | `portfolio-selection.md` §銘柄の段階は3段階(記録/研究と仮想/取引候補)。`src/fx_trader/predict/report.py` に銘柄の段階表。承認・停止は `src/fx_trader/modes/`(承認と停止規則)。7状態の一本化なし | 7状態の統一表現 |
| 8 | 実売買不能でも説明変数に使える | 部分 | 外部市場の日足を特徴に使う `config/default.toml` の `[macro."^GSPC"]` 等と `docs/features/macro-features.md`。台帳上の区別はなし | 台帳での明示 |
| 9 | マイナス・予算超過を理由に記録/研究から削除しない | 部分 | 方針は `portfolio-selection.md`(自信がつかない銘柄は記録と予想を続ける)、`docs/features/idea-registry.md`。「削除しない」ことを検証するテストは見つからず | 検証テスト |
| 10 | 既存の段階管理を拡張し二重台帳を作らない | 未 | 拡張対象の台帳が未作成 | 台帳作成時に確認 |
| 11 | 日勝率の分母が恣意的に変わらないよう、JST7時の共通集計・取引可能日/稼働日を別集計し従来定義との比較を保存 | 部分 | 7時区切りは `portfolio-selection.md` 「2026-12 見直し」(`trading_day`)と `src/fx_trader/modes/market_days.py`。別集計と比較保存の結果ファイルなし | 別集計と比較結果 |
| 12 | 商品ごとの取引セッションと実際の円転/受渡/資金拘束を別管理 | 部分 | 株式のセッション・休場・全決済は `docs/features/equities.md` と `src/fx_trader/equities.py`(`tests/test_equities.py`)。円転と資金拘束は `src/fx_trader/predict/eligibility.py::judge`(証拠金)と米国株の円換算案(equities.md) | 受渡・資金拘束の一般化 |
| 13 | 完了: 全金融商品の候補目録と研究優先度 | 未 | 該当なし | 目録、優先度 |
| 14 | 完了: 既存との差分、未確認事項 | 部分 | 未確認事項は `docs/features/venues-and-apis.md` §7 に列挙。「既存との差分」の表は商品全体ではなく無い | 差分表 |
| 15 | 完了: 取引許可の独立性テスト | 部分 | `tests/modes/test_modes_gate.py::test_a_never_approved_symbol_sends_no_real_order`、`test_approving_only_the_symbol_still_sends_no_real_order`(承認と実注文の関係)。商品台帳の登録と取引許可が独立であることを直接検証するテストはない | 台帳側のテスト |
| 16 | 完了: #13の200項目の役割台帳とは別責務で管理 | 未 | 商品台帳がないため | 台帳作成後 |
| 共通 | 追加指示: 商品は仮想評価も区別、取引を始めない、実取引は承認ゲート維持 | 部分 | 承認ゲートは `src/fx_trader/modes/`、`tests/modes/test_modes_gate.py`。全商品への適用は未 | 全商品の仮想評価 |

クローズ可否: いいえ(商品台帳・目録・差分・独立性テストが未作成。済は現状把握の1項目のみ)

## #25 追加FX・暗号資産の取引先と全API対応銘柄を調査する

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 日本居住の個人口座で使える登録業者に絞り、金融庁の一覧で照合 | 部分 | `docs/features/venues-and-apis.md` に国内取引所の表。金融庁一覧との照合は記録なし(同文書 §2 で「一覧を読めていない」と記載) | 一覧との照合 |
| 2 | 海外公開データの取得可能性と国内口座の取引可能性を分ける | 済 | `venues-and-apis.md` §2 注記(Binance等の取得可否と居住者の利用可否を別欄にしている) | なし |
| 3 | OANDA: REST、NYサーバー、Gold/25万円条件の確認 | 部分 | `venues-and-apis.md` §3 OANDA行(確度B、日本語案内。公式の確認は未) | 公式での確認 |
| 4 | Saxo: FX150以上、個人口座のAPI対象・最小数量・条件 | 未 | `docs/architecture/research.md` L20 に「APIの個別条件は未確認」とだけ | 確認 |
| 5 | IB日本口座のFX取引権限 | 未 | `venues-and-apis.md` §4 に「API可否は確認できず(C)」 | 確認 |
| 6 | 現在の21ペアとの差分を実際のAPI一覧で出す(EUR/CHF等の例は可否未確認) | 未 | 差分表なし。21ペアは `config/default.toml` と `docs/features/integration-redesign.md` L32 に列挙のみ | 各社のAPI一覧と差分 |
| 7 | 暗号: bitbank/BitTrade/Coincheck/Binance Japan/OKJ/SBI VC/その他の調査 | 部分 | `venues-and-apis.md` §1(各社の行あり。SBI VC・OKJ・Binance Japanは確度B/C、BitTradeの行なし) | BitTrade、確度の引き上げ |
| 8 | 取扱全体・販売所・板・証拠金・注文API対応を混同しない | 部分 | §1 の表は「取扱・レバレッジ」と「APIの有無」を別欄にするが、販売所/板の区別は Coincheck 行のみ | 全社の区別 |
| 9 | 取引ペアの差分、同一銘柄の費用/約定品質の比較 | 未 | 比較表なし(§1 は各社の費用の例のみ) | 比較 |
| 10 | 認証不要の公式APIから市場一覧・価格を取得し、日付つきスナップショットと差分を保存 | 部分 | `src/fx_trader/cli.py::_markets` が GMO FX/暗号・bitFlyer を取得して `fetched_ms` つきJSONを保存(`tests/test_markets.py::test_markets_command`)。保存済みスナップショットは `results/` と `data/` に見つからず。他社は取得せず。差分処理なし | 他社取得、保存、差分 |
| 11 | 新規上場/廃止/休止の検出と履歴 | 未 | `src/fx_trader/` に該当処理なし | 実装 |
| 12 | データ入手期間・レート制限・費用・最小数量・利用条件を記録 | 部分 | GMO暗号14銘柄は `config/gmo_symbols.toml`(手数料と最小数量、2026-12-02確認)。他社は §1 に断片的 | 他社分 |
| 13 | 完了: 業者別の全候補・既存との差分・新規原資産数・API取引可能数(未確認別枠) | 未 | 数値の一覧なし | 作成 |
| 14 | 完了: 10万円判定口座への適格性 | 部分 | 株の判定 `src/fx_trader/predict/eligibility.py`(`tests/predict/test_eligibility.py`)。FX/暗号の新規銘柄への適用結果なし | 新規銘柄への適用 |
| 15 | 完了: 無料で取得可能なデータの実測 | 部分 | `docs/architecture/research.md` L85-95 に取得元表(最古の日は未確認が多い) | 実測値 |
| 16 | 完了: 既存markets/取得基盤を拡張する最小計画 | 未 | 計画の文書なし | 作成 |

クローズ可否: いいえ(スナップショットと差分の保存、新規原資産数、比較表、最小計画が未作成)

## #26 株式・ETF・REITの取引先拡大と銘柄横断研究

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 現状の12銘柄に限定しない。東証全上場株・ETF/REITを候補目録化 | 未 | `config/default.toml` は日本6・米国6のまま。全上場の目録なし | 目録 |
| 2 | 米国・欧州・アジアの取引先が確認できる範囲を調べる | 部分 | 米国は `venues-and-apis.md` §4(moomoo、Alpaca、IB: 居住者可否は未確認)。欧州・アジアの調査なし | 欧州・アジア |
| 3 | 全候補を軽量スクリーニングし、流動性・価格帯・業種・独立性で段階的に分足を取得 | 未 | `src/fx_trader/predict/eligibility.py` は単銘柄の適格判定のみ。スクリーニングなし | 実装 |
| 4 | 勝てない商品も記録・研究を続ける | 部分 | 方針のみ(`portfolio-selection.md`) | 実装 |
| 5 | 取引先: 三菱UFJ eスマート(kabu)、IB、Saxo、楽天RSS/moomoo の注文権限・Windows常駐・株数単位・端株・手数料・為替費用・空売りの確認 | 部分 | `docs/architecture/research.md` L119-121(kabu: 1枚・条件あり、moomoo: 常駐ソフト要)、`venues-and-apis.md` §4(kabu: 確度B、登録数・レートは未確認)。端株・空売り・IBの居住者API可否は未確認 | 公式確認 |
| 6 | 現行の仮置き費用/数量を公式確認後に#7と連携 | 部分 | 仮置きは `equities.md` §取引先名と費用(`yahoo_jp` 0.0005・100株、`yahoo_us` 0.00495+為替0.0017)。公式確認の記録なし | 確認と#7連携 |
| 7 | データ: J-Quants(日足・財務・配当・分足/Tick・プラン・利用条件)の確認 | 未 | `docs/` `src/` `config/` のどこにも「J-Quants」の記載なし(grepで0件) | 調査 |
| 8 | 日足/分足の履歴と費用の比較(Yahooと) | 部分 | Yahooの取得範囲は `equities.md` §足の長さ(1分は直近数日、5分は約60日、日は約5年) | 他社との比較 |
| 9 | 株式分割・配当・上場廃止・過去時点の銘柄集合・市場カレンダーを扱う | 部分 | 休場日は `config/default.toml` の jp_holidays/us_holidays、`tests/test_equities.py`。分割・配当・上場廃止・時点の銘柄集合は扱いなし | 4項目 |
| 10 | 現在クラウド側の分足不足の解消計画 | 未 | 計画の文書なし(`config/default.toml` の quality.yahoo は20日で参考学習) | 計画 |
| 11 | 仮説: 寄り/引け・指数入替・業種間波及・決算・ETF乖離・相対強弱・配当落ちを価格系と別に検証 | 未 | 該当スクリプトなし(`scripts/research/` に株式の横断検証なし。`edge-scan-fx-equity.md` は走査の記述のみ) | 検証 |
| 12 | 調整後価格の見かけの利益を除く。持越禁止・予算・粒度判定を尊重 | 部分 | 持越禁止と全決済は `equities.md` §取引日、粒度は `eligibility.py`(`tests/predict/test_eligibility.py`) | 調整後価格の扱い |
| 13 | 完了: 全候補一覧 | 未 | 該当なし | |
| 14 | 完了: 研究用データの取得可能範囲、実注文APIの対応表 | 部分 | 取得範囲は equities.md、API表は `venues-and-apis.md` §4(確度B/C混在) | 公式確認 |
| 15 | 完了: 費用後の銘柄横断比較、既存FX/暗号への補完性 | 未 | 結果ファイルなし | |
| 16 | 完了: 分足不足の銘柄は未判定とし研究を打ち切らない | 部分 | 方針のみ | 実装 |

クローズ可否: いいえ(全上場の目録、J-Quants調査、横断仮説の検証、費用後比較が未着手)

## #27 指数・商品・債券・金利・オプションの取引可能性と研究方法を検証する

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 現行研究の外部指標を実際に取引できる商品に対応付ける | 部分 | `venues-and-apis.md` §6 対応表(関係の番号つき)。商品単位の対応は一部 | 全指標分 |
| 2 | 指数: 日経225マイクロ/mini・TOPIX・S&P500/Nasdaq のETF・先物・CFD、マイクロは指数×10円 | 部分 | `docs/architecture/research.md` L117-127(マイクロの取引額は指数の10倍、証拠金約4.4〜5.5万円の例、手数料22円)。mini/TOPIX/CFDの比較なし | mini、TOPIX、CFD |
| 3 | 現行1倍/10万円口座への適合を個別確認 | 部分 | research.md L125「1枚は予算の約7倍。1回の損失2%に損切り約0.28%以内が必要」(計算値) | 他の商品 |
| 4 | 商品: 金/銀/プラチナ/原油/天然ガス/銅/穀物の現物ETF・CFD・先物の費用比較 | 未 | 費用比較なし。金・銀連動トークンは `docs/features/commodity-tokens.md`(PAXG/XAUT、費用6bp歩進)に限る | 比較 |
| 5 | 限月・ロール・コンタンゴ・在庫統計・季節・受渡し、連続先物を発注価格にしない | 未 | 該当の処理・文書なし | 実装 |
| 6 | 債券・金利: 国債ETF/先物の取引可否、価格と利回りの逆関係・デュレーション・金利ショックの検証 | 未 | 該当なし(`docs/` の「デュレーション」「債券」は提案書の未確認表のみ) | 調査と検証 |
| 7 | オプション: 権限・プレミアム・Greeks・満期・行使・割当・証拠金・最大損失、売りは対象外、価格データから開始 | 未 | `relationship-catalog.md` F-04/F-11 に「未検証」の行があるだけ | 調査 |
| 8 | 観測値と取引可能商品の実価格を区別 | 部分 | 外部市場は特徴用(macro)、取引は別(`venues-and-apis.md` §6) | 仕様の登録 |
| 9 | 取引単位・証拠金・費用・夜間/休場・円換算・満期を商品仕様に登録、同一原資産のETF/CFD/先物を独立分散と見なさない | 未 | 仕様の登録先なし。暗号は通貨単位で建玉1つ(`portfolio-selection.md` §対象の銘柄)。指数・商品には未適用 | 登録 |
| 10 | 完了: 商品種別別の業者/API/データ/必要資金/費用の比較 | 部分 | research.md L119-121 の先物・米国株の表(確度B/C) | 指数以外 |
| 11 | 完了: 候補ごとの取引適格性 | 部分 | 株のみ `eligibility.py`。先物は計算値のみ | 他商品 |
| 12 | 完了: 既存と低相関になる仮説の費用後検証 | 部分 | 金トークンの先行遅行・乖離の費用後検証(`commodity-tokens.md` 結論3、費用往復2bpで日勝率81〜83%、8bp以上で崩れる)。指数・債券・オプションなし | 他種別 |
| 13 | 完了: 現行制約に合わない商品も観測・研究対象として保持 | 部分 | 方針のみ | 実装 |

クローズ可否: いいえ(商品・債券・オプションは未着手、指数も比較と検証が未完)

## #28 全商品横断の研究・採用・再評価を分離し、勝てる商品だけを動的に選ぶ

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 新規商品は追加だけで取引を始めない。既存の段階・eligibility・#4・#10・#17を再利用し全商品に同じゲートを適用 | 部分 | ゲート本体は存在: `src/fx_trader/predict/eligibility.py`、`src/fx_trader/modes/promotion.py`(`tests/modes/test_modes_promotion.py`)、`src/fx_trader/modes/gate.py`。全商品への適用は株とFX/暗号のみ | 全商品適用 |
| 2 | 予測だけの銘柄・取引候補・資金条件不適格を別管理し、研究・予測記録を続ける | 部分 | 段階表 `predict/report.py`、除外理由 `eligibility.py`(予算/1回の損失/粒度)、`tests/allocation/test_allocation_ineligible.py::test_review_excludes_ineligible_symbols_with_the_reason` | 統一した別管理 |
| 3 | 改善/条件変更後に再判定。自動の実取引開始は禁止 | 部分 | 再判定: `tests/allocation/test_allocation_ineligible.py::test_review_reevaluates_eligibility_every_cycle`。実取引は承認必須: `tests/modes/test_modes_gate.py` | 改善後の再判定の全体 |
| 4 | 商品ごとの時間帯・資産クラス・市場構造に合う学習/仮説を用意、全商品で同一FX指標を強制しない | 部分 | 株の取引日・全決済は `equities.md`、`tests/predict/test_sessions_equity.py`、`tests/predict/test_equity_pipeline.py`。指数・商品等は未 | 他の資産クラス |
| 5 | 資産クラス内/横断の共通学習と固有モデルの比較 | 部分 | `src/fx_trader/groups/pooling.py`(`tests/groups/test_pooling.py`)、`docs/features/asset-groups.md`。異種資産(株・商品)への適用は未 | 異種資産 |
| 6 | 既存全体への追加寄与(費用後期待値・日勝率・リスク)を同資金・同リスク・同評価日で測る | 部分 | 流れごとの統合比較は `docs/features/integration-redesign.md`、`src/fx_trader/integration/attribution.py`。商品追加前後の比較なし | 追加前後の測定 |
| 7 | 休場日・見送り・取引不能を区別、週末暗号・平日株・夜間先物のカバレッジを測る | 部分 | 市場日の扱い `src/fx_trader/modes/market_days.py`。カバレッジの測定結果なし | 測定 |
| 8 | 相関・共通因子・尾部依存・同時損失の確認、同じ原資産を重複保有しない | 部分 | 同一銘柄は建玉1つ(`portfolio-selection.md` §対象の銘柄)、相関は `asset-groups.md`。尾部依存なし | 尾部依存、原資産の一般化 |
| 9 | 研究コストの管理(取得・保存・計算・API回数の記録) | 部分 | `config/default.toml` の取得間隔、`docs/features/data-collection.md`。記録の集計なし | 集計 |
| 10 | 広く安価な初期調査→有望対象の精密評価→継続観測の段階 | 部分 | 方針は `portfolio-selection.md`(軽い手法を先に回す)。実装は未確認 | 実装 |
| 11 | 未判定/却下の理由と再検証条件を保存 | 済 | `config/ideas/*.toml` と `results/ideas.json`(123案)、`src/fx_trader/engine/registry.py::validate_ideas`(未試行3つ以上・分析必須)、`tests/engine/test_idea_registry.py::test_validate_catches_problems`。ただし対象は「案」であり商品ではない | 商品単位は#24の台帳に依存 |
| 12 | 調査対象数に固定上限を設けず、無制限のAPI呼出しはしない | 済 | `config/default.toml` のyahoo_symbol_gap_s・poll間隔、`docs/features/equities.md` §呼び出しの作法(429で停止) | なし |
| 13 | 完了: 商品別状態と理由の一覧 | 部分 | 段階表(`predict/report.py`)はFX・暗号と株のみ | 全商品 |
| 14 | 完了: 異種資産を加える前後の比較 | 未 | 結果なし | |
| 15 | 完了: 負の期待値/未承認/予算超過商品が注文対象にならないテスト | 部分 | 未承認: `tests/modes/test_modes_gate.py::test_a_never_approved_symbol_sends_no_real_order`、予算超過: `tests/predict/test_eligibility.py::test_one_unit_over_the_margin_limit_is_excluded_for_budget`。負の期待値の注文禁止のテストは見つからず | 負の期待値 |
| 16 | 完了: 改善後の再評価手順 | 部分 | `docs/features/evaluation-ladder.md`(設計。文書自身が「接続は未実装」と明記) | 実装 |

クローズ可否: いいえ(評価の梯子は設計のみ、異種資産の前後比較と負の期待値の注文禁止テストが未)

## #29 仮想取引を起点にした自律改善ループを実装する

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 手順1: 銘柄×取引先×戦略×版×時間幅×相場状態の予測・仮想約定・見送り・費用後損益を記録 | 部分 | 仮想口座 `src/fx_trader/paper/`(`account.py`、`store.py`、`tests/paper/`)。相場状態・見送りの記録の全次元は未確認 | 次元の不足 |
| 2 | 手順2: ラベル確定後・日次と十分な標本で評価。90/180/365日と短期を分離、期待値・日勝率・リスク・較正・稼働率・欠損・遅延、取引なしと記録失敗を区別 | 部分 | `src/fx_trader/predict/scoreboard.py`(`tests/predict/test_scoreboard.py`)、`results/ideas_runs.jsonl` の指標(win_lo、sharpe、cvar5、maxdd、直近90/180/365日)。自動の評価起動なし | 自動化 |
| 3 | 手順3: #22の失敗類型で改善対象を特定。確定しない場合は仮説として残す | 未 | 失敗類型から改善対象を選ぶ処理なし | 実装 |
| 4 | 手順4: 改善候補を自動生成して研究キューへ登録(A/B/C)、既知の却下理由を参照し同一試行の反復を避ける | 未 | `engine/registry.py::due` はデータ増加で再検定を促すだけ(候補生成なし)。`docs/workflow/next.md` 項目6が「ループを設計する」と未着手を示す | 実装 |
| 5 | 手順5: 過去データで逐次検証し、合格は前向き仮想比較へ。研究用仮想取引は合格前から継続 | 部分 | 逐次検証・事前登録は `idea-registry.md` §2、前向き比較は `paper/signals.py::judge_portfolio`。自動連結はなし | 連結 |
| 6 | 手順6: 結果を台帳・提案書へ追記し、改善/不変/悪化/未判定を記録、採用候補を選び次へ戻る | 部分 | `registry.py::append_run`(事前登録が無い結果は追記不可)、`export_json`。次候補への自動回帰なし | 回帰 |
| 7 | 設計: 永続的なジョブ状態(待機/実行/成功/失敗/未判定)、再開・重複防止、計算/保存/API予算 | 未 | ジョブ状態機械なし(`src/` で該当なし)。週次再学習は `scripts/retrain-weekly.ps1` のみ | 実装 |
| 8 | 改善の頻度は標本数と市場状態で決め、同一データで毎日最適化しない | 部分 | `registry.py::due` は「データが7日以上増えた時」のみ再検定(`tests/engine/test_idea_registry.py::test_due_flags_new_data`) | 市場状態の条件 |
| 9 | LLMの新仮説生成は任意、外部送信・有料API・自己コード変更は無断で行わない | 済 | 該当処理が存在しない(`src/` に外部LLM呼出しなし) | なし |
| 10 | 完了: 手動指示なしに仮想→評価→原因仮説→候補生成→検証→前向き仮想→記録→次候補生成を最低2サイクル通すE2E | 未 | E2Eテストなし。`results/ideas_runs.jsonl` の51件は人手で起動した結果で、自動サイクルではない | 実装 |
| 11 | 完了: 成績の悪い商品が研究から消えず改善対象になる。採用0件でも銘柄別の研究用仮想取引を継続 | 部分 | 方針は `portfolio-selection.md` §銘柄の段階。テストなし | テスト |
| 12 | 完了: 改善なし・標本不足・データ欠損・処理失敗・再起動のテスト、改善しなかった結果も保存 | 部分 | `tests/paper/test_promotion.py::test_restart_same_choice`、`idea-registry.md`(失敗も追記)。ループ全体のテストなし | ループ全体 |
| 13 | 完了: 実取引経路へは接続しない | 部分 | `tests/modes/test_modes_gate.py::test_a_non_main_account_never_reaches_the_real_account`(仮想口座から実口座へ届かない)。ループ自体が未実装 | 実装後に再確認 |

クローズ可否: いいえ(自律ループは `docs/workflow/next.md` 項目6で設計未着手。ジョブ状態・候補生成・2サイクルE2Eが無い)

## #30 改良版と現行版の並行仮想評価・自動採否・復元を実装する

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 候補ごとに版ID・親版・変更点・仮説ID・データ/コード版・作成/凍結時刻・学習範囲を保持 | 部分 | 試行番号(`trial["id"]`)と記録時刻(`paper/signals.py::_logged_ms`)はある。親版・変更点・仮説ID・凍結時刻・コード版を持つ項目は見つからず(grepで parent/lineage/凍結 該当なし) | 系譜の項目 |
| 2 | 異なる戦略/商品も独立した仮想台帳を持ち、同じ市場時刻・資金・費用・制約で対照比較 | 部分 | 判定口座と候補口座は同じ規則で動く(`tests/paper/test_promotion.py::test_candidate_account_rules_match_judge`)。戦略・商品ごとの独立台帳の比較なし | 一般化 |
| 3 | 採用前に費用後期待値・日勝率と区間・総円損益・稼働率・最大DD/CVaR・最悪日・較正・費用/遅延耐性を同一条件で比較 | 部分 | `paper/signals.py::_promotes` は「候補の合計が正・今の口座より大きい・最悪日が日損失上限以内」の3条件のみ(`tests/paper/test_promotion.py::test_promotion_boundaries`)。日勝率の区間・稼働率・CVaR・較正・耐性は比較しない | 指標の追加 |
| 4 | 日勝率だけの向上・取引日削減だけの向上・試行数の増加による偶然を排除 | 部分 | 総円損益と最悪日で判定するので日勝率だけでは昇格しない。試行数の補正は `docs/features/overfitting-guard.md`、`src/fx_trader/predict/guard.py` にあるが、`judge_portfolio` には未接続 | 接続 |
| 5 | 現行の昇格条件を下げない。標本不足なら保留 | 済 | `judge_portfolio` は `promotion_min_days` に達するまで判定せず(`test_new_portfolio_waits_as_candidate`)、`promotion_max_days` で落とす(`test_promotion_after_min_days`) | なし |
| 6 | 複数候補は選択バイアスを補正し新しい前向き期間で評価 | 部分 | 前向き期間で評価する形はある(`test_choice_uses_only_earlier_information`)。複数候補の補正は未接続 | 補正 |
| 7 | 既存の仮想口座内で採用/却下/保留/再研究/停止/復元を自動判断 | 部分 | 採用・却下・保留は上記。再研究・停止・復元の自動判断なし(`test_rejected_candidate_not_retried` は却下の再試行をしない) | 3状態 |
| 8 | 現行版の悪化時に安全に仮想判定から外し、旧版復元または見送り | 未 | `judge_portfolio` は「判定口座に版がない日が2日続いた時」の入替だけで、成績悪化での外しと旧版復元はない(`docs/features/evaluation-ladder.md` §4が「設計」と明記) | 実装 |
| 9 | 既存建玉は当初の規則で扱う。旧版・不採用版の記録を失わない | 済 | `tests/paper/test_promotion.py::test_open_position_keeps_its_conditions`、`test_previous_positions_not_compared`(`signals.py::_own_pnl`) | なし |
| 10 | 研究口座は負の期待値・未採用でも仮定を明示して評価、判定口座は現実の条件。実取引の承認・リスク・発注権限は変更しない | 部分 | 口座の種別(`paper/modes.py`)、`tests/modes/test_modes_gate.py`。明示する仮定の記録は未確認 | 仮定の記録 |
| 11 | 完了: 同一期間の新旧比較、改善版の仮想昇格、標本不足の保留 | 済 | `tests/paper/test_promotion.py::test_promotion_after_min_days`、`test_new_portfolio_waits_as_candidate` | なし |
| 12 | 完了: 悪化版の却下 | 済 | `test_rejected_candidate_not_retried`、`test_promotion_boundaries` | なし |
| 13 | 完了: 悪化検出後の復元 | 未 | 該当テスト・処理なし | 実装 |
| 14 | 完了: 再起動時の重複なし | 済 | `test_restart_same_choice`(状態を保存せず毎回再計算する設計) | なし |
| 15 | 完了: 仮想から実注文不可をE2Eで検証 | 部分 | `tests/modes/test_modes_gate.py` の各テスト(単体)。昇格を含むE2Eではない | E2E |
| 16 | 完了: 判定理由と版系譜を既存台帳に残す | 部分 | 入替の一覧(`JudgeChoice.switches`)は返すが、理由と系譜の台帳記録は未確認 | 記録 |

クローズ可否: いいえ(比較は総損益・最悪日の3条件のみ。悪化時の復元、版系譜、複数候補の補正が無い)

## #31 仮想取引から得た経験を研究知識として蓄積・再利用する

| # | 要求 | 判定 | 証拠 | 残り |
|---|---|---|---|---|
| 1 | 既存proposals.md・config/ideas・ideas_runs.jsonl・#12/#13/#17/#22を再利用し重複DBを作らない | 済 | 新しいDBは存在しない。`src/fx_trader/engine/registry.py` が `config/ideas/*.toml` と `results/ideas_runs.jsonl`(51行)から `results/ideas.json`(123案)を作る | なし |
| 2 | 戦略/特徴/商品/時間幅/相場条件/費用/版をキーにして蓄積 | 部分 | `config/ideas/*.toml` のキーは案ID・出典・原因分類(`validate_ideas` の REQUIRED)。商品・時間幅・相場条件・版をキーとして持つ構造は見つからず | キー構造 |
| 3 | 仮説・観測可能な前提・実験条件・成功/失敗・効果量と区間・失敗理由・適用範囲・再試験条件を蓄積 | 部分 | 事前登録 `config/ideas/prereg.toml`、失敗理由 `why`、再検討条件 `revisit`、指標(win_lo、sharpe、cvar5)を `results/ideas_runs.jsonl` に保存。適用範囲の欄なし、効果量の区間は一部 | 適用範囲 |
| 4 | データ不足と否定された仮説を区別 | 済 | `results/ideas.json` の分類 `ua`(`docs/features/idea-registry.md` L323 に「標本不足(データ不足)」の分類) | なし |
| 5 | 新しい結果を過去の同条件・異条件と比較し、失敗再現/改善/市場変化を候補として判定 | 未 | 該当処理なし | 実装 |
| 6 | #18〜#23の伝播・失敗・部分共有研究を再利用 | 部分 | #18〜#23 の内容は本担当外。台帳の再利用の接続は見つからず | 接続 |
| 7 | 次の実験を、情報価値・弱点補完・他商品での移転・データ改善後の再検証から選ぶ。探索と深掘りの両立 | 未 | 選定処理なし。`registry.py::due` は新データで再検定を促すだけ | 選定ロジック |
| 8 | 同じ仮説の無意味な反復を抑える | 部分 | `append_run` が事前登録のない結果を拒否(`tests/engine/test_idea_registry.py::test_append_run_enforces_prereg`)。反復の抑制ではない | 抑制 |
| 9 | 他商品の成功戦略は候補として移植し、商品固有の費用・時間・数量・流動性を再検証 | 未 | 移植処理なし | 実装 |
| 10 | 知識更新時刻を保存し、過去時点の逐次評価に未来の知識を混入させない | 部分 | 事前登録の日付が実行日より後なら追記不可(`registry.py::append_run`)。知識の更新時刻を過去評価で使う仕組みは見つからず | 時刻つき参照 |
| 11 | 生データ・秘密情報を公開リポジトリへ追加しない | 部分 | 方針のみ(`.gitignore`の確認は担当外で未実施) | 確認 |
| 12 | 完了: 過去の失敗を使って次候補が変わる自動テスト | 未 | 該当テストなし | |
| 13 | 完了: データが改善したら未判定案が再評価される自動テスト | 部分 | `tests/engine/test_idea_registry.py::test_due_flags_new_data`(データが増えると再検定が出る)。未判定案の再評価そのものではない | 再評価の検証 |
| 14 | 完了: 成功例を別商品へ移しても別検証する自動テスト | 未 | 該当テストなし | |
| 15 | 完了: 改善履歴と次の実験の選定理由の再現 | 部分 | 改善履歴は `results/ideas_runs.jsonl`(追記のみ)。選定理由の記録なし | 選定理由 |
| 補足 | `scripts/knowledge.py`(`brief`/`find`)の位置づけ | 部分 | `tests/test_knowledge_script.py`。文書(行)の検索のみで、構造化知識の照会ではない(`find` は全語を含む行を返す) | 構造化 |

クローズ可否: いいえ(3ケースの自動テストが未作成。台帳の再利用は済だが、比較判定・次実験の選定・移植の別検証が未実装)

## 件数(済/部分/未/不能。表の行を機械集計)

- #24: 済1 / 部分9 / 未7 / 不能0　#25: 済1 / 部分8 / 未7 / 不能0　#26: 済0 / 部分9 / 未7 / 不能0　#27: 済0 / 部分8 / 未5 / 不能0
- #28: 済2 / 部分13 / 未1 / 不能0　#29: 済1 / 部分8 / 未4 / 不能0　#30: 済5 / 部分9 / 未2 / 不能0　#31: 済2 / 部分9 / 未5 / 不能0
- 全Issueともクローズ可否は「いいえ」。「不能」に当たる項目はなし(公式仕様が未確認の項目は、調査自体が不能とは判断せず「部分」または「未」とした)。
