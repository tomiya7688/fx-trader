# 公開されている分析と売買の道具の調査

## 要約

- 目的: 公開されている分析、模擬、売買のソフトのうち、このアプリで使う物と参考にする物を決めて、理由と条件を残します。
- 状態: 調査の記録（順番待ちの考え方を研究用の確認で使用。GPUの学習の手段は調査と一部の実測。依存の追加はありません）
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [流れの統合](stream-integration.md)、[公開手法の予想役](external-experts-open-source.md)、[過学習の防止](overfitting-guard.md)
- 範囲の分担: 指標と予想役の調査は[公開手法の予想役](external-experts-open-source.md)です。この文書は、模擬、束ね方、検査、データ収集の道具を扱います。

## 調べ方

- 候補の洗い出しはCodex CLIのWeb検索で行いました（2026-12-01）。
- ライセンスと最後の更新はGitHubの公開情報、版とPythonの対応はPyPIの公開情報で確かめました。表の更新は、リポジトリの最後のpushの年月です。
- 「3.14の車輪」は、Windows用の組み立て済みの配布物がPython 3.14向けにあることです。「純Python」は版に依らない配布物です。実際の導入と動作は確かめていません。

## 判断

このアプリの依存は `websockets`、`numpy 2.5.5`、`scikit-learn` です。注文は送りません。

| 道具 | ライセンス | 更新 | Python 3.14 | 判断 | 使う部分と理由 |
| --- | --- | --- | --- | --- | --- |
| [HftBacktest](https://github.com/nkaz001/hftbacktest) | MIT | 2025-12 | 車輪あり（2.4.4） | 参考（使用中） | 順番待ちの模型。`numpy<2.3` を要求するため依存に入れません。考え方を自分で書きます |
| [river](https://github.com/online-ml/river) | BSD-3 | 2026-11 | 車輪あり | 参考 | 逐次の学習と重み付け。統合器の重みの比較に使う案です |
| [universal-portfolios](https://github.com/Marigold/universal-portfolios) | 表記が定型外 | 2026-11 | 純Python | 参考 | 逐次の配分の手法（指数勾配など）。ライセンス本文は未確認のため、コードは写しません |
| [skfolio](https://github.com/skfolio/skfolio) | BSD-3 | 2026-11 | 純Python | 保留 | 階層的な配分など。scipy、pandas、cvxpy、plotlyが必要で重くなります |
| [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib) | BSD-3 | 2026-11 | 車輪あり | 保留 | 同じ役目で、まず手法だけを比べます |
| [purged-cross-validation](https://github.com/eslazarev/purged-cross-validation) | MIT | 2026-11 | 未確認 | 参考 | 漏れを防ぐ分割と、補正したシャープ。既存の関門との比較に使います |
| [quantowl](https://github.com/landtml/quantowl) | MIT | 2026-10 | 未確認 | 参考 | 利用者が少なく、実装の検証が要ります |
| [pypbo](https://github.com/esvhd/pypbo) | AGPL-3.0 | 2026-07 | 未確認 | 写さない | 過学習の確率。論文の式から自分で書きます |
| [TA-Lib](https://github.com/TA-Lib/ta-lib-python) | BSD-2 | 2026-11 | 車輪あり | 候補 | 多数の指標を材料にできます。依存の追加は、指標を増やす設計と一緒に決めます |
| [Qlib](https://github.com/microsoft/qlib) | MIT | 2026-11 | 未確認 | 参考 | 特徴と評価の流れ。一部は予想役に取り込み済みです |
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) | LGPL-3.0 | 2026-12 | 車輪あり | 見送り | 大きな枠組みで、既存の模擬との二重化になります |
| [hummingbot](https://github.com/hummingbot/hummingbot) | Apache-2.0 | 2026-11 | 未確認 | 参考 | 指値で両側に置く手法の設計 |
| [freqtrade](https://github.com/freqtrade/freqtrade) | GPL-3.0 | 2026-11 | 未確認 | 写さない | GPLのコードはこのリポジトリに入れません |
| [gogocoin](https://github.com/bmf-san/gogocoin) | MIT | 2026-11 | 対象外（Go） | 参考 | bitFlyerの受信とリスクの制限の例。利用者は少数です |
| [CCXT](https://github.com/ccxt/ccxt) | MIT | 2026-11 | 未確認 | 見送り | 必要な取引所は、公式の公開APIから直接取得しています |
| [binance-public-data](https://github.com/binance/binance-public-data) | リポジトリに表記なし | 2026-10 | 対象外 | データを利用 | データには別の利用条件があります。再配布はしません |
| [yfinance](https://github.com/ranaroussi/yfinance) | Apache-2.0 | 2026-11 | 未確認 | 保留 | 非公式の取得先で、データの利用条件を確かめていません |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | MIT | 2026-11 | 未確認 | 見送り | 方針を直接学ぶ形で、過学習の検査と合いにくいためです |

## scikit-learnの学習をGPUで行う手段（2026-12-01）

条件はWindows、Python 3.14、GTX 1080（Pascal世代、compute capability 6.1）です。候補の洗い出しはCodex CLIで行い、要点を配布物の情報と公開の手順で確かめました。

| 手段 | 置き換えられる模型 | この環境 | 確かめ方 |
| --- | --- | --- | --- |
| scikit-learn 1.9.1の配列の共通規格（導入済み） | ridge、ロジスティック、標準化など | 使えます。速さはCPUとほぼ同じです | 実機で測定 |
| LightGBM 4.6.0（MIT、1.45MB） | 勾配ブースティング、分位点、ランダムフォレストとExtraTreesに近い形 | Windows版はGPU（OpenCL）込みで作られています | 公開の手順で確認。実機は未確認 |
| LightGBM 4.7.0 | 同じ | Windows版を作る手順から、GPUの指定が外れています | 公開の手順で確認 |
| CatBoost 1.2.10（Apache-2.0、101.7MB） | 勾配ブースティング。森はありません | 公式の文書ではPascalに対応します | 未確認 |
| XGBoost 3.3.0 | 勾配ブースティングと森 | GTX 1080に対応しません | 実機で失敗 |
| XGBoost 3.1.3（72.0MB） | 同じ | 公開の手順ではPascalを含みます | 実機は未確認 |
| RAPIDS cuML | 多数の模型 | Windowsに対応せず、Pascalは23.12までです | 公式の告知（Codexの調査） |
| scikit-learn-intelex | 多数の模型 | GPUはIntel製だけです | 公式の文書（Codexの調査） |
| ThunderGBM | 森と勾配ブースティング | Python 3.14向けの配布がありません | 配布物の情報 |

手元の実測です。30万行、31特徴の合成データで、CPUの値と比べました。

| 部品 | CPUの学習 | GPUの配列の学習 | 予測の差の最大 |
| --- | --- | --- | --- |
| ridge（svd） | 0.98秒 | 1.10秒 | 0.0000013 |
| ロジスティック | 0.14秒 | 0.10秒 | 0.0000001 |
| ランダムフォレスト、勾配ブースティング | 対応していません | 対応していません | 対象外 |

- 時間のかかる森、勾配ブースティング、ニューラルネットは、配列の共通規格では移せません。
- 森と勾配ブースティングの候補は、LightGBM 4.6.0が第1です。ダウンロードが小さく、1つの部品で4手法に対応できる見込みのためです。同じ計算ではないため、精度の比較が必要です。
- ニューラルネットは、自作のGPUの版を使います（[特徴の発見と手法づくり](method-discovery.md)の「本番の予想の学習」）。

## 取り込む順

1. 順番待ちの考え方で、指値の形を確かめます。10秒の記録と価格つきの約定の両方の確認が終わり、10秒ごとの合図ではマイナスでした（[流れの統合](stream-integration.md)の「板に注文を置く形の確認」）。
2. 逐次の重み付け（指数勾配など）を統合器の方針に加え、全体の流れで今の方針と比べます。重みは、その日より前の成績だけで決めます。
3. 漏れを防ぐ分割と過学習の確率を、既存の関門と同じ結果に当てて、食い違いを調べます。

## 制約と未解決

- 外部のコードは、このリポジトリに写していません。依存も追加していません。
- 各ソフトの成績の主張は確かめていません。道具があることは、利益が出ることを意味しません。
- 表の「未確認」は、調べていない項目です。依存に加える時は、先に導入と動作を確かめます。
