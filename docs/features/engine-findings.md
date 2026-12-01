# エンジンの発見（自動で書き出す表）

## 要約

- 目的: 手元の全系列を横断して自動で測った関連のうち、複数の手法・前半後半・直近・時間減衰・多重検定の補正を通ったものを、上位から並べる。人が読む提案は [提案書](proposals.md) の自動ブロックに出る。
- 状態: 自動生成（`python -m fx_trader engine run` が書き換える。手で編集しない）。
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [エンジンの設計](engine-design.md)、[エンジンの検証](engine-validation.md)、[統計・数値分析の手法](statistical-methods.md)

## 規模

| 項目 | 値 |
| --- | --- |
| 登録した系列（目録） | 216 |
| 日の格子で使う系列 | 212 |
| 生成した特徴 | 6427 |
| 目的変数 | 70 |
| 試した対（1段目、目的変数×特徴） | 449609 |
| 2段目の対（複数手法） | 1672 |
| 試した検定の延べ数（概算） | 1373737 |
| 相互作用の検定 | 11226 |
| 最後の確定日（取引日の番号） | 20786 |

注意: ここに並ぶのは、全期間を使った**探索の結果**で、そのまま採用ではない。採用は、`engine validate` の未来を使わない逐次の検証（[エンジンの検証](engine-validation.md)）と、既存の仮説→検証→採用の流れ（[提案書](proposals.md)）を通ってからである。

## 上位の関連（自明を除く。手法一致3以上、FDR通過、score順）

自明な関連（実現変動の持続: 同じ資産・同じ円クロス群の変動の特徴が次の日の変動を説明する）は 163 件あり、下の「自明な関連」に分けた。

手法は pearson・spearman・quantile・dcor・mi・te・granger・rf・gbm_perm・shap・stability（11個）。前半/後半・直近・減衰は、それぞれ同じ符号で続いているか。Bonfはp×全対数<0.05。

| 順位 | 目的変数 | 特徴 | 点 | 一致/11 | ρ全 | ρ前半 | ρ後半 | ρ直近 | ρ減衰 | 前後 | 直近 | 減衰 | Bonf |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | T:pnl:S09_prefix_long_GBP_JPY:pnl | pair:fx:GBP_JPY~yahoo:^GSPC\|rel1 | 89 | 8 | 0.084 | 0.046 | 0.121 | 0.053 | 0.110 | ○ | ○ | ○ | ○ |
| 2 | T:pnl:fx240m:logit_qt:NZD_JPY:pnl | fx:NZD_JPY\|close_loc | 88 | 9 | 0.099 | 0.103 | 0.097 | 0.247 | 0.155 | ○ | ○ | ○ | × |
| 3 | T:pnl:fx240m:logit_qt:NZD_JPY:win | fx:NZD_JPY\|close_loc | 88 | 9 | 0.081 | 0.119 | 0.041 | 0.168 | 0.110 | ○ | ○ | ○ | × |
| 4 | T:fx:AUD_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | 85 | 7 | 0.376 | 0.311 | 0.414 | 0.279 | 0.328 | ○ | ○ | ○ | ○ |
| 5 | T:fx:AUD_JPY:lrv | yahoo:^GSPC\|hl1 | 85 | 7 | 0.426 | 0.379 | 0.544 | 0.367 | 0.449 | ○ | ○ | ○ | ○ |
| 6 | T:fx:CAD_JPY:lrv | ext:ecb:EURJPY\|vol10 | 85 | 7 | 0.526 | 0.503 | 0.494 | 0.267 | 0.480 | ○ | ○ | ○ | ○ |
| 7 | T:fx:GBP_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | 85 | 7 | 0.355 | 0.283 | 0.391 | 0.187 | 0.324 | ○ | ○ | ○ | ○ |
| 8 | T:pnl:S09_prefix_long_GBP_JPY:pnl | pair:fx:GBP_JPY~yahoo:^IXIC\|rel1 | 85 | 7 | 0.086 | 0.045 | 0.123 | 0.044 | 0.092 | ○ | ○ | ○ | ○ |
| 9 | T:pnl:fx60m:reversal:USD_JPY:pnl | fx:USD_JPY\|lrv_gap | 85 | 7 | 0.106 | 0.097 | 0.115 | 0.146 | 0.112 | ○ | ○ | ○ | ○ |
| 10 | T:fx:EUR_JPY:sign | pnl:fx240m:reversal:USD_JPY\|lag3 | 84 | 8 | 0.062 | 0.073 | 0.054 | 0.191 | 0.108 | ○ | ○ | ○ | × |
| 11 | T:pnl:fx60m:logit_qt:EUR_JPY:win | pnl:fx240m:reversal:EUR_JPY\|std20 | 84 | 8 | 0.065 | 0.057 | 0.074 | 0.205 | 0.117 | ○ | ○ | ○ | × |
| 12 | T:pnl:fx60m:logit_qt:GBP_JPY:win | pnl:fx240m:logit_qt:USD_JPY\|sum5 | 84 | 8 | -0.067 | -0.063 | -0.070 | -0.134 | -0.096 | ○ | ○ | ○ | × |
| 13 | T:pnl:fx60m:logit_qt:USD_JPY:win | pnl:fx60m:logit_qt:AUD_JPY\|lag2 | 84 | 8 | -0.071 | -0.059 | -0.083 | -0.143 | -0.110 | ○ | ○ | ○ | × |
| 14 | T:fx:NZD_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | 82 | 6 | 0.371 | 0.309 | 0.399 | 0.212 | 0.300 | ○ | ○ | ○ | ○ |
| 15 | T:fx:USD_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | 82 | 6 | 0.382 | 0.302 | 0.438 | 0.213 | 0.344 | ○ | ○ | ○ | ○ |
| 16 | T:pnl:S09_postfix_short_EUR_JPY:pnl | yahoo:^IXIC\|ret3 | 82 | 6 | 0.065 | 0.060 | 0.070 | 0.139 | 0.074 | ○ | ○ | ○ | ○ |
| 17 | T:pnl:S09_prefix_long_GBP_JPY:pnl | pair:fx:EUR_JPY~yahoo:^GSPC\|rel1 | 82 | 6 | 0.073 | 0.037 | 0.108 | 0.056 | 0.105 | ○ | ○ | ○ | ○ |
| 18 | T:pnl:S09_prefix_long_USD_JPY:pnl | pair:fx:GBP_JPY~yahoo:^GSPC\|rel1 | 82 | 6 | 0.088 | 0.067 | 0.106 | 0.057 | 0.095 | ○ | ○ | ○ | ○ |
| 19 | T:pnl:S09_prefix_long_USD_JPY:pnl | pair:fx:GBP_JPY~yahoo:^IXIC\|rel1 | 82 | 6 | 0.093 | 0.064 | 0.118 | 0.062 | 0.092 | ○ | ○ | ○ | ○ |
| 20 | T:pnl:fx60m:reversal:USD_JPY:win | fx:USD_JPY\|hl1 | 82 | 6 | 0.099 | 0.121 | 0.079 | 0.115 | 0.084 | ○ | ○ | ○ | ○ |
| 21 | T:fx:GBP_JPY:ret | pnl:fx60m:reversal:USD_JPY\|sum5 | 80 | 7 | 0.065 | 0.056 | 0.077 | 0.142 | 0.100 | ○ | ○ | ○ | × |
| 22 | T:fx:NZD_JPY:ret | pnl:fx240m:reversal:USD_JPY\|lag3 | 80 | 7 | 0.057 | 0.052 | 0.063 | 0.152 | 0.106 | ○ | ○ | ○ | × |
| 23 | T:pnl:S09_postfix_short_AUD_JPY:win | pnl:S09n_nongotobi_long_EUR_JPY\|win5 | 80 | 7 | 0.069 | 0.062 | 0.075 | 0.134 | 0.084 | ○ | ○ | ○ | × |
| 24 | T:pnl:S09_prefix_long_AUD_JPY:win | pnl:fx60m:reversal:CAD_JPY\|lag3 | 80 | 7 | 0.070 | 0.056 | 0.080 | 0.154 | 0.091 | ○ | ○ | ○ | × |
| 25 | T:pnl:S09_prefix_long_GBP_JPY:win | pair:fx:EUR_JPY~yahoo:^N225\|rel20 | 80 | 7 | 0.063 | 0.042 | 0.081 | 0.136 | 0.093 | ○ | ○ | ○ | × |
| 26 | T:pnl:fx240m:logit_qt:NZD_JPY:win | fx:AUD_JPY\|close_loc | 80 | 7 | 0.074 | 0.088 | 0.059 | 0.106 | 0.090 | ○ | ○ | ○ | × |
| 27 | T:pnl:fx60m:logit:NZD_JPY:pnl | fx:AUD_JPY\|hl1 | 80 | 7 | 0.077 | 0.061 | 0.092 | 0.167 | 0.105 | ○ | ○ | ○ | × |
| 28 | T:pnl:fx60m:logit:NZD_JPY:pnl | fx:EUR_JPY\|hl1 | 80 | 7 | 0.084 | 0.086 | 0.077 | 0.048 | 0.097 | ○ | ○ | ○ | × |
| 29 | T:pnl:fx60m:logit:NZD_JPY:win | pnl:fx240m:logit_qt:GBP_JPY\|std20 | 80 | 7 | 0.090 | 0.078 | 0.093 | 0.114 | 0.081 | ○ | ○ | ○ | × |
| 30 | T:pnl:fx60m:logit_qt:NZD_JPY:win | fx:EUR_JPY\|lrv_gap | 80 | 7 | 0.084 | 0.092 | 0.076 | 0.109 | 0.089 | ○ | ○ | ○ | × |
| 31 | T:pnl:fx60m:reversal:USD_JPY:pnl | fx:EUR_JPY\|hl1 | 80 | 7 | 0.081 | 0.047 | 0.109 | 0.081 | 0.098 | ○ | ○ | ○ | × |
| 32 | T:pnl:S09_prefix_long_USD_JPY:pnl | pair:fx:AUD_JPY~yahoo:^GSPC\|rel1 | 78 | 5 | 0.075 | 0.044 | 0.102 | 0.042 | 0.101 | ○ | ○ | ○ | ○ |
| 33 | T:pnl:S09_prefix_long_USD_JPY:pnl | pair:fx:EUR_JPY~yahoo:^GSPC\|rel1 | 78 | 5 | 0.082 | 0.063 | 0.099 | 0.056 | 0.096 | ○ | ○ | ○ | ○ |
| 34 | T:pnl:fx60m:reversal:CAD_JPY:pnl | pair:fx:GBP_JPY~yahoo:^GSPC\|rel20 | 78 | 5 | 0.095 | 0.085 | 0.104 | 0.092 | 0.109 | ○ | ○ | ○ | ○ |
| 35 | T:fx:CAD_JPY:ret | pnl:fx240m:reversal:USD_JPY\|sum5 | 77 | 6 | 0.055 | 0.040 | 0.071 | 0.073 | 0.090 | ○ | ○ | ○ | × |
| 36 | T:fx:EUR_JPY:sign | pnl:fx60m:reversal:USD_JPY\|lag3 | 77 | 6 | 0.060 | 0.073 | 0.050 | 0.221 | 0.110 | ○ | ○ | ○ | × |
| 37 | T:fx:USD_JPY:ret | pnl:fx60m:logit:EUR_JPY\|sum5 | 77 | 6 | 0.057 | 0.039 | 0.074 | 0.092 | 0.110 | ○ | ○ | ○ | × |
| 38 | T:pnl:S09_postfix_short_AUD_JPY:win | pnl:S09n_nongotobi_long_USD_JPY\|win5 | 77 | 6 | 0.060 | 0.046 | 0.073 | 0.172 | 0.120 | ○ | ○ | ○ | × |
| 39 | T:pnl:S09_postfix_short_GBP_JPY:win | cot:MXN:net_asset\|lag_diff3 | 77 | 6 | -0.060 | -0.044 | -0.076 | -0.055 | -0.080 | ○ | ○ | ○ | × |
| 40 | T:pnl:S09_prefix_long_AUD_JPY:win | pair:fx:GBP_JPY~yahoo:^N225\|rel20 | 77 | 6 | 0.069 | 0.038 | 0.096 | 0.153 | 0.114 | ○ | ○ | ○ | × |

## 自明な関連（変動の持続。参考）

| 目的変数 | 特徴 | 点 | 一致/11 | ρ全 |
| --- | --- | --- | --- | --- |
| T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv1 | 96 | 10 | 0.677 |
| T:fx:NZD_JPY:lrv | fx:NZD_JPY\|hl5 | 96 | 10 | 0.668 |
| T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv5 | 96 | 10 | 0.714 |
| T:fx:AUD_JPY:lrv | fx:AUD_JPY\|lrv1 | 93 | 9 | 0.702 |
| T:fx:AUD_JPY:lrv | fx:AUD_JPY\|lrv5 | 93 | 9 | 0.696 |
| T:fx:CAD_JPY:lrv | fx:CAD_JPY\|lrv1 | 93 | 9 | 0.697 |
| T:fx:EUR_JPY:lrv | fx:EUR_JPY\|lrv1 | 93 | 9 | 0.746 |
| T:fx:GBP_JPY:lrv | fx:GBP_JPY\|lrv1 | 93 | 9 | 0.716 |

## 非線形・相互作用

積は、片方ずつの効果を除いた偏相関（BHで補正）。joint_topは『両方が上位3分位の日』の平均の差のt値。

| 種類 | 目的変数 | 特徴A | 特徴B | 統計量 | q | 前半 | 後半 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| joint_top | T:fx:NZD_JPY:lrv | ext:ecb:EURJPY\|vol20 | fx:AUD_JPY\|lrv1 | 38.739 | 0 | - | - |
| joint_top | T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv1 | fx:NZD_JPY\|vol5 | 39.383 | 0 | - | - |
| joint_top | T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv1 | fx:GBP_JPY\|lrv1 | 40.226 | 0 | - | - |
| joint_top | T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv1 | fx:CAD_JPY\|lrv1 | 41.383 | 0 | - | - |
| joint_top | T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv1 | fx:EUR_JPY\|lrv1 | 39.009 | 0 | - | - |
| joint_top | T:fx:USD_JPY:lrv | fx:CAD_JPY\|hl1 | fx:USD_JPY\|lrv1 | 37.962 | 0 | - | - |
| joint_top | T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv1 | fx:EUR_JPY\|lrv1 | 39.987 | 0 | - | - |
| joint_top | T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv1 | pnl:S09_postfix_short_USD_JPY\|std20 | 40.800 | 0 | - | - |
| joint_top | T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv1 | fx:GBP_JPY\|hl1 | 39.199 | 0 | - | - |
| joint_top | T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv1 | pnl:S09_prefix_long_USD_JPY\|std20 | 40.598 | 0 | - | - |
| joint_top | T:fx:EUR_JPY:lrv | fx:EUR_JPY\|vol60 | ext:ecb:EURJPY\|vol10 | 39.848 | 0 | - | - |
| joint_top | T:fx:EUR_JPY:lrv | fx:EUR_JPY\|vol60 | fx:NZD_JPY\|lrv1 | 40.597 | 0 | - | - |
| joint_top | T:fx:EUR_JPY:lrv | ext:ecb:EURJPY\|vol10 | fx:NZD_JPY\|lrv1 | 38.601 | 0 | - | - |
| joint_top | T:fx:GBP_JPY:lrv | fx:USD_JPY\|hl5 | fx:CAD_JPY\|lrv1 | 39.338 | 0 | - | - |
| joint_top | T:fx:GBP_JPY:lrv | fx:USD_JPY\|hl5 | fx:EUR_JPY\|lrv1 | 37.891 | 0 | - | - |

### 浅い木のルール（前70%で作り、後30%で確認）

| 目的変数 | 条件 | 前の平均 | 後の平均 | 後の件数 | 同符号 |
| --- | --- | --- | --- | --- | --- |
| T:fx:GBP_JPY:lrv | fx:GBP_JPY\|lrv1<=-5.067 & fx:GBP_JPY\|lrv5>-5.453 & fx:GBP_JPY\|lrv5<=-5.2 | -5.29772 | -5.35331 | 311 | ○ |
| T:fx:AUD_JPY:lrv | fx:AUD_JPY\|lrv1<=-4.963 & fx:AUD_JPY\|lrv1>-5.338 & fx:AUD_JPY\|lrv5>-5.12 | -5.05630 | -5.03684 | 237 | ○ |
| T:fx:NZD_JPY:lrv | fx:NZD_JPY\|hl5<=0.01012 & fx:EUR_JPY\|lrv5>-5.495 & fx:NZD_JPY\|hl5>0.008458 | -5.01266 | -5.04374 | 207 | ○ |
| T:fx:USD_JPY:lrv | fx:USD_JPY\|lrv5>-5.426 & fx:USD_JPY\|hl5<=0.01065 & fx:USD_JPY\|lrv5>-5.24 | -5.13711 | -5.14037 | 282 | ○ |
| T:fx:CAD_JPY:lrv | fx:CAD_JPY\|lrv5<=-5.079 & fx:CAD_JPY\|lrv1<=-5.399 & fx:CAD_JPY\|lrv5<=-5.495 | -5.58428 | -5.59511 | 209 | ○ |
| T:fx:NZD_JPY:lrv | fx:NZD_JPY\|hl5<=0.01012 & fx:EUR_JPY\|lrv5<=-5.495 & fx:AUD_JPY\|lrv1<=-5.333 | -5.38261 | -5.41933 | 198 | ○ |
| T:fx:EUR_JPY:lrv | fx:EUR_JPY\|lrv5<=-5.349 & fx:EUR_JPY\|lrv5>-5.589 & fx:EUR_JPY\|lrv1<=-5.432 | -5.50770 | -5.54543 | 185 | ○ |
| T:fx:AUD_JPY:lrv | fx:AUD_JPY\|lrv1<=-4.963 & fx:AUD_JPY\|lrv1>-5.338 & fx:AUD_JPY\|lrv5<=-5.12 | -5.19670 | -5.20540 | 202 | ○ |
| T:fx:AUD_JPY:lrv | fx:AUD_JPY\|lrv1<=-4.963 & fx:AUD_JPY\|lrv1<=-5.338 & fx:AUD_JPY\|vol20>0.004103 | -5.31283 | -5.38305 | 183 | ○ |
| T:fx:CAD_JPY:lrv | fx:CAD_JPY\|lrv5<=-5.079 & fx:CAD_JPY\|lrv1<=-5.399 & fx:CAD_JPY\|lrv5>-5.495 | -5.39025 | -5.45759 | 148 | ○ |
| T:fx:NZD_JPY:lrv | fx:NZD_JPY\|hl5<=0.01012 & fx:EUR_JPY\|lrv5<=-5.495 & fx:AUD_JPY\|lrv1>-5.333 | -5.20604 | -5.23851 | 144 | ○ |
| T:fx:GBP_JPY:lrv | fx:GBP_JPY\|lrv1<=-5.067 & fx:GBP_JPY\|lrv5>-5.453 & fx:GBP_JPY\|lrv5>-5.2 | -5.13889 | -5.18283 | 165 | ○ |

### GBMの相互作用（Friedman H。大きいほど強い）

| 目的変数 | 特徴A | 特徴B | H |
| --- | --- | --- | --- |
| T:fx:USD_JPY:lrv | fx:EUR_JPY\|lrv1 | fx:AUD_JPY\|hl1 | 0.774 |
| T:fx:GBP_JPY:lrv | fx:GBP_JPY\|lrv_gap | fx:NZD_JPY\|hl1 | 0.477 |
| T:fx:EUR_JPY:lrv | fx:EUR_JPY\|vol5 | fx:EUR_JPY\|vol10 | 0.341 |
| T:fx:NZD_JPY:lrv | fx:NZD_JPY\|vol10 | fx:USD_JPY\|lrv1 | 0.325 |
| T:fx:CAD_JPY:lrv | fx:EUR_JPY\|hl5 | fx:GBP_JPY\|hl5 | 0.313 |
| T:fx:AUD_JPY:lrv | fx:NZD_JPY\|hl5 | fx:NZD_JPY\|lrv1 | 0.299 |
| T:fx:NZD_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | fx:USD_JPY\|hl1 | 0.274 |
| T:fx:NZD_JPY:lrv | fx:AUD_JPY\|lrv_gap | fx:USD_JPY\|lrv1 | 0.271 |
| T:fx:GBP_JPY:lrv | fx:GBP_JPY\|hl5 | fx:GBP_JPY\|lrv_gap | 0.270 |
| T:fx:AUD_JPY:lrv | yahoo:DX-Y.NYB\|hl1 | fx:CAD_JPY\|lrv_gap | 0.268 |

## 資産間の影響の向き（近似）

グレンジャー=前日までのaの動きがbの動きを説明（BH補正済み）。pc_v=PCの近似でv字構造から決めた向き。lingam=非ガウス性で決めた向き。向きの図は仮説で、介入の証拠ではない。

| 種類 | 原因側 | 結果側 | 統計量 | 直近でも有意 |
| --- | --- | --- | --- | --- |
| granger | yahoo:^IXIC | yahoo:^N225 | 229.858 | ○ |
| granger | yahoo:^GSPC | yahoo:^N225 | 225.931 | ○ |
| granger | yahoo:^VIX | yahoo:^N225 | 172.176 | ○ |
| granger | fx:AUD_JPY | yahoo:^N225 | 102.097 | ○ |
| granger | fx:GBP_JPY | yahoo:^N225 | 61.697 | ○ |
| granger | fx:EUR_JPY | yahoo:^N225 | 42.423 | ○ |
| granger | crypto:BTC | yahoo:^N225 | 23.615 | ○ |
| granger | crypto:ETH | yahoo:^N225 | 19.544 | ○ |
| granger | yahoo:^GSPC | yahoo:DX-Y.NYB | 11.856 | ○ |
| granger | yahoo:^IXIC | yahoo:DX-Y.NYB | 10.925 | ○ |
| granger | fx:USD_JPY | yahoo:^N225 | 10.629 | × |
| granger | yahoo:DX-Y.NYB | yahoo:^N225 | 8.186 | × |
| granger | yahoo:^GSPC | yahoo:GC=F | 6.703 | × |
| granger | yahoo:^N225 | yahoo:^VIX | 5.881 | ○ |
| granger | yahoo:^IXIC | yahoo:GC=F | 5.834 | × |
| granger | fx:EUR_JPY | yahoo:^VIX | 5.647 | ○ |
| granger | yahoo:^N225 | yahoo:^GSPC | 5.556 | ○ |
| lingam | yahoo:^IXIC | yahoo:^GSPC | 0.959 | - |
| lingam | crypto:BTC | crypto:ETH | 0.834 | - |
| lingam | fx:EUR_JPY | fx:GBP_JPY | 0.834 | - |
| pc_v | yahoo:^GSPC | yahoo:^VIX | 0.777 | - |
| pc_v | fx:AUD_JPY | fx:GBP_JPY | 0.736 | - |
| pc_v | fx:EUR_JPY | fx:AUD_JPY | 0.691 | - |
| pc_v | fx:EUR_JPY | fx:USD_JPY | 0.671 | - |
| pc_v | fx:USD_JPY | fx:GBP_JPY | 0.613 | - |
| pc_v | yahoo:DX-Y.NYB | fx:USD_JPY | 0.599 | - |
| pc_v | yahoo:^GSPC | fx:AUD_JPY | 0.485 | - |
| pc_v | fx:AUD_JPY | yahoo:^VIX | 0.433 | - |
| pc_v | crypto:ETH | yahoo:^VIX | 0.390 | - |
| pc_v | yahoo:DX-Y.NYB | yahoo:GC=F | 0.386 | - |
| pc_v | yahoo:GC=F | yahoo:^TNX | 0.227 | - |
| pc_v | yahoo:CL=F | yahoo:^TNX | 0.196 | - |
| pc_v | fx:AUD_JPY | yahoo:^N225 | 0.195 | - |
| pc_v | fx:AUD_JPY | yahoo:CL=F | 0.180 | - |
| pc_v | yahoo:^N225 | yahoo:GC=F | 0.116 | - |
