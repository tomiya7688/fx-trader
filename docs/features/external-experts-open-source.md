# 公開されている手法の予想役

## 要約

- 目的: GitHub、論文、公開の指標で知られる予測と売買の手法を調べ、1分足だけで動くものを、既存の「予想役」と同じ形で合算に混ぜられるようにします。
- 状態: 提案（8つの予想役、測定の道具、コマンド `external-experts` まで実装。合算への自動の接続は未実装）
- 最終確認日: 2026-11-30
- 親ページ: [設計書の目次](../README.md)
- 関連: [場面に応じた合算](signal-orchestration.md)、[データ生成用の戦略](generated-strategies.md)、[過学習の防止](overfitting-guard.md)、[予測](prediction.md)
- 重ならない範囲: 「外部の考え方を取り入れた予想役」(main側の `external-experts.md`)は、別の外部知識の設計です。この文書は公開されている手法の取り込みだけを扱い、そちらは参照にとどめます。

## 背景と範囲

- 利用者の意向は「手法は何を使ってもよい。統合システムが、手法ごとに、どの場面で強く、どの場面で弱いかを知って重み付けする」です。そのため、新しい手法は単独で勝つ必要はありません。場面ごとに偏りが測れて、合算の材料になれば取り込みます。
- 入力は1分足(終値、高値、安値、始値)だけです。出来高、板、外部の指標は使いません。
- 各手法は、予測の時刻までに終わった足だけから、向きと強さを1つの値(合図)で返します。将来の足は使いません。
- 実口座へは流しません。測定と、合算の材料づくりまでです。

## 調査

調べ方: 既知の公開の手法の整理、PyPIの公開情報(版と依存とライセンス)の確認、WebSearch。この環境ではGitHubのAPIとコード検索に届かなかったため、星の数と更新の新しさは確認できていません。表の「信頼性」は、手法の根拠(論文、広く使われた定義か)で書いています。広告の「必ず勝てる」系の自動売買ソフトと、成績だけを主張して根拠の公開がないものは、最初から除きました。

| # | 候補 | 出典 | ライセンス | 中身(入力→出力) | 1分足で足りるか | 依存と重さ | 採否と理由 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Qlib Alpha158/360 | microsoft/qlib、PyPI pyqlib 0.9.7 | MIT | 日足中心の158個の特徴(KMID、ROC、BETA、RSQR、RSV、IMAX、CNTP等)。向きは模型が学ぶ | 足りる(出来高の特徴を除く) | pyqlibは mlflow、redis、pandas を要求し重い | 採用(BETA×RSQRを `alpha158_slope`)。他は既存の特徴と重なるか、出来高が要るため残す |
| 2 | TA-Lib のローソク足パターン | ta-lib.org、PyPI TA-Lib 0.8.3 | BSD-3-Clause | 60種ほどの足型。+100、-100、0で返す | 足りる | C本体が要る(車輪はある)。バージョンの固定は可能 | 採用(考え方。包み足、ハンマー系、明星、三兵・三羽を自分で書き直した `candle_patterns`)。TA-Libそのものは依存にしない |
| 3 | freqtrade-strategies(Supertrend、ichiV1、BinHV45、ClucMay、NostalgiaForInfinity等) | freqtrade/freqtrade-strategies、PyPI freqtrade 2026.10 | GPL-3.0 | 指標の組み合わせによる買いと売りの条件 | 足りる | freqtradeはccxt、SQLAlchemy、telegramなど重い | 採用はSupertrendの定義だけ(`supertrend`)。コードは写さない(GPL)。BinHV45、Cluckはボリンジャーの逆張りで既存と重なる。NFIは巨大で、最適化で調整した値が多く過学習の疑いが強い |
| 3b | Ichimoku(ichiV1の中心) | 公開の指標の定義 | 定義は公開 | 転換線、基準線、雲と価格の位置 | 足りる | 軽い | 残す。価格と基準線の位置は、順張りの3つ(slope、supertrend、tsmom)と近い |
| 4 | tsfresh | blue-yonder/tsfresh、PyPI 0.21.2 | MIT | 時系列から数百の特徴(autocorrelation、linear_trend、c3、time_reversal_asymmetry等) | 足りる | pandas、statsmodels、patsy、pywaveletsで重い | 採用(autocorrelationの考え方を `autocorr_momentum`)。多くの特徴は向きがなく、向きは対応の学習に任せる必要がある。残す |
| 5 | catch22 | DynamicsAndNeuralSystems/catch22、PyPI pycatch22 1.0.2 | GPL-3.0 | 22個の時系列の特徴(CO_f1ecac、SB_MotifThree等) | 足りる | C拡張 | 見送り。GPL-3.0で、特徴は向きを持たない場面の記述。場面の軸の候補として残す |
| 6 | FinRL | AI4Finance-Foundation/FinRL、PyPI finrl 0.3.7 | MIT | 強化学習(PPO、A2C等)で売買の方針を学ぶ。入力は価格と指標 | 足りる | torch、stable-baselines3、gymで重い。学習が不安定 | 見送り。予想役ではなく方針そのもの。報酬が模擬の損益で、過学習の検査と相性が悪い |
| 7 | 時系列モメンタム(TSMOM) | Moskowitz, Ooi, Pedersen, J. Financial Economics 2012 | 論文 | 複数期間の過去の変化の符号を、変動で割って建てる | 足りる | 軽い | 採用(`tsmom`)。根拠が最も確かな順張り |
| 8 | 分散比(Lo-MacKinlay) | Lo and MacKinlay, Review of Financial Studies 1988 | 論文 | VR(q)が1を超えれば変化に正の相関(順張り)、下回れば逆張り | 足りる | 軽い | 採用(`variance_ratio`)。順張りと逆張りを場面で切り替える |
| 9 | ロンドン・ブレイクアウト、Opening Range Breakout | MQL5のEA群、Crabel 1990 | 手法は公開 | 東京時間の高値と安値の範囲を、欧州時間に抜けた方向へ | 足りる(時刻が要る) | 軽い | 採用(`range_breakout`)。時刻の癖と値動きの両方を含み、既存の時間帯の戦略と補い合う |
| 10 | IBS(内部の足の位置)、ConnorsのRSI(2) | Larry Connorsらの公開の手法 | 定義は公開 | 終値が足の高値と安値のどこにあるか。低いほど上を期待 | 足りる | 軽い | IBSを採用(`ibs_reversion`)。RSI(2)は既存のRSIと重なる |
| 11 | Kaufman効率比、KAMA | Kaufman, 公開の指標 | 定義は公開 | 方向の変化÷道のりの合計 | 足りる | 軽い | 残す。場面の軸には使えるが、向きがない(分散比が近い役目) |
| 12 | 隠れマルコフ(hmmlearn) | hmmlearn/hmmlearn、PyPI 0.3.3 | BSD-3-Clause | 値動きの状態を隠れ変数で推定 | 足りる | scipy、scikit-learn。当てはめが不安定 | 見送り。場面の軸は既に blend が持つ(時間帯、値動き、流れの強さ)。推定の再現性が弱い |
| 13 | ハースト指数、DFA | 公開の手法 | 定義は公開 | 長期の記憶の強さ | 足りる(長い窓) | 軽い | 見送り。短い窓の推定の誤差が大きい。分散比が同じ役目をより安定して果たす |
| 14 | ピボットポイント、前日の高安 | 公開の指標 | 定義は公開 | 前日の高値、安値、終値から作る水準 | 足りる | 軽い | 見送り。前日の高値と安値は既存の特徴(`prev_high`、`prev_low`)と戦略(`prev_day_breakout`)にある |
| 15 | mlfinlab、Advances in Financial ML | Hudson and Thames、López de Prado | mlfinlabは制限付き | 三重の壁のラベル、分数の差分、メタラベル | 足りる | 重い | 見送り。ラベルの考え方は既存の `simulate` の損切りと時間切れに近い。分数の差分の特徴は残す |
| 16 | alphalens | quantopian/alphalens(後継のalphalens-reloaded) | Apache-2.0 | 合図と将来の変化のIC、分位ごとの成績、期間ごとの成績 | 足りる | pandasで重い | 手法の考え方を測定の道具に取り込む(`external/evaluate.py`)。コードは使わない |
| 17 | ta、stockstats、finta、pandas-ta | 各PyPI | ta=MIT、stockstats=BSD-3、finta=LGPL-3、pandas-taは版により制限 | 指標の関数の集まり | 足りる | pandas必須。pandas-taはnumbaを版で固定 | 見送り。指標は既存の `indicators.py` にあり、未来を使わない作りを自前でテストしている |
| 18 | WaveTrend、QQE、Heikin-Ashi | TradingViewの公開スクリプト | スクリプトごとに違う | オシレーターの交差 | 足りる | 軽い | 残す。既存のMACD、RSI、ストキャスティクスと重なる |
| 19 | LSTMやTransformerの価格予測のリポジトリ(Kaggle、GitHubに多数) | 多数 | 多様 | 深層学習で次の足を予測 | 足りる | torchで重い | 見送り。ランダム分割の漏れや、未来の正規化を含む例が多く、精度の自己申告は検証できない |
| 20 | 「AI」「必ず勝てる」を売りにする自動売買(MQL5 Marketの有料EA、シグナルの販売など) | 商用 | 商用 | 中身が非公開 | - | - | 除外(根拠が確認できない) |

## 選定

条件は、(1) 1分足とその時刻までの情報だけで向きと強さが返せる、(2) pip で入れる重い依存なしに自前で書ける(ネットワーク不要、版の固定が不要)、(3) 根拠が公開されている、(4) 既存の予想役と仕組みが違う、です。次の8つを選びました。

| 予想役 | 群 | 手法の要点 | 出典 | 狙う場面の仮説(測って確かめる) |
| --- | --- | --- | --- | --- |
| `alpha158_slope` | 順張り | 直近20本の終値の傾き(BETA)×当てはまり(RSQR) | Qlib Alpha158(MIT) | きれいな流れが続く場面 |
| `candle_patterns` | 足型 | 包み足、ハンマー系、明星、三兵・三羽の合計点 | TA-Libの考え方(BSD-3) | 流れの転換点 |
| `supertrend` | 順張り | ATRの帯と線までの距離 | Supertrend(freqtradeの公開戦略に多い) | 値動きが大きく片側に進む場面 |
| `ibs_reversion` | 逆張り | 足の中の位置。低いほど上を期待 | IBS(Connors) | 範囲の中の往復 |
| `tsmom` | 順張り | 4つの期間の変化÷変動の平均 | Moskowitz他 2012 | 長い流れ |
| `variance_ratio` | 場面切り替え | VR>1なら順張り、VR<1なら逆張り | Lo-MacKinlay 1988 | 順張りと逆張りが入れ替わる場面 |
| `autocorr_momentum` | 場面切り替え | 変化率の自己相関×最後の変化 | tsfreshの考え方(MIT) | 短い連続と反転 |
| `range_breakout` | 節目抜け | 東京時間の範囲を欧州時間に抜けた強さ | London Breakout、ORB | 欧州時間の始まり |

見送った理由は上の表にあります。順張り3、逆張り1、節目抜け1、足型1、場面切り替え2で、既存の群(順張り、逆張り、節目抜け、時間の癖)に足りない「足型」と「場面切り替え」を足しています。

## 設計

### 合図(`external/signals.py`)

- どの関数も、まとめた足(既定は予測の間隔、15分)の配列を受け取り、足ごとの値を返します。値が正なら上、負なら下です。先頭の足りない足はnanです。
- 設定は `SignalSettings`。本数や倍率の初期値は出典の標準で、結果を見て選びません。変えると、試した数の鍵が変わり、補正の試行数が増えます。
- 出力の単位は手法ごとに違います。単位を揃える仕事は対応の学習が受け持ちます。

### 予想役(`external/experts.py`)

- `EXTERNAL_EXPERTS` が、名前、群、対応の種類、出典、版、ライセンス、要点を持ちます。
- `external_inputs(series, index, settings, names)` は、行ごと(使う最後の1分足の位置)の合図を作ります。予測の時刻までに終わった最後のまとめた足の合図を取ります。途中の足が欠けて、最後のまとめた足が1本分より古い行はnanです。
- `fit_external_experts` と `forecast_external` は、`predict.experts` の対応(`fit_map`、`ExpertMap`)をそのまま使います。学習の行だけで合図からATRを1とした変化の期待値を作り、行のATRを掛けて価格差にします。手法の本来の向きが逆でも、逆の向きを学習します。
- 合算へは、列の名前 `ext:<名前>` で渡せる形(行×予想役の価格差)です。群は `GROUP_LABELS`(`pattern`=足型、`regime`=場面切り替え)です。

### 未来を使わないこと

- 合図は、予測の時刻までに終わった足だけで決まります。テストは、系列を行で切っても値が同じこと、行より後の足を乱数に書き換えても同じことを、全部の予想役で確かめます。
- Supertrendの線は直前の線に依るため、系列の先頭に依ります。数十本で影響は消えます。読む足を、期間の45日前から始めます。

### 測定(`external/evaluate.py`、コマンド `external-experts`)

- 予測の間隔の行と、正解(`make_labels`)、ATR(`stop_widths`)、場面(`strategies.tables.scenes_of`)を作ります。結果は、ATRを1とした変化にそろえます。
- 予想役ごとに、次を求めます。
  - 無条件の順位相関IC。年ごとのICと、ICが正の年の割合
  - 場面(16)ごとのICと、場面ごとの損益。行が足りない場面は出しません
  - 合図の向きで建てた模擬の取引の、費用を引いた1日の平均損益。`backtest.simulate` で、`strategies.runs` と同じ費用、損切り、全決済の規則です
  - 乱数基準。同じ取引数の乱数売買の分布(`guard.random_baseline`)での順位
  - 試した数の補正と安定性の関門(`guard.assess_guard`、`guard.apply_random`、`guard.guard_passes`)
- 試した数は、同じ市場と時間幅で記録済みの種類 `external` の鍵に、今回の鍵を足した数です。鍵は予想役の名前、時間幅、間隔、設定の組です。`--record` の時だけ、試行に書き込みます。
- 合図の向きは手法本来の向きで測ります。学習で向きを替えた結果ではないので、ICが負の予想役は「逆向きなら使える」と読めます。ただし、向きを替えて使う場合は、替えた後の試行も数に入れる必要があります。
- 読む価格は、最終確認の境目より前だけです。

```text
.venv/Scripts/python.exe -m fx_trader external-experts --source fxcm --symbol USD_JPY --horizon 60 --days 3000 --runs 100
```

## 出典、ライセンス、取り込んだ範囲、再配布

| 出典 | 取り込み方 | コードの写し | 再配布の扱い |
| --- | --- | --- | --- |
| Qlib Alpha158(MIT) | BETAとRSQRの定義を自分で書き直した | なし | 問題なし。コードを写していないので表記の義務もないが、出典をファイル先頭と表に書く |
| TA-Lib(BSD-3-Clause) | 足型の考え方。定義は単純化しており、TA-Libと同じ値にはならない | なし | 問題なし |
| Supertrend、IBS、London Breakout、ORB | 公開の指標と手法の定義 | なし | 定義は公開で問題なし |
| freqtrade-strategies(GPL-3.0) | コードは見ていないか、写していない | なし | GPLのコードをこのリポジトリに入れない |
| tsfresh(MIT) | 自己相関の定義だけ | なし | 問題なし |
| catch22/pycatch22(GPL-3.0) | 取り込まない | なし | 取り込まない |
| 論文(Moskowitz他、Lo-MacKinlay) | 式の再実装 | なし | 問題なし |

- このリポジトリにコピーした外部のコードはありません。そのため、ファイル先頭の出典は `experts.py` の `EXTERNAL_EXPERTS` に、版とライセンスとともに集約しています。
- 外部のライブラリは、実行にも依存にも入れていません(numpyだけ)。外部のコードの実行はありません。
- 再配布の問題がある取得物はありません。取得したデータや成果物を渡す必要が生じたら、`tomiya7688/data_transfar` で渡します([データ収集](data-collection.md)の「非公開データの受け渡し」)。GPLの手法は、(c) 手法だけを自分で再実装する扱いにしています。

## 実データの測定

FXCMのUSD_JPY(最終確認の境目より前)、2016年以降、時間幅60分(予測の間隔15分)、乱数売買100回、試した数8。

結果の表は、計画書 [公開手法の予想役](../plans/2026-11-30-external-experts-open-source.md) の「測定結果」にあります。要点: 関門を通った予想役は0。ICは全て0.02以下。`ibs_reversion` が11年すべてでICが正で最も安定。日本時間の早朝の場面では順張りの3つが負に偏る(逆張りの癖)。費用を引いた損益は全て負で、単独の採用はありません。合算で、場面ごとの重みがつくかは、結線の後に確かめます。

## 残した範囲

- 合算(`orchestrate.py`)への自動の接続。`forecast_external` の出力を、`data.names`、`data.groups`、`data.forecasts` に足す結線は未実装です。既存の関数の形を変えないため、統合の後に行います。
- 他の時間幅(15、240、1440)の測定。試した数が増えるため、利用者の判断を待ちます。
- Qlibの残りの特徴、Ichimoku、効率比、tsfreshとcatch22の向きのない特徴(場面の軸の候補)。
- 日本時間と夏時間: `range_breakout` はUTCの固定の時刻です。夏時間は考えない近似です。

## 受け入れ基準

- 全予想役で、行を切っても、後の足を書き換えても、値が変わらない。
- `rank_ic` が単調な関係で±1、独立な乱数で0に近い。
- 測定が、試した数、乱数基準の順位、関門の判定を返し、最終確認の境目より後を読まない。
- ruffの整形と検査、pytest がすべて通る。
