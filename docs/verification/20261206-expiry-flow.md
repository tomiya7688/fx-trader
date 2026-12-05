# 暗号資産の金曜の満期の時刻の前後の測定

## 要約

- 結果: 固定した3版は全部不合格でした。戻りは費用の前+4.3bp、費用の後-0.2bpです。
- 状態: 完了（不採用）
- 実施日: 2026-12-06
- 最終確認日: 2026-12-06
- 親ページ: [検証のポータル](README.md)
- 関連: [R49](../reports/r49-expiry-flow.md)、[満期の時刻の前後の設計](../features/expiry-flow.md)

## 目的と仮説

Deribitの金曜の満期の決済価格（7:30から8:00 UTCの指数の時間加重平均）に向けた売買が、後で戻るかを測ります。決済の時間帯は[Deribitの決済の説明](https://support.deribit.com/hc/en-us/articles/29734325712413-Settlement)を検索の結果で確かめました（2026-12-06）。

## データ

`gmo_crypto` の BTC_JPY と ETH_JPY の約定の1分足、2021-04-15から2026-11-30。金曜294回。ETHは欠けで280から286回です。

## 方法

[設計](../features/expiry-flow.md)の固定した3版と4つの合否です。固定は価格を読む前にmainへ反映しました。合成データのテストで、仕込んだ金曜の戻りが合格することを確かめました。

## 結果

数値は[R49の結果](../reports/r49-expiry-flow.md#結果)の表です。戻りの平均の検定の値は-0.06で、同じ版の168の置き方のうち対象以上が28個ありました。

## 分析（偶然か本物かの判定）

Romano-Wolfの調整後の有意確率は0.89以上、暦の帰無の割合は0.63以上で、偶然と区別できません。費用の前の金曜と他の曜日の差は+4.1bp（95%区間-4.4〜+12.2）です。

## 解釈

向きは仮説と合いますが、大きさが往復の費用と同じです。費用0でも元手10万円で年約2,200円、確かめるには約23年が要ります。

## 限界

- 過去の気配が無く、価格差は約1週間の値です。
- 建玉の向きを使っていません。
- 分解は結果を見た後のもので、候補の根拠にしません。

## 設計への反映

[満期の時刻の前後の設計](../features/expiry-flow.md)の状態を不採用にし、[関係の目録](../features/relationship-catalog.md)のF-11を測定済みにしました。

## レビュー

（記入中）

## 再現手順

```text
.venv/Scripts/python.exe scripts/research/expiry_flow_run.py --db <価格の保存先>
.venv/Scripts/python.exe scripts/research/expiry_flow_decompose.py --db <価格の保存先>
.venv/Scripts/python.exe -m pytest tests/flows/test_expiry.py -q
```
