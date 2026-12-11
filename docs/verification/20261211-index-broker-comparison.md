# 指数をAPIで取引する道の比較の調査（2026-12-11）

## 要約

- 目的: 日本の居住者の個人が、株価指数の商品を自作のプログラムから発注できる道を比べます。
- 結論: [R61](../reports/r61-index-broker-comparison.md)のとおりです。[前の調査](20261211-index-cfd-api.md)の「現実的なのはOANDAだけ」は狭すぎました。
- 状態: 公開情報の調査済み。口座、ログイン、実機の確認はしていません。
- 最終確認日: 2026-12-11
- 関連: [取引できる場とAPI](../features/venues-and-apis.md)

## 方法

- Codex CLI（gpt-6.1-terra、Web検索）に3回頼みました。内容は、CFDの業者、先物とETFの道、費用の空欄の埋め直しです。
- このPCの決まりで、業者のページはこちらから直接は取得していません。下の値は調査役が公式ページから読んだものです。
- 値下がりの円は、手元の外部系列（FREDの `NIKKEI225`、2026-08-28まで）から自分で計算しました。2026-08-29以降は使っていません。

## 主な値と出典

| 値 | 出典 |
| --- | --- |
| OANDAの指数CFDは本番もデモもMT5。MT4は2026-11-14に終了 | [取引概要](https://www.oanda.jp/indices/about/) |
| 楽天MT4のCFDの日本225は最小1、1単位は指数の1倍 | [数量の表](https://www.rakuten-sec.co.jp/web/cfd/rule/volume.html) |
| 楽天MT4のCFDの金利調整（12月11日、買い-8円、売り-4円） | [金利の実績](https://www.rakuten-sec.co.jp/web/cfd/financing/interest/) |
| サクソのOpenAPIは私的利用が無料 | [APIの案内](https://www.home.saxo/ja-jp/platforms/api) |
| FOREX.comのMT5の日本225は10単位から | [銘柄の詳細](https://www.forex.com/jp/help-and-support/index-margin-requirements/) |
| 日経225マイクロは1枚が指数の10倍、呼値5円 | [JPXの仕様](https://www.jpx.co.jp/derivatives/products/domestic/225micro-futures/index.html) |
| 楽天のマイクロの証拠金（2027年1月限の買い43,482円）と片道11円 | [証拠金と手数料](https://www.rakuten-sec.co.jp/smartphone/fop/futures/commission.html) |
| RSSの先物の注文はマイクロに対応 | [注文の説明](https://marketspeed.jp/ms2_rss/onlinehelp/ohm_002/ohm_002_06.html) |
| 1321は100分割し、売買単位10口、12月11日の終値599.9円 | [分割のお知らせ](https://nextfunds.jp/news/2026/pd_261006a.html) |
| IGは日本の口座にAPIを提供しない | [よくある質問](https://www.ig.com/jp/help-and-support/articles/838654-api%E3%82%A2%E3%82%AF%E3%82%BB%E3%82%B9%E3%81%AF%E6%8F%90%E4%BE%9B%E3%81%97%E3%81%A6%E3%81%84%E3%81%BE%E3%81%99%E3%81%8B) |

## 追加の確認（2026-12-12、Codex CLI で公式ページを読んだ結果）

- OANDA: 日経225の最小数量は1、NASDAQ100は0.1、S&P500は1単位（[銘柄一覧](https://www.oanda.jp/indices/lineup/)）。持ち越しの金利相当額は清算価格×割合×日数÷360（[取引概要](https://www.oanda.jp/indices/about/)）。
- フィリップ: 日経225の取引単位はCFD価格の1倍（[銘柄一覧](https://www.phillip.co.jp/cfd/lineup/)）。取引時間は月〜金8:00〜翌6:50。別の比較ページは終了時刻を6:15と書き、食い違う。
- 楽天MT4: 終了時の建玉に金利。土日分は金曜から月曜への持ち越しとして原則月曜に付与（[金利](https://www.rakuten-sec.co.jp/web/cfd/financing/interest/)）。配当相当額は買いが受取、売りが支払（[配当](https://www.rakuten-sec.co.jp/web/cfd/financing/dividend/)）。
- サクソ: 現行の限月ありの商品は確認できたが、最小数量は公式ページから見つからず。

確かめられなかった点: OANDAの注文刻み、日経225の具体的スプレッド幅、金利の割合が年率か、サクソの最小数量、フィリップの最小数量とスプレッド幅。

## 未確認の点

- 5社のCFDの時間帯ごとのスプレッド。公開の実績がありません。デモ口座で測ります。
- 楽天の金利調整が何日分かと、各社の配当調整の直近の値。
- サクソとフィリップの最小の数量。
- EAやRSSを無人で動かし続ける条件（再ログイン、認証）。
- インタラクティブ・ブローカーズ証券で、日本の個人がAPIから大証の先物を取引できるか。

## 次の測定

MT5のデモ口座で、`MetaTrader5` のPythonパッケージから銘柄の情報（スプレッド、持ち越しの金利、最小の数量）と値段を記録します。対象はOANDAと、最小の数量が未確認のフィリップ証券です。サクソバンク証券は、REST（OpenAPI）の試験環境で確かめます。口座の開設と端末の導入は、利用者の操作が要ります。
