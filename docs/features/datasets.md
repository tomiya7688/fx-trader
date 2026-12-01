# データ目録（使ったデータセット）

## 要約

- 目的: 分析に使ったデータセットを、名前・出所・期間・頻度・取得方法だけ記録する。データそのものはリポジトリに入れない（`data/` は gitignore。再配布しない）。
- 状態: 有効（データを追加したら1行足す）。
- 最終確認日: 2026-12-01
- 親ページ: [設計書の目次](../README.md)
- 関連: [データ収集](data-collection.md)、[分析結果（results/）](../../results/README.md)、[採用記録](adoption-log.md)

## 規則

- 元のデータ（価格・約定・板・DB・npz・ティック）はリポジトリに入れない。分析の結果は `results/` に入れ、どのデータを使ったかをこの表の名前で参照する。
- 出所の利用条件は、各提供元の規約に従う（再配布しない、私的な研究の範囲）。取得時のUser-Agentに個人情報を入れない。
- 取得スクリプトは `src/fx_trader/sources/` と `scripts/research/` にある。

## 一覧

| 名前 | 内容 | 出所 | 期間・頻度 | 取得方法 | 置き場所（ローカル） |
| --- | --- | --- | --- | --- | --- |
| TICKS-1S | 約定の1秒集計(Binance現物・先物の最後の価格と売買別数量、GMOの売買別の最初・最後の価格と数量)。先行遅行などの分析を、毎回の取り直し無しで回すための一括収集 | 上の GMO-TRADES、BINANCE-AGGTRADES を集計 | 2025-01〜(順次拡張)、1秒 | `scripts/collect/bulk_ticks.py`(再開できる。manifestに完了日を記録) | `data/ticks1s/{出所}_{銘柄}/{年-月}.npz` |
| NEWC-BYBIT | Bybit先物(BTC・ETH・XRP・SOL・DOGE USDT)の約定を1秒ごとの最初・最後の価格と買い売り数量・件数に集計(第2弾) | `public.bybit.com/trading/{銘柄}/` の日別約定 | 2025通年、1秒(疎) | `scripts/collect/newc_ticks.py bybit` | `data/newC/bybit_{銘柄}/{年-月}.npz` |
| NEWC-OKX | OKX永久先物(BTC・ETH USDT-SWAP)の約定の1秒集計(第2弾) | `www.okx.com/cdn/okex/traderecords/trades/daily/` | 2025通年(UTC+8日区切り)、1秒 | `newc_ticks.py okx` | `data/newC/okx_{銘柄}/{年-月}.npz` |
| NEWC-BITBANK | 国内bitbankの約定(BTC・ETH・XRP・SOL・DOGE/円)の1秒集計(第2弾) | `public.bitbank.cc/{pair}/transactions/{日}` | 2025通年(BTCは2026-04まで)、1秒 | `newc_ticks.py bitbank` | `data/newC/bitbank_{pair}/{年-月}.npz` |
| NEWC-DERIBIT | Deribit DVOL(BTC・ETH、1時間足)、永久先物の資金調達と1時間足 | Deribit公開API | 2021-03〜2026-12、1時間 | `scripts/collect/newc_small.py deribit` | `data/newC/small/deribit_*.csv.gz` |
| NEWC-BINANCE-PREMIUM | Binance先物の資金調達率・プレミアム指数・マーク価格(1時間、5銘柄) | `data.binance.vision` futures um monthly | 2022-06〜2026-10 | `newc_small.py binance` | `data/newC/small/binance_*.csv.gz` |
| NEWC-US-VENUES | Coinbase(BTC・ETH)・Bitstamp(BTC・ETH・XRP)の1時間足 | 各社の公開API | 2022-06〜 | `newc_small.py coinbase bitstamp` | `data/newC/small/coinbase_*`, `bitstamp_*` |
| NEWC-LLAMA | ステーブル(USDT・USDC・DAI)の日足価格、USDT・USDC供給、全体TVL、DEX出来高 | DefiLlama公開API | 2022-06〜、日 | `newc_small.py llama` | `data/newC/small/llama_*.csv.gz` |
| NEWC-MACRO | 米財務省の利回り曲線とTGA残高、ECBの為替(米ドル・円・ポンド) | 米財務省 home.treasury.gov / fiscaldata、ECB data-api | 2022〜、日 | `newc_small.py macro` | `data/newC/small/ust_*`, `ecb_*` |
| NEWC-OKX-RECENT | OKXの資金調達履歴(直近約3か月)と建玉・出来高(直近181日) | OKX公開API | 直近のみ | `newc_small.py okx` | `data/newC/small/okx_*.csv.gz` |
| FXCM-1M | 円クロス6本＋NZD/JPYの1分足（bid/ask） | FXCMの公開ヒストリカル | 2012〜2026、1分 | `python -m fx_trader backfill-fxcm` | `data/fx_trader.sqlite3` |
| GMO-FX | GMO外貨の足 | GMOの公開API | 直近、1分 | `python -m fx_trader backfill`、記録 | `data/fx_trader.sqlite3` |
| GMO-CRYPTO | GMOコインの足（BTC・ETH・XRP・SOL・DOGE・LTC） | GMOコインの公開API | 2021〜2026、1分〜 | `python -m fx_trader backfill` | `data/fx_trader.sqlite3` |
| GMO-CRYPTO-5M | 上の5分格子（研究用の加工） | 上から作成 | 5分 | `scripts/research/grid_crypto.py` | 作業用のnpz |
| MM-TICKS | 板貼りの測定用。GMO現物（BTC・ETH・XRP・DOGE・SOL）の約定1件ずつ（時刻ms・価格・数量・向き）と、Binance現物の1秒足の終値 | 上の GMO-TRADES と、`data.binance.vision/data/spot/daily/klines/{銘柄}USDT/1s/` | 2025-01〜2025-11、約定ごと・1秒 | `scripts/collect/mm_ticks.py`（再開できる。UAは fx-trader-research） | `data/mm/gmo/{銘柄}/{日}.npz`、`data/mm/bn/{銘柄}USDT/{日}.npz` |
| GMO-TRADES | GMOコインの約定（現物とレバレッジ `_JPY`。数量・売買の向き・時刻） | `api.coin.z.com/data/trades/{銘柄}/{年}/{月}/{日}_{銘柄}.csv.gz` | 2018〜、約定ごと | `scripts/research/ll6.py`（1日ずつ取って捨てる） | 作業用（保存しない） |
| BINANCE-KLINES | Binanceの現物・先物の1分足、買い手主導の出来高つき | `data.binance.vision` | 2021〜、1分 | `python -m fx_trader.sources.binance_vision` | `data/binance.sqlite3` |
| BINANCE-AGGTRADES | Binanceの約定（現物・先物） | `data.binance.vision` の aggTrades | 日ごと、約定ごと | `scripts/research/ll6.py` | 作業用（保存しない） |
| BINANCE-FUTURES | 資金調達率、プレミアム指数、建玉、ロング/ショート比、板の厚み | `data.binance.vision`（futures um） | 2021〜、1時間〜5分 | `sources/binance_vision.py`、`disc_collect.py` | `data/binance.sqlite3`、`data/discovery/` |
| HISTDATA | 為替28ペアの1分足・ティック（bid/ask） | HistData.com の公開ファイル | 2012〜2026、1分 | `python -m fx_trader import-histdata`、`scripts/research/relative_*.py` | 作業用 |
| YAHOO-DAILY | 株・ETF・指数・商品・金利・VIXの日足 | Yahoo Financeのチャート | 2006〜、日 | `python -m fx_trader backfill-yahoo` | `data/yahoo_aux.sqlite3` |
| COINBASE-DAILY | BTC・ETHの日足（高安つき） | Coinbaseの公開API | 2015〜、日 | `sources/external_data.py` | `data/external.sqlite3` |
| ECB-FX | ECBの為替参照レート（EUR基準の多通貨） | ECBの公開 | 1999〜、日 | `sources/external_data.py` | `data/external.sqlite3` |
| ECB-RATES | ECBの金利 | ECBの公開 | 日 | 同上 | 同上 |
| CFTC-TFF | 先物の建玉（通貨・商品） | CFTCの公開 | 週 | `python -m fx_trader fetch-cot` | 同上 |
| FEAR-GREED | 暗号資産の恐怖・強欲指数 | alternative.me の公開API | 日 | `sources/external_data.py` | 同上 |
| DEFILLAMA | ステーブルコインの供給 | DefiLlamaの公開API | 日 | 同上 | 同上 |
| COINMETRICS | 取引所の流入出など（コミュニティ版） | CoinMetricsの公開API | 日 | `scripts/research/disc_collect.py` | `data/discovery/extra.sqlite3` |
| BLOCKCHAIN-INFO | ビットコインのチェーン統計7系列 | blockchain.info の公開API | 日 | 同上 | 同上 |
| EVENTS | 経済指標・中銀会合のカレンダー（NFP・CPI・FOMC・日銀など702件） | 公開日程から作成（自作） | 2012〜、イベント | `sources/external_data.py` | `data/external.sqlite3` |
| GMO-FEES | 手数料・最小数量・レバレッジ上限 | GMOコインの公開API・サポートページ | 現在値 | `scripts/research/sizing_*.py` | 結果に記録 |

## 使えなかった・取れなかったもの

- 第2弾の確認(2026-12-01、プロキシ経由): Binance公開データのbookTicker・清算(liquidationSnapshot)は404（公開が無い）、Bybit API(403、地域制限)、BitMEX API・S3(403)、FRED(接続が切られる)、Kraken OHLC(直近720本のみ。約定の取得は時間がかかり見送り)、OKXの清算・ロング比のcdn(404)、bitFlyer・Coincheckの約定は直近のみ(bitFlyerは500件ずつ前へ遡る方式で、2025年へは約1万回の呼出しが要り見送り)、日銀の統計はHTMLのみで未解析。CoinGeckoは接続できたが過去365日までで未使用。
- FRED（接続が拒否される）、Dukascopy・Yahooの日中足（429）、GMOの公開レート（403）、Binanceの清算（公開が停止）、Bybit API（403）、mempool.spaceの履歴（現在値のみ）、板・気配の履歴（取引先の記録が必要）。
- ジパングコイン（ZPG）・DAIなどの円建て・金連動は、[商品トークン](commodity-tokens.md)の調査で確認中。
