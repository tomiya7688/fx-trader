# 口座と注文、予算とリスクの実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を1つずつ実装します。各作業はテストを先に書きます。

## 要約

- 目的: 仮想口座、注文の状態、逆指値の管理、決済の手順、予算とリスクの計算を、実行時の部品として作ります。運用モード、記録と分析、状態の画面が、同じ型と関数で口座を読み書きできるようにします。
- 状態: 実施中（実際の業者の接続と、レバレッジの段階の決め方は未実装）
- 最終確認日: 2026-11-29
- 設計: [口座と注文](../features/accounts-and-execution.md)、[予算とリスク](../features/risk-and-allocation.md)

**構成:** 新しいパッケージ `src/fx_trader/trading/` に、次の5つのファイルを置きます。

| ファイル | 内容 |
| --- | --- |
| `records.py` | 注文、約定、建玉、残高、通知の型。方向は買いが1、売りが-1 |
| `broker.py` | 業者接続の呼び出し口 `Broker`、実注文を無効にする `GuardedBroker` と `LiveGate` |
| `virtual.py` | 仮想口座 `VirtualAccount`。`Broker` を実装し、価格の到着で約定を模擬する |
| `risk.py` | 取引の可否、配分、レバレッジの段階、数量、損切り、決済の条件 |
| `trader.py` | 注文の記録と重複の防止、逆指値の管理、決済の手順、照合、緊急停止 `Trader` |

**使う技術:** Python 3.14、pytest、ruff。部品は追加しません。

## 全体の条件

- 実際の業者へは注文を送りません。業者の接続は呼び出し口 `Broker` だけを作り、実装は仮想口座だけです。
- 約定の価格、すべり、手数料は、過去データの模擬(`predict/backtest.py`)の `Costs`、`_fill`、`_quote` を使います。二重に実装しません。取引日、建てない時間帯、全決済の時刻は `predict/sessions.py` の関数を使います。
- 価格は `models.Quote`(買値と売値)です。時刻はUTCのエポックミリ秒です。
- 注文の安全の判断(重複、不明、逆指値の確認)は `Trader` に集め、仮想口座は業者と同じ呼び出し口だけを見せます。
- テストは `data/` とネットワークを使いません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- `cli.py`、`storage.py`、`report.py` は変更しません。`predict/portfolio.py` には、同じ判定を再利用するため、公開の関数 `group_name` と `lot_for` を足しました(中身は元の関数と同じです)。
- 確認: `ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider` がすべて通ること。

## 判断記録

設計書に書かれていない点は、最小の解釈を選びました。見直す場合は、この表を直します。

| 番号 | 設計書の点 | 判断 |
| --- | --- | --- |
| 1 | 仮想口座の「判断の次に届いた価格」 | 注文の依頼に判断の時刻 `ts_ms` を持たせ、それより後の最初の価格で約定する。同じ時刻の価格では約定しない |
| 2 | 逆指値の「到達した後の次の価格で約定」 | 買い建玉は買値(Bid)、売り建玉は売値(Ask)が水準に届いたら記録し、次の価格で、水準・届いた価格・次の価格のうち最も不利な値にすべりを加えて約定する(過去データの模擬の `_stop_price` と同じ) |
| 3 | 「価格が欠けた間に超えた場合」 | 前の価格から `gap_ms`(初期値2分)を超えた後の最初の価格が水準を超えていれば、その価格と水準の不利な方で、その場で約定する。2分は過去データの模擬の「欠け」と同じ間隔を使う |
| 4 | 逆指値が約定した建玉に残る逆指値 | 仮想口座は、建玉がなくなったら残りの逆指値を取消済みにする。新しい建玉は作らない。業者の実際の動きは接続の実装の前に確認する(手順の順序の安全は `Trader` のテストで確かめる) |
| 5 | 逆指値の「拒否」 | 拒否は確定した失敗なので、待たずに決済の手順にする。応答がない(不明)場合だけ、10秒待ってから決済する |
| 6 | 「約定から10秒」 | 建玉に守りがないことを最初に見つけた時刻から数える。`step` を数秒ごとに呼ぶので、差はその間隔以内 |
| 7 | 「不明の間は送り直さない」 | 同じ銘柄の建て注文が、未送信・送信中・受付済み・不明のどれかなら、別の番号でも送らない。約定した直後で建玉が一覧に出ていない間(60秒)も重複とする |
| 8 | 「60秒で確定できない場合は緊急停止」 | 送信中か不明のまま60秒を超えた注文を、一度だけ通知して緊急停止にする。決済の約定と逆指値の取消の確認も60秒 |
| 9 | 逆指値の取消が「分からない」 | 業者が「注文がない」と答えた場合(`OrderNotFound`)は取消済み、応答がない場合は不明として、通知し緊急停止にする。取消も決済も送り直さず、次の一覧で確定するまで待つ |
| 10 | 決済が失敗して「建玉が残る」 | 手順を終えて、逆指値を設定し直し、緊急停止にして通知する。その建玉の自動の決済は繰り返さない(利用者の決済の操作で再開する) |
| 11 | 緊急停止中の決済 | `stop_rule`、`horizon`、`close_all` の自動の決済は始めない。利用者の操作(`user`)と、逆指値を守れない建玉の決済(`unprotected`)は行う。緊急停止の解除は `release_emergency` だけ |
| 12 | 注文の記録の失敗 | 建ての注文は、記録できなければ送らず、緊急停止にする。逆指値と決済は、記録に失敗しても送る(建玉を守る操作を止めないため)。失敗は緊急停止にする |
| 13 | 「1銘柄の建玉は1つ」 | `Trader.submit_entry` が、業者の建玉の一覧と、自分が持つ未確定の注文の両方を調べる。一覧を取得できなければ送らない。判定の入力 `EntryInput.open_symbols` でも、取引の可否の段階で止められる |
| 14 | 配分の「順位の高い銘柄ほど多く」 | 重みを、候補の数から1まで順位ごとに1つずつ減らし、使える証拠金を重みで分ける。1銘柄40%・1グループ60%の残りで切り、切った分は他へ回さず残す(「無理に使い切らない」) |
| 15 | 「使える証拠金」と残高の割合 | `usable_margin` = 基準予算 − 当日の確定損失 − 使用中の証拠金。業者の利用可能な残高が少なければ残高。残高が分からなければ0。損失の2つの割合は `risk_base` = 基準予算と残高の合計の小さい方に掛ける |
| 16 | 数量 | 損失の上限÷(損切りの値幅＋費用)と、証拠金×レバレッジ÷価格の小さい方を、最小数量の単位に切り下げる。同時の損失の残りも上限に加える。最小数量が分からなければ取引しない(単位を確かめられないため) |
| 17 | 取引する条件の3(スプレッド) | 同じ時間帯の過去の上位10%の境目は呼び出し側が渡す。境目が分からなければ取引しない。スプレッドが境目と同じ値でも取引しない |
| 18 | 取引する条件の4(経済指標) | 設計書の第2段階のため作らない |
| 19 | 業者のメンテナンスの前後 | GMOコインは日本時間の土曜9時から11時、bitFlyerは毎日4時から4時10分に、前後10分(`maintenance_buffer_min`)を足して新規注文を出さない。前後の長さは設計書にないため、提案値とする |
| 20 | レバレッジ | 固定の段階(FX 1・2・4・8倍、暗号資産の証拠金 1・2倍、現物 1倍)は表にして検査する。設計書のとおり、段階の決め方は未実装なので、`max_leverage` の初期値は1で、1倍だけを使える |
| 21 | 設定 | `RiskConfig` が検査する(範囲外は `ConfigError` で起動を中止)。基準予算、割合、ATRの倍率は `from_predict` で `config/predict.toml` と同じ値を使う。自信の下限58%、レバレッジの上限、メンテナンスの余裕はこのクラスの初期値で、`predict.toml` は変えない |
| 22 | 費用の記録 | 仮想口座の手数料は、設計書どおり常に引く。取引の記録 `ClosedTrade` は、手数料を引いた損益と決済の理由、レバレッジ、仮想かどうかを持つ |

## 公開する関数と型

後続の機能(運用モード、記録と分析、状態の画面)が使う入口です。コメントに引数と戻り値を書いてあります。

- 型(`records.py`): `OrderState`、`OrderRequest`、`StopRequest`、`CloseRequest`、`Order`、`Fill`、`Position`、`Balance`、`ClosedTrade`、`Alert`
- 業者接続(`broker.py`): `Broker`(呼び出し口)、`BrokerError`、`BrokerTimeout`、`OrderNotFound`、`LiveGate`、`GuardedBroker`
- 仮想口座(`virtual.py`): `VirtualAccount`(`on_quote`、`place_order`、`place_stop`、`close_position`、`cancel_order`、`list_orders`、`list_fills`、`list_positions`、`get_balance`、`closed_trades`、`realized_pnl`)、`VirtualConfig`
- リスク(`risk.py`): `RiskConfig`、`usable_margin`、`risk_base`、`decide_entry`(`EntryInput`、`EntryDecision`)、`in_maintenance`、`allocate`(`AllocationCandidate`、`Allocation`)、`allowed_leverages`、`stop_width`、`stop_price`、`size_order`(`SizeInput`、`Sizing`)、`exit_reason`
- 窓口(`trader.py`): `Trader`(`submit_entry`、`step`、`request_close`、`close_all`、`startup`、`reconcile_positions`、`emergency_stop`、`release_emergency`、`is_protected`、`orders`、`alerts`、`emergencies`、`emergency`、`closing`)、`TraderConfig`、`SubmitResult`、`OrderJournal`、`MemoryJournal`、`JournalError`

## 使い方の流れ

1. 価格が届くたびに、仮想口座へ `on_quote` を渡す。実際の業者の接続は、`GuardedBroker` で包む。
2. 建てる判定: `decide_entry` → `stop_width`、`stop_price` → `usable_margin`、`allocate` → `size_order`。
3. `Trader.submit_entry(OrderRequest, 逆指値の価格)` で送る。数秒ごとに `Trader.step(時刻)` を呼ぶと、約定の確認、逆指値の設定、決済の手順の進行が行われる。
4. 決済の条件は `exit_reason` で調べ、決済するなら `Trader.request_close`。取引日の終わりの全決済は `close_all`。
5. 起動時は `Trader.startup(記録した建玉, 記録した逆指値の価格, 時刻)`。不一致は緊急停止になる。
6. 緊急停止の理由は `Trader.emergencies`、通知は `alerts`(または `notify` の関数)で読む。解除は利用者の操作から `release_emergency` を呼ぶ。

## 重点的に見る失敗

1. 同じ銘柄の建玉が重複すること(`test_second_entry_for_same_symbol_*`、`test_duplicate_position_*`)。
2. 応答がない注文を送り直して、二重に建つこと(`test_no_response_makes_order_unknown_and_blocks_resend`)。
3. 逆指値の拒否、不明で、守りのない建玉が残ること(`test_rejected_stop_*`、`test_unknown_stop_*`)。
4. 決済で、逆指値の取消より先に決済を送ること(`test_close_cancels_stop_before_*`、`test_close_does_not_send_when_*`)。
5. 無効の状態で、業者へ注文が送られること(`test_trading_broker.py`、`test_disabled_live_orders_never_reach_the_broker`)。
6. 損失の見込みと配分が上限を超えること(`test_size_never_exceeds_limits_*`、`test_allocation_never_exceeds_limits_*`)。
7. 仮想口座の約定の価格が、過去データの模擬とずれること(`test_virtual_account_matches_backtest_*`)。

## 作業1: 型と業者接続の呼び出し口

- [x] `records.py`、`broker.py` を作る。
- [x] `test_trading_broker.py`: 初期状態は無効、有効でも未承認の銘柄は送らない、承認だけでも送らない、両方で送る、建玉を守る操作は無効でも通る。

## 作業2: 仮想口座

- [x] `virtual.py` を作る。
- [x] `test_trading_virtual.py`: 次の価格で約定、売値と買値、広いスプレッドのすべり、手計算の損益、含み損益、レバレッジと証拠金、証拠金不足の拒否、番号の重複、逆指値(次の価格、戻った場合、欠け、売り建玉、取消、拒否、残りの取消)、一部の決済、円以外の通貨、取引日ごとの確定損益。

## 作業3: 予算とリスク

- [x] `risk.py` を作る。`portfolio.py` に `group_name`、`lot_for` を足す。
- [x] `test_trading_risk.py`: 予算の意味、設定の範囲、取引する条件の各項目と境界、メンテナンス、配分(順位、上限、使用中の証拠金、乱数での上限の確認)、損切り、数量(小さい方、レバレッジの段階、同時の損失、最小数量、円換算、乱数での上限の確認)、決済の条件(各条件、緊急停止、優先順位)。

## 作業4: 取引の窓口

- [x] `trader.py` を作る。
- [x] `test_trading_trader.py`: 送る前の記録、記録の失敗、重複の防止、不明の注文、60秒の緊急停止、逆指値の設定と確認、取消された逆指値の再設定、起動時の確認、決済の順序、取消が不明な場合、決済の拒否と不明、全決済、緊急停止中の決済、照合、通知。
- [x] `test_trading_flow.py`: 判定から数量、注文、逆指値、約定までの流れ。仮想口座と過去データの模擬の約定の価格の一致。

## 未実装と次の作業

- GMOコインFXとbitFlyerの接続(注文機能の確認の手順の1と2を含む、設計書の「注文機能の確認」)。接続は `Broker` を実装し、`GuardedBroker` で包む。応答を記録した自動テストは接続の作業で作る。
- 注文の記録先の保存(`OrderJournal` の保存の実装)は、記録と分析の作業で `storage` に作る。今は `MemoryJournal` だけ。
- レバレッジの段階の決め方(区分ごとの成績、件数の条件、60日の確認)。
- 経済指標の前後の条件(第2段階)。
- 運用モードとの接続のうち、仮想口座の運転での配線(価格が60秒届かない緊急停止、緊急停止の取り込み)は[常駐の運転](2026-11-29-runtime.md)で実装しました。実口座の停止ルールの決済と、昇格の承認で `LiveGate` を更新する部分は未実装です。
- 銘柄の信頼度(配分の順位)の計算。`allocate` は計算済みの値を受け取る。
- 業者側の逆指値の同時指定と有効期限、建玉を指定した決済の対応は、業者の仕様の確認の後に、接続で決める。
