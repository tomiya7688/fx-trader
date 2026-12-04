# 次の仕事

## 要約

- 目的: これから行う仕事を、上から順に持ちます。終えたら消し、見つけたら足します。
- 状態: 有効
- 最終確認日: 2026-12-04
- 親ページ: [知見の積み上げと参照](knowledge.md)

## 順番

元手は10万円です。金額は[恒常の指示22](../requirements.md)の形で出します。

00a. **価格の欠陥を除いた流れの作り直し（[R19](../reports/r19-rank-allocation-growth.md)）**。`results/streams` の1306.Tの10本は、分割が未調整の日足で作られています。分割を直した日足から作り直し、[P7](../verification/20261203-p7-selection.md)と[統合](../verification/20261203-streams-integration.md)を測り直します。その後、流れの読み込みに1日の損失の上限の検査を入れます。今の除外（`drop_broken_streams`）は、順位の持続と順位の資金配分の実行だけに入っています。

00. **全体の設計は [円の天井の統合設計](../features/yen-ceiling-architecture.md)（Issue #64）を正本にします。**最初に #66（費用の正本と全候補の再採点。3規則は正本の費用で年+13,115円→+551円）、並べて #49（前向きの記録）、次に #67（流れのカードとリスク予算の配分器。空き証拠金で建てない）、#68（別取引所の池。年100万円・月10万円に届く可能性が残る唯一の道）。円の数字は、正本の費用を通したものだけを報告に使います。#66の進み（2026-12-04）: [費用の正本](../features/canonical-cost.md)と決め打ちの静的検査は実装済みで、3規則はどれも費用の後で0より上と言えないため配分の対象外にしました（年-29,772円、DOTとATOMを除いて-6,398円）（[R22](../reports/r22-canonical-cost.md)）。残りは、先行遅行の規則2・規則4と他の候補の再採点、容量曲線の1件+10.2bpが手数料を引いた値かの確認、持ち越しの率の確認、価格差の記録を数週間に延ばすことです。

0a. **先行遅行の前向きの確認（10版の平均が主、動8が比較。[R10追試4](../reports/r10-model-zoo.md)）**。12月1日までの日ごとのデータを取得済み（`scripts/collect/xlag_ticks.py --cap-gb 5.3`、毎日1日分、約15MB）。**12月15日ごろ**に、`config/xlag_trades.toml` の終了日を延ばして取引表を作り直し（`xlag_trades_run.py`）、`xlag_ev_run.py --min-thr 24 --zoo --zoo3 --zoo4` で12月分を未使用の月として測り、基準1との差の区間の下限が0を超えるかで判定する。記録（価格・板・先行遅行）は `python -m fx_trader services status` で確認し、固まりは `services watch` が直す。登録（`register-autostart.ps1`）はユーザーが実行する。
0a. 手法の信頼の軸（[設計](../features/method-reliability-axes.md)）を、判断単位の記録を入力にする統合器へ進め、既存の統合（`integration/combiner.py`）へ結線する。順序は、3規則・先行遅行・目録の候補の判断の記録 → 軸の自動学習 → 等配分と今の統合に歩進で勝つかの測定。前向き（12月4日〜）で劣化を監視する。
0. 優先は Issue #53（子 #48〜#52: 実際の遅れ・容量・BCHの価格差・稼げる日・同時の建玉）。年100万円の目標（[逆算](../features/goal-arithmetic.md)）に約4倍足りない。先行遅行をGMOの全銘柄へ広げる（SOL・DOGE・ADA・DOT・LINK・LTC・BCHの約3.5GBの取得に利用者の許可が要る）、建玉・資金調達率で大きく動く日を見分ける。[ChatGPT 220項目の目録](../features/tips-catalog.md)の未検証78から、期待の大きい順に測る。
1. 前向きの確認は、データのあるリポジトリの直下で `.venv/Scripts/python.exe scripts/ops/daily_forward.py` を毎日1回実行します（定期実行の登録は [ハーネス・ループ・グラフ](../ENGINEERING.md)）。依存の順に回し、失敗や飛ばしを終了コード1と開始時の要約で示します。決済日の前向きの確認を続ける（12月4日から。`scripts/research/flow_forward_run.py`）。秒の単位の遅れと滑りを測る。滑りが往復1bpで、過去の余りは半分になる。
2. 予想の物差し（[版2](../features/prediction-scoreboard.md)、今の版は `v3_pooled`）を続ける。(a) 済（2026-12-03）: 勝った版の銘柄をまとめて学ぶ経路を、本番の模型へ入れました（`pool_symbols`、[結線](../features/prediction-scoreboard.md#本番の模型への結線2026-12-03)）。本番の経路の前後で、ブライアスコアは0.2510から0.2485、較正のずれは0.0390から0.0155で、損益は負のままです。(b) 1取引あたりの費用の前の損益が0.15bpと費用の約1bpに遠いので、時間幅を長く（1日以上）した版を、結果を見る前に登録して比べる。(c) 暗号資産の足の抜けを埋めて検証の行を増やす（今は1948行でほぼBTCだけ）。(d) 週明けの約34時間（月曜と火曜の前半）に行ができない作りを直す。
3. 取引所間の価格差の候補を、受け取った気配で前向きに確かめる（`scripts/research/flow_xlag_forward_run.py`、30日で停止の判定、60日で通過の判定）。記録が止まらないよう、`scripts/ops/check_recorders.py` を毎回の作業の初めに実行する。採点のうち、帰無・DSRとPBO・必要な日数は埋めた（遅れ500ミリ秒・滑り1bpで主の合否は通らず）。偏差24bp以上の版を `config/flow_xlag_forward_th24.toml` で前向きに確かめる（`--config config/flow_xlag_forward_th24.toml --out results/flows/xlag_forward_th24.json`）。残りは、全体へ足す前後（S9）と、稼ぎが集まる大きく動く日の原因の分解。
4. 正解と実際の取引の食い違い（1分後の始値、損切り、全決済）を直した正解を作り、物差しで比べる（Issue #2、#6）。
5. 時刻の決まった注文の次の候補を、結果を見る前に固定して測る。スワップの付与の時刻と水曜の3日分は測定済み・不合格（付与の後の売りは水曜だけ粗利+2.7bpだが費用約3bpに負ける。[結果](../features/fx-stage2-flows.md)）。残りは指数や先物の清算の時刻。
6. 自律の改善ループを設計する。固定、前向き、判定、記録を土台にする（Issue #29〜#31）。
7. 向きの予想の材料を足して物差しで比べる: 資金調達率、建玉、買い売りの偏り、金利差、経済指標の予定。
8. 外部の案の次の候補 FW1〜FW5（[提案書](../features/proposals.md)）。
9. 指値の条件（先行遅行、レバレッジと現物の差）を、気配と約定の記録を見る前に決めて測る。成行は成立しないことを確認済み。
10. PAXGの戻りと急落後の反発XRPを監査する（古い値、未来の情報）。
11. 済（2026-12-02）: `1306.T` の分割による値の誤りを直しました。Yahooの取り込み（`sources/yahoo.py`、`sources/yahoo_daily.py`）で `events.splits` を取り、分割の前の未調整の足を分割の比で割ってそろえます（[株式とETF](../features/equities.md#取得元-yahoo-finance-の公開チャートapi)）。保存済みの日足は `backfill-yahoo --interval 1d` の取り直しで直ります。
12. 済（2026-12-02）: `engine/features.py` の五十日を、共有の `flows.calendar.gotobi_mask`（祝日と年末年始を除いた営業日、休みは直前の営業日へ繰り上げ）にそろえ、`predict/features.py` と `strategies/signals.py` の二重の実装もこれに替えました。
13. 済（2026-12-02）: `tests/predict` の共有の補助（`light_models`、`Trained`）を `tests/predict/predict_helpers.py` へ移し、`conftest.py` を fixture だけにしました（`from conftest import` をやめ、指定の順による読み込みの失敗をなくしました）。
