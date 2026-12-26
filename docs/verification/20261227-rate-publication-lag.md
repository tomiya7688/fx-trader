# 月次の金利の公表の遅れ（先読み）の訂正

- 目的: 月次の金利を公表の前に判断へ使っていないかを確かめ、直した影響を測ります。
- 状態: ペソ円キャリーは測り直しました。FX6（順位の先読みも直しました）と南アフリカランドは、公表の遅れを入れた再測定が未実施です。
- 最終確認日: 2026-12-27
- 関連: [スワップとキャリー](../features/fx-swaps.md)、[通貨の要因](../features/fx-factors.md)

## 結論

- `monthly_usable` は、月の値を翌月1日から使っていました。月の平均は公表の前なので、判断には先読みです。
- 採用候補のペソ円の「見送りなし」「見送りあり（v1）」は、遅れ0〜3か月で数字が完全に同じです。下流の `daily.csv` の `MXN:filtered` を使う研究は影響を受けません。
- 理由は、金利差の最小が3.09%で、見送りの線の3%を一度も下回らないためです。
- 不採用だった「利下げの見送り」の2本は数字が変わります。補正の値2.77に届かないので、判断は同じです。

## 使う系列と遅れ

対象はOECDの3か月の金利（FRED）です。通貨の組は `IR3TIB01{JPM,EZM,GBM,AUM,CAM,CHM,NZM,SEM,NOM,USM}156N` です。新興国のキャリーは `IR3TIB01{MXM,ZAM,JPM}156N` です。

系列ごとの公表の日は**未確認**です。ALFREDの版の取得は、この環境の外部送信の検査に拒否されました。FREDのCSVの取得は時間切れでした。

遅れは、リポジトリの観測「1〜3か月遅れて公表」の上限の3か月を全系列の既定にしました（`config/fred_publication_lag.toml`）。月 m の値は、月 m+4 の1日から判断に使います。

## 直し方

- 判断（要因の順位、見送り）には、遅らせた金利を使います。
- 受け取る持ち越し（損益の積み上げ）には、遅れを掛けません。業者のスワップは公表と関係なく付くためです。
- 前向きの記録（`carry_forward`）は、DBにある公表済みの値だけを読むので変えていません。
- 順位づけのモメンタムは、公表の前の金利で超過収益を作っていたため、`known_rate` で作るように直しました（2026-12-27）。損益は従来どおり実際の金利で当てます。
- 負の公表の遅れ（`monthly_usable` と設定の `publication_lags`）は `ValueError` で拒否します。
- 版の改定による先読みは、この直しでは消えません。

## 測り方

- 期間: 2007-01-02〜2026-08-28。2026-08-29以降は読みません。
- `scripts/research/publication_lag_mxn.py` は、保存済みの `daily.csv` の `MXN:always` から日の損益を戻します。金利とVIXは手元のDBです。
- 遅れ0の5本は、固定の基準 `results/fx_em_carry/publication_lag_mxn_baseline.json`（2026-12-27に `summary_v2.json` から固定）と年の収益が一致しました（許容差1e-5）。`summary_v2.json` は測り直しで上書きされるため、照合には使いません。
- 結果: `results/fx_em_carry/publication_lag_mxn.json`

## 前後の数字

年の収益は固定の建玉の年率です。往復4bpの費用を引いています。t値は確認+直近（2019〜2026年8月）です。

| 流れ | 遅れ | 保有 | 発見 2007〜2018 | 確認 2019〜2022 | 直近 2023〜 | t値 |
| --- | --- | --- | --- | --- | --- | --- |
| 見送りなし | 0と3 | 100.0% | -0.21% | +11.34% | +18.25% | 2.81 |
| 見送りあり（v1） | 0と3 | 79.7% | +3.66% | +12.17% | +17.47% | 3.03 |
| vol | 0と3 | 69.7% | +2.50% | +6.14% | +15.86% | 2.18 |
| cut | 0（前） | 65.9% | +2.88% | +9.17% | +20.96% | 2.42 |
| cut | 3（後） | 67.3% | +3.77% | +11.01% | +16.45% | 2.27 |
| vol+cut | 0（前） | 56.2% | +1.47% | +3.96% | +19.12% | 1.68 |
| vol+cut | 3（後） | 57.4% | +2.38% | +2.95% | +13.29% | 1.20 |

遅れ1と2か月の数字はJSONにあります。

## 残り

- 公表の遅れを入れた再測定は未実施です。FREDのCSVの取得（`https://fred.stlouisfed.org/graph/fredgraph.csv?id=<系列ID>`）が、2026-12-27に信頼リスト外のため拒否されました。`fred.stlouisfed.org` を信頼リストに入れる許可が出るまで、保存済みの結果（`results/fx_factors/`、`results/fx_em_carry/summary*.json`）は直す前の値のままです。
- 取り直す時は、系列を `data/fred_csv/<系列ID>.csv` に保存します（`data/` は Git の対象外）。2026-08-29以降の行は分析に使いません。
- 再現手順（`--fred-dir` は `<系列ID>.csv` のフォルダ）:

```powershell
python scripts/research/fx_factors_run.py --fred-dir data/fred_csv
python scripts/research/fx_em_carry_run.py --fred-dir data/fred_csv --aux-db data/yahoo_aux.sqlite3
python scripts/research/fx_em_carry_run.py --fred-dir data/fred_csv --aux-db data/yahoo_aux.sqlite3 --v2 config/fx_em_carry_v2.toml --suffix _v2
python scripts/research/publication_lag_mxn.py --db data/external.sqlite3 --aux-db data/yahoo_aux.sqlite3
```
