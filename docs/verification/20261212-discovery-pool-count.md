# 発見期間で正の候補の数（4つの目録）

## 要約

- **目的**: 組み合わせの相手を探す前に、発見期間で t>2 の候補が、偶然の期待数より多いかを数えます。
- **状態**: 測定済み（計算のみ。注文と売買はしていません）。
- **結論**: t>2 の候補は全体で14件です。ランダムなら片側で約26件（1,146 × 2.3%）出るので、多いとは言えません。組み合わせの相手として確かめる根拠はまだありません。
- **最終確認日**: 2026-12-12
- **関連**: [組み合わせの記録](../features/method-combinations.md)、[C3×C4の相性](20261212-pair-compat-c3-c4.md)、[C3×C4の保留判定](20261212-pair-holdout-c3-c4.md)

## 何を

- 入力: `results/catalog/catalog_run_{equity,fx,crypto}_h.json` と `catalog_macro.json` の `disc.t`（発見期間の検定値）。
- 数えるもの: `disc` があり `t` が数値の行。`t > 2` の行数。
- 結果を見る前に決めた基準: 片側 t>2（約2.3%）。

## 数

| 目録 | 行数（disc あり） | t>2 | 最大の t と行 |
| --- | --- | --- | --- |
| 株式（equity_h） | 165 | 1 | 2.42（P_bigbody_fade、保有5日、139日） |
| 為替（fx_h） | 276 | 3 | 2.21（B_donchian_100、保有1日、358日） |
| 暗号資産（crypto_h） | 273 | 3 | 2.83（P_bigbody_fade、保有20日、180日） |
| マクロ（macro） | 432 | 7 | 2.58（CL=F_rev5、保有5日、806日） |
| 合計 | 1,146 | 14 | — |

ランダムの期待数は、行を独立と仮定した片側 t>2 の約2.3%で、1,146 × 0.023 ≈ 26件です。実際の14件は期待を下回ります。

## 読み方と限界

- 行は独立ではありません。同じ手法の保有日数違いや、同じ系列の重なりがあります。期待数は目安です。
- マクロの `CL=F_rev5` は806日と407日の2行で、同じ系統の重複です。重複を除くと t>2 は6件です。
- 行の数は多重検定の補正をしていません。ここでは「多いか」の確認だけで、採用の根拠にしません。
- 保有期間ごとの検定値は、目録の作り方（発見期間、費用、保有の長さ）に依存します。

## 判断

- 4つの目録のどれも、発見期間の正の候補が偶然より多くありません。
- そのため、組み合わせの相手を探して保留で判定する作業は、今は根拠がありません。
- 次に確かめるなら、保留に使わない未使用の期間ではなく、発見期間の候補を同じ費用と同じ物差しで測り直す作業です。その前に、重複を除いた候補の数を確定します。

## 再現

```powershell
python -c "import json; [print(p, sum(1 for x in json.load(open(p,encoding='utf-8'))['cells'] if isinstance(x,dict) and x.get('disc') and x['disc'].get('t') is not None and x['disc']['t']>2)) for p in ['E:/projects/fx_trader/results/catalog/catalog_run_equity_h.json','E:/projects/fx_trader/results/catalog/catalog_run_fx_h.json','E:/projects/fx_trader/results/catalog/catalog_run_crypto_h.json']]"
```

マクロは `catalog_macro.json` の `cells` に同じ形式で入っています。数はこの記録の表と一致します。
