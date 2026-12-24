# 検証記録: 日の局面の欠けの閾値を、判断する日までの日だけで決める（既定の変更）

## 要約

- 目的: `daily_features` の欠けの閾値が全期間の中央値で決まり、将来の日の欠けで過去の日の判定が変わる経路を塞ぐ。
- 結果: 既定の動作を因果版（判断する日までの日の中央値）にし、引数 `causal_min_count` を消した。呼出元は全部、因果版の結果を使う。
- 検証の方法: 合成データで「将来の日を欠けさせても、過去の日の判定が変わらない」テストを先に書き、変更前に失敗することを確かめた。変更後に通ることを確かめた。
- 実データ: 局面別の配分の2記録（[記録](20261205-regime-allocation.md)、[前向き](20261205-regime-forwardable.md)）は、旧版と同じ値です。配分が使うBTCの局面の列は、使う区間で旧版と完全に同じです。点の値も500回の帰無の確率も変わりません。
- 未確認: 同じ部品を使うほかの呼出元（下の表）の保存結果は、測り直していません。

## 目次

- 変更の対象と理由
- テストの設計
- 呼出元の洗い出し
- 影響を受ける保存結果
- 局面別の配分で値が変わらない理由
- 残っている未確認事項

## 変更の対象と理由

- 対象: `src/fx_trader/integration/regime.py` の `daily_features`。
- 理由: 旧版は、欠けの閾値を「全期間の日の件数の中央値の半分」で決めていた。将来の日が薄いと中央値が下がり、過去の日の実現変動が NaN から有効な値へ変わり得た。PR129 で `causal_min_count` を足したのは `regime_gate` だけだった。
- 変更: 閾値を「判断する日までの日の件数の中央値の半分」にした。引数は消し、既定の動作を因果版にした。`regime_gate.build_regime` の呼出しは引数なしに直した（動作は変わらない。元から因果版だった）。

## テストの設計

- 場所: `tests/integration/test_regime_causal.py`。
- 系列: 30日分の5分足の終値（乱数の歩み、seed 1）。Aは欠けなし（日5だけ100本）。Bは、15日目以降を10本だけに減らした（将来の日の欠け）。
- 比べるもの: 0〜14日目の実現変動（`daily_features`）、場面（`rough_context`）、荒さの対象（`rough_target`）。
- 変更前の結果: 2件とも失敗した（日5の実現変動が、A では NaN、B では有効な値になった）。
- 変更後の結果: 2件とも通る（下の「確認コマンド」を参照）。

## 呼出元の洗い出し

`rg` で `daily_features` `rough_context` `rough_target` `causal_min_count` を全域（src、scripts、tests、config）から洗った。

| 呼出元 | 種別 | 変更後の扱い |
| --- | --- | --- |
| `integration/market_context.py` `rough_context` | 本体（市場の場面） | 既定の因果版を使う。署名は変えない |
| `macro_context/targets.py` `rough_target` | 本体（対象の荒さ） | 既定の因果版を使う。署名は変えない |
| `predict/regime_gate.py` `build_regime` | 本体（局面の門） | 引数を消した。元から因果版 |
| `scripts/research/integrate_methods.py` | 研究スクリプト（daily_features 直接） | 既定の因果版を使う |
| `scripts/research/*`（regime_scan、regime_rules、regime_alloc_run、dayprob_eval、integrate_regime、macro_integrate、macro_analyze、macro_breadth、groups_integrate、regime_* 他） | 研究スクリプト（rough_context / rough_target 経由） | 同上 |
| `scripts/research/xlag_ev_run.py`、`flow_xlag_regime_run.py`、`newc_xl_residual_run.py` | 別の `daily_features`（独自定義） | 変更なし |
| `src/fx_trader/integration/regime_*.py` | 局面の配分・研究の部品。`daily_features` は直接呼ばず、`rough_context` 等の結果を使う | 変更なし（上流の結果だけが変わる） |

## 影響を受ける保存結果

変更で値が変わり得るのは、欠けの閾値が旧版と因果版で違う日（実際の日の件数が中央値付近の日）を含む計算である。

| 記録・結果 | 依存する経路 | 状態 |
| --- | --- | --- |
| `docs/verification/20261205-regime-allocation.md` | `regime_alloc_run.py` → `rough_context`（BTC） | 値は変わらない（列が同じ。下の節） |
| `docs/verification/20261205-regime-forwardable.md` | `regime_forward_run.py` → `rough_context`（BTC） | 値は変わらない（列が同じ。下の節） |
| `docs/verification/20261224-regime-gate.md` | `regime_gate.build_regime`（元から因果版） | 値は変わらない。閾値の説明を実装に合わせた |
| `results/integration/sized/regime_forwardable.json` | 上の forwardable の結果 | 値は変わらない（列が同じ） |
| `results/regime_gate/v1.json` | `regime_gate`（元から因果版） | 値は変わらない |
| 上の呼出元の表のうち、ほかの研究スクリプトの保存結果（`rough_context` / `rough_target` 経由） | BTC以外の系列も使う | 旧値は先読みを含む可能性がある（測り直していない） |

## 局面別の配分で値が変わらない理由

配分の測定で `daily_features` を通るのは、L1（荒さ）と L2（6場面）のBTC（`gmo_crypto/BTC/trade`）だけです。L3 はドル円の日の高安幅、L4 は20日の騰落、L5 は週末で、この部品を使いません。

| 比べたもの（BTC） | 結果 |
| --- | --- |
| 局面が違う日 | 3日。最後の日は2022-03-12 |
| 配分が局面を使う区間 | 2022-04-18〜2026-08-28（1,594日） |
| 区間の中で局面が違う日 | 0日 |
| 区間へそろえた L1・L2 の列 | 旧版と完全に同じ |

- 帰無は、この区間へ切った列を円環でずらします（乱数の種は0）。列と流れの行列が同じなので、500回の帰無の確率は旧値と同じになります。strict は500回を実行して確かめました（`results/integration/causal-remeasure/strict/`、`--nulls 500`）。16版（Fu を除く15版）の円、日シャープの差、帰無の平均、生の確率、調整後の確率、合否が、旧値の `results/integration/sized/regime_alloc_strict.json` と全部一致しました（例: L1-V3 は調整後0.044で合格）。clean の500回は未実行です（50/500で停止。約100分の見込み）。
- 点の値は、この作業の枝のコードで `--nulls 0` を実行し直して確かめました。clean・strict・続く流れの出力は、`results/integration/causal-remeasure/` の保存分と一致しました。
- 旧値の `results/integration/sized/` の JSON は書き換えていません。

系列全体の比較（旧版は `034b343b~1` の `regime.py`、2026-08-28までの1分足を5分足にして比較）は次のとおりです。

- 1分足のある107系列のうち53系列を比べました（残りの54系列は、2026-08-28までの1分足がありません）。比べた日数は計77,958日です。
- 実現変動が違う日は2,728日（30系列）、局面（6場面）が違う日は4,640日（29系列）です。2022-04-18以降に違う日がある系列は25ありますが、配分の測定に入る系列はBTCだけです。
- 系列ごとの内訳: `results/integration/causal-remeasure/label_compare.json`。配分の列の一致: 同じ場所の `allocation_columns.json`。
- 再現: `scripts/research/regime_label_compare.py --db <本体の data/fx_trader.sqlite3>`。

## 確認コマンド

- `.venv/Scripts/python.exe -m pytest tests/integration/test_regime_causal.py -q`
- 関連テスト（regime、market_context、macro、regime_gate）を通す。

## 残っている未確認事項

- `rough_context` / `rough_target` を使うほかの研究スクリプト（`regime_scan`、`regime_rules`、`dayprob_eval`、`integrate_regime`、`integrate_methods`、`macro_integrate`、`macro_analyze`、`macro_breadth`、`groups_integrate` など）の保存結果は、測り直していません。BTC以外の系列では局面の違う日が多く、値が変わる可能性があります。
