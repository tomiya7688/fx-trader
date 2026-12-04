# 検証記録: DSRの呼び出し元の監査

## 要約

- 結論1: DSR(試した数を割り引いたシャープ)の式は正しく、呼び出し元の数え方に問題がありました。3つのスクリプトを直しました。
- 結論2: 保存済みの結果から逆算すると、先行遅行の規則4(狭い6銘柄)がDSR 0.95を保てるのは、試行が約65本までです。格子の216本だけで超えています。
- 結論3: 流れの束(`combine_all.py`)のDSRは、何を試行と数えるかで0にも0.99超にもなり、合否の根拠になりません。束の否定の根拠は、日をずらした対照です([R23](../reports/r23-bundle-assumption-dependence.md))。
- 実施日: 2026-12-04
- 最終確認日: 2026-12-04
- 状態: 一部完了(3本は修正、他の呼び出し元は未確認)
- 対象の設計書: [統計・数値分析の手法](../features/statistical-methods.md)、[多数の手法の束ね直し](../features/multi-method-portfolio.md)、[取引所をまたぐ先行遅行](../features/cross-venue-lag.md)
- 関連する検証: [主要な結論の統計監査](20261204-statistics-audit.md)

投資の助言ではありません。過去のデータの計算です。

## 目的と仮説

- 確かめたいこと: DSRの呼び出し元は、試した数とシャープの単位を正しく渡しているか。
- 仮説: 試した数が今の格子だけ、または単位が混ざる呼び出しがあり、DSRが甘く出ている。
- 見る前に固定した合否の基準: ありません。監査は探索です。

## データ

| 項目 | 内容 |
| --- | --- |
| 流れの束 | `results/streams` の日損益。直す前の読み込みで4,497本、実際には取れない仮定の流れを外して4,031本 |
| 保存済みの検定 | `results/flows/xlag*overfit*.json` |
| 結果ファイル | `results/analysis/audit/combine_all_dsr.json`、`dsr_breakeven.json`、`combine_earnings.json` |

## 方法

- 定義(`analysis/inference_overfit.py`の`dsr`、`psr`、`expected_max_sharpe`)を原文で読みました。尖度は正規で3の値で渡す約束です。
- `combine_all.py`、`xlag_ev_overfit_run.py`、`xlag_rule2_overfit.py`、`slow_frozen_stats.py` を原文で読みました。
- 試験を先に書き、直しました(`tests/analysis/test_dsr_breakeven.py`)。
- 試した数が確定できないので、DSRが0.95を保つ最大の試行数を出す部品 `dsr_breakeven_trials` を足しました。
- 取引の表がない結果は、保存したPSRと必要日数から、シャープの推定のばらつきを逆算しました(`scripts/research/dsr_breakeven_run.py`)。

```powershell
.venv/Scripts/python.exe scripts/research/combine_all.py --json results/analysis/audit/combine_all_dsr.json
```

```powershell
.venv/Scripts/python.exe scripts/research/dsr_breakeven_run.py
```

`combine_all_dsr.json` の `old_spread_of_sharpe`、`dsr_old_spread`、`form_family_sensitivity` は、この監査の一時的な比較で足した値です。上の命令だけでは作られません。

## 見つけた問題と直し

| 呼び出し元 | 問題 | 直し |
| --- | --- | --- |
| `combine_all.py` | 束のシャープは建てた日で数え、試行間の分散は建てない日の0も含めて数えていました | 流れのシャープも建てた日だけで数えます |
| `combine_all.py` | 統合の道具が外している「取れない仮定の流れ」を材料にしていました | 同じ一覧(`integration_scale_run.py`の`_EXCLUDE`)で外します |
| `combine_all.py` | 後から増えた横長の表 `integration_daily.csv` で、読み込みが失敗していました | 材料から除きます |
| `xlag_ev_overfit_run.py` | 試した数の既定が90の固定値で、表示は「DSR(51)」の固定の文字でした | `--honest-trials` を必須にし、表示は実際の版の数にします |
| `slow_frozen_stats.py` | 尖度を不偏標準偏差で標準化し、((n-1)/n)の2乗だけ小さく出していました(6日で0.69倍、20日で0.90倍、49日で0.96倍) | 共通の `moments` と `sharpe_ratio` を使います |
| `xlag_rule2_overfit.py` | 試した数が格子の216本だけで、逆算に必要な値を保存していませんでした | 分散、歪度、尖度、0.95を保つ試行数を保存します |

## 結果

### DSRが0.95を保てる試行数(逆算)

| 対象 | 日のシャープ | DSR(格子の本数) | 0.95を保てる試行数 |
| --- | --- | --- | --- |
| 規則4・保有180秒、狭い6銘柄 | 0.345 | 0.74(216) | 約65 |
| 提案3q(較正した基準) | 0.132 | 0.22(51) | 約2 |
| 版の比較1回目の最良(ヒストグラムGBDT) | 0.229 | 0.55(75) | 約8 |
| 版の比較3回目の最良(中央値の目的) | 0.290 | 0.92(63) | 約45 |
| 版の比較4回目の最良(分位0.4) | 0.218 | 0.62(67) | 約10 |

- 逆算の値は、保存したPSRまたは必要日数から戻した近似です。規則4の行はPSRが1にきわめて近く(残りの裾が約3×10の-14乗)、精度が限られます。
- 全銘柄の格子の結果と、各格子の「最良」の一部は、保存したPSRが1のため逆算できません。
- どの対象も、格子の本数より少ない試行数でしか0.95を保てません。

### 流れの束: 直しの効果(同じ今の材料4,031本)

| 形 | 試行間の分散(旧→新) | DSR(旧→新) | 0.95を保てる試行数(旧→新) |
| --- | --- | --- | --- |
| A | 0.0079→0.114 | 0→0 | 4→1 |
| B | 同上 | 0→0 | 1→1 |
| C | 同上 | 0→0 | 3→1 |
| D | 同上 | 0→0 | 0→0 |

単位をそろえると、試行間の分散は約15倍になりました。DSRは前も後も0です。

### 流れの束: 何を試行と数えるか(結果を見た後の確認)

| 形 | 日のシャープ | 流れ1本ずつを試行にしたDSR | 形A〜Dの4本の分散で5形を試行にしたDSR |
| --- | --- | --- | --- |
| A | 0.132 | 0 | 0.9997 |
| B | 0.086 | 0 | 0.86 |
| C | 0.112 | 0 | 0.996 |
| D | 0.022 | 0 | 0.03 |

## 分析(偶然か本物か)

- 今のスクリプトは、束のシャープを、流れ1本ずつの最大の期待値と比べます。試行の家族が違います。性質の大きく違う流れ(費用で大きく負ける流れなど)が分散を広げ、厳しい側に振れます。試行の本数(4,031)と、分散を数えた本数(3,242)も違います。
- 形を試行にすると、似た4形の分散が小さく、甘い側に振れます。
- どちらも、流れの一覧を全期間を見て作ったことを数えていません。
- したがって、このDSRで束の合否は言いません。方法は、結果を見た後なので変えていません。

## 解釈

- DSRは「試行の家族」を決めないと値が定まりません。今後は、分岐点の試行数と、帰無の対照を併記するのがよいと考えます。確かさは中程度です。

## 限界

- `xlag_rule2_overfit.py` と `slow_frozen_stats.py` は直しましたが、取引の表と中間ファイルが見つからず、測り直していません。
- 次の呼び出し元は、今回は原文を確認していません: `r18_concentration.py`、`llref_f2.py`、`xlag_multi_run.py`、`integration_scale_run.py`、`p7_selection_run.py`、`newc_report.py`、`mm_report.py`、`stat_apply_trials.py`、`flow_xlag_latency_run.py`、`forced_flows_run.py`、`slow_multitest.py`。
- 試した数の全体の台帳は作っていません。日数と単位の違う家族の本数を足しても、正しいDSRになりません。
- 試験は分析と統合の範囲です。全テストは実行していません。

## 設計への反映

- [統計・数値分析の手法](../features/statistical-methods.md)に、DSRを使う時の3点を足しました。
- [多数の手法の束ね直し](../features/multi-method-portfolio.md)の結果を、今の値へ書き換えました。
