# 検証記録: 流れの1日の損益の上限

## 要約

- 結論: 流れの読み込みに上限30,000bpの検査を入れました。足す前の行と、足した後の日の両方を調べます。保存済みの4,539本は全部通り、過去の分割の欠陥の大きさは止まります。
- 実施日: 2026-12-08
- 状態: 完了
- 最終確認日: 2026-12-08
- 対象の設計書: [流れの台帳](../features/stream-admissibility.md#読み込みの検査)
- 関連する検証: [分割の修正](20261204-split-repair.md)

## 目的と仮説

- 確かめたいこと: 本物の急変を残し、壊れた値を止める上限があるかを調べます。
- 仮説: 実在の最大と過去の欠陥の間に空きがあれば、その中に上限を置けます。空きがなければ、大きさの検査は入れません。
- 合否の基準（上限の値は、分布を測った後に選びました。事前の固定ではありません）: 保存済みの全部の流れが通り、分割の欠陥の+950%（95,000bp）が止まることです。

## データ

| 項目 | 内容 |
| --- | --- |
| 取得元 | 保存済みの `results/streams` |
| 期間 | 各流れの全期間 |
| 件数（日・取引・流れ） | 4,539本、損益が0でない流れ×日は2,078,040 |
| 版（ファイルのハッシュ、結果ファイルの場所） | このコミットの `results/streams` |
| 除外したもの | 流れの形でない `integration_daily.csv` |

## 方法

- 実行したコマンド:
  - 統合の読み込みと順位の読み込みで、全部のファイルを読みました。
- 設定・条件（遅れ、費用、保有、局面など）: 1本の流れの1日の損益の絶対値です。費用の後の値を、そのまま使います。
- 試した数（建て方・設定の数。補正に使う）: 上限の値は1つだけを選びました。成績の比較はしていません。
- 未来を使っていないことの確認: 読み込みの時の1行ごとの検査で、他の日の値を使いません。

## 結果

| 量 | 値 |
| --- | --- |
| 1日の損益の絶対値の中央値 | 71bp |
| 99.9%点 | 2,593bp |
| 最大（`survey_all` の流れ、2023-07-13のXRP） | 19,477bp |
| 10,000bpを超える流れ | 7本 |
| 30,000bpを超える流れ | 0本 |
| 過去の分割の欠陥（直す前） | +95,000bpと+980,000bp |

## 分析（偶然か本物か）

- 仕組み（なぜ効くと考えるか）: 倍率を掛けても、本物の1日の値動きは元の建玉の3倍に届いていません。単位の取り違えと分割の戻りは、桁が違います。
- 帰無分布（順列・向きの反転）での位置: 検定ではないので、帰無との比較はありません。
- 反対の見方と、それへの答え: より低い上限なら多くの欠陥を止めますが、実在の急変も止めます。

## 解釈

- 解釈と、その根拠: 30,000bpは、壊れた値を止める最後の柵です。根拠は、実在の最大と欠陥の最小の空きです。
- 確かさ（強い・弱い・未確認）: 過去の記録に対しては強いです。将来の急変がこれを超える場合は、読み込みが止まって気付けます。

## 限界

- 分割の日の-90%のような、上限より小さい欠陥は止まりません。ETFの流れは、別に1日3,000bpの検査があります。
- `engine/catalog.py` と研究の道具の独自の読み込みには、この検査がありません。

## 設計への反映

- [流れの台帳](../features/stream-admissibility.md#読み込みの検査)

## 再現手順

- 検査の動きは `.venv/Scripts/python.exe -m pytest tests/integration/test_stream_data.py` で確かめます。
- 結果の表の値は、リポジトリの直下で次を実行します。

```python
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from fx_trader.integration.streams import load_streams

streams = [
    s
    for f in sorted(Path("results/streams").glob("*.csv*"))
    if f.name != "integration_daily.csv"
    for s in load_streams(f)
]
value = np.abs(np.concatenate([s.pnl_bp for s in streams]))
value = value[value > 0]
print(len(streams), len(value), np.quantile(value, [0.5, 0.999]))
for limit in (10_000, 30_000):
    print(limit, sum(bool((np.abs(s.pnl_bp) > limit).any()) for s in streams))
top = max(streams, key=lambda s: np.abs(s.pnl_bp).max())
i = int(np.argmax(np.abs(top.pnl_bp)))
print(top.name, date(1970, 1, 1) + timedelta(int(top.days[i])), top.pnl_bp[i])
```
