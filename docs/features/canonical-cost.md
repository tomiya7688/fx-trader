# 費用の正本

## 要約

- 目的: 研究・仮想取引・配分が、同じ式で往復の費用を引けるようにします。研究ごとの決め打ちをなくします。
- 状態: 部品と静的検査は実装済みです。全候補の再採点は途中です（3規則は済み、先行遅行は未実施。Issue #66）。
- 最終確認日: 2026-12-04
- 親ページ: [円の天井の統合設計](yen-ceiling-architecture.md)
- 関連: [判断記録 ADR-0008](../decisions/0008-canonical-cost-and-risk-budget.md)、[容量と建玉](sizing-and-capacity.md)、[検証記録](../verification/20261204-disc3-canonical-cost.md)

## 範囲

- 対象は GMOコインのレバレッジ暗号資産（取引所の名前は `gmo_leverage`）です。
- FX、現物、他の取引所は対象外です。未知の取引所を渡すとエラーにします。
- 税と、約定しなかった注文の損失は入れていません。

## 費用の式

往復の費用(bp) = 手数料 + 価格差 + 滑り + 持ち越し + 遅れ

| 部分 | 値の出どころ | 測っていない時の扱い |
| --- | --- | --- |
| 手数料 | `config/gmo_symbols.toml` の片道の2倍 | 表の最大を置き、仮定の印を付けます |
| 価格差 | `config/spread_profile_gmo_leverage.toml`。銘柄×日本時間の時の中央値か75%点。往復で1回分 | 銘柄の欠けた時は、その銘柄の最大。未知の銘柄は全体の最大。仮定の印を付けます |
| 滑り | `config/cost_model.toml` の建玉ごとの曲線。建玉の対数で内挿します | 曲線のない銘柄は ADA の曲線。曲線より大きい建玉は最後の傾きで延ばします。仮定の印を付けます |
| 持ち越し | 日本時間6時をまたぐ回数 × 1日0.04%（`fx_trader.predict.adaptive.margin_carry_bp`） | 率は取引所の資料で未確認です。掛かった取引に仮定の印を付けます |
| 遅れ | 呼び出し側が `delay_bp` で渡します | 既定は0です。取引表の入る値が遅れを含む場合は渡しません |

## 使い方

```python
from fx_trader.costs import canonical_net_bp, load_cost_model, roundtrip_cost_bp

cost = roundtrip_cost_bp("BTC", "gmo_leverage", ts_ms, notional=30_000.0, hold_ms=3_600_000)
cost.total_bp, cost.spread_assumed

model = load_cost_model()
table = model.table(symbols, ts_ms, hold_ms, notional)  # 取引ごとの内訳の表
net = canonical_net_bp(net_bp, 2.0, table["total_bp"])  # 表の仮の2bpを足し戻して正本を引く
```

- 建玉（円）は正の値にします。0以下はエラーです。
- 時刻は、日本時間の時を選ぶことと、持ち越しの回数を数えることにだけ使います。後の行の値は、前の行の費用を変えません。
- 滑りの曲線は、建玉が大きいほど下がってはいけません。下がる曲線は読み込みで止めます。

## 決め打ちの検査

- `scripts/ops/check_research_rules.py` の `hardcoded-cost` が、名前に COST・SPREAD・FEE・SLIP を含み `_BP` で終わる大文字の定数へ数値を書くと指摘します。
- `src/fx_trader/costs/` の中は対象外です。理由のある箇所は `# rules:` の印を付けます。
- 検査を入れた時点の29件は `config/research_rules_baseline.txt` に載せました。触る作業ごとに直します。

## 価格差の表の作り直し

記録のあるリポジトリの直下で実行します。

```powershell
python scripts/research/spread_profile_gmo_leverage.py --after 2026-11-28 --before 2026-12-05
```

期間を変えたら、表の値と、この費用を使った報告の数字を測り直します。

## 限界

- 価格差の表は、約1週間（2026-11-28から12-05 UTC）の気配です。これを過去の全期間へ当てると、「今の価格差で取引したら」という値になります。過去の実際の費用ではありません。
- DOT と ATOM の価格差は約1%です。呼値1円に対して価格が約100円台まで下がったためで、価格が高かった過去の期間には重すぎる可能性があります。
- 12-02以降の101件の取引では、入る時と出る時の実際の価格差の平均は4.95bpで、表の中央値は3.56bpでした。74%の取引で実際が上回りました。中央値の版は甘めです。判断には75%点の版を並べます。
- 滑りの曲線は、先行遅行の合図の場面で測ったものです。60分・240分の保有の取引には借りた値です。
- 持ち越しの率は仮の値です。

## テスト

`tests/costs/test_canonical.py` が次を確かめます。手数料の表との一致、日本時間の時の選び方、未知の銘柄と欠けた時の保守側の値、建玉に対する単調さ、持ち越しの回数、表と1件ずつの計算の一致、後の行が前の行を変えないこと、不正な入力の拒否。
