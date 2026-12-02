# R8 手数料の誤りの訂正

## 要約

- 目的: 費用の表が5銘柄に決め打ちで、他の銘柄の手数料が0として扱われていた欠陥（D1・D4）の訂正を記録する。
- 状態: 修正済み（2026-12-02）。最終確認日: 2026-12-02
- 関連: [統合の再設計](../features/integration-redesign.md)、Issue #7

## 経緯

GMOの公開API（`/public/v1/symbols`）で確認すると、手数料0はBTC・ETH・BCH・LTC・XRPだけで、他の9銘柄は片道3bp（往復6bp）だった。以前の測定は「手数料0」を全銘柄に当てており、費用が甘く出ていた。

## 修正

`config/gmo_symbols.toml` に14銘柄の手数料と最小数量を置き、費用の層が読む。銘柄の判定も14銘柄に広げた（テストあり）。

## 残る問題点

- スプレッドと最小注文の円換算は5銘柄だけ実測。他の9銘柄は未測定。
- FX21組の費用は未整備。

## 改善案がほしい点

- 14銘柄のスプレッドの測定方法（板の記録からの集計）。
- FXの費用表。

## 再現

`tests/integration/test_expected_profit.py::test_gmo_fee_table_covers_all_14_leverage_symbols`。
