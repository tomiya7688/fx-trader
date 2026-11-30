# 外部市場の特徴の実装計画

> **実装担当向け:** `superpowers:subagent-driven-development` で、作業を順に実装します。各作業はテストを先に書きます。

## 要約

- 目的: 外部市場の日足から特徴の群 `macro` を作り、値動き以外の材料を予測に足します。
- 状態: 実施中（実装と実データの取得の確認まで。効果の測定と実データの取り込みは残し）
- 最終確認日: 2026-11-30
- 設計: [外部市場の特徴（macro）](../features/macro-features.md)

**構成:** 新しい部品 `macro.py`（系列の設定と確定時刻）と `predict/macro.py`（日足の系列、読み込み、列の計算）を足します。`features.py` の `build_features` が日足を受け取ります。`evaluate`、`registry`、`orchestrate`、`runtime` が同じ `load_macro` で読みます。

**使う技術:** Python 3.14、numpy、pytest、ruff。部品は追加しません。

## 全体の条件

- 時刻はUTCのエポックミリ秒です。予測の時刻 `t` は、使う最後の足の開始の1分後です。
- 予測の時刻 `t` より後に確定する日足は、絶対に使いません。
- 値が作れない行は、今と同じく `nan` を入れて行ごと除きます。推測で埋めません。
- 群なしの列は変えません。特徴の版は4にします。
- テストは `data/` とネットワークを使いません。Yahooの日足の応答の見本を使います。
- `cli.py` と `storage.py` の変更は最小にします。`storage.py` は変えません。
- コメントは日本語のJSON風コメントを宣言の直前に書きます。
- 確認は `ruff format --check .`、`ruff check .`、`pytest -p no:cacheprovider` の3つで、どれも終了コード0にします。
- 注文は送りません。

## 重点的に見る失敗

1. `t` より後に確定する日足が特徴に入ること（作業2）。
2. 学習と予測で、日足の読み込み範囲の違いにより同じ時刻の特徴が変わること（作業3）。
3. 版に保存していない今の設定の系列で、予測の列を作ること（作業3）。
4. 株式の日足の取得範囲（5y）が変わること（作業1）。

## 作業1: 系列の設定と日足の取得

ファイル: `macro.py`、`config.py`、`sources/yahoo.py`、`cli.py`、`config/default.toml`。テスト: `tests/test_macro_config.py`、`tests/test_cli_macro.py`、`tests/fixtures/yahoo/`。

```python
class MacroSpec: symbol, name, zone, close_time, lag_days, features   # frozen
def parse_macro(value: object) -> dict[str, MacroSpec]      # ValueError
def confirm_ms(spec: MacroSpec, start_ms: np.ndarray) -> np.ndarray   # 日足の確定の時刻
def spec_to_dict(spec) -> dict / spec_from_dict(data) -> MacroSpec
def macro_store(path: Path) -> ContextManager[Store | None]
```

- 設定は任意の表 `macro` です（省略は空）。`config/default.toml` に8系列を入れます。
- `fetch_chart` に任意の `range_` を足します。外部市場の系列は `range=20y`（`range=max` は日足の指定でも月足や四半期の足で返るため。実測は下の「実データの確認」）、他は今のとおりです。
- `backfill-yahoo --interval 1d` は、`--symbol` を省略すると株式と `macro` の系列を取ります。外部市場の系列は取引所の確認をしません。

テスト:

- [ ] 設定の読み込み、誤り（知らない `zone`、`close_time`、`features`、名前の重複）。
- [ ] 確定の時刻: 米国の夏時間と冬時間、日本時間、先物の翌日。
- [ ] 日足の取得: `range=20y`、補助の保存先へ保存、株式の日足は `5y` のまま、1分足に外部市場の系列を指定すると断る。

## 作業2: 特徴の群 `macro`

ファイル: `predict/macro.py`、`predict/features.py`。テスト: `tests/predict/test_macro_features.py`。

```python
FEATURE_VERSION = 4
class DailySeries: spec, day, confirmed_ms, close
def load_macro(store, specs, start_ms, end_ms) -> dict[str, DailySeries]
def macro_names(spec) -> tuple[str, ...]
def feature_names(others, groups=(), macro=()) -> tuple[str, ...]
def build_features(series, *, step_min, others, groups=(), rule=..., macro=None) -> Features
```

- 日足は、現地の取引日ごとに1本、確定の時刻の昇順にします。
- 各特徴は日足の列で先に計算し、各 `t` で、確定が `t` 以前の最新の日足の値を取ります。10日より古い確定は `nan` にします。

テスト:

- [ ] 前日比、5日、`d1`、`z20` が手計算と一致する。
- [ ] 未来の漏れ: `t` より後の日足を書き換えても `t` の特徴が変わらない。
- [ ] 確定の時刻ちょうどと1ミリ秒前で、使う日足が切り替わる。
- [ ] 休場の日は直近の値、履歴が足りない行と古すぎる行は除く。
- [ ] 群なしの列は、版2の保存済みの行列と同じ。群 `macro` で系列がなければ失敗。

## 作業3: 各経路の接続

ファイル: `predict/evaluate.py`、`predict/registry.py`、`predict/orchestrate.py`、`runtime/sources.py`、`runtime/app.py`、`cli.py`。テスト: `tests/predict/test_macro_pipeline.py`。

- `train` は設定の系列を読み、版の情報の `macro` に系列を保存します。試行の記録に日数を残します。
- `predict_latest`、`final_check`、`indicator_rows` は、版の `macro` から同じ系列を `load_macro` で読みます。読み込み先は引数 `macro_store` で受け、渡さなければ価格の保存先です。
- 互換の検査は、版の `macro` から列の名前を作って比べます。
- コマンド `train`、`final-check`、`predict`、`orchestrate`、`run-virtual` は、補助の保存先を渡します。ファイルがなければ渡しません。
- `compare` は、保存した合図だけを使うので変えません。

テスト:

- [ ] 学習で `macro` の版を作り、予測が学習と同じ列で出る（合成の価格と日足）。
- [ ] 日足を書き換えても、確定が予測より後の部分は予測が変わらない。
- [ ] 版の系列の日足がなければ、予測は失敗する。
- [ ] 最終確認と合算の指標の予想役が、同じ列を作る。

## 実データの確認

実装の後に、日足の取得を1回行い（一時のDB）、取得できた系列と日数を下に書きます。実データ（`data/`）は書き換えません。実データの取り込みは利用者が行います。

2026-11-30に、`backfill-yahoo --interval 1d` を8系列で1回実行しました（一時の保存先。`data/` は触っていません）。取得は全系列で成功し、保存した本数は次のとおりです。

| シンボル | 保存した日数 | 期間（取引日） | 飛ばした足 |
| --- | --- | --- | --- |
| `^GSPC` | 5031 | 2006-11-28から2026-11-27 | 0 |
| `^IXIC` | 5031 | 2006-11-28から2026-11-27 | 0 |
| `^N225` | 4886 | 2006-11-30から2026-11-27 | 0 |
| `^VIX` | 5035 | 2006-11-27から2026-11-27 | 0 |
| `^TNX` | 5030 | 2006-11-27から2026-11-27 | 0 |
| `DX-Y.NYB` | 5032 | 2006-11-29から2026-11-27 | 1 |
| `GC=F` | 4874 | 2006-11-29から2026-11-27 | 158 |
| `CL=F` | 5029 | 2006-11-29から2026-11-27 | 3 |

実データで分かったことと、それに合わせた変更は次のとおりです。

- `range=max` は、日足の指定でも四半期や月の足で返りました（`dataGranularity` が `3mo`、`1mo`）。このため、日足のまま返る最長の `range=20y` にしました。
- 先物（`DX-Y.NYB`、`GC=F`、`CL=F`）の日足の末尾は、取引中の現在の足で、時刻が分の境界にありません（秒が付く）。今までの取得は応答全体を失敗にしたため、日足に限り、その足を飛ばして数えるようにしました。足が終わるまで保存しない規則と同じです。
- `GC=F` の飛ばした158本は、2006年から2007年ごろの古い足で、高値と安値が始値と終値に合わない矛盾した足です（既存の「矛盾する足は飛ばして数える」の扱い）。その日は日足がないので、前の確定済みの値を使い続けます。
- 保存した日足から `load_macro` と特徴の列を作り、全系列で有限の値が出ることを確かめました。最新の確定は、米国の指数が2026-11-27の21:00 UTC、先物が翌日の05:00 UTC、日経平均が06:30 UTCでした。

## 残す範囲

- 効果の測定（`macro` を足した版と足さない版の `compare`）。
- 実データの取り込みと、定期的な更新の運用。
- 日中足の外部市場、経済指標の発表時刻。
