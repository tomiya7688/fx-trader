# 常駐する処理の操作（GUIとシェル）

## 要約

- 目的: 価格・板・先行遅行の記録と仮想取引を、画面とシェルの同じ操作で、確認・起動・停止・再起動・見張りできるようにする。
- 状態: 実装済み（`fx_trader services`、状態の画面のパネル）。注文は送らない。最終確認日: 2026-12-02
- 親ページ: [設計書の目次](../README.md)
- 関連: [データの収集](data-collection.md)、[状態の画面](status-screen.md)

## 構成

- 一覧: `config/services.toml`（名前・表示名・`python -m fx_trader` の引数・保存の新しさを見る行）。新しい常駐処理は、ここに足すだけで両方に出る。
- 中身: `src/fx_trader/services/`。`control.py`（プロセスの検出・状態・起動・終了・見張り）、`runner.py`（シェルとGUIの入口）、`gui.py`（パネル）。
- 状態: 稼働（プロセスがあり、保存が新しい）、停止（プロセスが無い）、固まり（プロセスはあるが保存が止まっている）。

## 操作

```powershell
python -m fx_trader services status            # 一覧。停止・固まりがあれば終了コード1
python -m fx_trader services restart leadlag   # 名前を省くと全部
python -m fx_trader services watch --loop 60   # 60秒ごとに、停止・固まりを直す
```

- 画面: `python -m fx_trader status` の窓の「常駐する処理」。行を選んで、起動・停止・再起動。「止まった物を直す」は全部が対象。読み込みは別スレッドで、15秒ごとに更新する。
- 起動は、親のない別プロセスで行い、画面を閉じても止まらない。ログは `data/logs/<名前>.log`、`.err.log`。

## 判断

- `record` が `record-book` に誤って一致しないよう、コマンドの直後が空白か行末の行だけを数える。起動の外側と内側の2つは、1つのサービスとして数える。
- 固まりは、プロセスを `taskkill /T /F` で終了してから起動する。他のサービスには触れない。

## 未決

- 見張りは、`scripts/register-autostart.ps1` が `fx_trader-watch`（60秒ごと）としてサインイン時に登録する。登録はユーザーが実行する（タスクの登録はシステム設定の変更）。
- 仮想取引（`paper`）は保存の新しさを見ていない。
