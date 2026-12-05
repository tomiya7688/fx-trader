# 飛ばされた6件のテストは、条件をそろえると通るか

## 要約

- 目的: 飛ばしの条件を持つテストの実行で飛ばされた6件を、条件をそろえて実行します。
- 結論: 6件とも合格しました。GPUの5件と、非公開の取引表が要る1件です。
- 状態: 完了
- 最終確認日: 2026-12-05
- 親ページ: [検証のポータル](README.md)
- 関連: [開発の手順](../ENGINEERING.md)

## 最初の実行

飛ばしの条件を持つテストファイルを、`check.ps1` と同じGPU無効の設定（`CUDA_VISIBLE_DEVICES=-1`）で実行しました。結果は合格355件、飛ばし6件、実行時間は1,020秒です。

## 飛ばされた理由と、条件をそろえた実行

| テスト | 飛ばしの理由 | そろえた条件 | 結果 |
| --- | --- | --- | --- |
| `tests/gpu/test_cuda.py` の3件 | GPUが見えない | 共通キュー `gpu-training`、`FX_TRADER_TEST_GPU=1` | 合格 |
| `tests/predict/test_analog.py::test_analog_gpu_matches_cpu` | GPUが見えない | 同上 | 合格 |
| `tests/predict/test_sequence.py::test_fp16_matches_fp32_on_gpu` | GPUが見えない | 同上 | 合格 |
| `tests/analysis/test_stream_money_table.py::test_r16_fixed_version_reproduces_13115_yen` | 非公開の取引表がない | 取引表がある作業コピー（手元のmain）で、`FX_DISC3_OOS` に後の期間の表を指定 | 合格 |

GPUの5件は、1回の実行で5件合格（38.9秒）でした。GPUを隠したまま共通キューで実行した最初の回は、5件とも飛ばしになります。テストの設定（`tests/conftest.py`）が、指定がない限りGPUを隠すためです。

## 同じ実行で見つけた不具合

実行の出力に `RuntimeError: Signal source has been deleted` が複数回出ていました。画面の部品が先に破棄されたあと、裏の仕事が結果を送る時の例外です。テストは合格扱いでした。`src/fx_trader/services/gui.py` を直し、`tests/services/test_services_gui.py` に再現の検査を足しました。直したあとの状態と常駐の操作のテストは34件合格で、この例外は出ていません。

## 限界

非公開の取引表がない環境では、最後の1件は飛ばされます。飛ばさない実行の記録は、このページに残します。
