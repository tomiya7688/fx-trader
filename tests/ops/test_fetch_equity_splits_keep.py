"""分割の取得スクリプトが、手で足した「調整の倍率」と根拠を次の取得で消さないことのテスト。

通信はしない。取得結果の辞書を直接作って、保存前の統合だけを確かめる。
"""

# ruff: noqa: E501  (JSON風コメントは日本語の長い文を含むため、行の長さの検査を外す)

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# {
#   "責務": {"_load_fetch": "取得スクリプトを、通信をしない形で読み込む"},
#   "処理": ["scripts/ops/fetch_equity_splits.py をモジュールとして読み込む"],
#   "引数": {},
#   "戻り値": {"module": "取得スクリプトのモジュール"}
# }
def _load_fetch():
    spec = importlib.util.spec_from_file_location(
        "fetch_equity_splits", ROOT / "scripts" / "ops" / "fetch_equity_splits.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# {
#   "責務": {"test_manual_factor_is_kept_on_refetch": "次の取得で、手で足した倍率と根拠が消えないことを確かめる"},
#   "処理": [
#     "倍率と根拠を持つ前回の表と、倍率の無い新しい取得結果を作る",
#     "統合した結果に倍率と根拠が残り、取得した分割は新しい取得結果のままであることを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_manual_factor_is_kept_on_refetch():
    fetch = _load_fetch()
    previous = {
        "1321.T": {
            "market": "jp",
            "splits": [],
            "held_after_end": 1,
            "調整の倍率": 100.0,
            "調整の倍率の根拠": "根拠の文",
        }
    }
    fresh = {"1321.T": {"market": "jp", "splits": [], "held_after_end": 1}}
    merged = fetch._keep_manual_fields(previous, fresh)
    assert merged["1321.T"]["調整の倍率"] == 100.0
    assert merged["1321.T"]["調整の倍率の根拠"] == "根拠の文"
    assert merged["1321.T"]["held_after_end"] == 1


# {
#   "責務": {"test_fresh_splits_win_and_failures_keep_manual": "取得した分割は前回の値で上書きせず、失敗した銘柄にも手の値を残すことを確かめる"},
#   "処理": [
#     "前回の分割と、新しい取得の分割・失敗の銘柄を作る",
#     "分割は新しい取得の値のまま、失敗の銘柄の倍率は残り、前回に無い銘柄は足さないことを確かめる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_fresh_splits_win_and_failures_keep_manual():
    fetch = _load_fetch()
    previous = {
        "6758.T": {
            "market": "jp",
            "splits": [{"date": "2020-01-01", "ratio": 2.0}],
            "held_after_end": 0,
        },
        "1321.T": {"market": "jp", "splits": [], "held_after_end": 1, "調整の倍率": 100.0},
    }
    fresh = {
        "6758.T": {
            "market": "jp",
            "splits": [{"date": "2021-01-01", "ratio": 5.0}],
            "held_after_end": 0,
        },
        "1321.T": {"market": "jp", "error": "HTTPError"},
        "NEW.T": {"market": "jp", "splits": [], "held_after_end": 0},
    }
    merged = fetch._keep_manual_fields(previous, fresh)
    assert merged["6758.T"]["splits"] == [{"date": "2021-01-01", "ratio": 5.0}]
    assert merged["1321.T"]["調整の倍率"] == 100.0
    assert merged["1321.T"]["error"] == "HTTPError"
    assert "調整の倍率" not in merged["NEW.T"]
