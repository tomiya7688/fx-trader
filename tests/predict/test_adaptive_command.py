# {
#   "責務": {"test_adaptive_command": "従来と新しい適応の比較、持ち越し費用、設定、引数を検査する"},
#   "補足": ["data/とネットワークは使いません。合成の行で、乱数の種を固定します"]
# }
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from diagnose_data import FAST, synthetic_frame

from fx_trader.cli import build_parser
from fx_trader.config import ConfigError
from fx_trader.predict.adaptive_command import compare_adaptive, render_compare, with_carry
from fx_trader.predict.config import (
    AdaptiveConfig,
    adaptive_config,
    load_predict_config,
)

REAL = Path(__file__).resolve().parents[2] / "config" / "predict.toml"
CHEAP = ("reversal", "day_trend")
SMALL = AdaptiveConfig(
    hl_days=(30.0, 120.0), z=(0.0, 1.0), n0=(30.0, 100.0), warmup_days=60, select_z=2.0
)
OPTIONS = replace(FAST, adaptive_z=(0.0, 1.0))


# {
#   "責務": {"test_compare_noise": "信号のない2銘柄では、新しい適応は建てず、優位と出さない"}
# }
def test_noise_is_not_traded_and_no_edge():
    frames = {"A": synthetic_frame(seed=1), "B": synthetic_frame(seed=2)}
    result = compare_adaptive(frames, methods=CHEAP, options=OPTIONS, adaptive=SMALL)
    assert result["new"]["abstain_share"] > 0.85
    assert result["new"]["edge"] is False
    assert result["comparison"]["edge"] is False
    # 候補の数が試した数に入る(4候補 + 従来の鍵)
    assert result["trial_count"] >= 4 + len(OPTIONS.adaptive_z)
    text = render_compare(result)
    assert "見送り" in text and "従来" in text and "新しい" in text


# {
#   "責務": {"test_compare_signal": "埋め込んだ反転を、新しい適応が使う。見送りの理由が出る"}
# }
def test_embedded_reversal_is_found():
    frames = {
        "A": synthetic_frame(seed=3, reversal=6.0),
        "B": synthetic_frame(seed=4, reversal=6.0),
    }
    result = compare_adaptive(frames, methods=CHEAP, options=OPTIONS, adaptive=SMALL)
    new = result["new"]
    assert new["trades"] > 200
    assert new["summary"]["net_bp"] > 0
    assert new["share_by_method"]["reversal"] > new["share_by_method"]["day_trend"]
    assert set(new["abstain_by_reason"]) and "by_symbol" in new
    assert len(result["old"]["runs"]) == len(OPTIONS.adaptive_z)


# {
#   "責務": {"test_compare_prior_keys": "記録済みの鍵が試した数に足される"}
# }
def test_prior_keys_raise_the_trial_count():
    frames = {"A": synthetic_frame(seed=5, years=6)}
    base = compare_adaptive(frames, methods=CHEAP, options=OPTIONS, adaptive=SMALL)
    more = compare_adaptive(
        frames, methods=CHEAP, options=OPTIONS, adaptive=SMALL, prior_keys=["x1", "x2", "x3"]
    )
    assert more["trial_count"] == base["trial_count"] + 3
    assert more["z"] > base["z"]


# {
#   "責務": {"test_no_rows": "行がなければ断る"}
# }
def test_empty_frames_are_rejected():
    with pytest.raises(ValueError):
        compare_adaptive({}, methods=CHEAP)


# {
#   "責務": {"test_carry": "持ち越し費用は暗号資産の取引先だけに足し、FXと株式の費用は変えない"}
# }
def test_carry_applies_to_crypto_venues_only():
    frame = synthetic_frame(seed=6, years=2)
    config = AdaptiveConfig()
    same, fx_mean = with_carry(frame, config, "gmo_fx", True)
    assert same is frame and fx_mean == 0.0
    stock, _ = with_carry(frame, config, "yahoo_us", True)
    assert stock is frame
    crypto, mean = with_carry(frame, config, "gmo_crypto", True)
    assert (crypto.cost_bp >= frame.cost_bp).all() and mean > 0
    # 結果の確定が240分後なので、またぐのは日本時間2時から6時の予測の約1/6
    assert 0.2 < mean < 1.2
    off, zero = with_carry(frame, config, "gmo_crypto", False)
    assert off is frame and zero == 0.0
    assert np.isin(crypto.cost_bp - frame.cost_bp, [0.0, 4.0]).all()


# {
#   "責務": {"test_config": "[adaptive]の既定と検査"}
# }
def test_adaptive_config_defaults_and_validation():
    config = load_predict_config(REAL)
    assert config.adaptive == AdaptiveConfig()
    assert (
        config.adaptive.margin_carry_rate == 0.0004 and config.adaptive.margin_carry_hour_jst == 6
    )
    assert adaptive_config({}) == AdaptiveConfig()
    assert adaptive_config({"z": [0.5]}).z == (0.5,)
    for bad in (
        {"nope": 1},
        {"hl_days": []},
        {"n0": [0]},
        {"margin_carry_rate": -0.1},
        {"margin_carry_hour_jst": 24},
        {"margin_carry_venues": "gmo_crypto"},
        {"warmup_days": -1},
    ):
        with pytest.raises(ConfigError):
            adaptive_config(bad)


# {
#   "責務": {"test_parser": "コマンド compare-adaptive の引数"}
# }
def test_parser_has_compare_adaptive_command():
    args = build_parser().parse_args(
        ["compare-adaptive", "--source", "gmo_crypto", "--symbols", "BTC,ETH"]
    )
    assert args.symbols == ["BTC", "ETH"] and args.horizon == 240 and args.no_carry is False
    assert args.record is False and callable(args.run)
