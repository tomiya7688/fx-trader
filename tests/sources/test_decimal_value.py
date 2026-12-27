# {
#   "責務": {"test_decimal_value": "取得元の数値変換が、有限でない値を弾くことを確かめる"},
#   "補足": ["NaNや無限大は、変換の時点でSourceErrorにする(モデル側の検査の前に止める)"]
# }
from decimal import Decimal

import pytest

from fx_trader.sources import NonFiniteValue, SourceError, decimal_value, finite_float


# {
#   "責務": {"test_non_finite_values_are_rejected": "NaNと無限大をNonFiniteValueにする"},
#   "処理": ["非有限の値を変換し、NonFiniteValueになることと、SourceErrorでもあることを確かめる"],
#   "引数": {"value": "非有限の値"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "value",
    ["NaN", "sNaN", "Infinity", "-Infinity", "nan", Decimal("NaN"), Decimal("-Infinity")],
)
def test_non_finite_values_are_rejected(value):
    with pytest.raises(NonFiniteValue):
        decimal_value(value)
    assert issubclass(NonFiniteValue, SourceError)


# {
#   "責務": {"test_finite_values_are_converted": "有限の数値は、従来どおりDecimalにする"},
#   "処理": ["文字列、整数、Decimalを変換し、値を確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_finite_values_are_converted():
    assert decimal_value("1.5") == Decimal("1.5")
    assert decimal_value("-0.25") == Decimal("-0.25")
    assert decimal_value(3) == Decimal(3)
    assert decimal_value(Decimal("2.5")) == Decimal("2.5")


# {
#   "責務": {
#     "test_finite_float_rejects_non_finite": "NaNと無限大をNonFiniteValueにし、有限の値は通す"
#   },
#   "処理": ["非有限の値はNonFiniteValueになることを確かめ、有限の値はfloatになることを確かめる"],
#   "引数": [],
#   "戻り値": []
# }
def test_finite_float_rejects_non_finite():
    for value in ["nan", "inf", "-Infinity", "1e400", float("nan")]:
        with pytest.raises(NonFiniteValue):
            finite_float(value)
    assert finite_float("100.5") == 100.5
    assert finite_float(-0.25) == -0.25
