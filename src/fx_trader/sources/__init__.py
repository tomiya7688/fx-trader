# {
#   "責務": {"sources": "取得元ごとの応答を共通のデータ型へ変換する"}
# }
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation

from fx_trader.models import to_ms


# {
#   "責務": {"SourceError": "取得元の応答やファイルが、想定の形と違うことを表す"},
#   "フィールド": {}
# }
class SourceError(Exception):
    pass


# {
#   "責務": {"SourceRejected": "取得元が、要求を失敗の応答で断ったことを表す"},
#   "フィールド": {}
# }
class SourceRejected(SourceError):
    pass


# {
#   "責務": {"SourceMaintenance": "取得元が定期メンテナンス中で、要求に答えられないことを表す"},
#   "フィールド": {},
#   "補足": ["足がないことや要求の拒否とは扱いません。時間がたてば同じ要求が成功します"]
# }
class SourceMaintenance(SourceError):
    pass


# {
#   "責務": {"NonFiniteValue": "NaNや無限大の値を表す。1行だけの欠けとして扱える"},
#   "フィールド": {},
#   "補足": ["形の違い(数値でない文字列やfloat)と区別するため、SourceErrorの子にする"]
# }
class NonFiniteValue(SourceError):
    pass


# {
#   "責務": {"decimal_value": "応答の数値をDecimalにする"},
#   "処理": [
#     "文字列、整数、Decimalだけを受け付けて変換する",
#     "NaNや無限大(文字列のNaNも含む)は数値ではないので、NonFiniteValueで弾く"
#   ],
#   "引数": {"value": "応答の値"},
#   "戻り値": {"number": "有限のDecimalの値"},
#   "エラー": {
#     "NonFiniteValue": "NaNや無限大",
#     "SourceError": "floatや数値でない値"
#   }
# }
def decimal_value(value: object) -> Decimal:
    if isinstance(value, (str, Decimal)) or type(value) is int:
        try:
            number = Decimal(value)
        except InvalidOperation as error:
            raise SourceError(f"数値ではありません: {value!r}") from error
        # Decimal("NaN") や "Infinity" は変換できてしまうため、有限かを別に調べる
        if not number.is_finite():
            raise NonFiniteValue(f"数値ではありません（有限ではありません）: {value!r}")
        return number
    raise SourceError(f"数値ではありません: {value!r}")


# {
#   "責務": {"parse_utc": "ISO形式の日時をUTCのエポックミリ秒にする。ゾーンなしはUTC"},
#   "処理": ["日時として読む", "ゾーンがなければUTCを付ける", "ミリ秒にする"],
#   "引数": {"text": "日時の文字列"},
#   "戻り値": {"ms": "エポックミリ秒"},
#   "エラー": {"SourceError": "日時として読めない"}
# }
def parse_utc(text: object) -> int:
    try:
        value = datetime.fromisoformat(text)
    except (TypeError, ValueError) as error:
        raise SourceError(f"日時ではありません: {text!r}") from error
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return to_ms(value)
