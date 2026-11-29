# {
#   "責務": {"status.fmt": "画面に表示する数と時刻の文字列を作る"},
#   "補足": ["金額は円、時刻は日本時間です。符号は文字で表し、色だけで区別しません"]
# }
from datetime import datetime

from fx_trader.reports import JST


# {
#   "責務": {"yen": "金額を、符号なしの円の文字列にする"},
#   "処理": ["3桁ごとに区切り、小数点以下を四捨五入する"],
#   "引数": {"value": "金額"},
#   "戻り値": {"text": "例: 812,500円"}
# }
def yen(value: float) -> str:
    return f"{value:,.0f}円"


# {
#   "責務": {"signed_yen": "損益を、符号付きの円の文字列にする"},
#   "処理": ["正は+、負は-を付ける"],
#   "引数": {"value": "損益"},
#   "戻り値": {"text": "例: +3,000円、-500円"}
# }
def signed_yen(value: float) -> str:
    return f"{value:+,.0f}円"


# {
#   "責務": {"number": "価格や数量を、末尾の0を除いた文字列にする"},
#   "処理": ["3桁ごとに区切り、小数は最大6桁にして末尾の0を除く"],
#   "引数": {"value": "数"},
#   "戻り値": {"text": "例: 150.25、9,600,000"}
# }
def number(value: float) -> str:
    text = f"{value:,.6f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


# {
#   "責務": {"percent": "割合を、整数のパーセントの文字列にする"},
#   "処理": ["100倍して四捨五入する"],
#   "引数": {"value": "割合(0から1)"},
#   "戻り値": {"text": "例: 75%"}
# }
def percent(value: float) -> str:
    return f"{value * 100:.0f}%"


# {
#   "責務": {"clock": "時刻を、日本時間の時分秒の文字列にする"},
#   "処理": ["日本時間に変換する"],
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"text": "例: 10:04:58"}
# }
def clock(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms // 1000, JST).strftime("%H:%M:%S")


# {
#   "責務": {"age_text": "経過した時間を、秒か分の文字列にする"},
#   "処理": ["60秒未満は秒、以上は分にする。負の値は0秒にする"],
#   "引数": {"ms": "経過したミリ秒"},
#   "戻り値": {"text": "例: 2秒前、3分前"}
# }
def age_text(ms: int) -> str:
    seconds = max(0, ms) // 1000
    return f"{seconds}秒前" if seconds < 60 else f"{seconds // 60}分前"
