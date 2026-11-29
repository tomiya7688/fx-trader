# {
#   "責務": {"equities": "株式とETFの銘柄、市場の取引所、取引先の名前を、設定から決める"}
# }
from fx_trader.config import JP_SUFFIX, Config
from fx_trader.market_hours import Exchange

JPX = "jpx"
US = "us"
# 取引先の名前と、市場の取引所の名前
VENUE_EXCHANGE = {"yahoo_jp": JPX, "yahoo_us": US}
# 株式とETFの価格の取得元の名前
YAHOO_SOURCE = "yahoo"
# 株式の時間幅(分)と、予測の時刻の間隔(分)の下限。利用者の指示(2026-11-29)で、1分ごとには取引しない
EQUITY_MIN_HORIZON_MIN = 15
EQUITY_MIN_STEP_MIN = 5
_JP_VENUE = "yahoo_jp"
_US_VENUE = "yahoo_us"
# 立会の時間(現地の0時からの分)。日本取引所は2024年11月5日から15時30分まで
_JP_OPEN_MIN = 9 * 60
_JP_CLOSE_MIN = 15 * 60 + 30
# 昼休みと、引けの板寄せ(15時25分から15時30分)。どちらも連続の取引がなく、足がない
_JP_BREAKS = ((11 * 60 + 30, 12 * 60 + 30), (15 * 60 + 25, 15 * 60 + 30))
_US_OPEN_MIN = 9 * 60 + 30
_US_CLOSE_MIN = 16 * 60
# 米国の半日の立会の閉じる時刻
_US_EARLY_CLOSE_MIN = 13 * 60


# {
#   "責務": {"exchange_name": "銘柄の市場の取引所の名前を返す"},
#   "処理": [".Tで終わる銘柄は日本、他は米国にする"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"name": "jpxかus"}
# }
def exchange_name(symbol: str) -> str:
    return JPX if symbol.endswith(JP_SUFFIX) else US


# {
#   "責務": {"venue_of": "銘柄の取引先の名前を返す"},
#   "処理": ["日本はyahoo_jp、米国はyahoo_usにする"],
#   "引数": {"symbol": "銘柄"},
#   "戻り値": {"venue": "取引先の名前"}
# }
def venue_of(symbol: str) -> str:
    return _JP_VENUE if symbol.endswith(JP_SUFFIX) else _US_VENUE


# {
#   "責務": {"trading_venue": "取得元と銘柄から、費用と最小数量と規則を決める取引先の名前を返す"},
#   "処理": ["取得元がyahooなら、市場の取引先名(yahoo_jp、yahoo_us)にする", "他は取得元のまま"],
#   "引数": {"source": "価格の取得元", "symbol": "銘柄"},
#   "戻り値": {"venue": "取引先の名前"}
# }
def trading_venue(source: str, symbol: str) -> str:
    return venue_of(symbol) if source == YAHOO_SOURCE else source


# {
#   "責務": {"all_symbols": "記録する株式とETFの銘柄を、日本、米国の順に返す"},
#   "処理": ["設定の2つの一覧をつなぐ"],
#   "引数": {"config": "設定"},
#   "戻り値": {"symbols": "銘柄の一覧"}
# }
def all_symbols(config: Config) -> list[str]:
    return [*config.yahoo_jp_symbols, *config.yahoo_us_symbols]


# {
#   "責務": {"build_exchanges": "設定の休場から、日本と米国の取引所を作る"},
#   "処理": ["市場ごとの時間と、設定の休場、早く閉じる日を持たせる"],
#   "引数": {"config": "設定"},
#   "戻り値": {"exchanges": "取引所の名前から取引所への表"}
# }
def build_exchanges(config: Config) -> dict[str, Exchange]:
    return {
        JPX: Exchange(
            JPX,
            _JP_OPEN_MIN,
            _JP_CLOSE_MIN,
            9 * 60,
            breaks=_JP_BREAKS,
            holidays=frozenset(config.jp_holidays),
        ),
        US: Exchange(
            US,
            _US_OPEN_MIN,
            _US_CLOSE_MIN,
            -5 * 60,
            holidays=frozenset(config.us_holidays),
            early_closes={text: _US_EARLY_CLOSE_MIN for text in config.us_early_closes},
            us_dst=True,
        ),
    }
