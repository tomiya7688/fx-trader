# {
#   "責務": {"universe": "指数・変動・金利・商品・暗号株・構成銘柄の記号と、市場ごとの確定時刻(日本時間)の区分を決める"},
#   "補足": [
#     "確定の区分: us=米国の引け(日本時間5〜6時前後=翌朝)、asia=日本・アジアの引け(取引日の中)、eu=欧州の引け(取引日の中)",
#     "取引日は日本時間7:00境。米国の日足(現地日付D)は、日本時間D+1の5〜6時に確定するので、取引日D+1の開始(7:00)前に使えます",
#     "日本・アジアの日足(現地日付D)は、D日の午後(日本時間15時台まで)に確定し、取引日Dの中盤なので、取引日D+1以降の予測にだけ使います(当日分は使わない)"
#   ]
# }
INDICES_US = ["^GSPC", "^IXIC", "^DJI", "^RUT"]
INDICES_ASIA = ["^N225", "1306.T", "^HSI", "000001.SS", "^KS11"]
INDICES_EU = ["^STOXX50E", "^FTSE", "^GDAXI"]
VOL = ["^VIX", "^VIX9D", "^VVIX", "^VXN", "^MOVE", "^SKEW"]
RATES = ["^TNX", "^FVX", "^IRX", "^TYX"]
DOLLAR_COMMOD = ["DX-Y.NYB", "GC=F", "SI=F", "CL=F", "HG=F"]
CRYPTO_EQ = ["COIN", "MSTR", "MARA", "RIOT", "CLSK", "IBIT", "FBTC", "GBTC", "ETHE", "BITO"]
US_TOP = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "AVGO",
    "JPM",
    "LLY",
    "V",
    "XOM",
    "NFLX",
    "COST",
    "AMD",
    "ORCL",
]
JP_TOP = ["7203.T", "6758.T", "9984.T", "8035.T", "6861.T", "9983.T", "8306.T", "6098.T", "4063.T"]
SECTOR_ETF = ["XLK", "XLF", "XLE", "SMH", "SOXX", "ARKK"]
FUTURES = ["ES=F", "NQ=F", "NIY=F"]

# 日足の日付が1日早く付く記号(実測: ES=F・NQ=Fの日付Dの収益は、^GSPC・^IXICの日付D+1と相関0.68〜0.69で、同じ日付とは0.29)。
# 取り込み時に日付を+1日して、米国の株と同じ日付にそろえる。そろえないと、前日までの特徴に当日の動きが入る(未来の漏れ)
LABEL_SHIFT_DAYS = {
    s: 1 for s in ("ES=F", "NQ=F", "NIY=F", "CL=F", "DX-Y.NYB", "GC=F", "SI=F", "HG=F")
}

ALL_SYMBOLS = (
    INDICES_US
    + VOL
    + RATES
    + DOLLAR_COMMOD
    + CRYPTO_EQ
    + US_TOP
    + SECTOR_ETF
    + FUTURES
    + INDICES_ASIA
    + INDICES_EU
    + JP_TOP
)

# 確定の区分
US_CLOSE = set(INDICES_US + VOL + RATES + DOLLAR_COMMOD + CRYPTO_EQ + US_TOP + SECTOR_ETF + FUTURES)
ASIA_CLOSE = set(INDICES_ASIA + JP_TOP)
EU_CLOSE = set(INDICES_EU)

# 国・通貨ごとの、通貨(円建ての対ドル等)・国の指数・代表的な大型株(利用者の仮説の一覧。Yahooの記号)
COUNTRY = {
    "JPY": {
        "fx": "USDJPY=X",
        "index": "^N225",
        "stocks": ["7203.T", "6758.T", "9984.T", "8035.T", "6861.T", "9983.T", "8306.T"],
    },
    "DKK": {"fx": "DKK=X", "index": "^OMXC25", "stocks": ["NOVO-B.CO"]},
    "CHF": {"fx": "CHF=X", "index": "^SSMI", "stocks": ["NESN.SW", "ROG.SW", "NOVN.SW"]},
    "EUR": {"fx": "EURUSD=X", "index": "^AEX", "stocks": ["ASML.AS"]},
    "KRW": {"fx": "KRW=X", "index": "^KS11", "stocks": ["005930.KS", "000660.KS"]},
    "TWD": {"fx": "TWD=X", "index": "^TWII", "stocks": ["2330.TW"]},
    "AUD": {"fx": "AUDUSD=X", "index": "^AXJO", "stocks": ["BHP.AX", "RIO.AX", "CBA.AX"]},
    "CAD": {"fx": "CAD=X", "index": "^GSPTSE", "stocks": ["RY.TO", "SHOP.TO", "ENB.TO", "CNQ.TO"]},
    "NOK": {"fx": "NOK=X", "index": "^OSEBX", "stocks": ["EQNR.OL"]},
    "GBP": {"fx": "GBPUSD=X", "index": "^FTSE", "stocks": ["SHEL.L", "HSBA.L", "AZN.L"]},
    "SAR": {"fx": "SAR=X", "index": "^TASI.SR", "stocks": ["2222.SR"]},
}
COUNTRY_SYMBOLS = sorted({v for c in COUNTRY.values() for v in (c["fx"], c["index"], *c["stocks"])})
ALL_SYMBOLS = ALL_SYMBOLS + [s for s in COUNTRY_SYMBOLS if s not in ALL_SYMBOLS]
