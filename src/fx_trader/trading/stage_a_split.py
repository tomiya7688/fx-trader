"""段階Aの発見期間と確認期間の境界(事前登録の定数)。値は測定の前に固定し、結果を見て変えない。"""
# ruff: noqa: E501

import datetime as dt

# 保留の始め(これ以降は読まない。accuracy_stage_a.HOLDOUT_MS と同じ日)
HOLDOUT_DATE = (2026, 8, 29)
# 資産ごとの期間の始め(accuracy_stage_a.PERIOD_START と同じ)
PERIOD_START = {"fx": (2012, 1, 1), "crypto": (2021, 4, 15)}
# 資産ごとの確認期間の始め。期間(始め以上、保留の始め未満)の暦日の中点。
# 発見期間 = [始め, 境界)、確認期間 = [境界, 保留の始め)
CONFIRM_START = {"fx": (2019, 5, 1), "crypto": (2023, 12, 22)}


# {
#   "責務": {"_ms": "UTCの日付(年,月,日)をmsに直す"},
#   "処理": ["UTCの0時のエポックmsを返す"],
#   "引数": {"ymd": "(年, 月, 日)"},
#   "戻り値": {"ms": "時刻(ms)"}
# }
def _ms(ymd: tuple[int, int, int]) -> int:
    return int(dt.datetime(*ymd, tzinfo=dt.UTC).timestamp() * 1000)


# {
#   "責務": {"discovery_end_ms": "資産の発見期間の終わり(確認期間の始め)をmsで返す。この時刻以上の行は発見に使えない"},
#   "処理": ["CONFIRM_STARTから引く"],
#   "引数": {"asset": "fx または crypto"},
#   "戻り値": {"ms": "境界の時刻(ms、含まない側の終わり)"}
# }
def discovery_end_ms(asset: str) -> int:
    return _ms(CONFIRM_START[asset])


# {
#   "責務": {"confirm_end_ms": "確認期間の終わり(保留の始め)をmsで返す"},
#   "処理": ["保留の始めを返す"],
#   "引数": [],
#   "戻り値": {"ms": "保留の始め(ms)"}
# }
def confirm_end_ms() -> int:
    return _ms(HOLDOUT_DATE)
