# {
#   "責務": {"errors": "業者の接続部品の例外"}
# }
from fx_trader.trading.broker import BrokerError


# {
#   "責務": {"SpecUnconfirmed": "公式の仕様が未確認のため、操作を通信せず止めたことを表す"},
#   "補足": [
#     "BrokerErrorの子にしません。送っていないので、結果が不明な注文として扱わせないためです",
#     "文は docs/features/gmo-fx-adapter.md の表と対応します"
#   ]
# }
class SpecUnconfirmed(Exception):
    pass


# {
#   "責務": {"BrokerMaintenance": "業者がメンテナンス中と答えたことを表す"}
# }
class BrokerMaintenance(BrokerError):
    pass
