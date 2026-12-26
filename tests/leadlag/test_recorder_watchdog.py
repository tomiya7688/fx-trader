# {
#   "責務": {"test_recorder_watchdog": "データを届けない生きた接続を、つなぎ直すことを確かめる"},
#   "補足": [
#     "実際の業者へはつながない。偽の接続で、無言・購読の失敗・応答だけの接続を再現する",
#     "秒数は試験を速くするため短くする"
#   ]
# }
import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import asynccontextmanager

from fx_trader.leadlag.feeds import GMO_WS_URL
from fx_trader.leadlag.recorder import run_recorder
from fx_trader.leadlag.store import LeadLagStore

_BOARD = json.dumps(
    {
        "channel": "orderbooks",
        "symbol": "BTC_JPY",
        "timestamp": "2026-12-01T00:00:00.000Z",
        "asks": [{"price": "101", "size": "1"}],
        "bids": [{"price": "99", "size": "1"}],
    }
)
_HEARTBEAT = json.dumps({"ping": 1})


# {
#   "責務": {"_TimedSocket": "一定の間隔で電文を流す偽の接続。電文が空なら無言のまま待つ"},
#   "フィールド": {
#     "_messages": "流す電文", "_interval_s": "電文の間隔(秒)", "sent": "送った購読の電文"
#   }
# }
class _TimedSocket:
    # {
    #   "責務": {"__init__": "流す電文と間隔を決める"},
    #   "処理": ["電文と間隔を覚える", "購読の送信の記録を空にする"],
    #   "引数": {"messages": "流す電文", "interval_s": "電文の間隔(秒)"},
    #   "戻り値": []
    # }
    def __init__(self, messages: list[str], interval_s: float = 0.05) -> None:
        self._messages = messages
        self._interval_s = interval_s
        self.sent: list[str] = []

    # {
    #   "責務": {"send": "送られた購読の電文を覚える"},
    #   "処理": ["一覧に足す"],
    #   "引数": {"message": "電文"},
    #   "戻り値": []
    # }
    async def send(self, message: str) -> None:
        self.sent.append(message)

    # {
    #   "責務": {"__aiter__": "電文を繰り返し返す。電文が無ければ長く待つ"},
    #   "処理": ["空なら無言のまま待つ", "電文を間隔を空けて繰り返す"],
    #   "引数": {},
    #   "戻り値": {"messages": "電文の列"}
    # }
    async def __aiter__(self):
        if not self._messages:
            await asyncio.sleep(3600)
        while True:
            for message in self._messages:
                yield message
                await asyncio.sleep(self._interval_s)


# {
#   "責務": {"_fake_connect": "GMOコインの接続を順に返す偽の接続関数を作る"},
#   "処理": [
#     "Binanceの接続は無言の偽の接続を返す",
#     "GMOコインの接続は与えた順に返し、尽きたら無言の偽の接続を返す",
#     "GMOコインへの接続の回数を数える"
#   ],
#   "引数": {"gmo_sockets": "GMOコインへの接続を順に返す偽の接続"},
#   "戻り値": {"connect": "接続を開く関数", "gmo_opened": "GMOコインへの接続の回数を返す関数"}
# }
def _fake_connect(gmo_sockets: list[_TimedSocket]) -> tuple[Callable, Callable[[], int]]:
    pending = list(gmo_sockets)
    opened: list[str] = []

    @asynccontextmanager
    async def connect(url: str):
        opened.append(url)
        if url == GMO_WS_URL:
            socket = pending.pop(0) if pending else _TimedSocket([])
        else:
            socket = _TimedSocket([])
        yield socket

    def gmo_opened() -> int:
        return opened.count(GMO_WS_URL)

    return connect, gmo_opened


# {
#   "責務": {"test_silent_gmo_feed_reconnects": "応答だけで実データが無い接続を切ってつなぎ直す"},
#   "処理": [
#     "GMOコインの接続が応答だけを流し続けても、実データが無ければ切る",
#     "切った後につなぎ直す"
#   ],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_silent_gmo_feed_reconnects(tmp_path) -> None:
    connect, gmo_opened = _fake_connect([_TimedSocket([_HEARTBEAT])])
    with LeadLagStore(tmp_path / "ll.sqlite3") as store:
        stats = asyncio.run(
            run_recorder(
                store,
                {"BTC_JPY": "BTCUSDT"},
                duration_s=2.5,
                connect=connect,
                silence_s=0.3,
            )
        )
    assert gmo_opened() >= 2
    assert stats.reconnects >= 1


# {
#   "責務": {"test_gmo_error_reply_reconnects": "購読の失敗の応答を警告に残し、つなぎ直す"},
#   "処理": ["最初の接続が失敗の応答を返す", "警告に理由が出て、つなぎ直した後の接続で記録が進む"],
#   "引数": {"tmp_path": "作業フォルダ", "caplog": "ログの取得"},
#   "戻り値": []
# }
def test_gmo_error_reply_reconnects(tmp_path, caplog) -> None:
    failed = _TimedSocket([json.dumps({"error": "invalid symbol"})])
    connect, gmo_opened = _fake_connect([failed, _TimedSocket([_BOARD])])
    with caplog.at_level(logging.WARNING, logger="fx_trader.leadlag"):
        with LeadLagStore(tmp_path / "ll.sqlite3") as store:
            stats = asyncio.run(
                run_recorder(
                    store,
                    {"BTC_JPY": "BTCUSDT"},
                    duration_s=2.0,
                    connect=connect,
                    silence_s=5.0,
                )
            )
    assert gmo_opened() >= 2
    assert "invalid symbol" in caplog.text
    assert stats.tops >= 1


# {
#   "責務": {"test_live_gmo_feed_is_kept": "実データが届く接続は切らない"},
#   "処理": ["実データを一定の間隔で流し続け、GMOコインへの接続が1回のまま記録が進む"],
#   "引数": {"tmp_path": "作業フォルダ"},
#   "戻り値": []
# }
def test_live_gmo_feed_is_kept(tmp_path) -> None:
    connect, gmo_opened = _fake_connect([_TimedSocket([_BOARD], interval_s=0.05)])
    with LeadLagStore(tmp_path / "ll.sqlite3") as store:
        stats = asyncio.run(
            run_recorder(
                store,
                {"BTC_JPY": "BTCUSDT"},
                duration_s=1.5,
                connect=connect,
                silence_s=0.3,
            )
        )
    # Binanceは無言の偽の接続なので、つなぎ直しの数はGMOコインの接続の回数で見る
    assert gmo_opened() == 1
    # 定刻の数はタイマーで揺れるため、閾値は届き続けたことを示す最小限にする
    assert stats.tops >= 3
