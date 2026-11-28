# {
#   "責務": {"probe": "公開APIの銘柄名、応答の形、時刻の基準を実データで確かめる"}
# }
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from fx_trader.config import Config
from fx_trader.http import FetchError, Getter, HttpStatusError
from fx_trader.sources import SourceError, bitflyer, gmo

# 最新の約定と現在の差の許容値
_MAX_SKEW_MS = 600_000
_ERRORS = (FetchError, HttpStatusError, SourceError, OSError)
# 見本に残す配列の要素数
_SAMPLE_ITEMS = 3


# {
#   "責務": {"ProbeResult": "確認1項目の結果を表す"},
#   "フィールド": {"name": "項目名", "ok": "成否", "detail": "内容か失敗の理由"}
# }
@dataclass(frozen=True)
class ProbeResult:
    name: str
    ok: bool
    detail: str


# {
#   "責務": {"previous_day": "直前の営業日を返す"},
#   "処理": ["前の日へ戻る", "FXは土日を飛ばす"],
#   "引数": {"today": "当日の営業日", "weekdays_only": "平日だけにする"},
#   "戻り値": {"day": "直前の営業日"}
# }
def previous_day(today: date, weekdays_only: bool) -> date:
    day = today - timedelta(days=1)
    while weekdays_only and day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


# {
#   "責務": {"sample_saver": "応答の見本を保存しながら取得する関数を作る"},
#   "処理": ["取得する", "配列を先頭の数件に縮めてファイルに書く", "元の応答を返す"],
#   "引数": {"get": "取得関数", "directory": "保存先のフォルダ"},
#   "戻り値": {"get": "見本を保存する取得関数"}
# }
def sample_saver(get: Getter, directory: Path) -> Getter:
    # {
    #   "責務": {"saving": "取得して見本を保存する"},
    #   "処理": ["getを呼ぶ", "名前をURLと銘柄から作って書く"],
    #   "引数": {"url": "呼び出し先", "params": "query"},
    #   "戻り値": {"payload": "応答"}
    # }
    def saving(url: str, params: dict[str, str]) -> object:
        payload = get(url, params)
        text = "_".join([url.split("//")[-1], *params.values()])
        name = re.sub(r"[^A-Za-z0-9]+", "_", text)
        directory.mkdir(parents=True, exist_ok=True)
        content = json.dumps(_shorten(payload), ensure_ascii=False, default=str, indent=1)
        (directory / f"{name}.json").write_text(content, encoding="utf-8")
        return payload

    return saving


# {
#   "責務": {"_shorten": "見本用に配列を短くする"},
#   "処理": ["辞書は値を、配列は先頭の数件を再帰的に残す"],
#   "引数": {"value": "JSONの値"},
#   "戻り値": {"value": "短くした値"}
# }
def _shorten(value: object) -> object:
    if isinstance(value, dict):
        return {key: _shorten(item) for key, item in value.items()}
    if isinstance(value, list):
        # 銘柄の一覧は確認に使うため、現在価格の件数程度は残す
        limit = _SAMPLE_ITEMS if len(value) > 50 else len(value)
        return [_shorten(item) for item in value[:limit]]
    return value


# {
#   "責務": {"run_probe": "全項目を確かめて結果の一覧を返す"},
#   "処理": [
#     "現在価格に設定の銘柄があるか調べる",
#     "直前の営業日の足が返るか調べる",
#     "bitFlyerの現在価格の形を調べる",
#     "最新の約定が現在の時刻に近いか調べる"
#   ],
#   "引数": {"config": "設定", "get": "取得関数", "now_ms": "現在の時刻"},
#   "戻り値": {"results": "項目ごとの結果"}
# }
def run_probe(config: Config, get: Getter, now_ms: int) -> list[ProbeResult]:
    results: list[ProbeResult] = []

    # {
    #   "責務": {"check": "1項目を実行して結果に追加する"},
    #   "処理": ["処理を呼び、例外は失敗にする"],
    #   "引数": {"name": "項目名", "action": "成功の説明を返す処理"},
    #   "戻り値": []
    # }
    def check(name: str, action: Callable[[], str]) -> None:
        try:
            results.append(ProbeResult(name, True, action()))
        except _ERRORS as error:
            results.append(ProbeResult(name, False, str(error)[:300]))

    # {
    #   "責務": {"require": "空でないことを確かめて説明を返す"},
    #   "処理": ["空なら失敗にする"],
    #   "引数": {"items": "取得した一覧", "label": "説明"},
    #   "戻り値": {"detail": "件数の説明"},
    #   "エラー": {"SourceError": "一覧が空"}
    # }
    def require(items: list, label: str) -> str:
        if not items:
            raise SourceError(f"{label}がありません")
        return f"{label} {len(items)}件"

    today = gmo.business_date(now_ms)
    fx_day = previous_day(today, weekdays_only=True)
    for symbol in config.gmo_fx_symbols:
        check(
            f"gmo_fx ticker {symbol}",
            lambda symbol=symbol: require(_fx_ticker_items(get, symbol), "現在価格"),
        )
        for price_type in ("BID", "ASK"):
            check(
                f"gmo_fx klines {symbol} {price_type}",
                lambda symbol=symbol, price_type=price_type: require(
                    gmo.fetch_fx_klines(symbol, price_type, fx_day, get), f"{fx_day}の足"
                ),
            )
    crypto_day = previous_day(today, weekdays_only=False)
    for symbol in config.gmo_crypto_symbols:
        check(
            f"gmo_crypto ticker {symbol}",
            lambda symbol=symbol: require(gmo.fetch_crypto_tickers([symbol], get), "現在価格"),
        )
        check(
            f"gmo_crypto klines {symbol}",
            lambda symbol=symbol: require(
                gmo.fetch_crypto_klines(symbol, crypto_day, get), f"{crypto_day}の足"
            ),
        )
    for product in config.bitflyer_products:
        check(
            f"bitflyer ticker {product}",
            lambda product=product: require(
                [q for q in [bitflyer.fetch_ticker(product, get)] if q], "取引中の現在価格"
            ),
        )
        check(
            f"bitflyer executions {product}",
            lambda product=product: _check_time_basis(
                bitflyer.fetch_executions(product, None, get), now_ms
            ),
        )
    return results


# {
#   "責務": {"_fx_ticker_items": "FXの現在価格の応答から指定の銘柄を返す"},
#   "処理": ["tickerを呼ぶ", "状態と形を調べる", "銘柄で絞る"],
#   "引数": {"get": "取得関数", "symbol": "銘柄"},
#   "戻り値": {"items": "該当する要素"},
#   "エラー": {"SourceError": "応答の形が違う"}
# }
def _fx_ticker_items(get: Getter, symbol: str) -> list:
    payload = get(gmo.FX_BASE + "/v1/ticker", {})
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise SourceError(f"応答の形が違います: {str(payload)[:200]}")
    required = {"symbol", "bid", "ask", "timestamp"}
    return [
        item
        for item in payload["data"]
        if isinstance(item, dict) and item.get("symbol") == symbol and required <= set(item)
    ]


# {
#   "責務": {"_check_time_basis": "最新の約定の時刻が現在に近いか調べる"},
#   "処理": ["最新の約定と現在の差を調べる"],
#   "引数": {"rows": "約定", "now_ms": "現在の時刻"},
#   "戻り値": {"detail": "差の説明"},
#   "エラー": {"SourceError": "約定がないか差が大きい"}
# }
def _check_time_basis(rows: list, now_ms: int) -> str:
    if not rows:
        raise SourceError("約定がありません")
    skew = now_ms - max(row.ts_ms for row in rows)
    if abs(skew) > _MAX_SKEW_MS:
        raise SourceError(f"最新の約定と現在の差が{skew // 1000}秒です")
    return f"UTCとして差{skew // 1000}秒"
