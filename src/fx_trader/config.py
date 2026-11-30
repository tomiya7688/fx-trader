# {
#   "責務": {"config": "設定ファイル(TOML)を読み込み、値を検査する"}
# }
import re
import tomllib
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path

from fx_trader.macro import MacroSpec, parse_macro

# 公開APIの現在価格は、これより短い間隔で呼び出さない
_MIN_POLL_S = 5.0
# Yahoo Financeの取り直しと呼び出しの間隔の下限(秒)
_MIN_YAHOO_POLL_S = 60.0
_MIN_YAHOO_GAP_S = 2.0
# 日本の銘柄の終わり
JP_SUFFIX = ".T"
# 模型を保持するメモリの目安(MB)の初期値
_DEFAULT_MODEL_CACHE_MB = 2000


# {
#   "責務": {"ConfigError": "設定の読み込みと検査の失敗を表す"},
#   "フィールド": {}
# }
class ConfigError(Exception):
    pass


# {
#   "責務": {"UnrecoverableError": "人が直すまで同じ失敗になり、常駐を再開しない失敗を表す"},
#   "フィールド": {}
# }
class UnrecoverableError(ConfigError):
    pass


# {
#   "責務": {"Config": "アプリ全体の設定値を保持する"},
#   "フィールド": {
#     "db_path": "SQLiteファイルの場所",
#     "gmo_fx_symbols": "記録するFXの銘柄",
#     "gmo_crypto_symbols": "記録するGMOコインの暗号資産の銘柄",
#     "bitflyer_products": "記録するbitFlyerの銘柄",
#     "gmo_crypto_poll_s": "GMOコインの暗号資産の現在価格を取る間隔(秒)",
#     "bitflyer_poll_s": "bitFlyerの現在価格を取る間隔(秒)",
#     "quote_min_interval_ms": "気配を保存する最小の間隔(ミリ秒)",
#     "history_days": "過去データを取り込む日数",
#     "required_days": "品質判定に必要な日数",
#     "max_missing_ratio": "許容する欠けの割合",
#     "jump_ratio": "異常な値動きとみなす割合",
#     "fx_holidays": "FXの休日(MM-DD)",
#     "book_db_path": "板と約定の記録のSQLiteファイルの場所",
#     "book_interval_s": "板と約定を1行にまとめる区切り(秒)",
#     "book_stale_s": "区切りの終わりで、これ以上古い板は行にしない秒数",
#     "yahoo_jp_symbols": "記録する日本の株式とETFの銘柄(.Tで終わる)",
#     "yahoo_us_symbols": "記録する米国の株式とETFの銘柄(.Tで終わらない)",
#     "yahoo_poll_s": "Yahoo Financeの足を取り直す間隔(秒)",
#     "yahoo_symbol_gap_s": "Yahoo Financeの呼び出しの、銘柄ごとの間隔(秒)",
#     "yahoo_aux_db_path": "補助の5分足と日足のSQLiteファイルの場所",
#     "jp_holidays": "日本取引所の休場(YYYY-MM-DD)",
#     "us_holidays": "米国の休場(YYYY-MM-DD)",
#     "us_early_closes": "米国が13時に閉じる日(YYYY-MM-DD)",
#     "macro": "外部市場の日足の系列。シンボルごとの名前、時刻の規則、特徴。省略は空",
#     "paper_db_path": "仮想取引の記録のSQLiteファイルの場所",
#     "paper_model_cache_mb": "仮想取引が模型を保持するメモリの目安(MB、100万バイト)",
#     "live_bar_db_path": "記録中の約定の1分足のSQLiteファイルの場所"
#   }
# }
# {
#   "責務": {"QualityStandard": "品質の判定の基準(必要な日数と、許す欠けの割合)を表す"},
#   "フィールド": {"required_days": "必要な日数", "max_missing_ratio": "許す欠けの割合"}
# }
@dataclass(frozen=True)
class QualityStandard:
    required_days: int
    max_missing_ratio: float


@dataclass(frozen=True)
class Config:
    db_path: Path
    gmo_fx_symbols: tuple[str, ...]
    gmo_crypto_symbols: tuple[str, ...]
    bitflyer_products: tuple[str, ...]
    gmo_crypto_poll_s: float
    bitflyer_poll_s: float
    quote_min_interval_ms: int
    history_days: int
    required_days: int
    max_missing_ratio: float
    jump_ratio: float
    fx_holidays: tuple[str, ...]
    book_db_path: Path
    book_interval_s: int
    book_stale_s: int
    yahoo_jp_symbols: tuple[str, ...]
    yahoo_us_symbols: tuple[str, ...]
    yahoo_poll_s: float
    yahoo_symbol_gap_s: float
    yahoo_aux_db_path: Path
    jp_holidays: tuple[str, ...]
    us_holidays: tuple[str, ...]
    us_early_closes: tuple[str, ...]
    paper_db_path: Path
    paper_model_cache_mb: int
    live_bar_db_path: Path
    quality: dict[str, QualityStandard] = field(default_factory=dict)
    macro: dict[str, MacroSpec] = field(default_factory=dict)


# {
#   "責務": {"load_config": "設定ファイルを読み込み、検査済みのConfigを返す"},
#   "処理": [
#     "TOMLを読む", "仮想取引の記録の場所がなければ、価格の保存先と同じフォルダにする",
#     "模型を保持するメモリの目安がなければ、2000MBにする",
#     "記録中の約定の足の場所がなければ、価格の保存先と同じフォルダにする",
#     "項目の過不足を調べる", "型と範囲を検査する", "Configを作る"
#   ],
#   "引数": {"path": "設定ファイルの場所"},
#   "戻り値": {"config": "検査済みの設定"},
#   "エラー": {"ConfigError": "読めない、項目の過不足、型や範囲の違反"}
# }
def load_config(path: Path) -> Config:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"設定を読めません: {path}: {error}") from error
    names = {item.name for item in fields(Config)}
    # 以前の設定ファイルをそのまま使えるように、仮想取引の項目は省ける
    if "paper_db_path" not in raw and isinstance(raw.get("db_path"), str) and raw["db_path"]:
        raw["paper_db_path"] = (Path(raw["db_path"]).parent / "paper.sqlite").as_posix()
    raw.setdefault("paper_model_cache_mb", _DEFAULT_MODEL_CACHE_MB)
    if "live_bar_db_path" not in raw and isinstance(raw.get("db_path"), str) and raw["db_path"]:
        raw["live_bar_db_path"] = (Path(raw["db_path"]).parent / "live_bars.sqlite3").as_posix()
    raw.setdefault("quality", {})
    raw.setdefault("macro", {})
    if set(raw) != names:
        raise ConfigError(f"項目の過不足があります: {sorted(set(raw) ^ names)}")

    # 銘柄と休日は、空でない文字列の一覧
    optional = (
        "fx_holidays",
        "yahoo_jp_symbols",
        "yahoo_us_symbols",
        "jp_holidays",
        "us_holidays",
        "us_early_closes",
    )
    for name in (
        "gmo_fx_symbols",
        "gmo_crypto_symbols",
        "bitflyer_products",
        *optional,
    ):
        value = raw[name]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ConfigError(f"{name} は文字列の一覧にします")
        if not value and name not in optional:
            raise ConfigError(f"{name} が空です")
        raw[name] = tuple(value)
    for text in raw["fx_holidays"]:
        _check_month_day(text)

    for name in ("jp_holidays", "us_holidays", "us_early_closes"):
        for text in raw[name]:
            _check_date(name, text)
    # 市場は銘柄の終わりで決める。取り違えると時間の判定が合わない
    for name, expected in (("yahoo_jp_symbols", True), ("yahoo_us_symbols", False)):
        for symbol in raw[name]:
            if symbol.endswith(JP_SUFFIX) != expected:
                raise ConfigError(f"{name} の銘柄が市場と合いません: {symbol}")
    paths = ("db_path", "book_db_path", "yahoo_aux_db_path", "paper_db_path", "live_bar_db_path")
    for name in paths:
        if not isinstance(raw[name], str) or not raw[name]:
            raise ConfigError(f"{name} は空でない文字列にします")
        raw[name] = Path(raw[name])

    positive = (
        "quote_min_interval_ms",
        "history_days",
        "required_days",
        "book_interval_s",
        "book_stale_s",
        "paper_model_cache_mb",
    )
    for name in positive:
        if type(raw[name]) is not int or raw[name] <= 0:
            raise ConfigError(f"{name} は正の整数にします")
    # 区切りより短いと、区切りの中で届いた板も古いとみなすことがある
    if raw["book_stale_s"] < raw["book_interval_s"]:
        raise ConfigError("book_stale_s は book_interval_s 以上にします")
    for name in ("gmo_crypto_poll_s", "bitflyer_poll_s"):
        raw[name] = _number(name, raw[name])
        if raw[name] < _MIN_POLL_S:
            raise ConfigError(f"{name} は{_MIN_POLL_S}秒以上にします")
    for name, floor in (
        ("yahoo_poll_s", _MIN_YAHOO_POLL_S),
        ("yahoo_symbol_gap_s", _MIN_YAHOO_GAP_S),
    ):
        raw[name] = _number(name, raw[name])
        if raw[name] < floor:
            raise ConfigError(f"{name} は{floor}秒以上にします")
    for name in ("max_missing_ratio", "jump_ratio"):
        raw[name] = _number(name, raw[name])
        if not 0 < raw[name] < 1:
            raise ConfigError(f"{name} は0より大きく1より小さい値にします")
    raw["quality"] = _quality(raw["quality"])
    try:
        raw["macro"] = parse_macro(raw["macro"])
    except ValueError as error:
        raise ConfigError(str(error)) from error
    return Config(**raw)


# {
#   "責務": {"quality_standard": "取得元の品質の基準を返す"},
#   "処理": ["取得元の表があればそれ、なければ全体の必要な日数と欠けの割合"],
#   "引数": {"config": "設定", "source": "取得元"},
#   "戻り値": {"standard": "基準"}
# }
def quality_standard(config: Config, source: str) -> QualityStandard:
    return config.quality.get(source) or QualityStandard(
        config.required_days, config.max_missing_ratio
    )


def _quality(value: object) -> dict[str, QualityStandard]:
    if not isinstance(value, dict):
        raise ConfigError("quality は取得元ごとの表にします")
    result = {}
    for source, table in value.items():
        if not isinstance(table, dict) or set(table) != {"required_days", "max_missing_ratio"}:
            raise ConfigError(
                f"quality.{source} は required_days と max_missing_ratio の表にします"
            )
        required = table["required_days"]
        if type(required) is not int or required <= 0:
            raise ConfigError(f"quality.{source}.required_days は正の整数にします")
        missing = _number(f"quality.{source}.max_missing_ratio", table["max_missing_ratio"])
        if not 0 < missing < 1:
            raise ConfigError(
                f"quality.{source}.max_missing_ratio は0より大きく1より小さい値にします"
            )
        result[source] = QualityStandard(required, missing)
    return result


# {
#   "責務": {"_number": "整数か小数の設定値を小数にする"},
#   "処理": ["型を検査する", "小数にする"],
#   "引数": {"name": "項目名", "value": "設定値"},
#   "戻り値": {"number": "小数の値"},
#   "エラー": {"ConfigError": "数値でない"}
# }
def _number(name: str, value: object) -> float:
    if type(value) not in (int, float):
        raise ConfigError(f"{name} は数値にします")
    return float(value)


# {
#   "責務": {"_check_month_day": "休日の指定がMM-DDの実在する日付か調べる"},
#   "処理": ["形式を調べる", "うるう年で日付を作って実在を確かめる"],
#   "引数": {"text": "MM-DDの文字列"},
#   "戻り値": [],
#   "エラー": {"ConfigError": "形式の違反か実在しない日付"}
# }
def _check_month_day(text: str) -> None:
    if not re.fullmatch(r"\d{2}-\d{2}", text):
        raise ConfigError(f"fx_holidays は MM-DD にします: {text}")
    try:
        date(2000, int(text[:2]), int(text[3:]))
    except ValueError as error:
        raise ConfigError(f"fx_holidays の日付がありません: {text}") from error


# {
#   "責務": {"_check_date": "休場の指定がYYYY-MM-DDの実在する日付か調べる"},
#   "処理": ["形式を調べる", "日付として読めるか確かめる"],
#   "引数": {"name": "項目名", "text": "YYYY-MM-DDの文字列"},
#   "戻り値": [],
#   "エラー": {"ConfigError": "形式の違反か実在しない日付"}
# }
def _check_date(name: str, text: str) -> None:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ConfigError(f"{name} は YYYY-MM-DD にします: {text}")
    try:
        date.fromisoformat(text)
    except ValueError as error:
        raise ConfigError(f"{name} の日付がありません: {text}") from error
