# {
#   "責務": {"config": "設定ファイル(TOML)を読み込み、値を検査する"}
# }
import re
import tomllib
from dataclasses import dataclass, fields
from datetime import date
from pathlib import Path

# 公開APIの現在価格は、これより短い間隔で呼び出さない
_MIN_POLL_S = 5.0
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
#     "paper_db_path": "仮想取引の記録のSQLiteファイルの場所",
#     "paper_model_cache_mb": "仮想取引が模型を保持するメモリの目安(MB、100万バイト)",
#     "live_bar_db_path": "記録中の約定の1分足のSQLiteファイルの場所"
#   }
# }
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
    paper_db_path: Path
    paper_model_cache_mb: int
    live_bar_db_path: Path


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
    names = {field.name for field in fields(Config)}
    # 以前の設定ファイルをそのまま使えるように、仮想取引の項目は省ける
    if "paper_db_path" not in raw and isinstance(raw.get("db_path"), str) and raw["db_path"]:
        raw["paper_db_path"] = (Path(raw["db_path"]).parent / "paper.sqlite").as_posix()
    raw.setdefault("paper_model_cache_mb", _DEFAULT_MODEL_CACHE_MB)
    if "live_bar_db_path" not in raw and isinstance(raw.get("db_path"), str) and raw["db_path"]:
        raw["live_bar_db_path"] = (Path(raw["db_path"]).parent / "live_bars.sqlite3").as_posix()
    if set(raw) != names:
        raise ConfigError(f"項目の過不足があります: {sorted(set(raw) ^ names)}")

    # 銘柄と休日は、空でない文字列の一覧
    for name in ("gmo_fx_symbols", "gmo_crypto_symbols", "bitflyer_products", "fx_holidays"):
        value = raw[name]
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ConfigError(f"{name} は文字列の一覧にします")
        if not value and name != "fx_holidays":
            raise ConfigError(f"{name} が空です")
        raw[name] = tuple(value)
    for text in raw["fx_holidays"]:
        _check_month_day(text)

    for name in ("db_path", "book_db_path", "paper_db_path", "live_bar_db_path"):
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
    for name in ("max_missing_ratio", "jump_ratio"):
        raw[name] = _number(name, raw[name])
        if not 0 < raw[name] < 1:
            raise ConfigError(f"{name} は0より大きく1より小さい値にします")
    return Config(**raw)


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
