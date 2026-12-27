# {
#   "責務": {"registry": "学習した模型を版として保存し、読み込んで最新の予測を作る"},
#   "補足": [
#     "1つの版は1つのフォルダで、模型のファイルと情報のファイルを持ちます",
#     "学習した版は、検証の期間の合図のファイルも持ちます。古い版にはありません",
#     "情報のファイルを最後に書くので、情報がないフォルダは作りかけです",
#     "模型のファイルはpickleなので、保存先の中の自分で保存したファイルだけを読みます"
#   ]
# }
import json
import math
import pickle
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from itertools import count
from pathlib import Path

import numpy as np
import sklearn

from fx_trader.equities import YAHOO_SOURCE, trading_venue
from fx_trader.macro import MacroSpec, spec_from_dict
from fx_trader.market_hours import Exchange
from fx_trader.models import MINUTE_MS
from fx_trader.predict.backtest import Costs, EdgeWeight
from fx_trader.predict.config import rate_of
from fx_trader.predict.decision import (
    DECISIONS,
    decide,
    entry_cost,
    entry_weight,
    expected_values,
    method_expected_value,
)
from fx_trader.predict.features import (
    FEATURE_GROUPS,
    FEATURE_VERSION,
    HISTORY_MS,
    build_features,
    feature_names,
    subset,
)
from fx_trader.predict.macro import LEAD_MS, DailySeries, load_macro
from fx_trader.predict.models import (
    SEQUENCE_METHOD,
    ModelBundle,
    Prediction,
    combine,
    range_confidence,
)
from fx_trader.predict.sequence import (
    AUTO_DEVICE,
    TorchMissing,
    build_bars,
    inputs_for,
    require_torch,
)
from fx_trader.predict.series import Series, load_equity_series, load_series, spread_from_table
from fx_trader.predict.sessions import rule_of, venue_market
from fx_trader.storage import Store

# 版の形式の番号。保存する模型の組の構成を変えた時に上げる
MODEL_FORMAT = 2
_MODELS_FILE = "models.pkl"
_META_FILE = "meta.json"
# 書き終わるまでの情報のファイルの名前
_META_PARTIAL_FILE = "meta.json.part"
_SIGNALS_FILE = "signals.npz"
_SIGNALS_PARTIAL_FILE = "signals.npz.part"
# 保存する合図の項目。全部が同じ長さの1次元の配列
_SIGNAL_KEYS = ("ts_ms", "direction", "ev", "cost", "stop_width", "atr", "hour", "vote", "weight")
# 旧い合図にない項目。読む時に、全部1で補う
_OPTIONAL_SIGNAL_KEYS = ("weight",)
_META_KEYS = (
    "symbol",
    "horizon_min",
    "step_min",
    "source",
    "others",
    "train_period",
    "features",
    "feature_groups",
    "config",
    "scores",
    "input",
    "decision",
)
_INPUT_KEYS = ("source", "symbol", "others", "spread_tables")
# 版の名前と銘柄に使える文字。区切りの文字と、先頭の点は使えない
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
# 最新の足の終わりがこれより古ければ、予測しない。runtime/entry.py の予想の鮮度の検査も同じ値を使う
STALE_MS = 2 * MINUTE_MS
_DEFAULT_THRESHOLD = 0.55


# {
#   "責務": {"ModelMismatch": "保存した版が、今の特徴かライブラリの版と合わないことを表す"},
#   "フィールド": {}
# }
class ModelMismatch(Exception):
    pass


# {
#   "責務": {"LiveSignal": "1つの版の、最新の予測の時刻の合図を保持する"},
#   "フィールド": {
#     "version": "版の名前", "source": "入力の取得元", "symbol": "入力の銘柄",
#     "horizon_min": "予想の時間幅(分)", "pred_ms": "予測の時刻(使う最後の足が終わった時刻)",
#     "direction": "建てる向き。買いが1、売りが-1、建てないが0",
#     "ev": "版の方式の期待値(価格差)", "cost": "往復の費用(価格差)",
#     "stop_width": "損切りの幅(価格差)。求められなければnan",
#     "atr": "損切りの幅を倍率で割った値。求められなければnan", "prediction": "予測",
#     "price": "予測で使う最後の足の終値", "spread": "その足のスプレッド",
#     "base_symbol": "学習の銘柄",
#     "trade_ms": "入力の最後の約定の足の開始。約定の足がない入力と気配だけの取得元はNone",
#     "quote_tail": "約定の足がある取得元の入力に、気配の中値の足が混じればTrue"
#   },
#   "補足": ["trade_msとquote_tailは常駐の処理が設定します。predict_from_seriesは初期値のままです"]
# }
@dataclass(frozen=True)
class LiveSignal:
    version: str
    source: str
    symbol: str
    horizon_min: int
    pred_ms: int
    direction: int
    ev: float
    cost: float
    stop_width: float
    atr: float
    prediction: Prediction
    price: float = math.nan
    spread: float = math.nan
    base_symbol: str = ""
    trade_ms: int | None = None
    quote_tail: bool = False


# {
#   "責務": {"save_model": "模型と情報を、新しい版として保存する"},
#   "処理": [
#     "情報を検査し、ライブラリの版、特徴の版番号、版の形式の番号を足してJSONの文字列にする",
#     "tcnの模型は、ライブラリの版にPyTorchの版も足す",
#     "模型をバイト列にする",
#     "銘柄、時間幅、UTCの時刻の名前で、まだないフォルダを作る",
#     "模型を書いた後に、情報を書いて名前を変える",
#     "書き込みに失敗した場合は、作ったファイルとフォルダを消す"
#   ],
#   "引数": {
#     "root": "模型の保存先(本番はdata/models)", "models": "保存する模型の組",
#     "meta": "版の情報。versions、feature_version、model_formatはこの関数の値に置き換える",
#     "now_ms": "名前に使うUTCエポックミリ秒。Noneは現在の時刻"
#   },
#   "戻り値": {"version": "版の名前。同じ名前があれば番号を付ける"},
#   "副作用": {"ファイル": "保存先に版のフォルダを作る。既にある版は変えない"},
#   "エラー": {
#     "ValueError": "必要な項目がない、値が不正、JSONにできない",
#     "TorchMissing": "tcnの模型で、PyTorchがない"
#   }
# }
def save_model(root: Path, models: ModelBundle, meta: dict, now_ms: int | None = None) -> str:
    _check_meta(meta)
    record = meta | {
        "versions": _library_versions(models.direction.kind == SEQUENCE_METHOD),
        "feature_version": FEATURE_VERSION,
        "model_format": MODEL_FORMAT,
    }
    # フォルダを作る前に全部を変換して、変換の失敗で作りかけを残さない
    try:
        text = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=1)
    except TypeError as error:
        raise ValueError(f"情報をJSONにできません: {error}") from error
    data = pickle.dumps(models, protocol=pickle.HIGHEST_PROTOCOL)
    moment = (
        datetime.now(UTC)
        if now_ms is None
        else datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=now_ms)
    )
    stamp = f"{moment:%Y%m%dT%H%M%S}{moment.microsecond // 1000:03d}Z"
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    directory = _create_directory(root, f"{meta['symbol']}_{meta['horizon_min']}m_{stamp}")
    try:
        (directory / _MODELS_FILE).write_bytes(data)
        (directory / _META_PARTIAL_FILE).write_text(text, encoding="utf-8")
        (directory / _META_PARTIAL_FILE).replace(directory / _META_FILE)
    except BaseException:
        # このフォルダはこの呼び出しで作ったので、書いたファイルごと消せる
        for name in (_MODELS_FILE, _META_PARTIAL_FILE, _META_FILE):
            (directory / name).unlink(missing_ok=True)
        directory.rmdir()
        raise
    return directory.name


# {
#   "責務": {"load_model": "保存先の版の模型と情報を読み込む"},
#   "処理": [
#     "版の名前が保存先の直下を指すか調べる",
#     "情報を読み、版の形式の番号、ライブラリの版、特徴の版番号と一覧が今と合うか調べる",
#     "模型のファイルが保存先の中にあるか調べてから読み出す"
#   ],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": ["模型の組", "版の情報"],
#   "エラー": {
#     "ValueError": "版の名前が不正、保存先の外を指す、情報がJSONでない",
#     "FileNotFoundError": "版がないか、作りかけ",
#     "ModelMismatch": "版の形式、特徴、ライブラリの版の違いか番号がない、tcnでPyTorchがない"
#   }
# }
def load_model(root: Path, version: str) -> tuple[ModelBundle, dict]:
    base, directory = _version_directory(root, version)
    meta = json.loads((directory / _META_FILE).read_text(encoding="utf-8"))
    _check_compatible(meta, version)
    path = (directory / _MODELS_FILE).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"模型のファイルが保存先の外を指しています: {version!r}")
    # pickleは任意のコードを実行できるので、保存先の中の自分で保存したファイルだけを読む
    with path.open("rb") as file:
        models = pickle.load(file)
    return models, meta


# {
#   "責務": {"model_file_bytes": "版の模型のファイルの大きさを返す。メモリの見積もりに使う"},
#   "処理": ["版のフォルダを調べて、模型のファイルの大きさを読む"],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": {"size": "バイト数"},
#   "エラー": {"ValueError": "版の名前が不正", "FileNotFoundError": "模型のファイルがない"}
# }
def model_file_bytes(root: Path, version: str) -> int:
    _, directory = _version_directory(root, version)
    return (directory / _MODELS_FILE).stat().st_size


# {
#   "責務": {"save_signals": "版のフォルダに、検証の期間の合図を保存する"},
#   "処理": [
#     "版の名前が保存先の直下を指すか調べる",
#     "合図の項目と配列の形を調べる",
#     "情報のファイルがあり、合図がまだないことを調べる",
#     "作りかけの名前で書いてから、名前を変える。失敗した場合は作りかけを消す"
#   ],
#   "引数": {
#     "root": "模型の保存先", "version": "保存済みの版の名前",
#     "arrays": "ts_ms、direction、ev、cost、stop_width、atr、hour、voteの、同じ長さの1次元の配列"
#   },
#   "戻り値": [],
#   "副作用": {"ファイル": "版のフォルダに合図のファイルを作る。他のファイルは変えない"},
#   "エラー": {
#     "ValueError": "版の名前が不正、保存先の外を指す、項目か形が違う",
#     "FileNotFoundError": "版がないか、作りかけ",
#     "FileExistsError": "合図が保存済み"
#   }
# }
def save_signals(root: Path, version: str, arrays: Mapping[str, np.ndarray]) -> None:
    base, directory = _version_directory(root, version)
    _check_signals(arrays)
    if not (directory / _META_FILE).is_file():
        raise FileNotFoundError(f"版がないか、作りかけです: {version}")
    path = directory / _SIGNALS_FILE
    # リンクは指す先がなくても、書き込みの対象にしない
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"合図は保存済みです: {version}")
    partial_path = directory / _SIGNALS_PARTIAL_FILE
    if not partial_path.resolve().is_relative_to(base):
        raise ValueError(f"合図のファイルが保存先の外を指しています: {version!r}")
    try:
        # ファイルを渡すと、名前に拡張子が足されない
        with partial_path.open("wb") as file:
            np.savez_compressed(file, **arrays)
        partial_path.replace(path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise


# {
#   "責務": {"load_signals": "版のフォルダから、検証の期間の合図を読み込む"},
#   "処理": [
#     "版の名前とファイルが保存先の中を指すか調べる",
#     "情報のファイルがあることを調べる",
#     "pickleを使わずに配列を読み、項目と形を調べる",
#     "weightがない旧い合図は、全部1のweightを補う"
#   ],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": {"arrays": "項目の名前と配列の対応"},
#   "エラー": {
#     "ValueError": "版の名前が不正、保存先の外を指す、項目か形が違う",
#     "FileNotFoundError": "版がないか、作りかけ、合図がない"
#   },
#   "補足": ["今のコードやライブラリとの違いは調べません。模型はload_modelで調べます"]
# }
def load_signals(root: Path, version: str) -> dict[str, np.ndarray]:
    base, directory = _version_directory(root, version)
    if not (directory / _META_FILE).is_file():
        raise FileNotFoundError(f"版がないか、作りかけです: {version}")
    path = (directory / _SIGNALS_FILE).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"合図のファイルが保存先の外を指しています: {version!r}")
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    _check_signals(arrays)
    # 旧い合図は、重み付けを使わない合図(重み1)として読む
    if "weight" not in arrays:
        arrays["weight"] = np.ones(len(arrays["ts_ms"]), dtype=np.float64)
    return arrays


# {
#   "責務": {"check_version": "模型を読まずに、版が今のコードで使えるか調べる"},
#   "処理": [
#     "情報を読み、版の形式、ライブラリの版、特徴が今と合うか調べる",
#     "模型のファイルがあることを調べる"
#   ],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": {"meta": "版の情報"},
#   "エラー": {
#     "ValueError": "版の名前が不正、保存先の外を指す、情報が不正",
#     "FileNotFoundError": "版か模型のファイルがない", "ModelMismatch": "版が今のコードと合わない"
#   },
#   "補足": ["模型のファイルの中身は調べません。壊れた模型はload_modelで失敗します"]
# }
def check_version(root: Path, version: str) -> dict:
    meta = load_meta(root, version)
    _check_compatible(meta, version)
    _, directory = _version_directory(root, version)
    if not (directory / _MODELS_FILE).is_file():
        raise FileNotFoundError(f"模型のファイルがありません: {version}")
    return meta


# {
#   "責務": {"load_meta": "版のフォルダから、模型を読まずに情報だけを読み込む"},
#   "処理": [
#     "版の名前とファイルが保存先の中を指すか調べる",
#     "情報のファイルをJSONとして読む"
#   ],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": {"meta": "版の情報"},
#   "エラー": {
#     "ValueError": "版の名前が不正、保存先の外を指す、JSONでないか表でない",
#     "FileNotFoundError": "版がないか、作りかけ"
#   },
#   "補足": ["今のコードやライブラリとの違いは調べません。模型はload_modelで調べます"]
# }
def load_meta(root: Path, version: str) -> dict:
    base, directory = _version_directory(root, version)
    path = (directory / _META_FILE).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f"情報のファイルが保存先の外を指しています: {version!r}")
    if not path.is_file():
        raise FileNotFoundError(f"版がないか、作りかけです: {version}")
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"版の情報が表ではありません: {version}")
    return meta


# {
#   "責務": {"_version_directory": "版の名前から、保存先の直下の版のフォルダを求める"},
#   "処理": ["名前に使える文字か調べる", "リンクをたどった後の場所が保存先の直下か調べる"],
#   "引数": {"root": "模型の保存先", "version": "版の名前"},
#   "戻り値": ["保存先の絶対の場所", "版のフォルダの絶対の場所"],
#   "エラー": {"ValueError": "版の名前が不正、保存先の外を指す"}
# }
def _version_directory(root: Path, version: str) -> tuple[Path, Path]:
    if not _is_name(version):
        raise ValueError(f"版の名前が不正です: {version!r}")
    base = Path(root).resolve()
    # リンクをたどった後の場所で調べる
    directory = (base / version).resolve()
    if directory.parent != base:
        raise ValueError(f"版が保存先の外を指しています: {version!r}")
    return base, directory


# {
#   "責務": {"_check_signals": "合図の項目と配列の形を調べる"},
#   "処理": [
#     "項目の過不足を調べる。旧い合図にないweightは、なくてよい",
#     "全部が数値の1次元の配列で、同じ長さか調べる",
#     "多数決の向きのvoteが、int8の-1、0、1か調べる",
#     "重みのweightが、0以上の有限の値か調べる"
#   ],
#   "引数": {"arrays": "項目の名前と配列の対応"},
#   "戻り値": [],
#   "エラー": {
#     "ValueError": "項目の過不足、型か次元か長さの違い、voteが不正、weightが負か有限でない"
#   }
# }
def _check_signals(arrays: Mapping[str, np.ndarray]) -> None:
    required = set(_SIGNAL_KEYS) - set(_OPTIONAL_SIGNAL_KEYS)
    if not required <= set(arrays) <= set(_SIGNAL_KEYS):
        raise ValueError(f"合図の項目の過不足があります: {sorted(set(arrays) ^ set(_SIGNAL_KEYS))}")
    values = [np.asarray(arrays[name]) for name in _SIGNAL_KEYS if name in arrays]
    # object型はpickleで保存されるので、整数と小数だけにする
    if any(value.dtype.kind not in "if" or value.ndim != 1 for value in values):
        raise ValueError("合図は数値の1次元の配列にします")
    if len({len(value) for value in values}) != 1:
        raise ValueError("合図の長さが項目ごとに違います")
    vote = np.asarray(arrays["vote"])
    if vote.dtype != np.int8 or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("合図のvoteはint8の-1、0、1にします")
    if "weight" in arrays:
        weight = np.asarray(arrays["weight"], dtype=np.float64)
        if not (np.isfinite(weight) & (weight >= 0)).all():
            raise ValueError("合図のweightは0以上の有限の値にします")


# {
#   "責務": {"predict_latest": "保存した版で、最新の予測の時刻の予測を作る"},
#   "処理": [
#     "版を読み込む",
#     "版の入力の取得元と銘柄から、指定の時刻までに終わった足を気配の足の優先で読み込む。",
#     "読み始めは、最新の予測の時刻からHISTORY_MSより前になるように、間隔と古さの分も足す",
#     "最新の足が古ければ終わる",
#     "群macroの版は、版に保存した系列の日足を読み、確定済みの日足だけで列を作る",
#     "他の銘柄を読み込み、predict_from_seriesで予測を作る"
#   ],
#   "引数": {
#     "store": "価格の保存先", "root": "模型の保存先", "version": "版の名前",
#     "now_ms": "現在のUTCエポックミリ秒", "exchanges": "取引所の表。株式の版に必要",
#     "macro_store": "外部市場の日足の保存先。Noneは価格の保存先。群macroの版に使う"
#   },
#   "戻り値": {
#     "prediction": "予測。足がないか古い、時刻の行がない、窓の外、履歴が足りない場合はNone"
#   },
#   "エラー": {
#     "ValueError": "版の名前が不正、仮定のスプレッドが足りない、版の系列の日足がない",
#     "FileNotFoundError": "版がない",
#     "ModelMismatch": "版が今のコードと合わない"
#   },
#   "補足": [
#     "期間内に買値と売値の足があれば、その差をスプレッドにします",
#     "気配の足がない場合だけ約定か買値の足と、版に保存した表を使います。表は作り直しません"
#   ]
# }
def predict_latest(
    store: Store,
    root: Path,
    version: str,
    now_ms: int,
    exchanges: Mapping[str, Exchange] | None = None,
    macro_store: Store | None = None,
) -> Prediction | None:
    models, meta = load_model(root, version)
    inputs = meta["input"]
    source = inputs["source"]
    history_ms = _history_ms(meta)
    cost_venue = trading_venue(source, inputs["symbol"])

    # {
    #   "責務": {"load": "版の入力の取得元から、終わった足を履歴の期間だけ読み込む"},
    #   "処理": ["保存した表があれば仮定のスプレッドにする", "気配の足を優先して読み込む"],
    #   "引数": {"symbol": "入力の銘柄"},
    #   "戻り値": {"series": "中値の足"}
    # }
    def load(symbol: str) -> Series:
        # 足の終わりが現在以前になるのは、開始が1分前以前の足
        end_ms = now_ms - MINUTE_MS + 1
        start_ms = now_ms - history_ms
        if source == YAHOO_SOURCE:
            rate = meta["config"]["assumed_spread_rates"][cost_venue]
            return load_equity_series(store, source, symbol, start_ms, end_ms, rate)
        table = inputs["spread_tables"].get(symbol)
        spread = spread_from_table(table, f"{source} {symbol}") if table else None
        # 記録は気配の足だけを作り、約定の足は手動の取り込みまで古いままになる
        return load_series(store, source, symbol, start_ms, end_ms, spread, prefer_quotes=True)

    series = load(inputs["symbol"])
    if not len(series.ts_ms):
        return None
    last_end_ms = int(series.ts_ms[-1]) + MINUTE_MS
    if now_ms - last_end_ms > STALE_MS:
        return None
    others = {name: load(symbol) for name, symbol in inputs["others"].items()}
    macro = version_macro(
        meta,
        macro_store if macro_store is not None else store,
        *macro_window(meta, now_ms),
    )
    signal = predict_from_series(
        models,
        meta | {"version": version},
        series,
        others,
        now_ms,
        exchanges=exchanges,
        macro=macro,
    )
    return None if signal is None else signal.prediction


# {
#   "責務": {"predict_from_series": "読み込んだ模型と足から、最新の予測の時刻の合図を作る"},
#   "処理": [
#     "足を、指定の時刻までに終わり、HISTORY_MSに間隔と古さを足した期間に始まる足だけにする",
#     "最新の足が古ければ終わる",
#     "足の終わり以前の最新の予測の時刻の特徴を、版の群の列で作る。時間幅の窓の外の時刻は除く",
#     "模型の確率と値幅を、版の設定の下限で予測にまとめる。tcnは足の値の窓も入力にする",
#     "予測で使う最後の足の終値とスプレッド、版の手数料とすべりから費用を求める",
#     "2つの期待値と、版の方式で決めた建てる向きを加える",
#     "同じ足から、損切りの幅とATRを求める"
#   ],
#   "引数": {
#     "models": "模型の組", "meta": "版の情報。versionがあれば合図の版の名前にする",
#     "series": "入力の銘柄の1分足", "others": "他の銘柄の名前と1分足",
#     "now_ms": "現在のUTCエポックミリ秒", "device": "tcnの予測に使う装置。cpu、cuda、auto",
#     "exchanges": "取引所の表。株式の版に必要",
#     "macro": "外部市場の日足。シンボルから系列への表。群macroの版に必要"
#   },
#   "戻り値": {
#     "signal": "合図。足がないか古い、時刻の行がない、窓の外、履歴が足りない場合はNone"
#   },
#   "補足": [
#     "指定の時刻より後に終わる足は、渡しても使いません",
#     "版の設定にatr_multipleがなければ、損切りの幅とATRはnanです"
#   ]
# }
def predict_from_series(
    models: ModelBundle,
    meta: dict,
    series: Series,
    others: Mapping[str, Series],
    now_ms: int,
    *,
    device: str = AUTO_DEVICE,
    exchanges: Mapping[str, Exchange] | None = None,
    macro: Mapping[str, DailySeries] | None = None,
) -> LiveSignal | None:
    source = meta["input"]["source"]
    rule = rule_of(source, meta["input"]["symbol"], exchanges, meta["config"].get("sessions"))
    cost_venue = trading_venue(source, meta["input"]["symbol"])
    start_ms = now_ms - _history_ms(meta)
    series = _between(series, start_ms, now_ms)
    if not len(series.ts_ms):
        return None
    last_end_ms = int(series.ts_ms[-1]) + MINUTE_MS
    if now_ms - last_end_ms > STALE_MS:
        return None
    others = {name: _between(other, start_ms, now_ms) for name, other in others.items()}
    features = build_features(
        series,
        step_min=meta["step_min"],
        others=others,
        groups=_feature_groups(meta),
        rule=rule,
        macro=macro,
    )
    # 学習と同じく、予想する時刻の行だけを使う
    market = venue_market(source) if rule.exchange is None else None
    window = rule.prediction_window(features.ts_ms, meta["horizon_min"], market)
    features = subset(features, window)
    # 行がない時刻を、古い時刻の行で代用しない
    step_ms = meta["step_min"] * MINUTE_MS
    row = np.flatnonzero(features.ts_ms == last_end_ms // step_ms * step_ms)
    if not len(row):
        return None
    x = features.matrix[row]
    kind = models.direction.kind
    bars = build_bars(series, others) if kind == SEQUENCE_METHOD else None
    inputs_of_row = inputs_for(kind, x, features.index[row], bars, device)
    prob_up = models.direction.probability_up(inputs_of_row)
    low, mid, high = models.range.predict(x)
    prediction = combine(
        features.ts_ms[row],
        prob_up,
        low,
        mid,
        high,
        range_confidence(mid, models.change_calibrate, models.median_calibrate),
        meta["config"].get("threshold", _DEFAULT_THRESHOLD),
    )[0]
    # 費用は、予測で使う最後の足の値で見積もる。模擬の売買と同じ式にする
    last = int(features.index[row[0]])
    config = meta["config"]
    costs = Costs(
        rate_of(config["fee_rates"], config.get("fx_conversion_rates"), cost_venue),
        config["slippage_spreads"],
        config.get("edge_margin", 1.0),
        EdgeWeight(**config.get("edge_weight", {})),
    )
    cost = entry_cost(series.close[last], series.spread[last], costs)
    size, change = models.move.predict(inputs_of_row)
    by_size, by_change = expected_values(prob_up, size, change)
    entry = decide(meta["decision"], prob_up, size, change, cost * costs.edge_margin)
    # 重みは、建てる判定と同じ期待値と費用で決める
    weight = entry_weight(
        method_expected_value(meta["decision"], prob_up, size, change),
        cost * costs.edge_margin,
        costs.edge_weight,
    )
    prediction = replace(
        prediction,
        decision=meta["decision"],
        ev_direction_size=float(by_size[0]),
        ev_change=float(by_change[0]),
        cost=float(cost),
        entry=int(entry[0]),
        weight=float(weight[0]),
    )
    # 学習の合図と同じ期待値、損切りの幅、ATRにする
    expected = method_expected_value(meta["decision"], prob_up, size, change)
    width = atr = math.nan
    multiple = config.get("atr_multiple")
    if multiple:
        # evaluateはこの部品を読み込むので、ここで読み込む
        from fx_trader.predict.evaluate import stop_widths

        basis = rule.stop_basis_min(meta["horizon_min"])
        width = float(stop_widths(series, basis, multiple)[last])
        width *= rule.stop_scale(meta["horizon_min"])
        atr = width / multiple
    return LiveSignal(
        version=str(meta.get("version", "")),
        source=str(source),
        symbol=str(meta["input"]["symbol"]),
        horizon_min=int(meta["horizon_min"]),
        pred_ms=prediction.ts_ms,
        direction=prediction.entry,
        ev=float(expected[0]),
        cost=float(cost),
        stop_width=width,
        atr=atr,
        prediction=prediction,
        price=float(series.close[last]),
        spread=float(series.spread[last]),
        base_symbol=str(meta.get("symbol", "")),
    )


# {
#   "責務": {"_history_ms": "予測のために、現在より前から使う期間を返す"},
#   "処理": ["特徴の期間に、予測の間隔と古さの分を足す"],
#   "引数": {"meta": "版の情報"},
#   "戻り値": {"history_ms": "期間のミリ秒"}
# }
def _history_ms(meta: dict) -> int:
    # 予測の時刻は現在より最大で間隔と古さの分だけ前なので、その分も前から使う
    return HISTORY_MS + meta["step_min"] * MINUTE_MS + STALE_MS


# {
#   "責務": {"_between": "指定の期間に始まり、指定の時刻までに終わる足だけにする"},
#   "処理": ["開始の時刻で範囲を探して、配列の一部を返す"],
#   "引数": {"series": "1分足", "start_ms": "開始(含む)", "now_ms": "足の終わりの上限"},
#   "戻り値": {"series": "元の配列の一部"}
# }
def _between(series: Series, start_ms: int, now_ms: int) -> Series:
    first = int(np.searchsorted(series.ts_ms, start_ms, side="left"))
    stop = int(np.searchsorted(series.ts_ms, now_ms - MINUTE_MS, side="right"))
    return Series(*(getattr(series, name)[first:stop] for name in Series.__dataclass_fields__))


# {
#   "責務": {"macro_specs": "版の情報から、特徴に使った外部市場の系列を取り出す"},
#   "処理": ["群の項目がない版や、macroのない版は、系列なしとして扱う", "各系列を検査して作る"],
#   "引数": {"meta": "読み込み済みの版の情報"},
#   "戻り値": {"specs": "系列の設定の一覧(保存した順)"},
#   "エラー": {"ValueError": "系列の項目が不正"}
# }
def macro_specs(meta: dict) -> list[MacroSpec]:
    saved = meta.get("macro", [])
    if not isinstance(saved, list):
        raise ValueError("macro は一覧にします")
    return [spec_from_dict(item) for item in saved]


# {
#   "責務": {"version_macro": "版に保存した系列の日足を、学習と同じ読み方で読み込む"},
#   "処理": ["群にmacroがなければ読まない", "版の系列を、指定の期間でload_macroに渡す"],
#   "引数": {
#     "meta": "版の情報", "store": "日足の保存先", "start_ms": "読む足の開始の下限",
#     "end_ms": "読む足の開始の上限(含まない)"
#   },
#   "戻り値": {"macro": "日足の系列の表。群にmacroがなければNone"},
#   "エラー": {"ValueError": "系列の項目が不正、日足がない系列がある"},
#   "補足": ["今の設定ではなく、版に保存した系列を使います。学習と予測で同じ列にするためです"]
# }
def version_macro(
    meta: dict, store: Store, start_ms: int, end_ms: int
) -> dict[str, DailySeries] | None:
    if "macro" not in _feature_groups(meta):
        return None
    return load_macro(store, macro_specs(meta), start_ms, end_ms)


# {
#   "責務": {"macro_window": "最新の予測に使う、外部市場の日足の読み込みの期間を返す"},
#   "処理": ["価格の履歴の期間より、日足の先読み分だけ前から現在までにする"],
#   "引数": {"meta": "版の情報", "now_ms": "予測の時刻"},
#   "戻り値": ["開始(含む)", "終わり"]
# }
def macro_window(meta: dict, now_ms: int) -> tuple[int, int]:
    return now_ms - _history_ms(meta) - LEAD_MS, now_ms


# {
#   "責務": {"_feature_groups": "版の情報から、特徴に足した群の名前を取り出す"},
#   "処理": ["群の項目がない版は、群を足していない版として扱う"],
#   "引数": {"meta": "読み込み済みの版の情報"},
#   "戻り値": {"groups": "群の名前の一覧"}
# }
def _feature_groups(meta: dict) -> list[str]:
    return meta.get("feature_groups", [])


# {
#   "責務": {"_check_meta": "保存する情報の項目と値の形を調べる"},
#   "処理": [
#     "必要な項目があるか調べる",
#     "名前に使う銘柄と時間幅、予測の間隔を調べる",
#     "入力の項目と、他の銘柄の対応を調べる",
#     "特徴の群が、今のコードが知る群の一覧か調べる"
#   ],
#   "引数": {"meta": "版の情報"},
#   "戻り値": [],
#   "エラー": {"ValueError": "項目がないか、値が不正。方式がDECISIONSにない場合を含む"}
# }
def _check_meta(meta: dict) -> None:
    missing = [key for key in _META_KEYS if key not in meta]
    if missing:
        raise ValueError(f"情報の項目がありません: {', '.join(missing)}")
    if not _is_name(meta["symbol"]):
        raise ValueError(f"銘柄を名前に使えません: {meta['symbol']!r}")
    for key in ("horizon_min", "step_min"):
        if type(meta[key]) is not int or meta[key] <= 0:
            raise ValueError(f"{key} は正の整数にします: {meta[key]!r}")
    if not isinstance(meta["config"], dict):
        raise ValueError("config は表にします")
    if not _is_groups(meta["feature_groups"]):
        raise ValueError(f"feature_groups は特徴の群の一覧にします: {meta['feature_groups']!r}")
    inputs = meta["input"]
    if not isinstance(inputs, dict) or any(key not in inputs for key in _INPUT_KEYS):
        raise ValueError(f"input には次の項目が必要です: {', '.join(_INPUT_KEYS)}")
    if not isinstance(inputs["spread_tables"], dict):
        raise ValueError("input の spread_tables は表にします")
    others, mapping = meta["others"], inputs["others"]
    if not isinstance(others, list | tuple) or not isinstance(mapping, dict):
        raise ValueError("others は一覧、input の others は表にします")
    if set(others) != set(mapping):
        raise ValueError(f"他の銘柄と入力の対応が合いません: {others}, {mapping}")
    if meta["decision"] not in DECISIONS:
        raise ValueError(f"建てる判定の方式が不明です: {meta['decision']!r}")


# {
#   "責務": {"_check_compatible": "保存した情報が、今のコードとライブラリに合うか調べる"},
#   "処理": [
#     "版の形式の番号が同じか調べる",
#     "ライブラリの版が同じか調べる。tcnの版はPyTorchの版も調べる",
#     "特徴の計算方法の版番号が同じか調べる",
#     "今のコードが他の銘柄と外部市場の系列から作る特徴の名前と、一覧が同じか調べる",
#     "特徴の群が、今のコードが知る群の一覧か調べる",
#     "今のコードが他の銘柄と群から作る特徴の名前と、一覧が同じか調べる",
#     "建てる判定の方式があり、今のコードが知る方式か調べる"
#   ],
#   "引数": {"meta": "読み込んだ情報", "version": "エラーに表示する版の名前"},
#   "戻り値": [],
#   "エラー": {
#     "ModelMismatch": "形、各番号、ライブラリの版、特徴の違い。方式がない。tcnでPyTorchがない"
#   }
# }
def _check_compatible(meta: object, version: str) -> None:
    if not isinstance(meta, dict):
        raise ModelMismatch(f"情報の形が違います: {version}")
    # 古い形式の版は番号を持たず、模型の組の構成が違う
    if meta.get("model_format") != MODEL_FORMAT:
        raise ModelMismatch(f"版の形式の番号が違います: {version}: {meta.get('model_format')}")
    saved = meta.get("versions")
    sequential = meta.get("method") == SEQUENCE_METHOD or (
        isinstance(saved, dict) and "torch" in saved
    )
    try:
        current = _library_versions(sequential)
    except TorchMissing as error:
        raise ModelMismatch(f"版を読み込めません: {version}: {error}") from error
    if saved != current:
        raise ModelMismatch(f"ライブラリの版が違います: {version}: {saved}")
    # 名前が同じでも計算方法が違うと値が変わるので、版番号がない版も読まない
    if meta.get("feature_version") != FEATURE_VERSION:
        raise ModelMismatch(
            f"特徴の計算方法の版番号が違います: {version}: {meta.get('feature_version')}"
        )
    others = meta.get("others")
    if not isinstance(others, list) or not all(isinstance(name, str) for name in others):
        raise ModelMismatch(f"他の銘柄の一覧が不正です: {version}")
    groups = meta.get("feature_groups")
    if not _is_groups(groups):
        raise ModelMismatch(f"特徴の群の一覧が不正です: {version}")
    try:
        names = list(feature_names(others, groups, macro_specs(meta)))
    except ValueError as error:
        raise ModelMismatch(f"特徴の群が不正です: {version}: {error}") from error
    if meta.get("features") != names:
        raise ModelMismatch(f"特徴の一覧が違います: {version}")
    if meta.get("decision") not in DECISIONS:
        raise ModelMismatch(f"建てる判定の方式がないか不明です: {version}: {meta.get('decision')}")


# {
#   "責務": {"_library_versions": "模型の読み書きに影響するライブラリの版を返す"},
#   "処理": ["numpyとscikit-learnの版を集める", "指定があればPyTorchを読み込んで版を足す"],
#   "引数": {"with_torch": "TrueならPyTorchの版も含める"},
#   "戻り値": {"versions": "ライブラリ名と版の対応"},
#   "エラー": {"TorchMissing": "PyTorchの版が必要で、PyTorchがない"}
# }
def _library_versions(with_torch: bool = False) -> dict[str, str]:
    versions = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
    if with_torch:
        versions["torch"] = str(require_torch().__version__)
    return versions


# {
#   "責務": {"_is_groups": "値が、今のコードが知る特徴の群の一覧か調べる"},
#   "処理": ["一覧で、全部が知っている群の名前か調べる"],
#   "引数": {"value": "調べる値"},
#   "戻り値": {"ok": "使える場合はTrue。空の一覧も使える"}
# }
def _is_groups(value: object) -> bool:
    return isinstance(value, list | tuple) and all(
        isinstance(name, str) and name in FEATURE_GROUPS for name in value
    )


# {
#   "責務": {"_is_name": "値をフォルダの名前の1部分として使えるか調べる"},
#   "処理": ["文字列で、使える文字だけで、点が2つ続かないか調べる"],
#   "引数": {"value": "調べる値"},
#   "戻り値": {"ok": "使える場合はTrue"}
# }
def _is_name(value: object) -> bool:
    return isinstance(value, str) and bool(_NAME.fullmatch(value)) and ".." not in value


# {
#   "責務": {"_create_directory": "まだないフォルダを作る"},
#   "処理": ["指定の名前で作る", "同じ名前があれば、2からの番号を付けて作り直す"],
#   "引数": {"root": "作る場所", "name": "基本の名前"},
#   "戻り値": {"directory": "この呼び出しで作ったフォルダ"},
#   "副作用": {"ファイル": "フォルダを作る"}
# }
def _create_directory(root: Path, name: str) -> Path:
    for number in count(1):
        directory = root / (name if number == 1 else f"{name}_{number}")
        try:
            directory.mkdir()
        except FileExistsError:
            continue
        return directory
