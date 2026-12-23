# {
#   "責務": {"promotion_ledger": "昇格の判定に要る登録台帳(版ID、試行の記録、確認期間の登録と一度だけの消費、版の日次の列)を1つのファイルで永続化する"},
#   "補足": [
#     "台帳は1ファイル(JSON Lines)。1行が1件の記録で、追記のみ行い、書き換えない",
#     "読み書きは排他ロックの中で行う。台帳が壊れている、または読めない時は LedgerError にする",
#     "呼ぶ側は LedgerError を欠損として扱う(不合格になる。合格にはしない)",
#     "台帳の値は設計書(docs/features/symbol-promotion.md)の定義だけで作る。値を推定して埋めない",
#     "試行の数の定義は、台帳の試行の記録の件数。同じ行の別の期間や設定の評価し直しも1件として数える"
#   ]
# }
import json
import logging
import math
import statistics
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

from fx_trader.ledger.records import Trade
from fx_trader.locks import AlreadyRunning, single_instance
from fx_trader.modes.criteria import (
    C6_METHOD_DSR,
    HOLDOUT_FIRST_DAY,
    check_series,
    version_id,
)
from fx_trader.modes.promotion import FrozenSeries, Holdout, ModeData
from fx_trader.modes.state import ModeState

_logger = logging.getLogger(__name__)

# 台帳の記録の種類
KIND_VERSION = "version"
KIND_TRIAL = "trial"
KIND_HOLDOUT = "holdout"
KIND_CLAIM = "claim"
KIND_SERIES = "series"
_KINDS = (KIND_VERSION, KIND_TRIAL, KIND_HOLDOUT, KIND_CLAIM, KIND_SERIES)
# ロックの待ち: 最大この回数、この秒数ごとに取り直す
_LOCK_TRIES = 50
_LOCK_WAIT_S = 0.1


# {
#   "責務": {"LedgerError": "台帳が読めない、書けない、登録の条件を満たさないことを表す"},
#   "フィールド": {}
# }
class LedgerError(Exception):
    pass


# {
#   "責務": {"LedgerBroken": "台帳のファイルが壊れていて、読み取った内容を信用できないことを表す"},
#   "フィールド": {}
# }
class LedgerBroken(LedgerError):
    pass


# {
#   "責務": {"LedgerConflict": "同じ版や同じ確認期間で、内容の違う登録をしようとしたことを表す"},
#   "フィールド": {}
# }
class LedgerConflict(LedgerError):
    pass


# {
#   "責務": {"HoldoutSpent": "確認期間をすでに使ったため、もう一度判定に使えないことを表す"},
#   "フィールド": {}
# }
class HoldoutSpent(LedgerError):
    pass


# 版の内容(設計)に入れる、模型の情報の項目。学習の結果(期間、評価の数字、採否)、
# ライブラリの版、入力の価格の表は入れない。同じ設計で学び直しても版IDが変わらないようにする。
# 費用の条件は config(手数料・スリッページ)と trading_venue に含まれる
DESIGN_KEYS = (
    "symbol",
    "source",
    "horizon_min",
    "step_min",
    "method",
    "decision",
    "feature_groups",
    "features",
    "macro",
    "config",
    "others",
    "trading_venue",
)


# {
#   "責務": {"design_of": "模型の情報から、版IDの元になる設計の内容だけを取り出す"},
#   "処理": ["DESIGN_KEYS の項目を、模型の情報から順に取り出す。学習の結果は含めない"],
#   "引数": {"meta": "模型の情報(meta.json の内容)"},
#   "戻り値": {"design": "設計の内容の辞書"},
#   "エラー": {"ValueError": "設計の項目が1つでも無い"}
# }
def design_of(meta: Mapping[str, object]) -> dict:
    missing = [key for key in DESIGN_KEYS if key not in meta]
    if missing:
        raise ValueError(f"設計の項目がありません: {', '.join(missing)}")
    return {key: meta[key] for key in DESIGN_KEYS}


# {
#   "責務": {"ledger_version_of": "模型の情報から、登録台帳の版IDを作る。登録と判定の両方がこれを使う"},
#   "処理": ["design_of で設計の内容を取り、version_id で版IDにする"],
#   "引数": {"meta": "模型の情報(meta.json の内容)"},
#   "戻り値": {"version": "版ID(16文字の16進)"},
#   "エラー": {"ValueError": "設計の項目が無い、または内容がJSONにできない"}
# }
def ledger_version_of(meta: Mapping[str, object]) -> str:
    return version_id(design_of(meta))


# {
#   "責務": {"_check_int": "日の番号として使える整数かを調べる"},
#   "引数": {"value": "調べる値", "name": "項目の名前"},
#   "戻り値": {"value": "整数"},
#   "エラー": {"ValueError": "整数でない、または負"}
# }
def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name}は0以上の整数にします: {value!r}")
    return value


# {
#   "責務": {"_check_text": "記録に入れる文字の項目が空でないかを調べる"},
#   "引数": {"value": "調べる値", "name": "項目の名前"},
#   "戻り値": {"value": "文字"},
#   "エラー": {"ValueError": "文字でない、または空"}
# }
def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}は空でない文字にします: {value!r}")
    return value


# {
#   "責務": {"_parse": "台帳の1行を記録にする。壊れていれば台帳全体が壊れたものとして扱う"},
#   "引数": {"line": "1行の文字", "number": "行番号(エラーの表示用)"},
#   "戻り値": {"record": "記録(辞書)"},
#   "エラー": {"LedgerBroken": "JSONでない、種類が知らない、必要な項目がない"}
# }
def _parse(line: str, number: int) -> dict:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as error:
        raise LedgerBroken(f"台帳の{number}行目がJSONではありません") from error
    if not isinstance(record, dict) or record.get("kind") not in _KINDS:
        raise LedgerBroken(f"台帳の{number}行目の種類が不正です")
    return record


# {
#   "責務": {"_summary": "記録から、C6の試行の数と試行間のシャープの分散を作る"},
#   "処理": [
#     "試行の記録の件数を試行の数にする(0件なら無い扱い)",
#     "試行のシャープの標本分散(不偏)を作る。2件未満なら無い扱い"
#   ],
#   "引数": {"records": "台帳の記録"},
#   "戻り値": {"trials": "試行の数(0件ならNone)", "var_sr": "試行間の分散(無ければNone)"}
# }
def _summary(records: Sequence[dict]) -> tuple[int | None, float | None]:
    sharpes = [float(item["sharpe"]) for item in records if item["kind"] == KIND_TRIAL]
    if not sharpes:
        return None, None
    var = statistics.variance(sharpes) if len(sharpes) >= 2 else None
    return len(sharpes), var


# {
#   "責務": {"_c6_method": "版の登録内容に固定したC6の手法を、記録から取る"},
#   "処理": [
#     "版の登録の内容に c6_method があれば、その値を返す(dsr か spa 以外の値はそのまま返し、判定で欠損になる)",
#     "版の登録が無い、または c6_method が無ければ dsr"
#   ],
#   "引数": {"records": "台帳の記録", "version": "版ID"},
#   "戻り値": {"method": "C6の手法の名前"}
# }
def _c6_method(records: Sequence[dict], version: str) -> str:
    for item in records:
        if item["kind"] == KIND_VERSION and item["version"] == version:
            return str(dict(item["content"]).get("c6_method", C6_METHOD_DSR))
    return C6_METHOD_DSR


# {
#   "責務": {"_registration": "銘柄と版の確認期間の登録を、記録から探す"},
#   "引数": {"records": "台帳の記録", "symbol": "銘柄", "version": "版"},
#   "戻り値": {"found": "登録の記録。無ければNone"}
# }
def _registration(records: Sequence[dict], symbol: str, version: str) -> dict | None:
    for item in records:
        if item["kind"] == KIND_HOLDOUT and item["symbol"] == symbol and item["version"] == version:
            return item
    return None


# {
#   "責務": {"_spent": "確認期間をすでに判定に使ったかを調べる"},
#   "引数": {"records": "台帳の記録", "symbol": "銘柄", "version": "版", "period": "確認期間ID"},
#   "戻り値": {"spent": "使用済みならTrue"}
# }
def _spent(records: Sequence[dict], symbol: str, version: str, period: str) -> bool:
    return any(
        item["kind"] == KIND_CLAIM
        and item["symbol"] == symbol
        and item["version"] == version
        and item["period"] == period
        for item in records
    )


# {
#   "責務": {"_series_of": "版の日次の列を記録から取り出し、使えるものだけを返す"},
#   "処理": [
#     "版の列の記録がちょうど1件でなければ無い扱い",
#     "銘柄が版の登録と違う、値や日の順が壊れている、保留期間の日を含む列は使わない(警告を出す)",
#     "登録済みの確認期間の始め以降の日を含む列は使わない(後から確認期間を登録した場合の守り)"
#   ],
#   "引数": {"records": "台帳の記録", "version": "版ID"},
#   "戻り値": {"series": "取引日の番号から円へ。使えなければNone"}
# }
def _series_of(records: Sequence[dict], version: str) -> dict[int, float] | None:
    found = [i for i in records if i["kind"] == KIND_SERIES and i.get("version") == version]
    if not found:
        return None
    symbols = [
        i["symbol"] for i in records if i["kind"] == KIND_VERSION and i["version"] == version
    ]
    try:
        if len(found) != 1 or found[0]["symbol"] not in symbols:
            raise ValueError("版の列は1件で、銘柄が版の登録と同じである必要があります")
        days = found[0]["days"]
        series = check_series(days, HOLDOUT_FIRST_DAY)
        if list(series) != [day for day, _ in days]:
            raise ValueError("日が昇順ではありません")
        held = _registration(records, found[0]["symbol"], version)
        if held is not None and max(series) >= held["first_day"]:
            raise ValueError("列が確認期間と重なっています")
    except (KeyError, TypeError, ValueError) as error:
        _logger.warning("版%sの日次の列は使いません: %s", version, error)
        return None
    return series


# {
#   "責務": {"_other_series": "SPA用に、候補以外の試行の版の列を、候補と同じ日の順で集める"},
#   "処理": [
#     "試行の記録にある版のうち、候補以外の版を重複なく取る",
#     "列が無い、または日の集合が候補と違う版が1つでもあれば、試行を落とさずNoneにする"
#   ],
#   "引数": {"records": "台帳の記録", "version": "候補の版ID", "days": "候補の列の日(昇順)"},
#   "戻り値": {"others": "系列の組。揃わなければNone"}
# }
def _other_series(
    records: Sequence[dict], version: str, days: Sequence[int]
) -> tuple[tuple[float, ...], ...] | None:
    versions = dict.fromkeys(i["version"] for i in records if i["kind"] == KIND_TRIAL)
    others = []
    for other in versions:
        if other == version:
            continue
        series = _series_of(records, other)
        if series is None or list(series) != list(days):
            return None
        others.append(tuple(series.values()))
    return tuple(others) or None


# {
#   "責務": {"_Exists": "同じ登録がすでにあることを、追記せず終えるための内部の例外"},
#   "フィールド": {}
# }
class _Exists(Exception):
    pass


# {
#   "責務": {"PromotionLedger": "昇格の登録台帳の1ファイルを読み書きする"},
#   "フィールド": {"path": "台帳のファイルの場所"}
# }
class PromotionLedger:
    # {
    #   "責務": {"__init__": "台帳の場所を決める。ファイルはまだ作らない"},
    #   "引数": {"path": "台帳のファイルの場所"},
    #   "戻り値": []
    # }
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    # {
    #   "責務": {"_locked": "台帳のロックを取って、その中の処理を行う"},
    #   "処理": [
    #     "別のファイルのロックを、一定回数まで短い間隔で取り直す",
    #     "取れなければ台帳がロックされたままとして LedgerError にする"
    #   ],
    #   "戻り値": {"guard": "with文で使う文脈"},
    #   "エラー": {"LedgerError": "一定時間ロックを取れなかった"}
    # }
    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        guard = self.path.with_name(self.path.name + ".lock")
        stack = ExitStack()
        for _ in range(_LOCK_TRIES):
            try:
                stack.enter_context(single_instance(guard))
                break
            except AlreadyRunning:
                time.sleep(_LOCK_WAIT_S)
        else:
            raise LedgerError("昇格の台帳がロックされたままです")
        with stack:
            yield

    # {
    #   "責務": {"_read_locked": "台帳の全記録を読む。ロックの中で呼ぶ"},
    #   "処理": [
    #     "ファイルが無ければ空の台帳として扱う",
    #     "1行ずつ読み、1行でも壊れていれば台帳全体を壊れたものとして扱う"
    #   ],
    #   "戻り値": {"records": "記録の一覧(書いた順)"},
    #   "エラー": {"LedgerBroken": "壊れている", "LedgerError": "読めない"}
    # }
    def _read_locked(self) -> list[dict]:
        if not self.path.exists():
            return []
        try:
            text = self.path.read_text(encoding="utf-8")
        except OSError as error:
            raise LedgerError(f"昇格の台帳を読めません: {error}") from error
        records = []
        for number, line in enumerate(text.splitlines(), start=1):
            if line.strip():
                records.append(_parse(line, number))
        return records

    # {
    #   "責務": {"read": "台帳の全記録を、ロックを取って読む"},
    #   "処理": ["ロックを取り、_read_locked で読む"],
    #   "戻り値": {"records": "記録の一覧"},
    #   "エラー": {"LedgerError": "壊れている、読めない、ロックが取れない"}
    # }
    def read(self) -> list[dict]:
        with self._locked():
            return self._read_locked()

    # {
    #   "責務": {"_append": "1件の記録を、台帳の末尾に書く。ロックの中で検査と追記を行う"},
    #   "処理": [
    #     "ロックを取り、台帳を読み直す(壊れていれば止める)",
    #     "検査の関数が例外を返さなければ、1行を追記して閉じる"
    #   ],
    #   "引数": {
    #     "record": "書く記録", "check": "書く前に台帳を見て、登録できるか調べる関数(記録の一覧を受け取る)"
    #   },
    #   "戻り値": [],
    #   "副作用": {"ファイル": "台帳に1行追記する"}
    # }
    def _append(self, record: dict, check) -> None:
        with self._locked():
            records = self._read_locked()
            check(records)
            record = {**record, "at": int(time.time_ns() // 1_000_000)}
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False)
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError as error:
                raise LedgerError(f"昇格の台帳に書けません: {error}") from error

    # {
    #   "責務": {"register_version": "設計の内容を版として登録し、版IDを返す"},
    #   "処理": [
    #     "内容から版IDを作る",
    #     "同じ版IDが同じ銘柄と内容で登録済みなら何もせず返す",
    #     "同じ版IDで内容か銘柄が違えば拒否する。無ければ追記する"
    #   ],
    #   "引数": {"symbol": "銘柄", "content": "設計の内容"},
    #   "戻り値": {"version": "版ID"},
    #   "エラー": {"LedgerConflict": "同じ版IDで内容が違う", "ValueError": "銘柄が空、内容が不正"}
    # }
    def register_version(self, symbol: str, content: Mapping[str, object]) -> str:
        name = _check_text(symbol, "銘柄")
        found = version_id(content)
        stored = {"kind": KIND_VERSION, "symbol": name, "version": found, "content": dict(content)}

        def check(records: list[dict]) -> None:
            for item in records:
                if item["kind"] == KIND_VERSION and item["version"] == found:
                    if item["symbol"] != name or item["content"] != stored["content"]:
                        raise LedgerConflict(f"同じ版IDで内容が違います: {found}")
                    raise _Exists

        try:
            self._append(stored, check)
        except _Exists:
            pass
        return found

    # {
    #   "責務": {"register_trial": "試行を1件、台帳に記録する"},
    #   "処理": ["版が登録済みか調べ、シャープが有限の数か調べる", "1件追記する"],
    #   "引数": {"key": "銘柄・足・予想の型・手法の組み合わせ", "version": "版ID", "sharpe": "試行のシャープ"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "試行の記録を1件追記する"},
    #   "エラー": {"LedgerError": "版が未登録", "ValueError": "シャープが有限でない"}
    # }
    def register_trial(self, key: str, version: str, sharpe: float) -> None:
        name = _check_text(key, "試行の鍵")
        value = float(sharpe)
        if not math.isfinite(value):
            raise ValueError(f"シャープは有限の数にします: {sharpe!r}")

        def check(records: list[dict]) -> None:
            if not any(
                item["kind"] == KIND_VERSION and item["version"] == version for item in records
            ):
                raise LedgerError(f"版が登録されていません: {version}")

        self._append({"kind": KIND_TRIAL, "key": name, "version": version, "sharpe": value}, check)

    # {
    #   "責務": {"register_series": "版の日次の列(歩進検証の費用の後の円)を、一度だけ登録する"},
    #   "処理": [
    #     "重複、有限でない値、今日以降の日、保留期間(2026-08-29以降)の日を拒否する",
    #     "版が同じ銘柄で登録済みで、確認期間の始め以降の日が無いか調べる",
    #     "同じ内容の列が既にあれば何もせず、違う内容なら拒否する(上書きしない)"
    #   ],
    #   "引数": {
    #     "symbol": "銘柄", "version": "版ID", "rows": "(取引日の番号, 円)の一覧",
    #     "today": "今日の取引日の番号"
    #   },
    #   "戻り値": [],
    #   "副作用": {"ファイル": "列の記録を1件追記する"},
    #   "エラー": {
    #     "ValueError": "列の内容が不正",
    #     "LedgerError": "版が未登録か銘柄が違う、確認期間と重なる",
    #     "LedgerConflict": "別の列が登録済み"
    #   }
    # }
    def register_series(
        self, symbol: str, version: str, rows: Iterable[Sequence[object]], today: int
    ) -> None:
        name = _check_text(symbol, "銘柄")
        series = check_series(rows, min(_check_int(today, "今日の日"), HOLDOUT_FIRST_DAY))
        days = [[day, yen] for day, yen in series.items()]

        def check(records: list[dict]) -> None:
            if not any(
                item["kind"] == KIND_VERSION
                and item["version"] == version
                and item["symbol"] == name
                for item in records
            ):
                raise LedgerError(f"{name}の版が登録されていません: {version}")
            held = _registration(records, name, version)
            if held is not None and max(series) >= held["first_day"]:
                raise LedgerError("日次の列が確認期間と重なっています")
            for item in records:
                if item["kind"] == KIND_SERIES and item["version"] == version:
                    if item["symbol"] == name and item["days"] == days:
                        raise _Exists
                    raise LedgerConflict(f"版{version}の日次の列は登録済みです。上書きできません")

        try:
            self._append(
                {"kind": KIND_SERIES, "symbol": name, "version": version, "days": days}, check
            )
        except _Exists:
            pass

    # {
    #   "責務": {"register_holdout": "銘柄と版の確認期間を、判定の前に固定して登録する"},
    #   "処理": [
    #     "版が登録済みで、期間の日が整数で始まりが終わり以下か調べる",
    #     "同じ銘柄と版に別の期間があれば拒否する(期間の選び直しを防ぐ)",
    #     "同じ内容の登録が既にあれば何もしない"
    #   ],
    #   "引数": {
    #     "symbol": "銘柄", "version": "版ID", "period": "確認期間ID",
    #     "first_day": "始めの取引日の番号", "last_day": "終わりの取引日の番号"
    #   },
    #   "戻り値": [],
    #   "副作用": {"ファイル": "登録の記録を1件追記する"},
    #   "エラー": {"LedgerError": "版が未登録", "LedgerConflict": "別の期間が登録済み"}
    # }
    def register_holdout(
        self, symbol: str, version: str, period: str, first_day: int, last_day: int
    ) -> None:
        name = _check_text(symbol, "銘柄")
        label = _check_text(period, "確認期間ID")
        first = _check_int(first_day, "始めの日")
        last = _check_int(last_day, "終わりの日")
        if first > last:
            raise ValueError("確認期間は始めが終わり以下にします")
        record = {
            "kind": KIND_HOLDOUT,
            "symbol": name,
            "version": version,
            "period": label,
            "first_day": first,
            "last_day": last,
        }

        def check(records: list[dict]) -> None:
            if not any(
                item["kind"] == KIND_VERSION and item["version"] == version for item in records
            ):
                raise LedgerError(f"版が登録されていません: {version}")
            found = _registration(records, name, version)
            if found is None:
                return
            if (
                found["period"] == label
                and found["first_day"] == first
                and found["last_day"] == last
            ):
                raise _Exists
            raise LedgerConflict(
                f"{name}の版{version}には確認期間が登録済みです。選び直しはできません"
            )

        try:
            self._append(record, check)
        except _Exists:
            pass

    # {
    #   "責務": {"claim_holdout": "確認期間を判定に使ったことを記録する。一度だけ、終わった期間だけ"},
    #   "処理": [
    #     "登録済みで、期間が終わっていることを調べる(終わりの翌日以降)",
    #     "同じ期間を使用済みなら HoldoutSpent にする",
    #     "使用の記録を1件追記する"
    #   ],
    #   "引数": {"symbol": "銘柄", "version": "版ID", "period": "確認期間ID", "today": "今日の取引日の番号"},
    #   "戻り値": [],
    #   "副作用": {"ファイル": "使用の記録を1件追記する"},
    #   "エラー": {
    #     "LedgerError": "登録が無い、期間がまだ終わっていない",
    #     "HoldoutSpent": "同じ期間をすでに使った"
    #   }
    # }
    def claim_holdout(self, symbol: str, version: str, period: str, today: int) -> None:
        name = _check_text(symbol, "銘柄")

        def check(records: list[dict]) -> None:
            found = _registration(records, name, version)
            if found is None or found["period"] != period:
                raise LedgerError(f"確認期間が登録されていません: {name} {version} {period}")
            if found["last_day"] > today - 1:
                raise LedgerError("確認期間がまだ終わっていません")
            if _spent(records, name, version, period):
                raise HoldoutSpent(f"確認期間はすでに使いました: {name} {version} {period}")

        self._append(
            {"kind": KIND_CLAIM, "symbol": name, "version": version, "period": period}, check
        )


# {
#   "責務": {"build_mode_data": "台帳の値と取引から、昇格の判定に渡す成績の元を作る"},
#   "処理": [
#     "台帳を読み、試行の数と分散を作る。台帳が無い・壊れている時は無い扱いにする",
#     "銘柄ごとに、版の日次の列(使えるもの)を、SPA用の他の試行の系列と一緒に渡す",
#     "銘柄ごとに、版の確認期間が登録済みで未使用なら、確認期間の結果として渡す",
#     "台帳が読めない時は、警告を出して、試行と確認期間を無い扱いにする(不合格になる)"
#   ],
#   "引数": {
#     "ledger": "台帳。Noneなら台帳を使わない", "trades": "仮想の取引(全口座ぶん)",
#     "pairs": "(予測, 結果)の一覧", "open_days": "市場が開いた取引日の関数",
#     "state": "運用モードの状態", "symbols": "扱う銘柄",
#     "model_ids": "運用の版の名前から台帳の版IDへの対応",
#     "paper_trades": "paperの口座の取引(C7だけが使う)。無ければNone"
#   },
#   "戻り値": {"data": "成績の元"}
# }
def build_mode_data(
    ledger: PromotionLedger | None,
    *,
    trades: Sequence[Trade],
    pairs,
    open_days,
    state: ModeState,
    symbols: Sequence[str],
    model_ids: Mapping[str, str] | None = None,
    paper_trades: Sequence[Trade] | None = None,
) -> ModeData:
    trials: int | None = None
    var_sr: float | None = None
    holdouts: dict[str, Holdout] = {}
    methods: dict[str, str] = {}
    frozen: dict[str, FrozenSeries] = {}
    # 運用モードの版の名前から、台帳の版IDへの対応。対応が無い版は台帳を引けないので確認期間は無い扱い
    ids = model_ids or {}
    if ledger is not None:
        try:
            records = ledger.read()
            trials, var_sr = _summary(records)
            for symbol in symbols:
                name = state.model_of(symbol)[1]
                if name is None or name not in ids:
                    continue
                ledger_id = ids[name]
                methods[symbol] = _c6_method(records, ledger_id)
                series = _series_of(records, ledger_id)
                if series is not None:
                    others = _other_series(records, ledger_id, list(series))
                    frozen[symbol] = FrozenSeries(name, series, others)
                found = _registration(records, symbol, ledger_id)
                if found is None or _spent(records, symbol, ledger_id, found["period"]):
                    continue
                holdouts[symbol] = Holdout(
                    name,
                    found["first_day"],
                    found["last_day"],
                    trades,
                    found["period"],
                    ledger_id,
                )
        except LedgerError as error:
            _logger.warning("昇格の台帳を使えません。C6とC9は欠損として扱います: %s", error)
            trials, var_sr, holdouts, methods, frozen = None, None, {}, {}, {}
    return ModeData(
        trades,
        pairs,
        open_days,
        trials=trials,
        var_sr=var_sr,
        holdouts=holdouts,
        c6_methods=methods,
        frozen=frozen,
        paper_trades=paper_trades,
    )
