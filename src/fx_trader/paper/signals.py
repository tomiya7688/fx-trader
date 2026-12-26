# {
#   "責務": {"paper.signals": "取引日の版の一覧を決め、記録中の価格と版を保持して予測に使う"},
#   "補足": [
#     "版の一覧は、取引日の始め(日本時間7時)より前の試行と、前の取引日までの日の記録で決めます。",
#     "新しい組み合わせは候補の口座で比べてから、判定の口座に入れ替えます",
#     "対応していない条件の組み合わせは、別の条件に置き換えずに使いません",
#     "日の途中で再起動しても同じ一覧になります",
#     "予測の計算はregistryのpredict_from_seriesです",
#     "価格の履歴は、USBのドライブを毎分読まないようにメモリに保持し、照合の後に作り直します",
#     "約定の足がある取得元は、学習と同じく約定の足に版の仮定のスプレッドを付けて使います",
#     "約定の足がまだない分は、板の記録の処理がそろえた記録中の約定の足を使います",
#     "そろわない分は気配の中値で埋めます",
#     "学習と同じと確かめていない入力(欠けか照合の未合格)をInputBarsのquote_tailで返します",
#     "模型は、模型のファイルの大きさで見積もったメモリの上限まで保持します"
#   ]
# }
import logging
import sqlite3
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, fields
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import numpy as np

from fx_trader.live_bars import LiveBarStore
from fx_trader.models import MINUTE_MS
from fx_trader.paper.account import (
    CANDIDATE,
    ENTRY_RATE_MAX_AGE_MS,
    JUDGE,
    RESEARCH,
    symbol_account,
)
from fx_trader.predict.config import POSITION_MODES, PredictConfig
from fx_trader.predict.execution import Plan
from fx_trader.predict.features import HISTORY_MS
from fx_trader.predict.models import SEQUENCE_METHOD, ModelBundle
from fx_trader.predict.portfolio import Options, _rate_pair
from fx_trader.predict.registry import (
    LiveSignal,
    check_version,
    load_model,
    model_file_bytes,
    predict_from_series,
)
from fx_trader.predict.sequence import require_torch
from fx_trader.predict.series import Series, load_series, with_assumed_spread
from fx_trader.predict.sessions import TRADING_DAY_SHIFT_MS
from fx_trader.sources import bitflyer, gmo
from fx_trader.storage import Store

__all__ = [
    "DayPlan",
    "InputBars",
    "JudgeChoice",
    "LiveRates",
    "LiveSignal",
    "ModelCache",
    "PlannedVersion",
    "SeriesCache",
    "combined_input",
    "day_plan",
    "judge_portfolio",
    "predict_from_series",
]

_DAY_MS = 86_400_000
# 保持する足の期間。予測に使う期間(40日と間隔の分)より長くする
_KEEP_MS = HISTORY_MS + _DAY_MS
# 足がまだない銘柄を読み直す時に、前の読み取りの終わりからさかのぼる幅
_LATE_MS = 60 * MINUTE_MS
# 記録中の約定の足で、毎回読み直す直近の長さ。分の確定の後に変わる分と、後からそろう分を読むため
LIVE_REREAD_MS = 300_000
_logger = logging.getLogger("fx_trader.paper")
# 組み合わせの試行の版の行で、読める項目。他の項目がある条件は、対応していないとする
_ROW_KEYS = frozenset(
    (
        "version",
        "symbol",
        "source",
        "horizon_min",
        "method",
        "decision",
        "venue",
        "venue_symbol",
        # 費用を決める取引先名と、学習の品質の印。仮想取引は使わない記録の項目
        "trade_venue",
        "reference",
        *(item.name for item in fields(Options)),
    )
)
# 数え方の記録がない以前の試行の数え方
_OLD_POSITION_MODE = "symbol"
# 仮想取引が価格を読み、建てられる取得元
_PAPER_SOURCES = frozenset((gmo.FX_SOURCE, gmo.CRYPTO_SOURCE, bitflyer.SOURCE))
# 判定の口座に版がない日がこの数だけ続けば、動かない組み合わせと扱う
_IDLE_DAYS = 2


# {
#   "責務": {"InputBars": "予測の入力の足の出所を保持する"},
#   "フィールド": {
#     "trade_source": "約定の足がある取得元ならTrue",
#     "trade_ms": "入力の最後の約定の足の開始。入力に約定の足がなければNone",
#     "quote_tail": "約定の足がある取得元の入力が、学習と同じと確かめていなければTrue"
#   },
#   "補足": [
#     "記録中の約定の足を読まない場合は、気配の中値の足が混じればTrueです",
#     "読む場合は、最後の確定した足より後にそろっていない分(気配の足がない分も)があるか、",
#     "記録中の足を使い、その銘柄が照合で合格していなければTrueです"
#   ]
# }
@dataclass(frozen=True)
class InputBars:
    trade_source: bool
    trade_ms: int | None
    quote_tail: bool


# {
#   "責務": {"combined_input": "1回の予測で使う全部の銘柄の入力の出所を、1つにまとめる"},
#   "処理": [
#     "約定の足がある取得元の入力だけを選ぶ。なければ気配の入力にする",
#     "どれかに気配の足が混じれば、混じるとする",
#     "最後の約定の足は、銘柄の中で最も古いものにする。約定の足がない銘柄があればNone"
#   ],
#   "引数": {"inputs": "銘柄ごとの入力の出所"},
#   "戻り値": {"combined": "まとめた出所"}
# }
def combined_input(inputs: Sequence[InputBars]) -> InputBars:
    traded = [item for item in inputs if item.trade_source]
    if not traded:
        return InputBars(False, None, False)
    ends = [item.trade_ms for item in traded]
    oldest = None if None in ends else min(ends)
    return InputBars(True, oldest, any(item.quote_tail for item in traded))


# {
#   "責務": {"_Held": "1つの銘柄の保持している足を表す"},
#   "フィールド": {
#     "series": "足", "loaded": "読み終えた終わり",
#     "quoted": "足ごとの、気配の中値で埋めた印。約定の足がない取得元はNone",
#     "live": "足ごとの、記録中の約定の足の印。記録中の足を読まない場合はNone",
#     "gaps": "記録中の足を読む場合の、そろっていない分の開始(昇順)。読まない場合はNone"
#   }
# }
@dataclass(frozen=True)
class _Held:
    series: Series
    loaded: int
    quoted: np.ndarray | None
    live: np.ndarray | None = None
    gaps: np.ndarray | None = None

    # {
    #   "責務": {"size": "配列の大きさを返す"},
    #   "処理": ["足と印と欠けの配列の大きさを足す"],
    #   "引数": {},
    #   "戻り値": {"size": "バイト数"}
    # }
    @property
    def size(self) -> int:
        marks = (self.quoted, self.live, self.gaps)
        return _bytes(self.series) + sum(0 if item is None else item.nbytes for item in marks)


# {
#   "責務": {"PlannedVersion": "取引日に口座が使う版と、その条件を保持する"},
#   "フィールド": {
#     "version": "版の名前", "source": "入力の取得元", "symbol": "入力の銘柄",
#     "horizon_min": "予想の時間幅(分)", "step_min": "予測の間隔(分)", "options": "建てる条件"
#   }
# }
@dataclass(frozen=True)
class PlannedVersion:
    version: str
    source: str
    symbol: str
    horizon_min: int
    step_min: int
    options: Options


# {
#   "責務": {"DayPlan": "取引日の、口座ごとの版の一覧を保持する"},
#   "フィールド": {
#     "day": "取引日", "accounts": "口座と、使う版の一覧",
#     "problems": "版がない口座の、日の状態と理由", "excluded": "除いた版と理由",
#     "modes": "口座ごとの建玉の数え方"
#   }
# }
@dataclass(frozen=True)
class DayPlan:
    day: int
    accounts: Mapping[str, tuple[PlannedVersion, ...]]
    problems: Mapping[str, tuple[str, str]]
    excluded: Mapping[str, str]
    modes: Mapping[str, str] = field(default_factory=dict)

    # {
    #   "責務": {"versions": "予測する版を、判定、研究、銘柄の台帳の順に重複なく返す"},
    #   "処理": ["口座の順に集めて、同じ版は1回にする"],
    #   "引数": {},
    #   "戻り値": {"versions": "版の一覧"}
    # }
    def versions(self) -> list[PlannedVersion]:
        found: dict[str, PlannedVersion] = {}
        for items in self.accounts.values():
            for item in items:
                found.setdefault(item.version, item)
        return list(found.values())


# {
#   "責務": {"day_plan": "取引日の口座ごとの版の一覧を決める"},
#   "処理": [
#     "取引日の始めより前に記録された試行と、前の取引日までの日の記録だけを使う",
#     "judge_portfolioで、判定の口座の組み合わせと、候補の組み合わせを決める",
#     "判定と研究の口座は、判定の口座の組み合わせの版と条件と建玉の数え方を使う",
#     "対応していない条件がある組み合わせは使わず、状態と理由を残す",
#     "候補の口座は、候補の組み合わせの版と条件と数え方を使う。候補がなければno_candidateにする",
#     "銘柄ごとの台帳の数え方は、今の設定にする",
#     "銘柄ごとの台帳は、時間幅ごとの最新の学習の版を、成行、利益確定なしで使う",
#     "模型を読まずに版を調べ、使えない版は理由を残して除く",
#     "版がない口座は、日の状態と理由を残す"
#   ],
#   "引数": {
#     "store": "試行の保存先", "root": "模型の保存先", "config": "予測の設定",
#     "symbols": "対象の(取得元, 銘柄)の一覧", "day": "取引日",
#     "daily": "判定と候補の口座の日の記録(judge_portfolioの形)。空なら以前の決め方"
#   },
#   "戻り値": {"plan": "版の一覧"},
#   "エラー": {"sqlite3.OperationalError": "試行を読めない"}
# }
def day_plan(
    store: Store,
    root: Path,
    config: PredictConfig,
    symbols: Sequence[tuple[str, str]],
    day: int,
    daily: Sequence[Mapping] = (),
) -> DayPlan:
    start_ms = day * _DAY_MS - TRADING_DAY_SHIFT_MS
    trials = [trial for trial in store.trials() if _logged_ms(trial) < start_ms]
    excluded: dict[str, str] = {}
    checked: dict[str, tuple[dict | None, str | None]] = {}
    known = set(symbols)

    # {
    #   "責務": {"planned": "版を調べて、使える場合は条件を付ける。除外の理由も返す"},
    #   "引数": {
    #     "version": "版", "key": "(取得元, 銘柄)", "horizon_min": "時間幅", "options": "条件"
    #   },
    #   "戻り値": {"item": "使う版。使えなければNone", "reason": "除外の理由。使えればNone"}
    # }
    def planned(
        version: str, key: tuple[str, str], horizon_min: int, options: Options
    ) -> tuple[PlannedVersion | None, str | None]:
        item, reason = _planned_version(
            version,
            key,
            horizon_min,
            options,
            known=known,
            fee_rates=config.fee_rates,
            root=root,
            checked=checked,
        )
        if reason is not None:
            excluded.setdefault(version, reason)
        return item, reason

    accounts: dict[str, tuple[PlannedVersion, ...]] = {}
    problems: dict[str, tuple[str, str]] = {}

    # {
    #   "責務": {"assign": "口座に版の一覧を設定する"},
    #   "処理": ["同じ版は1回にする", "版がなければ、除いた理由をまとめて残す"],
    #   "引数": {"account": "口座", "wanted": "版の名前と、使える場合の版"},
    #   "戻り値": []
    # }
    def assign(account: str, wanted: list[tuple[str, PlannedVersion | None, str | None]]) -> None:
        # 同じ版が2回あると、注文の行が重なって記録できないので、1回にする
        found = {item.version: item for _, item, _ in wanted if item is not None}
        accounts[account] = tuple(found.values())
        if not accounts[account]:
            reasons = [f"{version}: {reason}" for version, item, reason in wanted if item is None]
            problems[account] = ("no_model", " / ".join(reasons) or "版がありません")

    # {
    #   "責務": {"wanted_of": "組み合わせの試行の版を、使えるかを調べて並べる"},
    #   "処理": ["chosenの行ごとに、版を調べて条件を付ける"],
    #   "引数": {"trial": "組み合わせの試行"},
    #   "戻り値": {"wanted": "版の名前と、使える場合の版の一覧"}
    # }
    def wanted_of(trial: Mapping) -> list[tuple[str, PlannedVersion | None, str | None]]:
        wanted = []
        for row in trial.get("chosen") or []:
            key = (str(row["venue"]), str(row["venue_symbol"]))
            item, reason = planned(row["version"], key, int(row["horizon_min"]), _options(row))
            wanted.append((row["version"], item, reason))
        return wanted

    modes: dict[str, str] = {}
    choice = judge_portfolio(trials, daily, day, config)
    portfolio = choice.incumbent
    refused = None
    if portfolio is None:
        refused = ("no_portfolio", "採用された組み合わせがありません")
    elif reason := _unsupported(portfolio):
        text = f"対応していない組み合わせの条件です(試行{portfolio['id']}): {reason}"
        refused = ("unsupported_portfolio", text)
    if refused is not None:
        for account in (JUDGE, RESEARCH):
            accounts[account] = ()
            problems[account] = refused
    else:
        wanted = wanted_of(portfolio)
        for account in (JUDGE, RESEARCH):
            assign(account, wanted)
            modes[account] = _position_mode(portfolio)
    if choice.candidate is None:
        accounts[CANDIDATE] = ()
        problems[CANDIDATE] = ("no_candidate", "候補の組み合わせがありません")
    else:
        assign(CANDIDATE, wanted_of(choice.candidate))
        modes[CANDIDATE] = _position_mode(choice.candidate)

    latest: dict[tuple[str, str], dict[int, dict]] = {}
    for trial in sorted(trials, key=lambda item: item["id"]):
        if trial.get("kind") != "train" or trial.get("status") != "ok" or "version" not in trial:
            continue
        inputs = trial.get("input") or {}
        key = (inputs.get("source"), inputs.get("symbol"))
        # 番号の順に上書きするので、時間幅ごとに最新の試行が残る
        latest.setdefault(key, {})[int(trial["horizon_min"])] = trial
    fixed = Options("market", 0.0, (), config.portfolio.trade_risk_share)
    for key in symbols:
        wanted = [
            (trial["version"], *planned(trial["version"], key, horizon, fixed))
            for horizon, trial in sorted(latest.get(key, {}).items())
        ]
        assign(symbol_account(*key), wanted)
        modes[symbol_account(*key)] = config.portfolio.position_mode
    return DayPlan(day, accounts, problems, excluded, modes)


# {
#   "責務": {"_planned_version": "版を、銘柄の検査と版の検査を通して使える形にする"},
#   "処理": [
#     "対象の銘柄と手数料の設定を、行の(取得元, 銘柄)ごとに毎回調べる",
#     "版の情報は、最初に読んだ結果を版の名前で覚えて使い回す",
#     "使えなければ、理由を返す"
#   ],
#   "引数": {
#     "version": "版", "key": "(取得元, 銘柄)", "horizon_min": "時間幅", "options": "条件",
#     "known": "対象の銘柄の集合", "fee_rates": "手数料の設定", "root": "模型の保存先",
#     "checked": "版の名前ごとの、版の情報と除外の理由の保持"
#   },
#   "戻り値": {"item": "使う版。使えなければNone", "reason": "除外の理由。使えればNone"}
# }
def _planned_version(
    version: str,
    key: tuple[str, str],
    horizon_min: int,
    options: Options,
    *,
    known,
    fee_rates,
    root: Path,
    checked: dict,
) -> tuple[PlannedVersion | None, str | None]:
    # 銘柄と手数料は行ごとに調べる。版の名前で覚えるのは、版の情報だけにする
    if key not in known:
        return None, f"ValueError: 対象の銘柄ではありません: {key[0]} {key[1]}"
    if key[0] not in fee_rates:
        return None, f"ValueError: 手数料の設定がありません: {key[0]}"
    if version not in checked:
        try:
            checked[version] = (check_version(root, version), None)
        except Exception as error:
            checked[version] = (None, f"{type(error).__name__}: {error}")
    meta, reason = checked[version]
    if meta is None:
        return None, reason
    return PlannedVersion(version, *key, horizon_min, int(meta["step_min"]), options), None


# {
#   "責務": {"_position_mode": "組み合わせの試行の、建玉の数え方を返す"},
#   "処理": ["試行に記録した口座の設定の値を使う。記録がなければ以前の数え方にする"],
#   "引数": {"trial": "組み合わせの試行"},
#   "戻り値": {"mode": "数え方"}
# }
def _position_mode(trial: Mapping) -> str:
    return (trial.get("config") or {}).get("position_mode", _OLD_POSITION_MODE)


# {
#   "責務": {"_unsupported": "仮想取引が同じに動かせない、組み合わせの条件を調べる"},
#   "処理": [
#     "建玉の数え方が分かるか調べる",
#     "版の行に知らない項目がないか調べる",
#     "仮想取引が扱わない取得元の行がないか調べる",
#     "約定と決済の条件と建てる時刻の指定が、模擬の関数で使える値か調べる",
#     "決済の方式が追いかける決済か利益確定なら、必要な幅があるか調べる"
#   ],
#   "引数": {"trial": "組み合わせの試行"},
#   "戻り値": {"reason": "理由。全部使える場合はNone"}
# }
def _unsupported(trial: Mapping) -> str | None:
    mode = _position_mode(trial)
    if mode not in POSITION_MODES:
        return f"建玉の数え方が不明です: {mode}"
    for row in trial.get("chosen") or []:
        unknown = sorted(set(row) - _ROW_KEYS)
        if unknown:
            return f"知らない条件の項目があります: {', '.join(unknown)}"
        # 一部の行だけを動かすと、過去データの模擬と違う組み合わせになる
        if "venue" in row and row["venue"] not in _PAPER_SOURCES:
            return f"仮想取引が扱わない取得元です: {row['venue']}"
        try:
            options = _options(row)
            # 約定の方式と幅は、模擬と同じ決まりで確かめる
            Plan(
                options.entry,
                options.take_profit_atr,
                1,
                options.trail_start_atr,
                options.trail_gap_atr,
            )
        except (KeyError, TypeError, ValueError) as error:
            return f"{type(error).__name__}: {error}"
        widths = {"trail": options.trail_gap_atr, "take_profit": options.take_profit_atr}
        if not widths.get(options.exit_rule, 1) > 0:
            return f"決済の方式{options.exit_rule}の幅がありません"
    return None


# {
#   "責務": {"_logged_ms": "試行を記録した日時をミリ秒にする"},
#   "処理": ["ISO 8601の文字列を読む"],
#   "引数": {"trial": "試行"},
#   "戻り値": {"ts_ms": "UTCのエポックミリ秒"}
# }
def _logged_ms(trial: Mapping) -> int:
    return int(datetime.fromisoformat(trial["logged_at"]).timestamp() * 1000)


# {
#   "責務": {"JudgeChoice": "取引日の、判定の口座の組み合わせと候補の組み合わせを保持する"},
#   "フィールド": {
#     "incumbent": "判定と研究の口座が使う組み合わせの試行。なければNone",
#     "candidate": "候補の口座で比べている組み合わせの試行。なければNone",
#     "switches": "判定の口座の組み合わせを替えた(使い始めの取引日, 前の番号, 次の番号)の一覧"
#   }
# }
@dataclass(frozen=True)
class JudgeChoice:
    incumbent: Mapping | None
    candidate: Mapping | None
    switches: tuple = ()


# {
#   "責務": {"judge_portfolio": "取引日に判定の口座と候補の口座が使う組み合わせを決める"},
#   "処理": [
#     "状態がokで採用の組み合わせの試行と、前の取引日までの判定と候補の口座の日の記録を使う",
#     "候補の口座の記録がなければ、以前と同じく日の始めより前の最新の採用を判定の口座に使う",
#     "記録がある最初の日は、以前の決め方の組み合わせから始め、日ごとに順に進める",
#     "日の始めに、より新しい試行のうち最新を選ぶ。今の組み合わせがなければ判定の口座に使う",
#     "今の組み合わせが対応していなければ、選んだ試行をすぐ使う。対応していない試行は候補にしない",
#     "判定の口座に版がない日(no_model)が、記録のある日で2日続けば、動かない組み合わせと扱う",
#     "動かない組み合わせは、候補が動いた日の次の取引日か、新しい試行が届いた日に比べず入れ替える",
#     "動かない組み合わせと同じ日に版がない候補は落とす",
#     "他は候補にして、判定が出るまで替えない",
#     "日の終わりに両方の口座がokの日を数え、日数の下限にそろった時点で1回だけ判定する",
#     "比べる損益は、判定の口座は今の、候補の口座は候補の組み合わせの版の建玉だけにする",
#     "その建玉も、組み合わせを使い始めた日以後に建てたものだけにする",
#     "入れ替えは、候補の合計が正、今の口座の合計より大きい、最悪の日が日の損失の上限以内の全部",
#     "不合格の候補と、記録のある取引日が上限に達してもそろわない候補は落とす"
#   ],
#   "引数": {
#     "trials": "試行",
#     "daily": "日の記録。account、day、status、pnl_yen(日に分けた損益の円)と、parts",
#     "day": "取引日", "config": "予測の設定"
#   },
#   "戻り値": {"choice": "判定と候補の組み合わせと、入れ替えの一覧"},
#   "補足": [
#     "日の記録は、判定と候補の口座の、当日より前の行だけを使います",
#     "選び直しの状態は保存せず、毎回最初から計算するので、再起動と並びの順で結果は変わりません",
#     "合計と最悪の日は、両方の口座がokの日の損益だけで比べます",
#     "partsは(版, 予測の時刻)ごとの日の損益です。partsがない行は口座全体の損益を使います",
#     "判定の日の記録の次の取引日から入れ替えます。持っている建玉は建てた時の条件で決済します"
#   ]
# }
def judge_portfolio(
    trials: Sequence[Mapping], daily: Sequence[Mapping], day: int, config: PredictConfig
) -> JudgeChoice:
    adopted = sorted(
        (
            trial
            for trial in trials
            if trial.get("kind") == "portfolio"
            and trial.get("status") == "ok"
            and trial.get("adopted") is True
        ),
        key=lambda trial: trial["id"],
    )
    # 試行を使い始める取引日。日の始めが記録の日時より後になる最初の日
    opens = [(_logged_ms(trial) + TRADING_DAY_SHIFT_MS) // _DAY_MS + 1 for trial in adopted]

    # {
    #   "責務": {"newest": "取引日の始めに使える、番号が指定より大きい最新の試行を返す"},
    #   "処理": ["番号の大きい順に、使い始めの日が来ている試行を探す"],
    #   "引数": {"current": "取引日", "floor": "これ以下の番号は選ばない。Noneは全部"},
    #   "戻り値": {"trial": "試行。なければNone"}
    # }
    def newest(current: int, floor: int | None) -> Mapping | None:
        for trial, first in zip(reversed(adopted), reversed(opens), strict=True):
            if floor is not None and trial["id"] <= floor:
                return None
            if first <= current:
                return trial
        return None

    records: dict[int, dict[str, Mapping]] = {}
    for row in daily:
        if row["day"] < day and row["account"] in (JUDGE, CANDIDATE):
            records.setdefault(int(row["day"]), {})[row["account"]] = row
    begun = min((found for found, rows in records.items() if CANDIDATE in rows), default=None)
    if begun is None:
        # 候補の口座がまだない記録。以前と同じく最新の採用を判定の口座に使う
        return JudgeChoice(newest(day, None), None)
    settings = config.portfolio
    limit = Decimal(str(settings.budget_yen)) * Decimal(str(settings.daily_loss_share))
    incumbent = newest(begun, None)
    # 判定の口座の組み合わせを使い始めた取引日。以前の決め方の分は、その試行を使い始めた日
    since = begun if incumbent is None else opens[adopted.index(incumbent)]
    # これ以下の番号の試行は、使ったか、候補にしたか、落としたので選ばない
    floor = None if incumbent is None else incumbent["id"]
    candidate = None
    candidate_since = begun
    pairs: list[tuple[Decimal, Decimal]] = []
    recorded = 0
    switches = []
    # 判定の口座に版がなかった日の連続の数。一時的な失敗で替えないように数える
    idle = 0
    for current in range(begun, day + 1):
        found = None if candidate is not None else newest(current, floor)
        if found is not None:
            floor = found["id"]
            if incumbent is None:
                incumbent, since = found, current
            elif _unsupported(found) is not None:
                # 候補の口座で動かせないので、比べずに落とす
                pass
            elif idle >= _IDLE_DAYS or _unsupported(incumbent) is not None:
                switches.append((current, incumbent["id"], found["id"]))
                incumbent, since, idle = found, current, 0
            else:
                candidate, pairs, recorded, candidate_since = found, [], 0, current
        if current == day or current not in records:
            continue
        rows = records[current]
        idle = idle + 1 if rows.get(JUDGE, {}).get("status") == "no_model" else 0
        if candidate is None:
            continue
        if idle >= _IDLE_DAYS:
            status = rows.get(CANDIDATE, {}).get("status")
            if status == "ok":
                switches.append((current + 1, incumbent["id"], candidate["id"]))
                incumbent, since, candidate, idle = candidate, current + 1, None, 0
                continue
            if status == "no_model":
                candidate = None
                continue
        # 記録のある取引日だけを数える。停止していた日は数えない
        recorded += 1
        if all(rows.get(name, {}).get("status") == "ok" for name in (JUDGE, CANDIDATE)):
            pairs.append(
                (
                    _own_pnl(rows[JUDGE], incumbent, since),
                    _own_pnl(rows[CANDIDATE], candidate, candidate_since),
                )
            )
        if len(pairs) >= settings.promotion_min_days:
            if _promotes(pairs, limit):
                switches.append((current + 1, incumbent["id"], candidate["id"]))
                incumbent, since = candidate, current + 1
            candidate = None
        elif recorded >= settings.promotion_max_days:
            candidate = None
    return JudgeChoice(incumbent, candidate, tuple(switches))


# {
#   "責務": {"_own_pnl": "日の損益のうち、組み合わせの版で使い始めた後に建てた建玉の分を返す"},
#   "処理": [
#     "partsがなければ口座全体の損益を返す",
#     "partsを(版, 予測の時刻)の順にし、組み合わせの版で、予測の取引日が使い始め以後の分を足す"
#   ],
#   "引数": {"row": "日の記録", "trial": "組み合わせの試行", "since": "使い始めた取引日"},
#   "戻り値": {"pnl": "円"},
#   "補足": ["前の組み合わせや落とした候補の、持ち越した建玉の損益を比べる日に入れないためです"]
# }
def _own_pnl(row: Mapping, trial: Mapping | None, since: int) -> Decimal:
    parts = row.get("parts")
    if parts is None:
        return Decimal(row["pnl_yen"])
    versions = {item["version"] for item in (trial or {}).get("chosen") or []}
    total = Decimal(0)
    for (version, pred_ms), amount in sorted(parts.items()):
        # 予測の時刻の取引日。その日の版の一覧で建てた建玉
        opened = (pred_ms + TRADING_DAY_SHIFT_MS) // _DAY_MS
        if version in versions and opened >= since:
            total += Decimal(amount)
    return total


# {
#   "責務": {"_promotes": "候補が入れ替えの3条件を全部満たすか調べる"},
#   "処理": [
#     "候補の合計が正か調べる",
#     "候補の合計が今の口座の合計より大きいか調べる。同額は満たさない",
#     "候補の最悪の日が、日の損失の上限以内か調べる。上限ちょうどは満たす"
#   ],
#   "引数": {
#     "pairs": "両方の口座がokの日の(今の口座の損益, 候補の損益)",
#     "limit": "日の損失の上限"
#   },
#   "戻り値": {"promotes": "全部満たせばTrue"}
# }
def _promotes(pairs: Sequence[tuple[Decimal, Decimal]], limit: Decimal) -> bool:
    incumbent = sum((left for left, _ in pairs), Decimal(0))
    candidate = sum((right for _, right in pairs), Decimal(0))
    worst = min(right for _, right in pairs)
    return candidate > 0 and candidate > incumbent and worst >= -limit


# {
#   "責務": {"_options": "組み合わせの試行の行から、版の条件を作る"},
#   "処理": [
#     "記録した条件の項目を戻す",
#     "決済の方式と建てる時刻の記録がない以前の行は、持ち切り(幅の値の決済)と日の初めにする"
#   ],
#   "引数": {"row": "chosenの1行"},
#   "戻り値": {"options": "条件"}
# }
def _options(row: Mapping) -> Options:
    return Options(
        entry=row["entry"],
        take_profit_atr=row["take_profit_atr"],
        excluded_hours=tuple(row.get("excluded_hours") or ()),
        risk_share=row["risk_share"],
        r_count=row.get("r_count", 0),
        r_mean=row.get("r_mean"),
        r_var=row.get("r_var"),
        exit_rule=row.get("exit_rule", "hold"),
        trail_start_atr=row.get("trail_start_atr", 0.0),
        trail_gap_atr=row.get("trail_gap_atr", 0.0),
        day_entry=row.get("day_entry", "start"),
    )


# {
#   "責務": {"SeriesCache": "銘柄ごとの直近の1分足を、上限の大きさまで保持する"},
#   "フィールド": {
#     "_store": "価格の保存先", "_max_bytes": "配列の合計の上限",
#     "_live": "記録中の約定の足の保存先。Noneは読まない",
#     "_verified": "照合で合格した(取得元, 銘柄)を返す関数",
#     "_entries": "キーごとの保持している足(_Held)。使った順",
#     "_stale": "作り直す必要があるキー",
#     "size_bytes": "保持している配列の合計", "_warned": "上限を超えた通知をしたか",
#     "_live_failed": "記録中の足を読めない通知をしたか"
#   },
#   "処理": [
#     "初回に期間の全部を読み、以後は新しい分だけを足す",
#     "記録中の約定の足を読む場合は、直近5分も毎回読み直す",
#     "作り直しを指示されたキーは、期間の全部を読み直す",
#     "古い足と使っていない銘柄を捨てる"
#   ]
# }
class SeriesCache:
    # {
    #   "責務": {"__init__": "空の保持を作る"},
    #   "処理": ["保存先と上限を持つ"],
    #   "引数": {
    #     "store": "価格の保存先", "max_bytes": "配列の合計の上限",
    #     "live": "記録中の約定の足の保存先。Noneは今までどおり読まない",
    #     "verified": "照合で合格した(取得元, 銘柄)を返す関数。既定は空"
    #   },
    #   "戻り値": []
    # }
    def __init__(
        self,
        store: Store,
        max_bytes: int,
        live: LiveBarStore | None = None,
        verified: Callable[[], frozenset] = frozenset,
    ) -> None:
        self._store = store
        self._max_bytes = max_bytes
        self._live = live
        self._verified = verified
        self._live_failed = False
        self._entries: OrderedDict[tuple[str, str], _Held] = OrderedDict()
        self._stale: set[tuple[str, str]] = set()
        self.size_bytes = 0
        self._warned = False

    # {
    #   "責務": {"update": "指定の時刻までに終わった足を足して、銘柄の足を返す"},
    #   "処理": ["loadを呼び、足だけを返す"],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "now_ms": "足の終わりの上限",
    #     "table": "版に保存した、日本時間の時ごとの仮定のスプレッドの表。ない場合はNone"
    #   },
    #   "戻り値": {"series": "中値の足"},
    #   "エラー": {
    #     "sqlite3.OperationalError": "価格を読めない。保持している足は変えない",
    #     "ValueError": "約定の足がある取得元で、表がないか、足の時の値がない"
    #   }
    # }
    def update(
        self,
        source: str,
        symbol: str,
        now_ms: int,
        table: Mapping[int | str, float] | None = None,
    ) -> Series:
        return self.load(source, symbol, now_ms, table)[0]

    # {
    #   "責務": {"load": "指定の時刻までに終わった足と、その出所を返す"},
    #   "処理": [
    #     "保持を進める",
    #     "指定の時刻より後に終わる足を除く",
    #     "返す足の中の、最後の約定の足と、気配の足が混じるかを調べる",
    #     "約定の足がある取得元は、全部の足のスプレッドを版の仮定の表の値にする"
    #   ],
    #   "引数": {
    #     "source": "取得元", "symbol": "銘柄", "now_ms": "足の終わりの上限",
    #     "table": "版に保存した、日本時間の時ごとの仮定のスプレッドの表。ない場合はNone"
    #   },
    #   "戻り値": ["中値の足", "入力の出所(InputBars)"],
    #   "エラー": {
    #     "sqlite3.OperationalError": "価格を読めない。保持している足は変えない",
    #     "ValueError": "約定の足がある取得元で、表がないか、足の時の値がない"
    #   },
    #   "補足": [
    #     "気配の足だけの取得元は、買値と売値の足がそろう分を使い、記録した差をスプレッドにします",
    #     "読み終えた分より前に後から足された足と直された足は、作り直しまで読み直しません",
    #     "記録中の約定の足を読む場合、最後の約定の足は照合で確定した足です"
    #   ]
    # }
    def load(
        self,
        source: str,
        symbol: str,
        now_ms: int,
        table: Mapping[int | str, float] | None = None,
    ) -> tuple[Series, InputBars]:
        held = self._refresh((source, symbol), now_ms)
        series = held.series
        stop = int(np.searchsorted(series.ts_ms, now_ms - MINUTE_MS + 1, side="left"))
        if stop < len(series.ts_ms):
            series = Series(*(getattr(series, name)[:stop] for name in Series.__dataclass_fields__))
        if held.quoted is None:
            return series, InputBars(False, None, False)
        quoted = held.quoted[:stop]
        if held.live is None:
            traded = series.ts_ms[~quoted]
            last = int(traded[-1]) if len(traded) else None
            used = InputBars(True, last, bool(quoted.any()))
        else:
            live = held.live[:stop]
            confirmed = series.ts_ms[~(quoted | live)]
            last = int(confirmed[-1]) if len(confirmed) else None
            # 指定の時刻までに終わった分の欠けだけを数える
            gaps = int(np.searchsorted(held.gaps, now_ms - MINUTE_MS + 1, side="left"))
            unverified = bool(live.any()) and (source, symbol) not in self._verified()
            used = InputBars(True, last, bool(quoted.any()) or gaps > 0 or unverified)
        return with_assumed_spread(series, table, f"{source} {symbol}"), used

    # {
    #   "責務": {"invalidate": "保持している全部の銘柄を、作り直しの対象にする"},
    #   "処理": ["今のキーを覚える。足は読み直すまで残す"],
    #   "引数": {},
    #   "戻り値": []
    # }
    def invalidate(self) -> None:
        self._stale = set(self._entries)

    # {
    #   "責務": {"refresh_stale": "作り直しの対象を1銘柄だけ読み直す"},
    #   "処理": ["対象がなければ終わる", "期間の全部を読み直す。読めなければ対象に残す"],
    #   "引数": {"now_ms": "足の終わりの上限"},
    #   "戻り値": {"done": "1銘柄を読み直したらTrue"}
    # }
    def refresh_stale(self, now_ms: int) -> bool:
        key = next((key for key in self._entries if key in self._stale), None)
        if key is None:
            return False
        try:
            self._refresh(key, now_ms)
        except sqlite3.Error as error:
            _logger.warning("価格を読み直せません: %s %s: %s", *key, error)
            return False
        return True

    # {
    #   "責務": {"_refresh": "指定の時刻までに終わった足まで、保持を進める"},
    #   "処理": [
    #     "初回と作り直しは、保持する期間の全部を読み、約定の足がある取得元かを調べる",
    #     "約定の足がある取得元で記録中の約定の足を読む場合は、_refresh_liveで進める",
    #     "2回目からは、最後の足の次から読んで足す。足がなければ前の終わりの少し前から読む",
    #     "保持する期間より古い足を捨てる。気配で埋めた印も同じ足にそろえる"
    #   ],
    #   "引数": {"key": "取得元と銘柄", "now_ms": "足の終わりの上限"},
    #   "戻り値": {"held": "保持している足"},
    #   "エラー": {"sqlite3.OperationalError": "価格を読めない。保持している足は変えない"}
    # }
    def _refresh(self, key: tuple[str, str], now_ms: int) -> _Held:
        start_ms = now_ms - _KEEP_MS
        # 足の終わりが現在以前になるのは、開始が1分前以前の足
        end_ms = now_ms - MINUTE_MS + 1
        entry = None if key in self._stale else self._entries.get(key)
        # 足と、その足が気配の中値かの組
        parts: list[tuple[Series, bool]] = []
        marks: list[np.ndarray] = []
        from_ms, loaded = start_ms, end_ms
        if entry is None:
            # 学習と同じく、約定の足が1本でもある取得元は、約定の足で読む
            trade = self._has_trade(key, 0, end_ms)
        else:
            trade = entry.quoted is not None
        if trade and self._live is not None:
            held = self._refresh_live(key, entry, start_ms, end_ms)
            self._put(key, held)
            return held
        if entry is not None:
            series, loaded = entry.series, entry.loaded
            if len(series.ts_ms):
                from_ms = max(start_ms, int(series.ts_ms[-1]) + MINUTE_MS)
            else:
                from_ms = max(start_ms, loaded - _LATE_MS)
            kept = _since(series, start_ms)
            parts.append((kept, False))
            if trade:
                marks.append(entry.quoted[len(series.ts_ms) - len(kept.ts_ms) :])
        if from_ms < end_ms:
            added = self._read(key, from_ms, end_ms, trade)
            parts += added
            if trade:
                marks += [np.full(len(part.ts_ms), quoted) for part, quoted in added]
        if entry is None or len(parts) > 1 or len(parts[0][0].ts_ms) != len(entry.series.ts_ms):
            # 連結して作り直し、捨てた足と読み取りの余りの領域を残さない
            series = _joined([part for part, _ in parts])
            quoted = np.concatenate(marks) if trade else None
            held = _Held(series, max(end_ms, loaded), quoted)
        else:
            held = _Held(entry.series, max(end_ms, loaded), entry.quoted)
        self._put(key, held)
        return held

    # {
    #   "責務": {"_refresh_live": "記録中の約定の足を読む取得元の保持を進める"},
    #   "処理": [
    #     "保持がなければ、保持する期間の全部を読む",
    #     "指定の終わりが読み終えた終わり以前なら、保持を変えない",
    #     "他は、直近5分と最後の確定した足の後のうち、遅い方から読み直す。前の足と欠けは残す"
    #   ],
    #   "引数": {
    #     "key": "取得元と銘柄", "entry": "保持している足かNone",
    #     "start_ms": "保持する期間の開始", "end_ms": "読む終わり(含まない)"
    #   },
    #   "戻り値": {"held": "保持する足"},
    #   "エラー": {"sqlite3.OperationalError": "価格を読めない。保持している足は変えない"}
    # }
    def _refresh_live(
        self, key: tuple[str, str], entry: _Held | None, start_ms: int, end_ms: int
    ) -> _Held:
        if entry is not None and entry.live is not None:
            if end_ms <= entry.loaded:
                return entry
            series, quoted, live = entry.series, entry.quoted, entry.live
            confirmed = series.ts_ms[~(quoted | live)]
            from_ms = max(start_ms, entry.loaded - LIVE_REREAD_MS)
            if len(confirmed):
                from_ms = max(from_ms, int(confirmed[-1]) + MINUTE_MS)
            from_ms = _ceil_minute(from_ms)
            first = int(np.searchsorted(series.ts_ms, start_ms))
            cut = int(np.searchsorted(series.ts_ms, from_ms))
            kept = _sliced(series, slice(first, cut))
            gaps = entry.gaps[(entry.gaps >= start_ms) & (entry.gaps < from_ms)]
            old = (kept, quoted[first:cut], live[first:cut], gaps)
        else:
            from_ms = _ceil_minute(start_ms)
            empty = np.zeros(0, dtype=bool)
            old = (_joined([]), empty, empty, np.zeros(0, dtype=np.int64))
        new = self._read_live(key, from_ms, end_ms)
        series = _joined([old[0], new[0]])
        quoted, live, gaps = (np.concatenate(pair) for pair in zip(old[1:], new[1:], strict=True))
        return _Held(series, end_ms, quoted, live, gaps)

    # {
    #   "責務": {"_read_live": "期間の足を、確定した足、そろった記録中の足、気配の中値の順に読む"},
    #   "処理": [
    #     "照合で確定した約定の足を、学習の読み方で読む",
    #     "最後の確定した足より後の分ごとに、そろった記録中の分を探す",
    #     "約定のあるそろった分は記録中の足にし、約定0件のそろった分は足を作らない",
    #     "そろっていない分は欠けにして、気配の中値の足があれば埋める"
    #   ],
    #   "引数": {
    #     "key": "取得元と銘柄", "start_ms": "開始(分の境目、含む)", "end_ms": "終了(含まない)"
    #   },
    #   "戻り値": ["足", "気配の中値の印", "記録中の足の印", "欠けの分の開始"],
    #   "エラー": {"sqlite3.OperationalError": "価格を読めない"},
    #   "補足": ["記録中の足の保存先が読めなければ、全部の分をそろっていない分にします"]
    # }
    def _read_live(
        self, key: tuple[str, str], start_ms: int, end_ms: int
    ) -> tuple[Series, np.ndarray, np.ndarray, np.ndarray]:
        confirmed = _joined([])
        if start_ms < end_ms and self._has_trade(key, start_ms, end_ms):
            confirmed = load_series(self._store, *key, start_ms, end_ms, _no_spread)
            start_ms = int(confirmed.ts_ms[-1]) + MINUTE_MS
        end_ms = max(start_ms, end_ms)
        minutes = np.arange(start_ms, end_ms, MINUTE_MS, dtype=np.int64)
        rows = self._complete_minutes(key, start_ms, end_ms)
        gaps = minutes[~np.isin(minutes, np.array(list(rows), dtype=np.int64))]
        traded = sorted((row for row in rows.values() if row.trades > 0), key=lambda r: r.start_ms)
        live = Series(
            np.array([row.start_ms for row in traded], dtype=np.int64),
            *(
                np.array([getattr(row, name) for row in traded], dtype=np.float64)
                for name in ("open", "high", "low", "close")
            ),
            np.zeros(len(traded)),
        )
        quotes = load_series(self._store, *key, start_ms, end_ms, quotes_only=True)
        quotes = _sliced(quotes, np.isin(quotes.ts_ms, gaps))
        # 記録中の足と気配の足は分が重ならないため、時刻の順に並べ直す
        tail = _joined([live, quotes])
        order = np.argsort(tail.ts_ms, kind="stable")
        is_quote = np.arange(len(tail.ts_ms))[order] >= len(live.ts_ms)
        none = np.zeros(len(confirmed.ts_ms), dtype=bool)
        series = _joined([confirmed, _sliced(tail, order)])
        quoted = np.concatenate([none, is_quote])
        return series, quoted, np.concatenate([none, ~is_quote]), gaps

    # {
    #   "責務": {"_complete_minutes": "期間のそろった記録中の分を読む"},
    #   "処理": ["そろった分だけを選ぶ", "読めなければ警告を1回残して空にする"],
    #   "引数": {"key": "取得元と銘柄", "start_ms": "開始", "end_ms": "終了"},
    #   "戻り値": {"rows": "分の開始からLiveMinuteへの辞書"}
    # }
    def _complete_minutes(self, key: tuple[str, str], start_ms: int, end_ms: int) -> dict:
        if start_ms >= end_ms:
            return {}
        try:
            rows = self._live.minutes(*key, start_ms, end_ms)
        except sqlite3.Error as error:
            if not self._live_failed:
                self._live_failed = True
                _logger.warning(
                    "記録中の約定の足を読めないため、気配の中値で埋め、"
                    "確かめていない入力にします: %s",
                    error,
                )
            return {}
        self._live_failed = False
        return {row.start_ms: row for row in rows if row.complete}

    # {
    #   "責務": {"_read": "期間の足を、学習と同じ読み方で読む"},
    #   "処理": [
    #     "約定の足がある取得元は、学習の読み方(load_series)で約定の足を読む",
    #     "最後の約定の足より後は、買値と売値の足を読む"
    #   ],
    #   "引数": {
    #     "key": "取得元と銘柄", "start_ms": "開始(含む)", "end_ms": "終了(含まない)",
    #     "trade": "約定の足がある取得元か"
    #   },
    #   "戻り値": {"parts": "古い順の(足, 気配の中値の足か)の一覧"},
    #   "エラー": {"sqlite3.OperationalError": "価格を読めない"},
    #   "補足": [
    #     "記録の処理は気配の足だけを作り、約定の足は照合と取り込みで後からできます",
    #     "約定の足がまだない後ろの期間は、気配の中値を約定の価格の代わりにします",
    #     "約定の足の途中の欠けは、学習と同じく埋めません",
    #     "約定の足がある取得元のスプレッドは、loadで版の表の値にします"
    #   ]
    # }
    def _read(
        self, key: tuple[str, str], start_ms: int, end_ms: int, trade: bool
    ) -> list[tuple[Series, bool]]:
        parts = []
        if trade and self._has_trade(key, start_ms, end_ms):
            traded = load_series(self._store, *key, start_ms, end_ms, _no_spread)
            parts.append((traded, False))
            start_ms = int(traded.ts_ms[-1]) + MINUTE_MS
        if start_ms < end_ms:
            quotes = load_series(self._store, *key, start_ms, end_ms, quotes_only=True)
            parts.append((quotes, True))
        return parts

    # {
    #   "責務": {"_has_trade": "期間内に約定の足があるか調べる"},
    #   "処理": ["最初の1本だけを読んで、読み出しを閉じる"],
    #   "引数": {"key": "取得元と銘柄", "start_ms": "開始(含む)", "end_ms": "終了(含まない)"},
    #   "戻り値": {"found": "あればTrue"},
    #   "エラー": {"sqlite3.OperationalError": "価格を読めない"}
    # }
    def _has_trade(self, key: tuple[str, str], start_ms: int, end_ms: int) -> bool:
        with closing(self._store.iter_bars(*key, "trade", start_ms, end_ms)) as found:
            return next(found, None) is not None

    # {
    #   "責務": {"_put": "銘柄の足を保持して、上限を超えた分を捨てる"},
    #   "処理": [
    #     "合計を更新して最後に使った順にし、作り直しの対象から外す",
    #     "上限を超える間、古い銘柄を捨てる。1回だけ警告する"
    #   ],
    #   "引数": {"key": "取得元と銘柄", "entry": "保持する足"},
    #   "戻り値": [],
    #   "副作用": {"self": "保持を変える"}
    # }
    def _put(self, key: tuple[str, str], entry: _Held) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self.size_bytes -= old.size
        self._stale.discard(key)
        self._entries[key] = entry
        self.size_bytes += entry.size
        while self.size_bytes > self._max_bytes and self._entries:
            dropped_key, dropped = self._entries.popitem(last=False)
            self._stale.discard(dropped_key)
            self.size_bytes -= dropped.size
            if not self._warned:
                self._warned = True
                _logger.warning(
                    "価格の保持が上限(%dMB)を超えたため、使っていない銘柄を捨てます。"
                    "読み直しで遅くなります",
                    self._max_bytes // 1_000_000,
                )


# {
#   "責務": {"_no_spread": "約定の足を読む時の、仮のスプレッドを返す"},
#   "処理": ["0を返す。値は後で版の表の値に置き換える"],
#   "引数": {"ts_ms": "足の開始"},
#   "戻り値": {"spread": "0"}
# }
def _no_spread(ts_ms: int) -> float:
    return 0.0


# {
#   "責務": {"_bytes": "足の配列の大きさを返す"},
#   "処理": ["配列の大きさを足す"],
#   "引数": {"series": "足"},
#   "戻り値": {"size": "バイト数"}
# }
def _bytes(series: Series) -> int:
    return sum(getattr(series, name).nbytes for name in Series.__dataclass_fields__)


# {
#   "責務": {"_since": "指定の時刻以後に始まる足だけにする"},
#   "処理": ["開始の位置を探して、配列の後ろを返す"],
#   "引数": {"series": "足", "start_ms": "開始(含む)"},
#   "戻り値": {"series": "元の配列の一部"}
# }
def _since(series: Series, start_ms: int) -> Series:
    first = int(np.searchsorted(series.ts_ms, start_ms))
    return Series(*(getattr(series, name)[first:] for name in Series.__dataclass_fields__))


# {
#   "責務": {"_sliced": "足の配列の一部を選ぶ"},
#   "処理": ["項目ごとに同じ位置を選ぶ"],
#   "引数": {"series": "足", "index": "位置の指定(範囲、真偽の配列、位置の配列)"},
#   "戻り値": {"series": "選んだ足"}
# }
def _sliced(series: Series, index) -> Series:
    return Series(*(getattr(series, name)[index] for name in Series.__dataclass_fields__))


# {
#   "責務": {"_ceil_minute": "時刻を、それ以後の最初の分の境目にする"},
#   "処理": ["分の長さで切り上げる"],
#   "引数": {"ts_ms": "時刻"},
#   "戻り値": {"start_ms": "分の境目"}
# }
def _ceil_minute(ts_ms: int) -> int:
    return -(-ts_ms // MINUTE_MS) * MINUTE_MS


# {
#   "責務": {"_joined": "時刻の順の足を、新しい配列につなぐ"},
#   "処理": ["項目ごとに連結する"],
#   "引数": {"parts": "足の一覧"},
#   "戻り値": {"series": "つないだ足"}
# }
def _joined(parts: Sequence[Series]) -> Series:
    if not parts:
        # 空の足。時刻は整数、値は小数
        return Series(np.zeros(0, dtype=np.int64), *(np.zeros(0) for _ in range(5)))
    return Series(
        *(
            np.concatenate([getattr(part, name) for part in parts])
            for name in Series.__dataclass_fields__
        )
    )


# {
#   "責務": {"ModelCache": "使う版の模型を、見積もったメモリの上限まで保持する"},
#   "フィールド": {
#     "_root": "模型の保存先", "max_bytes": "見積もりの合計の上限",
#     "size_bytes": "保持している版の見積もりの合計",
#     "_models": "版ごとの((模型, 情報), 見積もり)。使った順",
#     "_wanted": "当日の版。先読みする順", "_queue": "まだ先読みしていない版"
#   },
#   "処理": [
#     "見積もりは模型のファイルの大きさです",
#     "上限を超える場合は、当日に使わない版を、使っていない順に捨てる",
#     "当日の版は追い出さない。入らない版は、使うたびに読んで保持しない"
#   ],
#   "補足": [
#     "版は毎回同じ順に使うので、当日の版を古い順に捨てると、読み直しばかりになるためです",
#     "当日の版を渡していない場合は、全部の版が捨てる対象です"
#   ]
# }
class ModelCache:
    # {
    #   "責務": {"__init__": "空の保持を作る"},
    #   "処理": ["保存先と上限を持つ"],
    #   "引数": {"root": "模型の保存先", "max_bytes": "模型のファイルの大きさの合計の上限"},
    #   "戻り値": []
    # }
    def __init__(self, root: Path, max_bytes: int) -> None:
        self._root = root
        self.max_bytes = max_bytes
        self.size_bytes = 0
        self._models: OrderedDict[str, tuple[tuple[ModelBundle, dict], int]] = OrderedDict()
        self._wanted: dict[str, None] = {}
        self._queue: list[str] = []

    # {
    #   "責務": {"__len__": "保持している版の数を返す"},
    #   "処理": ["数える"],
    #   "引数": {},
    #   "戻り値": {"count": "数"}
    # }
    def __len__(self) -> int:
        return len(self._models)

    # {
    #   "責務": {"__contains__": "版を保持しているか調べる"},
    #   "処理": ["名前を探す"],
    #   "引数": {"version": "版の名前"},
    #   "戻り値": {"held": "保持していればTrue"}
    # }
    def __contains__(self, version: object) -> bool:
        return version in self._models

    # {
    #   "責務": {"want": "当日に使う版を指定する"},
    #   "処理": ["一覧が変わった場合だけ、保持していない版を先読みの対象にする"],
    #   "引数": {"versions": "当日の版。先読みする順"},
    #   "戻り値": []
    # }
    def want(self, versions: Sequence[str]) -> None:
        if list(versions) == list(self._wanted):
            return
        self._wanted = dict.fromkeys(versions)
        self._queue = [version for version in self._wanted if version not in self._models]

    # {
    #   "責務": {"preload_one": "当日の版を1つ、上限に入る場合だけ先に読む"},
    #   "処理": [
    #     "保持していない次の版を選ぶ。入らない版は読まずに飛ばす",
    #     "読み込みの失敗はログに残して、先読みの対象から外す"
    #   ],
    #   "引数": {},
    #   "戻り値": {"worked": "1版を読もうとしたらTrue。読む版がなければFalse"}
    # }
    def preload_one(self) -> bool:
        while self._queue:
            version = self._queue.pop(0)
            if version in self._models:
                continue
            try:
                size = model_file_bytes(self._root, version)
                if not self._make_room(size):
                    continue
                self._keep(version, self._load(version), size)
            except Exception as error:
                # 予測の時にも失敗し、model_errorとして記録される
                _logger.warning("模型を先に読めません: %s: %s", version, error)
            return True
        return False

    # {
    #   "責務": {"get": "版の模型と情報を返す"},
    #   "処理": ["保持していれば返す", "なければ読み込み、上限に入る場合だけ保持する"],
    #   "引数": {"version": "版の名前"},
    #   "戻り値": ["模型の組", "版の情報"],
    #   "エラー": {"Exception": "load_modelの失敗"}
    # }
    def get(self, version: str) -> tuple[ModelBundle, dict]:
        found = self._models.get(version)
        if found is not None:
            self._models.move_to_end(version)
            return found[0]
        loaded = self._load(version)
        size = model_file_bytes(self._root, version)
        if self._make_room(size):
            self._keep(version, loaded, size)
        return loaded

    # {
    #   "責務": {"_load": "版を読み込む"},
    #   "処理": ["読み込んで、tcnの版はCPUの1スレッドにする", "情報に版の名前を足す"],
    #   "引数": {"version": "版の名前"},
    #   "戻り値": ["模型の組", "版の情報"],
    #   "エラー": {"Exception": "load_modelの失敗"}
    # }
    def _load(self, version: str) -> tuple[ModelBundle, dict]:
        models, meta = load_model(self._root, version)
        if models.direction.kind == SEQUENCE_METHOD:
            require_torch().set_num_threads(1)
        return models, meta | {"version": version}

    # {
    #   "責務": {"_make_room": "指定の大きさが入るように、当日に使わない版を捨てる"},
    #   "処理": ["上限を超える間、当日に使わない版を、使っていない順に捨てる"],
    #   "引数": {"size": "入れる版の見積もり"},
    #   "戻り値": {"fits": "入ればTrue"}
    # }
    def _make_room(self, size: int) -> bool:
        if size > self.max_bytes:
            return False
        for version in [name for name in self._models if name not in self._wanted]:
            if self.size_bytes + size <= self.max_bytes:
                break
            self.size_bytes -= self._models.pop(version)[1]
        return self.size_bytes + size <= self.max_bytes

    # {
    #   "責務": {"_keep": "読んだ版を保持する"},
    #   "処理": ["一覧と合計に足す"],
    #   "引数": {"version": "版の名前", "loaded": "模型と情報", "size": "見積もり"},
    #   "戻り値": []
    # }
    def _keep(self, version: str, loaded: tuple[ModelBundle, dict], size: int) -> None:
        self._models[version] = (loaded, size)
        self.size_bytes += size


# {
#   "責務": {"LiveRates": "記録中の価格から、円に直す値を返す"},
#   "フィールド": {"_store": "価格の保存先"}
# }
class LiveRates:
    # {
    #   "責務": {"__init__": "保存先を持つ"},
    #   "処理": ["保存先を残す"],
    #   "引数": {"store": "価格の保存先"},
    #   "戻り値": []
    # }
    def __init__(self, store: Store) -> None:
        self._store = store

    # {
    #   "責務": {"at": "指定の時刻以前に終わった最新の気配の足の、円の値を返す"},
    #   "処理": [
    #     "円は1",
    #     "他の通貨は、取引先で決まる通貨と円の組の足の中値の終値を読む"
    #   ],
    #   "引数": {
    #     "currency": "通貨", "ts_ms": "時刻", "venue": "取引先",
    #     "max_age_ms": "使う足の古さの上限。Noneなら上限なし(古い足は警告だけ出す)"
    #   },
    #   "戻り値": {"rate": "円の値。足がないか読めなければNone。上限指定で足がなければNone"},
    #   "補足": [
    #     "組の決め方は口座の模擬と同じです。FXはgmo_fx、暗号資産は同じ取引先です",
    #     "新しく建てる判断は上限を指定し、決済と評価は上限なしで今まで通り読みます",
    #     "上限なしで、ENTRY_RATE_MAX_AGE_MSより古い足を使う時は警告を出します"
    #   ]
    # }
    def at(
        self, currency: str, ts_ms: int, venue: str, *, max_age_ms: int | None = None
    ) -> float | None:
        if currency == "JPY":
            return 1.0
        source, symbol = _rate_pair(venue, currency)
        # 上限つきの時は、上限より古い足を検索の時点で除く
        first = None if max_age_ms is None else ts_ms - max_age_ms
        try:
            found = self._store.latest_quote(source, symbol, ts_ms - MINUTE_MS, first)
        except sqlite3.Error as error:
            _logger.warning("円に直す値を読めません: %s %s: %s", source, symbol, error)
            return None
        if found is None:
            return None
        start, close = found
        if max_age_ms is None and ts_ms - start > ENTRY_RATE_MAX_AGE_MS:
            _logger.warning(
                "古い気配で円に直します: %s %s 足の始まり=%d 時刻=%d", source, symbol, start, ts_ms
            )
        return close
