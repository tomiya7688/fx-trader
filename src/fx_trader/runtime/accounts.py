# {
#   "責務": {
#     "runtime.accounts": "複数の仮想口座の設定(AccountSpec)と、外部の戦略の差し込み口を定義する"
#   },
#   "補足": [
#     "口座の識別子は ledger.records の形(例: main、random-01、trend-01)です",
#     "設定ファイルは config/accounts.toml です。省略すると識別子mainの1口座で、今と同じ動作です",
#     "売買の方針は、modelが採用した版の予測で建てる今の動作、",
#     "externalが戦略のオブジェクト(ExternalStrategy)の返す向きで建てる動作です",
#     "戦略のオブジェクトは設定ファイルに書かず、Runtimeを作る側が渡します",
#     "戦略の実装は src/fx_trader/strategies/ の担当で、ここは薄い差し込み口だけを持ちます",
#     "設定の strategy(戦略の名前)、seed、strategy_settings は、",
#     "strategies.external.build_strategies が戦略のオブジェクトにします"
#   ]
# }
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Protocol

from fx_trader.config import ConfigError
from fx_trader.ledger.records import ACCOUNT_MAIN, valid_account_id
from fx_trader.strategies.signals import STRATEGIES, strategy_settings_from
from fx_trader.trading.risk import RiskConfig

# 売買の方針。採用した版の予測で建てる、戦略のオブジェクトの向きで建てる
POLICIES = ("model", "external")
# 口座の設定でリスクの上限として上書きできる項目。基準予算は initial_cash で決める
_RISK_FIELDS = tuple(item.name for item in fields(RiskConfig) if item.name != "budget_yen")


# {
#   "責務": {"AccountSpec": "仮想口座1つの設定を保持する"},
#   "フィールド": {
#     "account_id": "口座の識別子", "initial_cash": "初期の資金(円)。Noneはリスクの設定の基準予算",
#     "policy": "売買の方針。modelかexternal",
#     "versions": "使う版の名前。空なら起動で渡した全部の対象",
#     "risk": "リスクの上限の上書き(trade_risk_shareなど。基準予算は除く)",
#     "strategy": "生成戦略の名前。方針externalだけ。Noneは呼ぶ側が戦略を渡す",
#     "seed": "戦略の乱数の種(0以上の整数)",
#     "strategy_settings": "戦略の設定の上書き(StrategySettingsの項目)"
#   },
#   "エラー": {
#     "ConfigError": "識別子の形が不正、資金が正でない、方針を知らない、上書きの名前を知らない、",
#     "ConfigError(続き)": "戦略の名前、種、設定が不正、方針modelの口座に戦略がある"
#   }
# }
@dataclass(frozen=True)
class AccountSpec:
    account_id: str = ACCOUNT_MAIN
    initial_cash: float | None = None
    policy: str = "model"
    versions: tuple[str, ...] = ()
    risk: Mapping[str, float] = field(default_factory=dict)
    strategy: str | None = None
    seed: int = 0
    strategy_settings: Mapping[str, float] = field(default_factory=dict)

    # {
    #   "責務": {"__post_init__": "設定の値を検査する"},
    #   "処理": ["識別子の形、資金、方針、リスクの上書きの名前と範囲を調べる"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "値が不正"}
    # }
    def __post_init__(self) -> None:
        if not valid_account_id(self.account_id):
            raise ConfigError(f"口座の識別子が不正です: {self.account_id!r}")
        cash = self.initial_cash
        # nanは比較がFalseになるので、一緒に除ける
        if cash is not None and not (
            isinstance(cash, int | float) and math.isfinite(cash) and cash > 0
        ):
            raise ConfigError(f"{self.account_id}: initial_cash は正の数にします: {cash!r}")
        if self.policy not in POLICIES:
            raise ConfigError(f"{self.account_id}: policy は{POLICIES}のどれかにします")
        unknown = set(self.risk) - set(_RISK_FIELDS)
        if unknown:
            raise ConfigError(f"{self.account_id}: 知らないリスクの項目です: {sorted(unknown)}")
        # 上書きの値の範囲を、起動の前に確かめる
        self.risk_config(RiskConfig())
        self._check_strategy()

    # {
    #   "責務": {"_check_strategy": "戦略の名前、種、設定を検査する"},
    #   "処理": ["戦略は方針externalだけ。名前は生成戦略の一覧、種は0以上の整数、設定は項目と範囲"],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "値が不正"}
    # }
    def _check_strategy(self) -> None:
        name = self.account_id
        seed = self.seed
        if type(seed) is not int or seed < 0:
            raise ConfigError(f"{name}: seed は0以上の整数にします: {seed!r}")
        if self.strategy is None:
            if self.strategy_settings:
                raise ConfigError(f"{name}: strategy_settings は strategy と一緒に書きます")
            return
        if self.policy != "external":
            raise ConfigError(f"{name}: strategy は policy = 'external' の口座だけに書けます")
        if self.strategy not in STRATEGIES:
            raise ConfigError(f"{name}: 知らない戦略です: {self.strategy!r}")
        try:
            strategy_settings_from(self.strategy_settings)
        except ValueError as error:
            raise ConfigError(f"{name}: {error}") from error

    # {
    #   "責務": {"risk_config": "口座のリスクの設定を作る"},
    #   "処理": ["全体の設定の基準予算を口座の資金に替え、上書きを当てはめる"],
    #   "引数": {"base": "全体のリスクの設定"},
    #   "戻り値": {"risk": "口座のリスクの設定"},
    #   "エラー": {"ConfigError": "上書きが範囲の外"}
    # }
    def risk_config(self, base: RiskConfig) -> RiskConfig:
        cash = base.budget_yen if self.initial_cash is None else float(self.initial_cash)
        return replace(base, budget_yen=cash, **self.risk)


# {
#   "責務": {"default_accounts": "口座を指定しない時の口座の一覧を返す"},
#   "戻り値": {"accounts": "識別子mainの1口座。資金はリスクの設定の基準予算、方針はmodel"}
# }
def default_accounts() -> tuple[AccountSpec, ...]:
    return (AccountSpec(),)


# {
#   "責務": {"load_accounts_config": "TOMLの[[account]]表から、口座の一覧を読む"},
#   "処理": [
#     "ファイルを読み、知らない項目を除く",
#     "識別子が重なる口座と、口座が1つもない設定は不正にする"
#   ],
#   "引数": {"path": "設定ファイル"},
#   "戻り値": {"accounts": "口座の一覧。ファイルの順"},
#   "エラー": {"ConfigError": "読めない、知らない項目、範囲の外、識別子の重複、口座がない"}
# }
def load_accounts_config(path: Path) -> tuple[AccountSpec, ...]:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"設定を読めません: {path}: {error}") from error
    tables = raw.get("account", [])
    if not isinstance(tables, list) or not tables:
        raise ConfigError(f"口座がありません: {path}")
    specs = tuple(_spec(table) for table in tables)
    seen: set[str] = set()
    for spec in specs:
        if spec.account_id in seen:
            raise ConfigError(f"口座の識別子が重なっています: {spec.account_id}")
        seen.add(spec.account_id)
    return specs


# {
#   "責務": {"_spec": "設定の表1つから口座の設定を作る"},
#   "引数": {"table": "TOMLの表"},
#   "戻り値": {"spec": "口座の設定"},
#   "エラー": {"ConfigError": "知らない項目、型が違う、範囲の外"}
# }
def _spec(table: Any) -> AccountSpec:
    if not isinstance(table, dict):
        raise ConfigError("口座の設定が表ではありません")
    body = dict(table)
    unknown = set(body) - {
        "id",
        "initial_cash",
        "policy",
        "versions",
        "risk",
        "strategy",
        "seed",
        "strategy_settings",
    }
    if unknown:
        raise ConfigError(f"知らない項目です: {sorted(unknown)}")
    if "id" not in body:
        raise ConfigError("口座に id がありません")
    versions = body.get("versions", [])
    if not isinstance(versions, list) or not all(isinstance(item, str) for item in versions):
        raise ConfigError(f"{body['id']}: versions は文字列の一覧にします")
    risk = body.get("risk", {})
    if not isinstance(risk, dict):
        raise ConfigError(f"{body['id']}: risk は表にします")
    settings = body.get("strategy_settings", {})
    if not isinstance(settings, dict):
        raise ConfigError(f"{body['id']}: strategy_settings は表にします")
    try:
        return AccountSpec(
            account_id=body["id"],
            initial_cash=body.get("initial_cash"),
            policy=body.get("policy", "model"),
            versions=tuple(versions),
            risk=dict(risk),
            strategy=body.get("strategy"),
            seed=body.get("seed", 0),
            strategy_settings=dict(settings),
        )
    except TypeError as error:
        raise ConfigError(f"設定の型が違います: {error}") from error


# {
#   "責務": {"StrategyView": "外部の戦略が建てる向きを決めるために渡す、対象1件の値を保持する"},
#   "フィールド": {
#     "account_id": "口座の識別子", "symbol": "銘柄", "source": "取得元",
#     "horizon_min": "予想の時間幅(分)", "ts_ms": "予測の時刻(予測の間隔に切り下げた時刻)",
#     "bid": "買値", "ask": "売値",
#     "position_side": "この口座の、この銘柄の建玉の向き。建玉がなければ0",
#     "step_min": "対象の予測の間隔(分)。戦略が足をまとめる分の初期値"
#   }
# }
@dataclass(frozen=True)
class StrategyView:
    account_id: str
    symbol: str
    source: str
    horizon_min: int
    ts_ms: int
    bid: float
    ask: float
    position_side: int = 0
    step_min: int = 15

    # {
    #   "責務": {"mid": "中値を返す"},
    #   "戻り値": {"mid": "買値と売値の平均"}
    # }
    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


# {
#   "責務": {"ExternalStrategy": "口座の方針externalで、建てる向きを返す戦略の差し込み口"},
#   "補足": [
#     "name: 記録の予測の版に入れる名前(口座の識別子と別に、戦略を区別する)",
#     "entry_direction: 対象ごとに予測の間隔で呼ぶ。買いは1、売りは-1、建てないは0を返す",
#     "返した向きは、建てる判定(スプレッド、時間帯、停止、重複、損切りと数量、上限)を通ります。",
#     "自信と期待値の検査だけ省きます。戦略は値幅の予想を持たないためです",
#     "例外を投げるか、1、-1、0以外を返すと、その回は建てず、通知します"
#   ]
# }
class ExternalStrategy(Protocol):
    name: str

    # {
    #   "責務": {"entry_direction": "対象の建てる向きを返す"},
    #   "引数": {"view": "対象の値"},
    #   "戻り値": {"direction": "1、-1、0"}
    # }
    def entry_direction(self, view: StrategyView) -> int: ...
