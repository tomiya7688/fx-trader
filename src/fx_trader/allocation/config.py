# {
#   "責務": {"allocation.config": "順位と割合の見直しの設定を保持し、検査する"},
#   "補足": [
#     "初期値は docs/features/risk-and-allocation.md の「順位と割合の見直し」の表の値です(提案)",
#     "商品の種類(fx、crypto、今後の株式など)は、名前の文字列と kinds の表で決めます。",
#     "kinds にない名前は default_kind の種類です。コードは特定の種類に依存しません"
#   ]
# }
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from fx_trader.config import ConfigError
from fx_trader.ledger.records import ACCOUNTS, valid_account_id


# {
#   "責務": {"AllocationConfig": "順位と割合の見直しの設定を保持する。範囲外なら作れない"},
#   "フィールド": {
#     "review_days": "見直しの周期(取引日)", "lookback_days": "成績に使う窓(取引日)",
#     "half_life_days": "古い記録の重みが半分になる日数",
#     "prior_count": "件数で0に近づける、仮想の件数",
#     "prior_pnl_yen": "損益の成績で、仮想の件数1件あたりの損益の絶対値(円)。prior_scaleがfixedの時と、窓に取引がない時に使う",
#     "prior_scale": "事前値の決め方。median(窓の中の1件の損益の絶対値の中央値。数十円の取引でも順位がつく)かfixed(prior_pnl_yen)",
#     "pnl_weight": "信頼度に占める損益の成績の重み", "accuracy_weight": "同じく正解率の成績の重み",
#     "min_count": "順位をつけるのに必要な、窓の中の取引の件数",
#     "smoothing": "見直しごとに、目標へ近づく割合(1は平滑化なし)",
#     "initial_share": "新しい商品の最初の割合", "probation_share": "仮組み入れの1商品の割合",
#     "probation_total": "仮組み入れの割合の合計の上限",
#     "symbol_share": "1商品の割合の上限(使える証拠金に対して)",
#     "default_kind_cap": "種類ごとの上限がない種類の、割合の上限",
#     "kind_caps": "種類ごとの割合の上限", "exclude_below": "これ未満の信頼度の商品は割合を0にする",
#     "kinds": "種類ごとの商品の名前の一覧", "default_kind": "kinds にない名前の種類",
#     "account": "成績に使う口座。virtualかreal",
#     "account_id": "成績に使う口座の識別子。Noneは絞らない"
#   },
#   "エラー": {"ConfigError": "値が範囲の外(起動を中止する)"}
# }
@dataclass(frozen=True)
class AllocationConfig:
    review_days: int = 5
    lookback_days: int = 60
    half_life_days: float = 20.0
    prior_count: float = 10.0
    prior_pnl_yen: float = 2000.0
    prior_scale: str = "median"
    pnl_weight: float = 0.7
    accuracy_weight: float = 0.3
    min_count: int = 10
    smoothing: float = 0.5
    initial_share: float = 0.02
    probation_share: float = 0.02
    probation_total: float = 0.10
    symbol_share: float = 0.4
    default_kind_cap: float = 0.6
    kind_caps: Mapping[str, float] = field(default_factory=dict)
    exclude_below: float = 0.0
    kinds: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    default_kind: str = "other"
    account: str = "virtual"
    account_id: str | None = None

    # {
    #   "責務": {"__post_init__": "値の範囲を確かめる"},
    #   "処理": [
    #     "日数と件数は1以上、割合は0以上1以下(平滑化と上限は0より大きい)",
    #     "重みは0以上で合計が正、1つの商品が2つの種類に入っていないか調べる"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    def __post_init__(self) -> None:
        for name in ("review_days", "lookback_days", "min_count"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} は1以上にします: {getattr(self, name)}")
        for name in ("half_life_days", "prior_pnl_yen"):
            value = getattr(self, name)
            # nanは比較がFalseになるので、一緒に除ける
            if not (math.isfinite(value) and value > 0):
                raise ConfigError(f"{name} は正の数にします: {value}")
        for name in ("prior_count", "pnl_weight", "accuracy_weight"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ConfigError(f"{name} は0以上にします: {value}")
        if self.prior_scale not in ("median", "fixed"):
            raise ConfigError(f"prior_scale はmedianかfixedにします: {self.prior_scale}")
        if self.pnl_weight + self.accuracy_weight <= 0:
            raise ConfigError("pnl_weight と accuracy_weight の合計は正にします")
        for name in ("smoothing", "symbol_share", "default_kind_cap"):
            if not 0 < getattr(self, name) <= 1:
                raise ConfigError(f"{name} は0より大きく1以下にします: {getattr(self, name)}")
        for name in ("initial_share", "probation_share", "probation_total"):
            if not 0 <= getattr(self, name) <= 1:
                raise ConfigError(f"{name} は0以上1以下にします: {getattr(self, name)}")
        if not -1 <= self.exclude_below <= 1:
            raise ConfigError(f"exclude_below は-1以上1以下にします: {self.exclude_below}")
        for name, cap in self.kind_caps.items():
            if not 0 < cap <= 1:
                raise ConfigError(f"kind_caps.{name} は0より大きく1以下にします: {cap}")
        if self.account not in ACCOUNTS:
            raise ConfigError(f"account は{ACCOUNTS}のどれかにします: {self.account}")
        if self.account_id is not None and not valid_account_id(self.account_id):
            raise ConfigError(f"account_id の形が不正です: {self.account_id!r}")
        seen: dict[str, str] = {}
        for kind, names in self.kinds.items():
            for name in names:
                if seen.setdefault(name, kind) != kind:
                    raise ConfigError(f"{name} が2つの種類に入っています: {seen[name]}、{kind}")
        if not self.default_kind:
            raise ConfigError("default_kind が空です")

    # {
    #   "責務": {"kind_cap": "種類の割合の上限を返す"},
    #   "引数": {"kind": "種類"},
    #   "戻り値": {"cap": "kind_caps の値。なければ default_kind_cap"}
    # }
    def kind_cap(self, kind: str) -> float:
        return float(self.kind_caps.get(kind, self.default_kind_cap))


# {
#   "責務": {"kind_of": "商品の名前から、種類を決める"},
#   "処理": [
#     "kinds の一覧から、名前そのものを探す",
#     "なければ、取引先の接頭辞(「:」の前)を除いた名前を探す",
#     "どちらにもなければ default_kind"
#   ],
#   "引数": {"symbol": "商品の名前", "config": "設定"},
#   "戻り値": {"kind": "種類の名前"}
# }
def kind_of(symbol: str, config: AllocationConfig) -> str:
    bare = symbol.rpartition(":")[2]
    for name in (symbol, bare):
        for kind, names in config.kinds.items():
            if name in names:
                return kind
    return config.default_kind


# {
#   "責務": {"load_allocation_config": "TOMLの[allocation]表から設定を読む"},
#   "処理": [
#     "ファイルを読む", "知らない項目を除く",
#     "kinds と kind_caps は[allocation.kinds]、[allocation.kind_caps]の表から読む"
#   ],
#   "引数": {"path": "設定ファイル"},
#   "戻り値": {"config": "順位と割合の見直しの設定"},
#   "エラー": {"ConfigError": "読めない、知らない項目、範囲の外"}
# }
def load_allocation_config(path: Path) -> AllocationConfig:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"設定を読めません: {path}: {error}") from error
    table: dict[str, Any] = dict(raw.get("allocation", {}))
    unknown = set(table) - {item.name for item in fields(AllocationConfig)}
    if unknown:
        raise ConfigError(f"知らない項目です: {sorted(unknown)}")
    try:
        kinds = {
            str(kind): tuple(map(str, names)) for kind, names in table.pop("kinds", {}).items()
        }
        caps = {str(kind): float(cap) for kind, cap in table.pop("kind_caps", {}).items()}
        return AllocationConfig(**table, kinds=kinds, kind_caps=caps)
    # 表でない、数でない値は、型の違いとして設定の誤りに統一する
    except (TypeError, ValueError, AttributeError) as error:
        raise ConfigError(f"設定の型が違います: {error}") from error
