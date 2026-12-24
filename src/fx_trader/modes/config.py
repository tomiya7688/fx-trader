# {
#   "責務": {
#     "modes.config": "運用モードの設定(停止ルールの値、昇格と再開の条件)を保持し、検査する"
#   },
#   "補足": [
#     "初期値は docs/features/modes.md の表の値です。提案の値も同じ初期値にしています",
#     "基準予算、日の損失の割合、取引する自信の下限は RiskConfig と同じ値を使います(from_risk)",
#     "実践中の変更は翌取引日から有効にします。これは ModeManager.schedule_config が行います"
#   ]
# }
import math
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from fx_trader.config import ConfigError
from fx_trader.trading.risk import RiskConfig

# 停止ルールの番号から、再開の期間と件数を決める理由の分類
_GROUPS = {
    "G7": "excess_profit",
    "G8": "excess_profit",
    "G6": "accuracy",
    "S1": "accuracy",
    "S3": "accuracy",
    "G1": "big_loss",
    "G2": "big_loss",
    "G3": "loss_streak",
    "G4": "loss_streak",
    "G5": "loss_streak",
    "S2": "pnl",
}
# 理由の分類ごとの、再開に必要な(取引日数、仮想口座の取引の件数)の初期値
_RESUME = {
    "excess_profit": (3, 30),
    "accuracy": (10, 100),
    "big_loss": (10, 100),
    # 日勝率のWilson下限(day_win)でも判定するので、日数は10に縮める(旧20)
    "loss_streak": (10, 100),
    "pnl": (20, 200),
}


# {
#   "責務": {"_resume_default": "再開の条件の初期値の写しを返す"},
#   "戻り値": {"resume": "理由の分類ごとの(日数, 件数)"}
# }
def _resume_default() -> dict[str, tuple[int, int]]:
    return dict(_RESUME)


# {
#   "責務": {"ModesConfig": "運用モードの設定を保持する。範囲外なら作れない"},
#   "フィールド": {
#     "budget_yen": "基準予算(円)", "g1_loss_yen": "G1 日の損失の上限(円)",
#     "g2_loss_share": "G2 日の損失の、基準予算に対する割合",
#     "g3_days": "G3 損失の日が連続する日数", "g4_days": "G4 大きな損失の日が続く日数",
#     "g4_loss_yen": "G4 大きな損失の下限(円)",
#     "g5_loss_share": "G5 大きな損失の、基準予算に対する割合",
#     "g6_min_count": "G6 判定に必要な件数", "g6_accuracy": "G6 日の正解率の下限(これ未満で該当)",
#     "g7_profit_yen": "G7 日の利益の上限(円。超えると該当)",
#     "g8_profit_share": "G8 日の利益の、基準予算に対する割合(超えると該当)",
#     "s1_window": "S1 直近の件数", "s1_accuracy": "S1 正解率の下限",
#     "s2_window": "S2 直近の取引の件数", "s2_profit_factor": "S2 利益合計÷損失合計の下限",
#     "s3_min_count": "S3 判定に必要な件数", "s3_accuracy": "S3 日の正解率の下限",
#     "min_confidence": "予測の結果に数える、方向の自信の下限",
#     "price_gap_s": "緊急停止にする、価格が届かない秒数(実口座。60秒のまま維持)",
#     "signal_stale_s": "合図を出さない(建てない)条件の、気配の遅れの秒数。緊急停止にはしない",
#     "order_failure_limit": "緊急停止にする、注文の失敗の連続の回数(設計に値がないため提案)",
#     "promote_days": "昇格に必要な、市場が開いた取引日の数",
#     "promote_trades": "昇格に必要な、仮想口座の取引の件数",
#     "min_profit_factor": "昇格に必要な、利益合計÷損失合計",
#     "max_drawdown_share": "昇格に許す、資産の最大の下落の、基準予算に対する割合",
#     "order_confirmed": "口座と注文の「注文機能の確認」が済んだか。済むまで昇格の候補にならない",
#     "resume": "理由の分類ごとの、再開に必要な(取引日数, 件数)",
#     "review_stops": "見直しが必要になる、停止の回数",
#     "review_window_days": "その停止を数える取引日数",
#     "review_stuck_days": "評価のまま基準を満たせない取引日数",
#     "revoke_max_tries": "承認の取り消しで、注文の取消を試す上限の回数",
#     "revoke_retry_s": "注文の取消を試し直すまでの秒数",
#     "revoke_confirm_s": "注文の決着と即時決済の完了を待つ期限の秒数。超えたら取消失敗",
#     "promote_span_days": "昇格のC2: 評価期間の暦の日数の下限(1年)",
#     "promote_max_drawdown_share": "昇格のC4: 資産の最大の下落の、基準予算に対する上限(10%)",
#     "promote_hac_z": "昇格のC1: 平均の下限を求める、Newey-Westの標準誤差の倍率(両側95%は1.96)",
#     "promote_ruin_share": "昇格のC5: 循環ブロック・ブートストラップで資産が0以下になる割合の上限",
#     "promote_bootstrap_runs": "昇格のC5: ブートストラップの回数(1万回)",
#     "promote_bootstrap_block": "昇格のC5: 循環ブロックの長さ(取引日)",
#     "promote_bootstrap_seed": "昇格のC5: 乱数の種(判定の記録に残す)",
#     "promote_pvalue": "昇格のC6: 多重検定の補正後の有意水準",
#     "promote_cost_share": "昇格のC8: 費用率の上限(費用の合計÷費用の前の損益の合計)"
#   },
#   "エラー": {"ConfigError": "値が範囲の外(起動を中止する)"}
# }
@dataclass(frozen=True)
class ModesConfig:
    budget_yen: float = 100_000.0
    g1_loss_yen: float = 100_000.0
    g2_loss_share: float = 0.10
    g3_days: int = 3
    g3_window: int = 10
    g3_target: float = 0.6
    g3_z: float = 1.645
    day_win_lower: float = 0.5
    g4_days: int = 2
    g4_loss_yen: float = 30_000.0
    g5_loss_share: float = 0.05
    g6_min_count: int = 10
    g6_accuracy: float = 0.45
    g7_profit_yen: float = 500_000.0
    g8_profit_share: float = 0.30
    s1_window: int = 30
    s1_accuracy: float = 0.45
    s2_window: int = 30
    s2_profit_factor: float = 0.9
    s3_min_count: int = 10
    s3_accuracy: float = 0.40
    min_confidence: float = 0.58
    price_gap_s: int = 60
    signal_stale_s: int = 5
    order_failure_limit: int = 3
    promote_days: int = 20
    promote_trades: int = 200
    min_profit_factor: float = 1.2
    max_drawdown_share: float = 0.20
    order_confirmed: bool = False
    resume: dict[str, tuple[int, int]] = field(default_factory=_resume_default)
    review_stops: int = 2
    review_window_days: int = 60
    review_stuck_days: int = 40
    revoke_max_tries: int = 3
    revoke_retry_s: int = 10
    revoke_confirm_s: int = 120
    promote_span_days: int = 365
    promote_max_drawdown_share: float = 0.10
    promote_hac_z: float = 1.96
    promote_ruin_share: float = 0.01
    promote_bootstrap_runs: int = 10_000
    promote_bootstrap_block: int = 5
    promote_bootstrap_seed: int = 0
    promote_pvalue: float = 0.05
    promote_cost_share: float = 0.50

    # {
    #   "責務": {"__post_init__": "値の範囲を確かめる"},
    #   "処理": [
    #     "金額は正の有限の数、割合は0より大きく1以下、日数と件数は1以上か調べる",
    #     "再開の条件に、5つの理由の分類がそろい、日数と件数が1以上か調べる"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    def __post_init__(self) -> None:
        for name in ("budget_yen", "g1_loss_yen", "g4_loss_yen", "g7_profit_yen"):
            value = getattr(self, name)
            # nanは比較がFalseになるので、一緒に除ける
            if not (math.isfinite(value) and value > 0):
                raise ConfigError(f"{name} は正の数にします: {value}")
        shares = (
            "g2_loss_share",
            "g5_loss_share",
            "g6_accuracy",
            "g8_profit_share",
            "s1_accuracy",
            "s3_accuracy",
            "max_drawdown_share",
        )
        for name in shares:
            if not 0 < getattr(self, name) <= 1:
                raise ConfigError(f"{name} は0より大きく1以下にします: {getattr(self, name)}")
        if not 0.5 < self.min_confidence <= 1:
            raise ConfigError(f"min_confidence は0.5より大きく1以下にします: {self.min_confidence}")
        if not (math.isfinite(self.s2_profit_factor) and self.s2_profit_factor > 0):
            raise ConfigError("s2_profit_factor は正の数にします")
        if not (math.isfinite(self.min_profit_factor) and self.min_profit_factor > 0):
            raise ConfigError("min_profit_factor は正の数にします")
        for name in ("g3_target", "day_win_lower"):
            if not 0 < getattr(self, name) < 1:
                raise ConfigError(f"{name} は0より大きく1未満にします: {getattr(self, name)}")
        if not (math.isfinite(self.g3_z) and self.g3_z > 0):
            raise ConfigError("g3_z は正の数にします")
        if not (math.isfinite(self.promote_hac_z) and self.promote_hac_z > 0):
            raise ConfigError("promote_hac_z は正の数にします")
        for name in ("promote_max_drawdown_share", "promote_ruin_share", "promote_pvalue"):
            if not 0 < getattr(self, name) < 1:
                raise ConfigError(f"{name} は0より大きく1未満にします: {getattr(self, name)}")
        if not 0 < self.promote_cost_share <= 1:
            raise ConfigError(
                f"promote_cost_share は0より大きく1以下にします: {self.promote_cost_share}"
            )
        for name in ("promote_span_days", "promote_bootstrap_runs", "promote_bootstrap_block"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} は1以上にします: {getattr(self, name)}")
        if self.promote_bootstrap_seed < 0:
            raise ConfigError("promote_bootstrap_seed は0以上にします")
        counts = (
            "g3_days",
            "g3_window",
            "g4_days",
            "g6_min_count",
            "s1_window",
            "s2_window",
            "s3_min_count",
            "price_gap_s",
            "signal_stale_s",
            "order_failure_limit",
            "promote_days",
            "promote_trades",
            "review_stops",
            "review_window_days",
            "review_stuck_days",
            "revoke_max_tries",
            "revoke_retry_s",
            "revoke_confirm_s",
        )
        for name in counts:
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} は1以上にします")
        if set(self.resume) != set(_RESUME):
            raise ConfigError(f"resume の分類が違います: {sorted(set(self.resume) ^ set(_RESUME))}")
        for name, (days, trades) in self.resume.items():
            if days < 1 or trades < 1:
                raise ConfigError(f"resume.{name} は1以上にします")

    # {
    #   "責務": {"from_risk": "リスクの設定と同じ値を引き継いで、運用モードの設定を作る"},
    #   "処理": ["基準予算、日の損失の割合、自信の下限を写し、他は指定か初期値にする"],
    #   "引数": {"risk": "リスクの設定", "changes": "上書きする項目"},
    #   "戻り値": {"config": "運用モードの設定"},
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    @classmethod
    def from_risk(cls, risk: RiskConfig, **changes: Any) -> ModesConfig:
        values = {
            "budget_yen": risk.budget_yen,
            "g2_loss_share": risk.daily_loss_share,
            "min_confidence": risk.min_confidence,
        }
        return cls(**(values | changes))

    # {
    #   "責務": {"with_changes": "一部の項目を変えた設定を作る"},
    #   "引数": {"changes": "上書きする項目"},
    #   "戻り値": {"config": "運用モードの設定"},
    #   "エラー": {"ConfigError": "範囲の外"}
    # }
    def with_changes(self, **changes: Any) -> ModesConfig:
        return replace(self, **changes)


# {
#   "責務": {"reason_group": "停止ルールの番号から、再開の条件を決める理由の分類を返す"},
#   "引数": {"code": "G1からG8、S1からS3"},
#   "戻り値": {"group": "理由の分類"},
#   "エラー": {"KeyError": "知らない番号"}
# }
def reason_group(code: str) -> str:
    return _GROUPS[code]


# {
#   "責務": {"resume_requirement": "評価に入った理由から、再開に必要な日数と件数を決める"},
#   "処理": [
#     "理由の番号を分類にし、分類ごとの日数と件数を探す",
#     "重なった場合は、日数と件数をそれぞれ長いほうにする。理由がなければ昇格と同じ"
#   ],
#   "引数": {"config": "設定", "codes": "評価に入った理由の番号"},
#   "戻り値": {"requirement": "(取引日数, 件数)"}
# }
def resume_requirement(config: ModesConfig, codes: Iterable[str]) -> tuple[int, int]:
    needs = [config.resume[reason_group(code)] for code in codes]
    if not needs:
        return config.promote_days, config.promote_trades
    return max(days for days, _ in needs), max(trades for _, trades in needs)


# {
#   "責務": {"load_modes_config": "TOMLの[modes]表から設定を読む"},
#   "処理": ["ファイルを読む", "知らない項目を除く", "再開の条件は[modes.resume]表から読む"],
#   "引数": {"path": "設定ファイル"},
#   "戻り値": {"config": "運用モードの設定"},
#   "エラー": {"ConfigError": "読めない、知らない項目、範囲の外"}
# }
def load_modes_config(path: Path) -> ModesConfig:
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"設定を読めません: {path}: {error}") from error
    table = dict(raw.get("modes", {}))
    unknown = set(table) - {field.name for field in fields(ModesConfig)}
    if unknown:
        raise ConfigError(f"知らない項目です: {sorted(unknown)}")
    resume = _resume_default()
    for name, pair in table.pop("resume", {}).items():
        if name not in resume or not isinstance(pair, list) or len(pair) != 2:
            raise ConfigError(f"resume.{name} は[日数, 件数]にします")
        resume[name] = (int(pair[0]), int(pair[1]))
    return ModesConfig(**table, resume=resume)
