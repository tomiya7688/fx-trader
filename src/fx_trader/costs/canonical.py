"""費用の正本。銘柄・取引所・時刻・建玉・保有から、往復の費用(bp)を返します。

手数料は config/gmo_symbols.toml を使います。
暗号資産レバレッジ(gmo_leverage)の価格差は config/spread_profile_gmo_leverage.toml
(気配の記録から作る固定の表。作り方は scripts/research/spread_profile_gmo_leverage.py)、
滑りの曲線と持ち越しは config/cost_model.toml を使います。
外国為替FX(gmo_fx)の価格差は config/spread_profile_gmo_fx_jst.toml
(1分足の買値と売値から作る固定の表。作り方は scripts/research/spread_profile_gmo_fx_bars.py)です。
滑りは未測定のため呼び出し側が往復の値を渡し、持ち越し(スワップ)は費用に足しません。
スワップは受け払いのある損益として研究の側が数えます。
時刻は日本時間の時を選ぶことにだけ使います。
測っていない値は保守側の値を置き、結果に「仮定」の印を付けます。
設計: docs/features/canonical-cost.md
"""

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from fx_trader.predict.adaptive import margin_carry_bp

VENUE = "gmo_leverage"
VENUE_FX = "gmo_fx"
# FXの滑りは銘柄ごとの曲線がないため、全銘柄がこの名前の平らな曲線を借り、仮定の印が付く
_FX_SLIP = "FXの滑り(未測定)"
QUANTILES = ("median", "p75")
# 研究の事前登録で固定した往復の費用(bp)。段階1の見積りで、実際のスプレッド・手数料ではない。
# 正本の時変な費用とは別物。固定の値を使う研究スクリプトはこの定数を参照する。
# 結果を変えないため、値は変えない(研究の事前登録の値と同じ)。
STUDY_ROUNDTRIP_BP = 10.0
CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
_HOUR_MS = 3_600_000
_JST_HOURS = 9


# {
#   "責務": "1件の往復の費用の内訳",
#   "フィールド": {
#     "fee_bp": "手数料の往復", "spread_bp": "価格差(往復で1回分)",
#     "slip_bp": "建玉の大きさによる滑りの往復",
#     "carry_bp": "持ち越し", "delay_bp": "遅れの分(呼び出し側が渡す)", "total_bp": "合計",
#     "fee_assumed": "手数料が仮定か", "spread_assumed": "価格差が仮定か",
#     "slip_assumed": "滑りが仮定か",
#     "carry_assumed": "持ち越しが掛かり、率が未確認か"
#   }
# }
@dataclass(frozen=True)
class Cost:
    fee_bp: float
    spread_bp: float
    slip_bp: float
    carry_bp: float
    delay_bp: float
    total_bp: float
    fee_assumed: bool
    spread_assumed: bool
    slip_assumed: bool
    carry_assumed: bool


# {
#   "責務": "費用を引くための固定の表の束",
#   "フィールド": {
#     "fee_oneway_bp": "銘柄ごとの片道の手数料",
#     "spread_bp": "分位→銘柄→日本時間24時の価格差(記録のない時はNaN)",
#     "slip_notional": "滑りの曲線の建玉(円、昇順)", "slip_curves": "銘柄ごとの往復の滑り(bp)",
#     "slip_fallback": "曲線のない銘柄に使う銘柄", "carry_rate": "持ち越しの1日の割合",
#     "carry_hour_jst": "持ち越しの区切りの日本時間の時", "venue": "この表が使える取引所の区分"
#   }
# }
@dataclass(frozen=True)
class CostModel:
    fee_oneway_bp: dict[str, float]
    spread_bp: dict[str, dict[str, np.ndarray]]
    slip_notional: np.ndarray
    slip_curves: dict[str, np.ndarray]
    slip_fallback: str
    carry_rate: float
    carry_hour_jst: int
    venue: str = VENUE

    # {
    #   "責務": {"__post_init__": "欠けた値や、建玉が大きいほど費用が下がる表を受け付けない"},
    #   "処理": [
    #     "滑りの建玉は2点以上の正の有限の昇順にする",
    #     "滑りの曲線は同じ長さで、0以上の有限の値が下がらないようにする",
    #     "価格差の表は24個で、欠け(nan)でない値が1つ以上あり、0以上の有限の値にする"
    #   ],
    #   "引数": {},
    #   "戻り値": [],
    #   "エラー": ["表が上の条件に合わない時(ValueError)"]
    # }
    def __post_init__(self) -> None:
        grid = self.slip_notional
        if (
            len(grid) < 2
            or not np.all(np.isfinite(grid) & (grid > 0))
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError("滑りの曲線の建玉は、2点以上の正の昇順にします")
        for symbol, curve in self.slip_curves.items():
            if (
                len(curve) != len(grid)
                or not np.all(np.isfinite(curve) & (curve >= 0))
                or np.any(np.diff(curve) < 0)
            ):
                raise ValueError(f"滑りの曲線は、0以上で建玉に対して下がらない値にします: {symbol}")
        if self.slip_fallback not in self.slip_curves:
            raise ValueError(f"滑りの曲線の代わりの銘柄がありません: {self.slip_fallback}")
        for quantile, profiles in self.spread_bp.items():
            for symbol, row in profiles.items():
                found = row[~np.isnan(row)]
                if (
                    len(row) != 24
                    or not len(found)
                    or not np.all(np.isfinite(found) & (found >= 0))
                ):
                    raise ValueError(f"価格差の表は、24個の0以上の値にします: {quantile} {symbol}")

    # {
    #   "責務": {"_spread": "1銘柄の価格差を、日本時間の時で引く"},
    #   "処理": ["未知の銘柄は全銘柄の全時刻の最大を置く", "記録のない時はその銘柄の最大を置く"],
    #   "引数": {"symbol": "銘柄", "hours": "日本時間の時の配列", "quantile": "medianかp75"},
    #   "戻り値": ["価格差(bp)の配列", "仮定の印の配列"]
    # }
    def _spread(self, symbol: str, hours: np.ndarray, quantile: str):
        profiles = self.spread_bp[quantile]
        if symbol not in profiles:
            worst = max(float(np.nanmax(v)) for v in profiles.values())
            return np.full(len(hours), worst), np.ones(len(hours), dtype=bool)
        found = profiles[symbol][hours]
        missing = np.isnan(found)
        return np.where(missing, np.nanmax(profiles[symbol]), found), missing

    # {
    #   "責務": {"_slip": "1銘柄の往復の滑りを、建玉の対数で補間する"},
    #   "処理": [
    #     "最小の建玉より小さい時は最小の値を置く",
    #     "最大の建玉より大きい時は最後の区間の傾きで延ばし、仮定の印を付ける",
    #     "曲線のない銘柄は代わりの曲線を置き、仮定の印を付ける"
    #   ],
    #   "引数": {"symbol": "銘柄", "notional": "建玉(円)の配列"},
    #   "戻り値": ["滑り(bp)の配列", "仮定の印の配列"]
    # }
    def _slip(self, symbol: str, notional: np.ndarray):
        curve = self.slip_curves.get(symbol)
        borrowed = curve is None
        if borrowed:
            curve = self.slip_curves[self.slip_fallback]
        x, grid = np.log(notional), np.log(self.slip_notional)
        out = np.interp(x, grid, curve)
        slope = (curve[-1] - curve[-2]) / (grid[-1] - grid[-2])
        beyond = x > grid[-1]
        out = np.where(beyond, curve[-1] + slope * (x - grid[-1]), out)
        return out, beyond | borrowed

    # {
    #   "責務": {"table": "取引の列から、費用の内訳の表を返す"},
    #   "処理": [
    #     "入力の長さと値を確かめる",
    #     "手数料の往復、日本時間の時の価格差、建玉の滑り、区切りをまたぐ持ち越しを足す",
    #     "約定価格に価格差が入っている値は、価格差の項と仮定の印を0にする"
    #   ],
    #   "引数": {
    #     "symbols": "銘柄の列", "ts_ms": "建てた時刻(ms)", "hold_ms": "保有(ms)",
    #     "notional": "建玉(円)。1つの値か列",
    #     "venue": "取引所の区分。模型の区分と同じ値(gmo_leverageかgmo_fx)",
    #     "quantile": "価格差の分位(medianかp75)",
    #     "delay_bp": "表に遅れが入っていない研究が渡す、遅れの分",
    #     "spread_in_price": "建てと返しが約定価格で、価格差が値幅に入っている時はTrue"
    #   },
    #   "戻り値": ["Costと同じ名前の列を持つ表(行の順は入力の順)"],
    #   "エラー": ["未知の取引所か分位、正でない建玉、負の保有か遅れ、長さの食い違い(ValueError)"]
    # }
    def table(
        self,
        symbols: Sequence[str],
        ts_ms,
        hold_ms,
        notional,
        venue: str = VENUE,
        quantile: str = "median",
        delay_bp=0.0,
        spread_in_price: bool = False,
    ) -> pd.DataFrame:
        if venue != self.venue:
            raise ValueError(f"費用の表がない取引所です: {venue}")
        if quantile not in QUANTILES:
            raise ValueError(f"価格差の分位は {QUANTILES} のどれかです: {quantile}")
        names = np.asarray(symbols, dtype=object)
        n = len(names)
        ts = np.broadcast_to(np.asarray(ts_ms, dtype=np.int64), n)
        hold = np.broadcast_to(np.asarray(hold_ms, dtype=np.int64), n)
        size = np.broadcast_to(np.asarray(notional, dtype=np.float64), n)
        delay = np.broadcast_to(np.asarray(delay_bp, dtype=np.float64), n).copy()
        if not np.all(np.isfinite(size) & (size > 0)):
            raise ValueError("建玉は正の有限の値にします")
        if np.any(hold < 0):
            raise ValueError("保有は0以上にします")
        if not np.all(np.isfinite(delay) & (delay >= 0)):
            raise ValueError("遅れの費用は0以上の有限の値にします")
        hours = (ts // _HOUR_MS + _JST_HOURS) % 24
        fee = np.empty(n)
        spread = np.empty(n)
        slip = np.empty(n)
        fee_assumed = np.zeros(n, dtype=bool)
        spread_assumed = np.zeros(n, dtype=bool)
        slip_assumed = np.zeros(n, dtype=bool)
        worst_fee = max(self.fee_oneway_bp.values())
        for symbol in set(names.tolist()):
            at = names == symbol
            fee[at] = 2 * self.fee_oneway_bp.get(symbol, worst_fee)
            fee_assumed[at] = symbol not in self.fee_oneway_bp
            spread[at], spread_assumed[at] = self._spread(symbol, hours[at], quantile)
            slip[at], slip_assumed[at] = self._slip(symbol, size[at])
        if spread_in_price:
            spread[:] = 0.0
            spread_assumed[:] = False
        carry = margin_carry_bp(ts, ts + hold, rate=self.carry_rate, hour_jst=self.carry_hour_jst)
        return pd.DataFrame(
            {
                "fee_bp": fee,
                "spread_bp": spread,
                "slip_bp": slip,
                "carry_bp": carry,
                "delay_bp": delay,
                "total_bp": fee + spread + slip + carry + delay,
                "fee_assumed": fee_assumed,
                "spread_assumed": spread_assumed,
                "slip_assumed": slip_assumed,
                "carry_assumed": carry > 0,
            }
        )


# {
#   "責務": {"load_cost_model": "設定の3つの表から費用の模型を作る"},
#   "引数": {"config_dir": "設定のフォルダ"},
#   "戻り値": ["費用の模型"],
#   "エラー": ["表がない時(FileNotFoundError)", "曲線が不正な時(ValueError)"]
# }
def load_cost_model(config_dir: Path = CONFIG_DIR) -> CostModel:
    def read(name: str) -> dict:
        return tomllib.loads((Path(config_dir) / name).read_text(encoding="utf-8"))

    fees = read("gmo_symbols.toml")["fee_oneway_bp"]
    profile = read("spread_profile_gmo_leverage.toml")
    costs = read("cost_model.toml")
    spread = {
        q: {
            symbol: np.array(row[f"{q}_bp"], dtype=np.float64)
            for symbol, row in profile["symbols"].items()
        }
        for q in QUANTILES
    }
    slip = costs["slip"]
    return CostModel(
        fee_oneway_bp={k: float(v) for k, v in fees.items()},
        spread_bp=spread,
        slip_notional=np.array(slip["notional_jpy"], dtype=np.float64),
        slip_curves={k: np.array(v, dtype=np.float64) for k, v in slip["roundtrip_bp"].items()},
        slip_fallback=slip["fallback"],
        carry_rate=float(costs["carry"]["daily_rate"]),
        carry_hour_jst=int(costs["carry"]["hour_jst"]),
    )


# {
#   "責務": {"load_fx_cost_model": "外国為替FXの手数料表と価格差の表から費用の模型を作る"},
#   "処理": [
#     "手数料は gmo_symbols.toml の fx_fee_oneway_bp を使う",
#     "滑りは全銘柄に同じ往復の値を置き、仮定の印が付くようにする",
#     "持ち越しの率は0にする"
#   ],
#   "引数": {"config_dir": "設定のフォルダ", "slip_roundtrip_bp": "往復の滑り(bp)。Noneは設定の値"},
#   "戻り値": ["費用の模型(区分はgmo_fx)"],
#   "エラー": ["表がない時(FileNotFoundError)", "滑りが負か有限でない時、表が不正な時(ValueError)"]
# }
def load_fx_cost_model(
    config_dir: Path = CONFIG_DIR, slip_roundtrip_bp: float | None = None
) -> CostModel:
    def read(name: str) -> dict:
        return tomllib.loads((Path(config_dir) / name).read_text(encoding="utf-8"))

    fees = read("gmo_symbols.toml")["fx_fee_oneway_bp"]
    profile = read("spread_profile_gmo_fx_jst.toml")
    costs = read("cost_model.toml")
    slip = float(
        costs["fx"]["slip_roundtrip_bp"] if slip_roundtrip_bp is None else slip_roundtrip_bp
    )
    grid = np.array(costs["slip"]["notional_jpy"], dtype=np.float64)
    return CostModel(
        fee_oneway_bp={k: float(v) for k, v in fees.items()},
        spread_bp={
            q: {
                symbol: np.array(row[f"{q}_bp"], dtype=np.float64)
                for symbol, row in profile["symbols"].items()
            }
            for q in QUANTILES
        },
        slip_notional=grid,
        slip_curves={_FX_SLIP: np.full(len(grid), slip)},
        slip_fallback=_FX_SLIP,
        carry_rate=0.0,
        carry_hour_jst=int(costs["carry"]["hour_jst"]),
        venue=VENUE_FX,
    )


# 設定の読み込みは区分ごとに1回だけにする
@cache
def _default_model(venue: str) -> CostModel:
    return load_fx_cost_model() if venue == VENUE_FX else load_cost_model()


# {
#   "責務": {"roundtrip_cost_bp": "1件の往復の費用の内訳を返す"},
#   "引数": {
#     "symbol": "銘柄(例 BTC)", "venue": "取引所の区分", "ts_ms": "建てた時刻(ms)",
#     "notional": "建玉(円)",
#     "hold_ms": "保有(ms)", "quantile": "価格差の分位", "delay_bp": "遅れの分",
#     "model": "費用の模型。Noneは設定から読む",
#     "spread_in_price": "価格差が値幅に入っている時はTrue"
#   },
#   "戻り値": ["Cost"]
# }
def roundtrip_cost_bp(
    symbol: str,
    venue: str,
    ts_ms: int,
    notional: float,
    hold_ms: int = 0,
    quantile: str = "median",
    delay_bp: float = 0.0,
    model: CostModel | None = None,
    spread_in_price: bool = False,
) -> Cost:
    model = model or _default_model(venue)
    row = model.table(
        [symbol], [ts_ms], [hold_ms], [notional], venue, quantile, delay_bp, spread_in_price
    ).iloc[0]
    return Cost(
        **{k: bool(v) if k.endswith("_assumed") else float(v) for k, v in row.to_dict().items()}
    )


# {
#   "責務": {"canonical_net_bp": "研究の表の費用後の値を、正本の費用の後の値に置き換える"},
#   "引数": {"net_bp": "表の費用後(bp)", "table_cost_bp": "表が引いていた往復の費用(bp)",
#   "total_bp": "正本の費用の合計(bp)"},
#   "戻り値": ["正本の費用の後(bp)の配列"]
# }
def canonical_net_bp(net_bp, table_cost_bp: float, total_bp) -> np.ndarray:
    return np.asarray(net_bp, dtype=np.float64) + table_cost_bp - np.asarray(total_bp)
