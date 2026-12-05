"""R45: 決済日の建玉を前の日までの揺れで決める版を、平らな10倍と比べる。

固定値: config/settle_sizing.toml(結果を見る前に固定)。費用は R30 と同じ決済日の流れの関数を使う。
円は元手10万円の固定の建玉。出力は --out のJSON。投資の助言ではありません。実注文はしません。
"""

import argparse
import datetime as dt
import json
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r30_one_account as r30  # noqa: E402
import r42_carry_regime as r42  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.analysis.inference_overfit import holm  # noqa: E402
from fx_trader.flows.carry_gates import asof, shift_p  # noqa: E402
from fx_trader.flows.settle_sizing import (  # noqa: E402
    day_group,
    group_p,
    group_t,
    lot_leverage,
    size_weights,
    vol_and_target,
)

ROOT = smt.ROOT
CAPITAL = smt.CAPITAL


# {
#   "責務": {"Events": "決済日の流れと、各日の判断に使える揺れと価格を持つ"},
#   "フィールド": {"day": "暦日の番号", "one": "費用後の1倍の暦日の割合", "at": "決済日の位置",
#     "price": "決済日ごとの1ドルの円", "days": "ドル円の日番号", "close": "ドル円の値", "cfg": "固定値"}
# }
class Events:
    # {
    #   "責務": {"__init__": "流れとドル円の日次を読み、決済日の位置と価格を用意する"},
    #   "引数": {"base": "R27の固定値", "cfg": "R45の固定値", "path": "流れのCSV", "db": "外部データ"},
    #   "戻り値": []
    # }
    def __init__(self, base: dict, cfg: dict, path: Path, db: Path):
        data = cfg["data"]
        end = r42.day_number(data["before"])
        s = pd.read_csv(path)
        first = int(s["day"].min())
        self.cfg = cfg
        self.day = np.arange(first, end)
        self.one = r30.settlement_series(base, path, "main", first, end)
        self.at = np.sort(s.loc[s["day"] < end, "day"].to_numpy()) - first
        con = sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)
        rows = con.execute(
            "select substr(date,1,10), value from series where source='fred' and series_id=? "
            "and value is not null order by date",
            (data["series"],),
        ).fetchall()
        con.close()
        self.days = np.array([r42.day_number(x[0]) for x in rows])
        self.close = np.array([float(x[1]) for x in rows])
        self.price = asof(self.days, self.close, self.day[self.at] - data["lag"])

    # {
    #   "責務": {"weights": "決済日ごとの、揺れで決めた倍率を返す"},
    #   "引数": {"window": "揺れの行数", "power": "累乗", "lag": "値の遅れの日数。省くと固定値"},
    #   "戻り値": ["倍率", "揺れ"]
    # }
    def weights(self, window: int, power: float, lag: int | None = None):
        size = self.cfg["size"]
        vol, target = vol_and_target(
            self.days,
            self.close,
            self.day[self.at],
            window,
            size["target_rows"],
            self.cfg["data"]["lag"] if lag is None else lag,
        )
        return size_weights(vol, target, power, size["weight_min"], size["weight_max"]), vol

    # {
    #   "責務": {"series": "決済日の倍率を最小の注文の単位に丸めて、暦日の割合にする"},
    #   "引数": {"w": "決済日ごとの倍率"},
    #   "戻り値": ["暦日の割合", "丸めた後の決済日ごとの建玉の倍率"]
    # }
    def series(self, w: np.ndarray):
        size = self.cfg["size"]
        lev = lot_leverage(size["base_leverage"] * w, CAPITAL, self.price, size["min_units"])
        out = np.zeros(len(self.day))
        out[self.at] = self.one[self.at] * lev
        return out, lev


# {
#   "責務": {"drawdown": "固定の建玉の円の、最大の落ち込みを返す"},
#   "引数": {"r": "暦日の割合"},
#   "戻り値": {"yen": "円"}
# }
def drawdown(r: np.ndarray) -> float:
    total = np.cumsum(r * CAPITAL)
    return float(np.max(np.maximum.accumulate(np.maximum(total, 0.0)) - total))


# {
#   "責務": {"compare": "1つの版の円、シャープ、同じ揺れの差、止めた回数を、平らな版と並べる"},
#   "引数": {"events": "決済日", "w": "版の倍率", "flat": "平らな版の暦日の割合",
#     "periods": "期間の名前と選ぶ印", "dist": "分布の固定値"},
#   "戻り値": {"row": "辞書"}
# }
def compare(events: Events, w: np.ndarray, flat: np.ndarray, periods: dict, dist: dict) -> dict:
    r, lev = events.series(w)
    size = events.cfg["size"]
    return {
        "円": {k: r42.money(r[s], events.day[s], dist) for k, s in periods.items()},
        "年率シャープ": {k: r42.annual_sharpe(r[s]) for k, s in periods.items()},
        "シャープの差": {
            k: r42.annual_sharpe(r[s]) - r42.annual_sharpe(flat[s]) for k, s in periods.items()
        },
        "同じ揺れでの年の円の差": {k: r42.same_risk_yen(r[s], flat[s]) for k, s in periods.items()},
        "同じ揺れでの最大の落ち込みの円": {
            k: drawdown(r[s] * flat[s].std() / r[s].std()) for k, s in periods.items()
        },
        "建玉の倍率": {
            "平均": float(lev.mean()),
            "最小": float(lev.min()),
            "最大": float(lev.max()),
            "上の限度に当たった回数": int((w >= size["weight_max"]).sum()),
            "下の限度に当たった回数": int((w <= size["weight_min"]).sum()),
        },
    }


# {
#   "責務": {"by_group": "決済日を組に分け、平らな版の1回の平均と揺れを期間ごとに返す(原因の分解)"},
#   "引数": {"events": "決済日", "group": "決済日ごとの組の番号", "names": "組の名前",
#     "vol": "決済日ごとの揺れ", "periods": "期間の名前と選ぶ印"},
#   "戻り値": {"rows": "行の一覧"}
# }
def by_group(
    events: Events, group: np.ndarray, names: list, vol: np.ndarray, periods: dict
) -> list[dict]:
    one = events.one[events.at] * CAPITAL * events.cfg["size"]["base_leverage"]
    rows = []
    for period, sel in periods.items():
        for g, label in enumerate(names):
            pick = sel[events.at] & (group == g) & np.isfinite(vol)
            x, z = one[pick], one[pick] / (vol[pick] * 100)
            rows.append(
                {
                    "期間": period,
                    "組": label,
                    "回数": int(pick.sum()),
                    "揺れの中央値_日の%": float(np.median(vol[pick]) * 100),
                    "1回の平均の円": float(x.mean()),
                    "1回の標準偏差の円": float(x.std(ddof=1)),
                    "平均/標準偏差": float(x.mean() / x.std(ddof=1)),
                    "揺れで割った値の平均/標準偏差": float(z.mean() / z.std(ddof=1)),
                }
            )
    return rows


# {
#   "責務": {"recent_windows": "暦日の末尾から数える直近の窓の印を返す"},
#   "引数": {"day": "暦日の番号(連続・昇順)"},
#   "戻り値": {"windows": "窓の名前と選ぶ印"}
# }
def recent_windows(day: np.ndarray) -> dict:
    return {f"recent{n}": day >= day[-1] - (n - 1) for n in (730, 365, 180, 90)}


# {
#   "責務": {"reference": "区切りの後の決済日まで含めた平らな版を、参考として返す(合否に使わない)"},
#   "引数": {"base": "R27の固定値", "cfg": "R45の固定値", "args": "入力の場所",
#     "cut": "合否の期間の最後の暦日番号", "dist": "分布の固定値"},
#   "戻り値": {"out": "辞書"}
# }
def reference(base: dict, cfg: dict, args: argparse.Namespace, cut: int, dist: dict) -> dict:
    before = cfg["explore"]["reference"]["before"]
    longer = {**cfg, "data": {**cfg["data"], "before": before}}
    events = Events(base, longer, args.settlement, args.rates_db)
    flat, _ = events.series(np.ones(len(events.at)))
    day = events.day
    periods = {"all": np.ones(len(day), dtype=bool), **recent_windows(day)}
    after = day > cut
    return {
        "終わりの手前": before,
        "ドル円の最後の日": str(smt.EPOCH + dt.timedelta(days=int(events.days[-1]))),
        "回数": {k: int(s[events.at].sum()) for k, s in periods.items()},
        "円": {k: r42.money(flat[s], day[s], dist) for k, s in periods.items()},
        "区切りの後の回数": int(after[events.at].sum()),
        "区切りの後の合計の円": float(flat[after].sum() * CAPITAL),
    }


# {
#   "責務": {"main": "平らな版、2つの版、固定した合否、近い設定、揺れの組ごとの表を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="R45 決済日の建玉を揺れで決める")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--rates-db", type=Path, default=Path("data/external.sqlite3"))
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/r45_settle_sizing.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / "config/settle_sizing.toml").read_text(encoding="utf-8"))
    size, verdict, dist = cfg["size"], cfg["verdict"], base["distribution"]
    events = Events(base, cfg, args.settlement, args.rates_db)
    day = events.day
    split = r42.day_number(cfg["data"]["split"])
    periods = {
        "all": np.ones(len(day), dtype=bool),
        "discovery": day < split,
        "later": day >= split,
        **recent_windows(day),
    }
    flat, flat_lev = events.series(np.ones(len(events.at)))
    out: dict = {
        "固定値": cfg,
        "期間": [str(smt.EPOCH + dt.timedelta(days=int(day[i]))) for i in (0, -1)],
        "決済日の回数": int(len(events.at)),
        "平ら": {
            "円": {k: r42.money(flat[s], day[s], dist) for k, s in periods.items()},
            "年率シャープ": {k: r42.annual_sharpe(flat[s]) for k, s in periods.items()},
            "最大の落ち込みの円": {k: drawdown(flat[s]) for k, s in periods.items()},
            "建玉の倍率の平均": float(flat_lev.mean()),
        },
        "版": {},
    }
    raw = []
    for name, power in size["powers"].items():
        w, vol = events.weights(size["window"], power)
        res = compare(events, w, flat, periods, dist)

        # {"責務": {"gain": "倍率を受けてシャープの差を返す"}, "引数": {"x": "倍率"}, "戻り値": {"d": "差"}}
        def gain(x: np.ndarray) -> float:
            return r42.annual_sharpe(events.series(x)[0]) - r42.annual_sharpe(flat)

        p = shift_p(w, gain, verdict["min_shift"])
        raw.append(p)
        res["ずらす帰無の確率"] = p
        res["近い設定"] = {}
        for window in size["neighbors"]:
            other = compare(events, events.weights(window, power)[0], flat, periods, dist)
            res["近い設定"][str(window)] = {
                k: other[k] for k in ("シャープの差", "同じ揺れでの年の円の差")
            }
        out["版"][name] = res
    for res, adj in zip(out["版"].values(), holm(raw, verdict["level"])["adj_p"], strict=True):
        near = [x["同じ揺れでの年の円の差"]["all"] for x in res["近い設定"].values()]
        res["Holm補正後の確率"] = float(adj)
        res["条件"] = {
            "両期間でシャープの差が正": res["シャープの差"]["discovery"] > 0
            and res["シャープの差"]["later"] > 0,
            "帰無を超える": bool(adj < verdict["level"]),
            "同じ揺れの落ち込みが小さい": res["同じ揺れでの最大の落ち込みの円"]["all"]
            < out["平ら"]["最大の落ち込みの円"]["all"],
            "近い設定の過半が正": sum(x > 0 for x in near) * 2 > len(near),
        }
        res["通過"] = all(res["条件"].values())
    _, vol = events.weights(size["window"], 1.0)
    edges = np.nanquantile(vol, [1 / 3, 2 / 3])
    tercile = np.searchsorted(edges, vol)
    out["揺れの組ごと"] = by_group(events, tercile, ["揺れ小", "揺れ中", "揺れ大"], vol, periods)
    one = events.one[events.at]
    finite = np.isfinite(vol)
    out["揺れと1回の大きさの順位相関"] = float(
        pd.Series(vol[finite]).corr(pd.Series(np.abs(one[finite])), method="spearman")
    )
    kind = cfg["explore"]["day_type"]
    dom = np.array([(smt.EPOCH + dt.timedelta(days=int(day[i]))).day for i in events.at])
    group = day_group(dom, tuple(kind["edges"]))
    out["日の種類ごと"] = by_group(events, group, kind["names"], vol, periods)
    out["日の種類の並べ替えの確率"] = {}
    out["日の種類の円環の確率"] = {}
    for period in ("all", "discovery", "later"):
        pick = periods[period][events.at] & finite
        out["日の種類の並べ替えの確率"][period] = group_p(
            one[pick] / vol[pick], group[pick], kind["paths"], kind["seed"]
        )
        # 札を円環でずらす版は、組の並びの順序を保つ
        x = one[pick] / vol[pick]
        out["日の種類の円環の確率"][period] = shift_p(
            group[pick], lambda g, x=x: group_t(x, g), verdict["min_shift"]
        )
    late = cfg["explore"]["publication"]["lag"]
    out["直近の窓の回数"] = {k: int(s[events.at].sum()) for k, s in periods.items()}
    out["参考_区切りの後を含む平らな版"] = reference(base, cfg, args, events.day[-1], dist)
    out["公表の遅れに合わせた版"] = {"遅れの日数": late}
    for name, power in size["powers"].items():
        w = events.weights(size["window"], power, late)[0]
        res = compare(events, w, flat, periods, dist)
        out["公表の遅れに合わせた版"][name] = {
            k: res[k] for k in ("円", "シャープの差", "同じ揺れでの年の円の差")
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
