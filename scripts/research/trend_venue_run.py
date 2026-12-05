# 暗号資産の日足の順張りを、GMOの現物とレバレッジの形で元手10万円の円に測る(R50)
# 使い方: python scripts/research/trend_venue_run.py --data <fx_traderのdataフォルダ>
# 固定値: config/trend_venue.toml。設計: docs/features/trend-venue.md
import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import r30_one_account as r30  # noqa: E402
import r42_carry_regime as r42  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.analysis.inference_overfit import holm  # noqa: E402
from fx_trader.costs import load_cost_model  # noqa: E402
from fx_trader.flows.trend_venue import (  # noqa: E402
    asset_signal,
    order_units,
    pnl_table,
    regime_labels,
    sharpe,
    shift_p,
)
from fx_trader.predict.adaptive import margin_carry_bp  # noqa: E402
from fx_trader.predict.series import Series  # noqa: E402
from fx_trader.strategies.literature import literature_positions  # noqa: E402

CAPITAL = smt.CAPITAL
_MIN = 60_000
_DAY = 86_400_000
# 日の区切りは日本時間7時(UTCの22時)
_SHIFT = 2 * 3_600_000
PARTS = ("gross", "fee", "spread", "slip", "holding", "net")


# {
#   "責務": {"day_number": "ISOの日付を、1970-01-01からの日番号にする"},
#   "引数": {"text": "日付"},
#   "戻り値": {"day": "日番号"}
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - dt.date(1970, 1, 1)).days


# {
#   "責務": {"gmo_daily": "GMOの1分足を日本時間7時境の日足にし、遅れた約定の値を足す"},
#   "処理": ["終わりの日までの日だけを返す", "遅れた値は、日の区切りから遅れの分より後の最初の1分足の始値"],
#   "引数": {"db": "足のDB", "symbol": "銘柄", "end": "終わりの日番号", "delay_ms": "遅れ"},
#   "戻り値": {"frame": "日番号を添字にした o,h,l,c,delayed の表"}
# }
def gmo_daily(db: Path, symbol: str, end: int, delay_ms: int) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    limit = (end + 1) * _DAY - _SHIFT + delay_ms + _DAY
    df = pd.read_sql(
        "select start_ms t, cast(open as real) o, cast(high as real) h, cast(low as real) l, "
        "cast(close as real) c from bars where source='gmo_crypto' and symbol=? "
        "and price_type='trade' and timeframe='1m' and start_ms<? order by start_ms",
        con,
        params=(symbol, limit),
    )
    con.close()
    g = df.groupby((df["t"] + _SHIFT) // _DAY)
    out = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    out = out[out.index <= end]
    at = np.searchsorted(df["t"].to_numpy(), (out.index.to_numpy() + 1) * _DAY - _SHIFT + delay_ms)
    if np.any(at >= len(df)):
        raise ValueError(f"遅れた値を取る足がありません: {symbol}")
    out["delayed"] = df["o"].to_numpy()[at]
    return out


# {
#   "責務": {"coinbase_yen": "Coinbaseの日足の終値と、前の日までのドル円で円に直した値を返す"},
#   "引数": {"db": "外部データのDB", "asset": "BTCかETH", "end": "終わりの日番号"},
#   "戻り値": {"frame": "日番号を添字にした o,h,l,c(ドル)と円の値yen"}
# }
def coinbase_yen(db: Path, asset: str, end: int) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    q = "select date, value from series where source=? and series_id=? order by date"
    close = pd.read_sql(q, con, params=("coinbase", f"{asset}-USD_close"))
    rate = pd.read_sql(q, con, params=("fred", "DEXJPUS"))
    con.close()
    day = np.array([day_number(d) for d in close["date"]])
    rday = np.array([day_number(d) for d in rate["date"]])
    rvalue = rate["value"].to_numpy(float)
    keep = np.isfinite(rvalue)
    at = np.searchsorted(rday[keep], day - 1, side="right") - 1
    usd = close["value"].to_numpy(float)
    out = pd.DataFrame({"o": usd, "h": usd, "l": usd, "c": usd}, index=day)
    out["yen"] = usd * rvalue[keep][at]
    return out[out.index <= end]


# {
#   "責務": {"Market": "銘柄ごとの日をそろえた値と、規則ごとの向きをまとめる"},
#   "フィールド": {
#     "days": "日番号(n)", "price": "判断の時の円の値(n, 銘柄)", "exec": "約定の円の値(n, 銘柄)",
#     "rules": "規則名→向き(n, 銘柄)"
#   }
# }
class Market:
    # {
    #   "責務": {"__init__": "銘柄ごとの表を共通の日にそろえ、各銘柄の全部の履歴で向きを作る"},
    #   "引数": {
    #     "frames": "銘柄の順の表", "rules": "規則名", "price": "判断の値の列名",
    #     "execution": "約定の値の列名"
    #   },
    #   "戻り値": []
    # }
    def __init__(self, frames, rules, price: str, execution: str):
        days = frames[0].index
        for f in frames[1:]:
            days = days.intersection(f.index)
        self.days = days.to_numpy()
        self.price = np.column_stack([f.loc[days, price] for f in frames])
        self.exec = np.column_stack([f.loc[days, execution] for f in frames])
        columns = {name: [] for name in rules}
        for f in frames:
            bars = Series(
                f.index.to_numpy(np.int64) * _DAY,
                *(f[k].to_numpy(float) for k in ("o", "h", "l", "c")),
                np.zeros(len(f)),
            )
            for name, pos in literature_positions(bars, rules).items():
                columns[name].append(pd.Series(pos, index=f.index).loc[days].to_numpy())
        self.rules = {name: np.column_stack(v) for name, v in columns.items()}

    # {
    #   "責務": {"signal": "指定の規則の平均の向きを返す"},
    #   "引数": {"names": "規則名", "long_only": "買いだけにするか"},
    #   "戻り値": {"signal": "(n, 銘柄)"}
    # }
    def signal(self, names, long_only: bool) -> np.ndarray:
        return asset_signal([self.rules[k] for k in names], long_only)


# {
#   "責務": {"run": "1つの版の向きから、銘柄ごとの損益の内訳と建玉を返す"},
#   "処理": ["指標がそろう日より後の判断だけを使う", "銘柄ごとに元手の等分を建玉の狙いにする"],
#   "引数": {
#     "m": "市場", "signal": "(n, 銘柄)の向き", "cfg": "固定値", "venue": "版の固定値",
#     "slip": "銘柄ごとの往復の滑り(bp)", "price": "約定の値(n, 銘柄)",
#     "spread_key": "価格差の表の名前"
#   },
#   "戻り値": ["内訳の名前→(n-1-warmup, 銘柄)の円", "建玉の円(同じ形)", "損益の日番号"]
# }
def run(m: Market, signal, cfg, venue, slip, price, spread_key: str = "spread_bp"):
    start = cfg["warmup_days"]
    days = m.days[start:]
    stake = CAPITAL / len(cfg["assets"])
    close_ms = (days + 1) * _DAY - _SHIFT
    crossings = margin_carry_bp(close_ms[:-1], close_ms[1:], rate=1e-4, hour_jst=6)
    parts = {k: [] for k in PARTS}
    notional = []
    for j, asset in enumerate(cfg["assets"]):
        units = order_units(
            signal[start:, j],
            stake,
            m.price[start:, j],
            venue["min_units"][asset],
            venue["step_units"][asset],
        )
        table = pnl_table(
            units,
            price[start:, j],
            crossings,
            venue["taker_fee_bp"],
            venue[spread_key][asset],
            slip[asset],
            venue["holding_bp_per_day"],
        )
        for k in PARTS:
            parts[k].append(table[k])
        notional.append(units[:-1] * price[start:-1, j])
    parts = {k: np.column_stack(v) for k, v in parts.items()}
    return parts, np.column_stack(notional), days[1:]


# {
#   "責務": {"money": "日の円の列を、元手に対する稼ぎと危うさの行にする"},
#   "引数": {"day": "日番号", "yen": "日の円", "cfg": "固定値"},
#   "戻り値": {"row": "年の円、シャープ、落ち込み、再投資の分布、直近の窓"}
# }
def money(day: np.ndarray, yen: np.ndarray, cfg: dict) -> dict:
    end = day_number(cfg["end"])
    series = smt.calendar_series(day, yen, int(day[0]), int(day[-1]) + 1)
    ex = cfg["explore"]
    row = smt.money_row(series / CAPITAL, 1.0, 365.0, paths=ex["paths"], seed=ex["seed"])
    row["年率シャープ"] = sharpe(series)
    row["合計の円"] = float(series.sum())
    row["始め"] = str(dt.date(1970, 1, 1) + dt.timedelta(int(day[0])))
    row["終わり"] = str(dt.date(1970, 1, 1) + dt.timedelta(int(day[-1])))
    windows = {}
    for w in ex["windows_days"]:
        x = series[-w:]
        windows[str(w)] = {
            "合計の円": float(x.sum()),
            "年の円": float(x.sum() / len(x) * 365),
            "年率シャープ": sharpe(x),
        }
    row["直近の窓"] = windows
    row["区切りの日"] = str(dt.date(1970, 1, 1) + dt.timedelta(end))
    return row


# {
#   "責務": {"decompose": "損益を、費用の内訳、買いと売り、持っている量と切り替えに分ける"},
#   "引数": {"parts": "内訳", "notional": "建玉の円", "price": "約定の値(n-1-warmupより1長い)"},
#   "戻り値": {"out": "年あたりの円の内訳"}
# }
def decompose(parts, notional, price) -> dict:
    years = len(notional) / 365
    out = {f"年の{k}": float(parts[k].sum() / years) for k in PARTS}
    for label, mask in (
        ("買い", notional > 0),
        ("売り", notional < 0),
        ("持たない", notional == 0),
    ):
        out[f"{label}の日の割合"] = float(mask.mean())
        out[f"{label}の年の費用前"] = float(parts["gross"][mask].sum() / years)
    change = price[1:] / price[:-1] - 1
    exposure = notional.mean(axis=0)
    beta = float((exposure * change).sum() / years)
    out["持っている量の平均の円"] = float(notional.sum(axis=1).mean())
    out["建玉の大きさの平均の円"] = float(np.abs(notional).sum(axis=1).mean())
    out["持っている量の平均で出る年の費用前"] = beta
    out["切り替えで出る年の費用前"] = out["年のgross"] - beta
    return out


# {
#   "責務": {"regimes": "銘柄×日を、値の向きと揺れの高低の4組に分けて損益をまとめる"},
#   "引数": {"m": "市場", "parts": "内訳", "cfg": "固定値"},
#   "戻り値": {"rows": "組ごとの行"}
# }
def regimes(m: Market, parts, cfg) -> list[dict]:
    start, ex = cfg["warmup_days"], cfg["explore"]
    labels = [
        regime_labels(m.price[:, j], ex["trend_lookback_days"], ex["vol_lookback_days"])
        for j in range(m.price.shape[1])
    ]
    # 判断の日の組で、次の日の損益を分ける
    trend = np.column_stack([t[start:-1] for t, _ in labels])
    high = np.column_stack([h[start:-1] for _, h in labels])
    rows = []
    for t, tname in ((1, "上向き"), (0, "下向き")):
        for h, hname in ((1, "揺れ大"), (0, "揺れ小")):
            mask = (trend == t) & (high == h)
            x = parts["net"][mask]
            if len(x) < 2:
                continue
            rows.append(
                {
                    "局面": f"{tname}・{hname}",
                    "銘柄の日数": int(mask.sum()),
                    "合計の円": float(x.sum()),
                    "1日の平均の円": float(x.mean()),
                    "平均÷標準偏差": float(x.mean() / x.std(ddof=1)) if x.std() > 0 else 0.0,
                }
            )
    return rows


# {
#   "責務": {"hold_row": "BTCとETHの現物の等分の持ちっぱなしの日の円を返す"},
#   "引数": {"m": "現物の市場", "cfg": "固定値", "slip": "滑り"},
#   "戻り値": ["日番号", "日の円"]
# }
def hold_row(m: Market, cfg, slip):
    ones = np.ones_like(m.price)
    parts, _, day = run(m, ones, cfg, cfg["venue"]["spot"], slip, m.exec)
    return day, parts["net"].sum(axis=1)


# {
#   "責務": {"rounding": "最小の注文と刻みで持てなかった日の割合と、制約が無い場合の成績を返す"},
#   "引数": {"m": "市場", "signal": "向き", "cfg": "固定値", "venue": "版の固定値", "slip": "滑り"},
#   "戻り値": {"out": "銘柄ごとの割合と、制約なしの成績"}
# }
def rounding(m: Market, signal, cfg, venue, slip) -> dict:
    _, notional, _ = run(m, signal, cfg, venue, slip, m.exec)
    wanted = signal[cfg["warmup_days"] : -1] != 0
    lost = {
        asset: float((wanted[:, j] & (notional[:, j] == 0)).sum() / max(wanted[:, j].sum(), 1))
        for j, asset in enumerate(cfg["assets"])
    }
    free = dict(venue)
    free["min_units"] = free["step_units"] = dict.fromkeys(cfg["assets"], 1e-10)
    parts, _, day = run(m, signal, cfg, free, slip, m.exec)
    return {
        "合図があるのに持てない日の割合": lost,
        "制約なし": money(day, parts["net"].sum(axis=1), cfg),
    }


# {
#   "責務": {"with_account": "R48の1口座(キャリー1倍と決済日10倍)と合わせた場合を測る"},
#   "処理": [
#     "同じ暦日にそろえ、日の円の相関を出す",
#     "元手を分けるので、順張りの割合ごとに両方を縮めて足す。円は大きさに比例すると仮定する"
#   ],
#   "引数": {"day": "順張りの損益の日番号", "yen": "順張りの日の円", "cfg": "固定値"},
#   "戻り値": {"out": "相関と、口座だけ、順張りだけ、割合ごとの成績"}
# }
def with_account(day: np.ndarray, yen: np.ndarray, cfg: dict) -> dict:
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    end = day_number(cfg["end"]) + 1
    first = int(day[0])
    carry = r42.Carry(base, ROOT / "results/fx_em_carry/daily.csv", end)
    gotobi_path = ROOT / "results/streams/flow_settlement.csv"
    start = int(pd.read_csv(gotobi_path)["day"].min())
    gotobi = r30.settlement_series(base, gotobi_path, "main", start, end) * r42.SETTLE_LEV
    stop = min(end, int(day[-1]) + 1, int(carry.day.max()) + 1)
    account = smt.calendar_series(carry.day, carry.net(), first, stop) * CAPITAL
    account += gotobi[first - start : stop - start] * CAPITAL
    trend = smt.calendar_series(day, yen, first, stop)
    days = np.arange(first, stop)
    return {
        "日の円の相関": float(np.corrcoef(account, trend)[0, 1]),
        "口座だけ": money(days, account, cfg),
        "順張りだけ": money(days, trend, cfg),
        "順張りの割合ごと": {
            str(w): money(days, (1 - w) * account + w * trend, cfg)
            for w in cfg["explore"]["trend_weights"]
        },
    }


# {
#   "責務": {"main": "固定値を読み、合否と分解と参考の版を出して書き出す"},
#   "引数": [],
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "flows" / "trend_venue.json")
    args = parser.parse_args()
    path = ROOT / "config" / "trend_venue.toml"
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    rules, assets, judge = cfg["rules"], cfg["assets"], cfg["judge"]
    end = day_number(cfg["end"])
    delay_ms = judge["delay_minutes"] * _MIN
    model = load_cost_model()
    stake = CAPITAL / len(assets)
    table = model.table(assets, 0, 0, stake)
    slip = dict(zip(assets, table["slip_bp"], strict=True))
    markets, delayed = {}, {}
    for name, venue in cfg["venue"].items():
        frames = [
            gmo_daily(args.data / "fx_trader.sqlite3", a + venue["symbol_suffix"], end, delay_ms)
            for a in assets
        ]
        markets[name] = Market(frames, rules, "c", "c")
        delayed[name] = Market(frames, rules, "c", "delayed").exec
    hold_day, hold_yen = hold_row(markets["spot"], cfg, slip)
    report = {
        "固定値のSHA256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "滑りの往復bp": slip,
        "持ちっぱなし": money(hold_day, hold_yen, cfg),
        "版": {},
    }
    pvalues = []
    for name, venue in cfg["venue"].items():
        m = markets[name]
        signal = m.signal(rules, venue["long_only"])
        parts, notional, day = run(m, signal, cfg, venue, slip, m.exec)
        net = parts["net"].sum(axis=1)

        def score(s, m=m, venue=venue):
            full = np.zeros_like(m.price)
            full[cfg["warmup_days"] :] = s
            p, _, d = run(m, full, cfg, venue, slip, m.exec)
            return sharpe(smt.calendar_series(d, p["net"].sum(axis=1), int(d[0]), int(d[-1]) + 1))

        p = shift_p(signal[cfg["warmup_days"] :], score, judge["min_shift_days"])
        pvalues.append(p)
        late_parts, _, late_day = run(m, signal, cfg, venue, slip, delayed[name])
        entry = {
            "成績": money(day, net, cfg),
            "帰無の確率": p,
            "分解": decompose(parts, notional, m.exec[cfg["warmup_days"] :]),
            "遅れ": money(late_day, late_parts["net"].sum(axis=1), cfg),
            "銘柄ごとの合計の円": dict(zip(assets, parts["net"].sum(axis=0).tolist(), strict=True)),
            "局面": {"束": regimes(m, parts, cfg)},
            "規則ごと": {},
            "年ごとの円": {},
        }
        years = np.array([(dt.date(1970, 1, 1) + dt.timedelta(int(d))).year for d in day])
        entry["年ごとの円"] = {str(y): float(net[years == y].sum()) for y in np.unique(years)}
        for rule in rules:
            rp, rn, rd = run(m, m.signal([rule], venue["long_only"]), cfg, venue, slip, m.exec)
            entry["規則ごと"][rule] = money(rd, rp["net"].sum(axis=1), cfg)
            entry["局面"][rule] = regimes(m, rp, cfg)
        explore = {}
        wide, _, d = run(m, signal, cfg, venue, slip, m.exec, "spread_p75_bp")
        explore["価格差が75%点"] = money(d, wide["net"].sum(axis=1), cfg)
        none, _, d = run(m, signal, cfg, venue, dict.fromkeys(assets, 0.0), m.exec)
        explore["滑りなし"] = money(d, none["net"].sum(axis=1), cfg)
        if not venue["long_only"]:
            lp, _, d = run(m, m.signal(rules, True), cfg, venue, slip, m.exec)
            explore["買いだけ"] = money(d, lp["net"].sum(axis=1), cfg)
        entry["参考の版"] = explore
        # ここから下は結果を見た後の追加の探索。合否に使わない
        entry["刻みの影響"] = rounding(m, signal, cfg, venue, slip)
        entry["1口座との組み合わせ"] = with_account(day, net, cfg)
        report["版"][name] = entry
    adjusted = holm(pvalues, judge["alpha"])["adj_p"]
    for (_name, entry), adj in zip(report["版"].items(), adjusted, strict=True):
        passed = {
            "C1_合計が正": entry["成績"]["合計の円"] > 0,
            "C2_帰無": bool(adj < judge["alpha"]),
            "C3_持ちっぱなしを上回る": entry["成績"]["年率シャープ"]
            > report["持ちっぱなし"]["年率シャープ"],
            "C4_遅れても正": entry["遅れ"]["合計の円"] > 0,
        }
        entry["帰無の確率_Holm"] = float(adj)
        entry["条件"] = passed
        entry["合否"] = "合格" if all(passed.values()) else "不合格"

    # 参考: Coinbaseの終値(高安なし)。合否に使わない
    frames = [coinbase_yen(args.data / "external.sqlite3", a, end) for a in assets]
    coin = Market(frames, rules, "yen", "yen")
    split = day_number(cfg["reference"]["coinbase_split"])
    reference = {}
    for name, venue in cfg["venue"].items():
        parts, notional, day = run(
            coin, coin.signal(rules, venue["long_only"]), cfg, venue, slip, coin.exec
        )
        net = parts["net"].sum(axis=1)
        reference[name] = {
            "前": money(day[day < split], net[day < split], cfg),
            "後": money(day[day >= split], net[day >= split], cfg),
            "全部": money(day, net, cfg),
            "分解": decompose(parts, notional, coin.exec[cfg["warmup_days"] :]),
        }
    day, yen = hold_row(coin, cfg, slip)
    reference["持ちっぱなし"] = {
        "前": money(day[day < split], yen[day < split], cfg),
        "後": money(day[day >= split], yen[day >= split], cfg),
        "全部": money(day, yen, cfg),
    }
    report["参考_Coinbase"] = reference
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, entry in report["版"].items():
        row = entry["成績"]
        print(
            name,
            entry["合否"],
            entry["条件"],
            f"年{row['固定の建玉の年の円']:+.0f}円",
            f"落ち込み{row['固定の建玉の最大の落ち込みの円']:.0f}",
            f"シャープ{row['年率シャープ']:.2f}",
            f"p={entry['帰無の確率_Holm']:.3f}",
        )
    print("持ちっぱなし", round(report["持ちっぱなし"]["固定の建玉の年の円"]))


if __name__ == "__main__":
    main()
