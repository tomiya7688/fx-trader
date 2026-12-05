"""R42: ペソ円キャリー(v1の見送りつき)と決済日の1口座を、前の日までの局面で分ける。

固定値: config/r42_carry_regime.toml(結果を見る前に固定)。費用と期間の扱いは R27 と R30 の関数を使う。
円は元手10万円で、キャリーは建玉1倍、決済日は10倍。出力は --out のJSONと局面の表のCSV。
投資の助言ではありません。実注文はしません。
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
import stream_money_table as smt  # noqa: E402

from fx_trader.analysis.inference_overfit import (  # noqa: E402
    holm,
    stationary_bootstrap_ci,
)
from fx_trader.costs import load_fx_cost_model  # noqa: E402
from fx_trader.flows.carry_gates import (  # noqa: E402
    after_strong,
    asof,
    below_mean,
    granted_yen,
    grid_gap,
    jump_top,
    pnl_parts,
    recent_masks,
    shift_p,
    swap_part,
    tilt_weights,
    window_rank,
)
from fx_trader.flows.settle_sizing import day_group  # noqa: E402
from fx_trader.predict.fx_factors import monthly_usable  # noqa: E402
from fx_trader.sources.gmo_swaps import load_rows  # noqa: E402

ROOT = smt.ROOT
CAPITAL = smt.CAPITAL
DAY_MS = 86_400_000
CARRY_LEV, SETTLE_LEV = 1.0, 10.0
STATES = {
    "T": ("ペソ円の流れが下げ", "ペソ円の流れが上げ"),
    "S": ("株が平均より下", "株が平均より上"),
    "V": ("VIXが急に上げた後", "VIXは落ち着き"),
}


# {
#   "責務": {"day_number": "ISOの日付を、1970-01-01からの日番号にする"},
#   "引数": {"text": "日付"},
#   "戻り値": {"n": "日番号"}
# }
def day_number(text: str) -> int:
    return (dt.date.fromisoformat(text) - smt.EPOCH).days


# {
#   "責務": {"closes": "外部の日足から、終値を日番号の順に読む"},
#   "引数": {"con": "データベース", "symbol": "系列の名前", "end": "この日番号より前だけ読む"},
#   "戻り値": ["日番号の配列", "終値の配列"]
# }
def closes(con: sqlite3.Connection, symbol: str, end: int):
    rows = con.execute(
        "select start_ms, close from bars where source='yahoo_1d' and symbol=? and start_ms<? "
        "order by start_ms",
        (symbol, end * DAY_MS),
    ).fetchall()
    if not rows:
        raise ValueError(f"日足がありません: {symbol}")
    return np.array([r[0] // DAY_MS for r in rows]), np.array([float(r[1]) for r in rows])


# {
#   "責務": {"Carry": "ペソ円キャリーの日の列と、持たない印を足した時の費用後の割合を作る"},
#   "フィールド": {"day": "日番号", "daily": "持ち続けた日の割合", "held": "v1の持つ印", "half": "片道の費用の割合"}
# }
class Carry:
    # {
    #   "責務": {"__init__": "R27と同じ手順で、持つ印と費用の正本の片道費用を用意する"},
    #   "引数": {"cfg": "R27の固定値", "path": "キャリーの日のCSV", "end": "この日番号より前だけ使う"},
    #   "戻り値": []
    # }
    def __init__(self, cfg: dict, path: Path, end: int):
        c = cfg["carry"]
        d = pd.read_csv(path)
        name = c["symbol"].split("_")[0]
        day = np.array([day_number(x) for x in d["day"]], dtype=np.int64)
        keep = day < end
        self.day = day[keep]
        self.daily, self.held = smt.recover_held(
            d[f"{name}:always"].to_numpy()[keep],
            d[f"{name}:filtered"].to_numpy()[keep],
            c["old_roundtrip_bp"] / 2 / 1e4,
        )
        model = load_fx_cost_model(slip_roundtrip_bp=c["main_slip_roundtrip_bp"])
        ts = self.day * DAY_MS + c["execution_hour_utc"] * 3_600_000
        table = model.table(
            [c["symbol"]] * len(ts),
            ts,
            0,
            CARRY_LEV * CAPITAL,
            venue="gmo_fx",
            quantile=c["main_quantile"],
        )
        self.half = table["total_bp"].to_numpy() / 2 / 1e4

    # {
    #   "責務": {"net": "持たない印を足した持ち方の、費用後の日の割合を返す"},
    #   "引数": {"off": "持たない日の印。Noneならv1のまま"},
    #   "戻り値": {"r": "日の割合(建玉1倍)"}
    # }
    def net(self, off: np.ndarray | None = None) -> np.ndarray:
        held = self.held if off is None else self.held * ~off
        return smt.carry_pnl(self.daily, held, self.half) * CARRY_LEV


# {
#   "責務": {"flags": "固定した3本の規則の、持たない日の印を作る"},
#   "引数": {"rule": "規則の名前", "value": "近い設定の値。Noneなら主の設定", "cfg": "R42の固定値", "carry": "キャリー", "ext": "系列名ごとの(日番号, 終値)"},
#   "戻り値": {"off": "持たない日の印"}
# }
def flags(rule: str, value: int | None, cfg: dict, carry: Carry, ext: dict) -> np.ndarray:
    c, lag = cfg["rules"][rule], cfg["data"]["lag"]
    if rule == "T":
        index = np.cumprod(1.0 + carry.daily)
        return below_mean(index, value or c["window"], lag)
    if rule == "S":
        days, close = ext["^GSPC"]
        flag = below_mean(close, value or c["window"], 1)
    else:
        days, close = ext["^VIX"]
        flag = jump_top(close, value or c["change"], c["window"], c["quantile"], 1)
    # 外部の系列は、判断の日の lag 日前以前の最後の足の印を使う
    got = asof(days, flag.astype(float), carry.day - lag + 1)
    # flag[i] は i-1 行目までの値で作るので、1行後の足の日付で引いている
    return np.nan_to_num(got) > 0


# {
#   "責務": {"money": "固定の建玉の円、最悪日、落ち込み、t値、複利の分布をまとめる"},
#   "引数": {"r": "日の割合", "day": "日番号", "dist": "分布の固定値"},
#   "戻り値": {"row": "R30と同じ形の辞書"}
# }
def money(r: np.ndarray, day: np.ndarray, dist: dict) -> dict:
    series = smt.calendar_series(day, r, int(day[0]), int(day[-1]) + 1)
    return smt.money_row(series, 1.0, 365.0, dist["paths"], dist["seed"])


# {
#   "責務": {"state_rows": "局面の印ごと、期間ごとに、日の平均の円と日数を表の行にする"},
#   "引数": {"method": "手法の名前", "r": "日の割合", "day": "日番号", "flag": "局面の印", "rule": "局面の名前", "periods": "期間の名前と選ぶ印"},
#   "戻り値": {"rows": "行の一覧"}
# }
def state_rows(method, r, day, flag, rule, periods) -> list[dict]:
    rows = []
    for period, sel in periods.items():
        for value, label in zip((True, False), STATES[rule], strict=True):
            pick = sel & (flag == value)
            used = pick & (r != 0)
            yen = r * CAPITAL
            rows.append(
                {
                    "method": method,
                    "regime": rule,
                    "state": label,
                    "period": period,
                    "days": int(pick.sum()),
                    "active_days": int(used.sum()),
                    "yen": round(float(yen[pick].sum())),
                    "mean_yen_per_active_day": round(float(yen[used].mean()), 2)
                    if used.any()
                    else 0,
                    "worst_yen": round(float(yen[pick].min())) if pick.any() else 0,
                }
            )
    return rows


# {
#   "責務": {"loss_parts": "規則の差の円を、外した日の損益と、切り替えの費用の変化に分ける"},
#   "引数": {"carry": "キャリー", "off": "持たない日の印", "swap": "持ち越しの割合"},
#   "戻り値": {"parts": "費用の前の差(持ち越しと値動きに分ける)と、費用の差(円)"}
# }
def loss_parts(carry: Carry, off: np.ndarray, swap: np.ndarray) -> dict:
    change = (carry.held * ~off - carry.held) * CAPITAL * CARRY_LEV
    gross = float((change * carry.daily).sum())
    carried = float((change * swap).sum())
    total = float((carry.net(off) - carry.net()).sum() * CAPITAL)
    return {
        "費用の前の差の円": round(gross),
        "うち持ち越しの円": round(carried),
        "うち値動きの円": round(gross - carried),
        "費用の差の円": round(total - gross),
    }


# {
#   "責務": {"swap_series": "金利の系列から、キャリーの日ごとの持ち越しの割合を作り直す"},
#   "引数": {"con": "外部データのデータベース", "carry": "キャリー", "cfg": "R42の固定値"},
#   "戻り値": {"swap": "日の割合(建玉1倍、持ち続けた場合)"}
# }
def swap_series(con: sqlite3.Connection, carry: Carry, cfg: dict) -> np.ndarray:
    days = [smt.EPOCH + dt.timedelta(days=int(n)) for n in carry.day]
    rates = []
    for series in (cfg["rate"], cfg["jpy_rate"]):
        rows = con.execute(
            "select date, value from series where source='fred' and series_id=? "
            "and value is not null order by date",
            (series,),
        ).fetchall()
        if not rows:
            raise ValueError(f"金利の系列がありません: {series}")
        dates = [dt.date.fromisoformat(r[0][:10]) for r in rows]
        rates.append(monthly_usable(dates, np.array([float(r[1]) for r in rows]), days))
    summary = json.loads((ROOT / cfg["markup_source"]).read_text(encoding="utf-8"))
    markup = summary["markups"][cfg["currency"]]["markup"]
    return swap_part(carry.day, rates[0] - rates[1], markup)


# {
#   "責務": {"swap_check": "持ち越しを引いた値動きが、公表の4桁の為替から作れるかを区間ごとに調べる"},
#   "引数": {"con": "外部データのデータベース", "carry": "キャリー", "swap": "持ち越しの割合", "cfg": "R42の固定値"},
#   "戻り値": {"rows": "区間の始まりの日と、持ち越しを引いた場合と引かない場合の外れ幅"}
# }
def swap_check(con: sqlite3.Connection, carry: Carry, swap: np.ndarray, cfg: dict) -> list[dict]:
    values = dict(
        con.execute(
            "select substr(date,1,10), value from series where source='fred' and series_id=? "
            "and value is not null",
            (cfg["jpy_fx"],),
        ).fetchall()
    )
    dates = [(smt.EPOCH + dt.timedelta(days=int(n))).isoformat() for n in carry.day]
    jpy = np.array([values[d] for d in dates], dtype=float)
    unit = cfg["quote_unit"]
    low, high = cfg["quote_range"]
    start = np.arange(round(low / unit), round(high / unit) + 1) * unit
    rows = []
    for s in cfg["check_starts"]:
        e = s + cfg["check_length"]
        gaps = {}
        for label, move in (("引いた場合", carry.daily - swap), ("引かない場合", carry.daily)):
            ratio = np.cumprod(jpy[s + 1 : e] / jpy[s : e - 1] / (1 + move[s + 1 : e]))
            gaps[label] = grid_gap(ratio, start, unit)
        rows.append({"始まり": dates[s], **gaps})
    return rows


# {
#   "責務": {"split_state": "v1が持つ日の1日の平均の円を、印の日と他の日で持ち越しと値動きに分ける"},
#   "引数": {"carry": "キャリー", "swap": "持ち越しの割合", "flag": "局面の印", "periods": "期間の名前と選ぶ印"},
#   "戻り値": {"out": "期間ごと、印ごとの日数と平均の円(費用の前)"}
# }
def split_state(carry: Carry, swap: np.ndarray, flag: np.ndarray, periods: dict) -> dict:
    out: dict = {}
    for period, sel in periods.items():
        out[period] = {}
        for label, pick in (("印の日", flag), ("他の日", ~flag)):
            used = sel & pick & (carry.held > 0)
            weight = carry.held[used] * CAPITAL * CARRY_LEV
            total = carry.daily[used] * weight
            part = swap[used] * weight
            out[period][label] = {
                "持つ日数": int(used.sum()),
                "持ち越しの平均の円": float(part.mean()) if used.any() else 0.0,
                "値動きの平均の円": float((total - part).mean()) if used.any() else 0.0,
                "値動きの標準偏差の円": float((total - part).std(ddof=1))
                if used.sum() > 1
                else 0.0,
            }
    return out


# {
#   "責務": {"ratio_grid": "傾きの比を変えた時の、同じ揺れでの年の円の差と年率シャープを返す(見た後の探索)"},
#   "引数": {"gotobi": "暦日の割合(10倍)", "flag": "局面の印", "ratios": "印の日/他の日の大きさの比", "periods": "期間の名前と選ぶ印"},
#   "戻り値": {"out": "比ごと、期間ごとの値"}
# }
def ratio_grid(gotobi, flag, ratios, periods) -> dict:
    event = gotobi != 0
    out: dict = {}
    for ratio in ratios:
        r = gotobi * tilt_weights(flag, event, ratio)
        out[str(ratio)] = {
            k: {
                "同じ揺れでの年の円の差": same_risk_yen(r[s], gotobi[s]),
                "年率シャープ": annual_sharpe(r[s]),
            }
            for k, s in periods.items()
        }
    return out


# {
#   "責務": {"annual_sharpe": "暦日の割合の列の、年率のシャープを返す"},
#   "引数": {"r": "暦日の割合"},
#   "戻り値": {"value": "揺れが0なら0"}
# }
def annual_sharpe(r: np.ndarray) -> float:
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd * np.sqrt(365.0)) if sd > 0 else 0.0


# {
#   "責務": {"same_risk_yen": "平らな版と同じ日の揺れにそろえた時の、年の円の差を返す"},
#   "引数": {"r": "傾けた版の暦日の割合", "flat": "平らな版の暦日の割合"},
#   "戻り値": {"yen": "円"}
# }
def same_risk_yen(r: np.ndarray, flat: np.ndarray) -> int:
    return round(float((r.mean() * flat.std() / r.std() - flat.mean()) * 365 * CAPITAL))


# {
#   "責務": {"two_sided": "印をずらす帰無で、得の両側の確率を返す"},
#   "引数": {"flag": "印", "gain": "印を受けて得を返す関数", "min_shift": "最小のずれ"},
#   "戻り値": {"p": "両側の確率"}
# }
def two_sided(flag: np.ndarray, gain, min_shift: int) -> float:
    up = shift_p(flag, gain, min_shift)
    down = shift_p(flag, lambda f: -gain(f), min_shift)
    return float(min(1.0, 2 * min(up, down)))


# {
#   "責務": {"tilt": "決済日の大きさを局面で傾けた版を、同じ平均の倍率の版と比べる(探索)"},
#   "引数": {"gotobi": "暦日の割合(10倍)", "gday": "暦日の番号", "flag": "局面の印", "strong": "印の日が強い局面ならTrue", "ratio": "強い/弱いの比", "periods": "期間の名前と選ぶ印", "dist": "分布の固定値", "min_shift": "帰無の最小のずれ"},
#   "戻り値": {"result": "円、差、両側の帰無の確率"}
# }
def tilt(gotobi, gday, flag, strong, ratio, periods, dist, min_shift) -> dict:
    event = gotobi != 0

    # {"責務": {"sized": "印を受けて、傾けた版の暦日の割合を返す"}, "引数": {"f": "印"}, "戻り値": {"r": "割合"}}
    def sized(f: np.ndarray) -> np.ndarray:
        return gotobi * tilt_weights(f if strong else ~f, event, ratio)

    w = tilt_weights(flag if strong else ~flag, event, ratio)
    r = gotobi * w
    p_yen = two_sided(flag, lambda f: float((sized(f) - gotobi).sum()), min_shift)
    base = annual_sharpe(gotobi)
    p_sharpe = two_sided(flag, lambda f: annual_sharpe(sized(f)) - base, min_shift)
    sharpe = {
        k: {"平ら": annual_sharpe(gotobi[s]), "傾け": annual_sharpe(r[s])}
        for k, s in periods.items()
    }
    # 平らな版と同じ日の揺れにそろえた時の、年の円の差
    same_risk = {k: same_risk_yen(r[s], gotobi[s]) for k, s in periods.items()}
    states = {}
    for label, pick in (("印の日", flag & event), ("他の日", ~flag & event)):
        x = gotobi[pick] * CAPITAL
        states[label] = {
            "回数": int(pick.sum()),
            "1回の平均の円": float(x.mean()),
            "1回の標準偏差の円": float(x.std(ddof=1)),
            "平均/標準偏差": float(x.mean() / x.std(ddof=1)),
        }
    return {
        "弱い局面の倍率": float(SETTLE_LEV * w[event].min()),
        "強い局面の倍率": float(SETTLE_LEV * w[event].max()),
        "円": {k: money(r[s], gday[s], dist) for k, s in periods.items()},
        "差の円": {k: round(float((r - gotobi)[s].sum() * CAPITAL)) for k, s in periods.items()},
        "年率シャープ": sharpe,
        "同じ揺れでの年の円の差": same_risk,
        "局面ごとの1回": states,
        "両側の帰無の確率_円": p_yen,
        "両側の帰無の確率_シャープ": p_sharpe,
        "r": r,
    }


# {
#   "責務": {"yen_parts": "割合の内訳を元手の円にする。持つ日の割合はそのまま"},
#   "引数": {"parts": "pnl_parts の結果(建玉1倍)"},
#   "戻り値": {"out": "円の辞書"}
# }
def yen_parts(parts: dict) -> dict:
    scale = CAPITAL * CARRY_LEV
    return {k: v if k == "持つ日の割合" else round(v * scale) for k, v in parts.items()}


# {
#   "責務": {"one_account": "1口座の直近の窓を、キャリーと決済日と和に分けて円で返す"},
#   "引数": {"carry": "キャリーの暦日の割合", "gotobi": "決済日の暦日の割合", "day": "日番号",
#     "dist": "分布の固定値"},
#   "戻り値": {"out": "窓ごと、部分ごとの合計の円と money の行"}
# }
def one_account(carry: np.ndarray, gotobi: np.ndarray, day: np.ndarray, dist: dict) -> dict:
    periods = {"all": np.ones(len(day), dtype=bool), **recent_masks(day)}
    parts = {"キャリー": carry, "決済日": gotobi, "和": carry + gotobi}
    return {
        k: {
            name: {"窓の合計の円": round(float(r[s].sum() * CAPITAL)), **money(r[s], day[s], dist)}
            for name, r in parts.items()
        }
        for k, s in periods.items()
    }


# {
#   "責務": {"price_part": "持った日の値動きだけの年の円と、定常ブートストラップの95%区間を返す"},
#   "引数": {"x": "選んだ期間の値動きの日の割合", "years": "期間の年数"},
#   "戻り値": {"out": "年の円、下の端、上の端"}
# }
def price_part(x: np.ndarray, years: float) -> dict:
    ci = stationary_bootstrap_ci(x, mean_block=20.0, b=5000, seed=1)
    scale = len(x) / years * CAPITAL * CARRY_LEV
    return {
        "年の円": round(ci["estimate"] * scale),
        "95%区間の円": [round(v * scale) for v in ci["ci"]],
    }


# {
#   "責務": {"latest_windows": "直近の窓の合計の円を、過去の同じ長さの全部の窓の中に置く"},
#   "引数": {"series": "名前ごとの日番号と割合と建玉の倍率"},
#   "戻り値": {"out": "名前と長さごとの window_rank の結果(合計は円)"}
# }
def latest_windows(series: dict) -> dict:
    out = {}
    for name, (day, r) in series.items():
        out[name] = {}
        for n in (730, 365, 180, 90):
            got = window_rank(day, r * CAPITAL, n)
            got["最後の合計"] = round(got["最後の合計"])
            out[name][f"recent{n}"] = got
    return out


# {
#   "責務": {"strong_follow": "直近の窓以上に強かった過去の窓の次の窓を、円でまとめる"},
#   "引数": {"day": "日番号", "r": "元手に対する日の割合"},
#   "戻り値": {"out": "長さごとの after_strong の結果(平均は円)"}
# }
def strong_follow(day: np.ndarray, r: np.ndarray) -> dict:
    out = {}
    for n in (365, 180, 90):
        got = after_strong(day, r * CAPITAL, n)
        if got["回数"]:
            got["次の窓の平均"] = round(got["次の窓の平均"])
        out[f"recent{n}"] = got
    return out


# {
#   "責務": {"day_types": "直近の窓の決済日を、日にちの組に分けて回数と合計の円にする"},
#   "引数": {"day": "暦日の番号", "r": "決済日の元手に対する割合", "spec": "日の種類の固定値"},
#   "戻り値": {"out": "窓ごと、組ごとの回数と合計の円"}
# }
def day_types(day: np.ndarray, r: np.ndarray, spec: dict) -> dict:
    dom = np.array([(smt.EPOCH + dt.timedelta(days=int(d))).day for d in day])
    group = day_group(dom, tuple(spec["edges"]))
    return {
        window: {
            name: {
                "回数": int((s & (r != 0) & (group == k)).sum()),
                "合計の円": round(float(r[s & (group == k)].sum() * CAPITAL)),
            }
            for k, name in enumerate(spec["names"])
        }
        for window, s in recent_masks(day).items()
    }


# {
#   "責務": {"broker_swaps": "直近の窓の持ち越しを、業者の付与の実績と、研究の作り直しで比べる"},
#   "引数": {"link": "価格のデータベース", "path": "業者の付与のCSV", "day": "研究の日番号",
#     "swap": "研究の持ち越しの割合", "end": "実績だけを見る参考の終わりの日番号(含まない)"},
#   "戻り値": {"out": "窓ごとの円(建玉は元手の固定、持ち続けた場合)"}
# }
def broker_swaps(
    link: sqlite3.Connection, path: Path, day: np.ndarray, swap: np.ndarray, end: int
) -> dict:
    rows = [r for r in load_rows(path) if r.symbol == "MXN_JPY" and r.days > 0]
    price = []
    for r in rows:
        before = ((r.day - smt.EPOCH).days + 1) * DAY_MS
        got = link.execute(
            "select close from bars where source='gmo_fx' and symbol='MXN_JPY' and timeframe='1m' "
            "and price_type='bid' and start_ms<? order by start_ms desc limit 1",
            (before,),
        ).fetchone()
        price.append(float(got[0]) if got else np.nan)
    number = np.array([(r.day - smt.EPOCH).days for r in rows])
    buy, price = np.array([r.buy for r in rows]), np.array(price)
    out = {}
    for n in (730, 365, 180, 90):
        pick = (number > day[-1] - n) & (number <= day[-1])
        model = swap[day > day[-1] - n].sum() * CAPITAL * CARRY_LEV
        real = granted_yen(buy[pick], price[pick], CAPITAL * CARRY_LEV)
        out[f"recent{n}"] = {"研究の持ち越しの円": round(model), "業者の実績の円": round(real)}
    for n in (365, 90):
        pick = (number >= end - n) & (number < end)
        real = granted_yen(buy[pick], price[pick], CAPITAL * CARRY_LEV)
        out[f"参考_{n}日_終わり{smt.EPOCH + dt.timedelta(days=end - 1)}"] = {
            "業者の実績の円": round(real)
        }
    return out


# {
#   "責務": {"main": "局面の表、規則ごとの円と固定した合否、近い設定、決済日との1口座を保存する"},
#   "引数": [],
#   "戻り値": [],
#   "副作用": ["JSONとCSVを書きます", "標準出力へ要約を書きます"]
# }
def main() -> None:
    ap = argparse.ArgumentParser(description="R42 キャリーの局面")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--aux-db", type=Path, default=Path("data/yahoo_aux.sqlite3"))
    ap.add_argument("--rates-db", type=Path, default=Path("data/external.sqlite3"))
    ap.add_argument("--price-db", type=Path, default=Path("data/fx_trader.sqlite3"))
    ap.add_argument("--swaps", type=Path, default=ROOT / "results/gmo_swaps/history.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/r42_carry_regime.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    base = tomllib.loads((ROOT / "config/stream_money_table.toml").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / "config/r42_carry_regime.toml").read_text(encoding="utf-8"))
    data, verdict, dist = cfg["data"], cfg["verdict"], base["distribution"]
    end, split, joint = (day_number(data[k]) for k in ("before", "split", "joint_after"))
    carry = Carry(base, args.carry, end)
    con = sqlite3.connect(f"file:{args.aux_db.resolve().as_posix()}?mode=ro", uri=True)
    ext = {s: closes(con, s, end) for s in ("^GSPC", "^VIX")}
    con.close()
    con = sqlite3.connect(f"file:{args.rates_db.resolve().as_posix()}?mode=ro", uri=True)
    swap = swap_series(con, carry, cfg["decompose"])
    checked = swap_check(con, carry, swap, cfg["decompose"])
    con.close()
    day = carry.day
    v1 = carry.net()
    periods = {
        "all": np.ones(len(day), dtype=bool),
        "discovery": day < split,
        "later": day >= split,
        **recent_masks(day),
    }
    settle = pd.read_csv(args.settlement)
    first = int(settle["day"].min())
    gotobi = r30.settlement_series(base, args.settlement, "main", first, end) * SETTLE_LEV
    gday = np.arange(first, end)
    jday = np.arange(joint, end)
    j_carry = smt.calendar_series(day, v1, joint, end)
    j_gotobi = gotobi[jday - first]
    out: dict = {
        "固定値": cfg,
        "v1": {k: money(v1[s], day[s], dist) for k, s in periods.items()},
        # 直近の窓の追加は結果を見た後(2026-12-06)。合否には使わない
        "v1の内訳の円": {
            k: yen_parts(pnl_parts(carry.held, carry.daily, swap, v1, s))
            for k, s in periods.items()
        },
        "1口座の直近の窓": one_account(j_carry, j_gotobi, jday, dist),
        "1口座_v1": money(j_carry + j_gotobi, jday, dist),
        "持ち越しの作り直しの確かめ": checked,
        "規則": {},
    }
    rows, raw_p = [], []
    explore = cfg["explore"]["settlement_tilt"]
    tilts: dict = {}
    for rule in cfg["rules"]:
        off = flags(rule, None, cfg, carry, ext)
        rows += state_rows("carry_v1", v1, day, off, rule, periods)
        # 決済日の局面は、キャリーの日の印を暦日へ当てる
        gflag = np.nan_to_num(asof(day, off.astype(float), gday)) > 0
        gperiods = {
            "all": np.ones(len(gday), dtype=bool),
            "discovery": gday < split,
            "later": gday >= split,
            **recent_masks(gday),
        }
        rows += state_rows("gotobi_x10", gotobi, gday, gflag, rule, gperiods)
        res = tilt(
            gotobi,
            gday,
            gflag,
            explore["strong_is_flag"][rule],
            explore["ratio"],
            gperiods,
            dist,
            verdict["min_shift"],
        )
        tilted = res.pop("r")
        res["1口座"] = money(j_carry + tilted[jday - first], jday, dist)
        res["比を変えた版"] = ratio_grid(gotobi, gflag, explore["grid"], gperiods)
        tilts[rule] = res
        r = carry.net(off)
        diff = (r - v1) * CAPITAL
        p = shift_p(off, lambda f: float((carry.net(f) - v1).sum()), verdict["min_shift"])
        raw_p.append(p)
        near = {}
        for value in cfg["rules"][rule]["neighbors"]:
            other = carry.net(flags(rule, value, cfg, carry, ext))
            near[str(value)] = round(float((other - v1).sum() * CAPITAL))
        out["規則"][rule] = {
            "差の内訳": loss_parts(carry, off, swap),
            "局面ごとの持ち越しと値動き": split_state(carry, swap, off, periods),
            "持たない日の割合": float(off.mean()),
            "v1が持つ日のうち外す割合": float(off[carry.held > 0].mean()),
            "円": {k: money(r[s], day[s], dist) for k, s in periods.items()},
            "差の円": {k: round(float(diff[s].sum())) for k, s in periods.items()},
            "差のHACのt値": float(smt.hac_tstat(diff)["t"]),
            "ずらす帰無の確率": p,
            "近い設定の差の円": near,
            "1口座": money(smt.calendar_series(day, r, joint, end) + j_gotobi, jday, dist),
        }
    adjusted = holm(raw_p, verdict["level"])["adj_p"]
    for res, adj in zip(out["規則"].values(), adjusted, strict=True):
        near = res["近い設定の差の円"].values()
        res["Holm補正後の確率"] = float(adj)
        res["条件"] = {
            "両期間で差が正": res["差の円"]["discovery"] > 0 and res["差の円"]["later"] > 0,
            "帰無を超える": bool(adj < verdict["level"]),
            "落ち込みが小さい": res["円"]["all"]["固定の建玉の最大の落ち込みの円"]
            < out["v1"]["all"]["固定の建玉の最大の落ち込みの円"],
            "近い設定の過半が正": sum(x > 0 for x in near) * 2 > len(near),
        }
        res["通過"] = all(res["条件"].values())
    for key in ("円", "シャープ"):
        raw = [t[f"両側の帰無の確率_{key}"] for t in tilts.values()]
        for res, adj in zip(tilts.values(), holm(raw, verdict["level"])["adj_p"], strict=True):
            res[f"Holm補正後の確率_{key}"] = float(adj)
    out["探索_決済日の傾斜"] = {
        "平らな版": {
            k: money(gotobi[s], gday[s], dist)
            for k, s in {
                "all": gday >= first,
                "discovery": gday < split,
                "later": gday >= split,
            }.items()
        },
        "傾けた版": tilts,
    }
    moved = carry.held * (carry.daily - swap)
    out["v1の値動きの年の円"] = {
        k: price_part(moved[s], (day[s][-1] - day[s][0] + 1) / 365) for k, s in periods.items()
    }
    both = np.arange(first, end)
    long_carry = smt.calendar_series(day, v1, first, end)
    out["直近の窓の過去の中の位置"] = latest_windows(
        {
            "キャリー_2007年から": (day, v1 * CARRY_LEV),
            "キャリーの値動き_2007年から": (day, moved * CARRY_LEV),
            "決済日_2012年から": (gday, gotobi),
            "和_2012年から": (both, long_carry + gotobi),
        }
    )
    out["1口座_2012年から"] = one_account(long_carry, gotobi, both, dist)["all"]
    out["同じ以上に強い窓の次の窓"] = {
        "キャリー_2007年から": strong_follow(day, v1 * CARRY_LEV),
        "キャリーの値動き_2007年から": strong_follow(day, moved * CARRY_LEV),
    }
    sizing = tomllib.loads((ROOT / "config/settle_sizing.toml").read_text(encoding="utf-8"))
    out["決済日の直近の日の種類"] = day_types(gday, gotobi, sizing["explore"]["day_type"])
    link = sqlite3.connect(f"file:{args.price_db.resolve().as_posix()}?mode=ro", uri=True)
    reference = day_number(cfg["explore"]["swap_check"]["before"])
    out["持ち越しの業者の実績"] = broker_swaps(link, args.swaps, day, swap, reference)
    link.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    table = pd.DataFrame(rows)
    table.to_csv(args.out.with_name("r42_carry_regime_states.csv"), index=False)
    print(json.dumps(out, ensure_ascii=False, default=float))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
