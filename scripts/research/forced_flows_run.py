# {
#   "責務": {"forced_flows_run": "道筋3(#57)の強制フロー5本を、FXCMの歴史とGMOコインの実際の買値・売値で測り、合否と円を書く"},
#   "処理": [
#     "config/forced_flows.toml の決まりを4組の円クロスに当てる",
#     "期間・年・直近90/180/365日の成績、損益の分解、滑りの感度、時刻をずらした対照を出す",
#     "DSRとPBOとHACのt値で偶然を調べ、元手10万円・倍率20/15/10倍の円を出す"
#   ],
#   "引数": {"--db": "1分足の保存先", "--cache": "控えのフォルダ(任意)"},
#   "副作用": {"ファイル": "results/forced_flows/summary.json"},
#   "補足": ["設計: docs/features/yen-equation-levers.md の道筋3。記録: docs/verification/20261203-forced-flows.md"]
# }
import argparse
import datetime as dt
import json
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.analysis.inference_overfit import cscv_pbo, dsr, hac_tstat, moments
from fx_trader.flows.analyze import bonferroni_t, summary
from fx_trader.flows.forced import Spec, day_set, fills, yen_per_trade
from fx_trader.flows.prices import load_quotes

ROOT = Path(__file__).resolve().parents[2]
_EPOCH = dt.date(1970, 1, 1)


# {
#   "責務": {"_ms": "日付をUTCのミリ秒にする"},
#   "引数": {"day": "日付"},
#   "戻り値": {"ms": "ミリ秒"}
# }
def _ms(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(), dt.UTC).timestamp() * 1000)


# {
#   "責務": {"_spec": "設定の1本をSpecにする"},
#   "引数": {"raw": "設定の辞書"},
#   "戻り値": {"spec": "Spec"}
# }
def _spec(raw: dict) -> Spec:
    return Spec(
        raw["name"],
        raw["tz"],
        raw["entry"],
        raw["exit"],
        int(raw["side"]),
        raw.get("signal_from"),
        raw.get("signal_to"),
        raw.get("ref"),
        float(raw.get("min_gap_bp", 0.0)),
    )


# {
#   "責務": {"_basket": "組ごとの取引を、日ごとの束(組の平均bp)と分解の平均にまとめる"},
#   "引数": {"parts": "組→Fills"},
#   "戻り値": {"basket": "day, net, gross, spread, cost の配列の辞書(日ごと)"}
# }
def _basket(parts: dict) -> dict:
    items = list(parts.values())
    day = np.concatenate([p.day for p in items])
    if day.size == 0:
        return {k: np.array([]) for k in ("day", "net", "gross", "spread", "fee", "slip")}
    unique, place = np.unique(day, return_inverse=True)
    count = np.bincount(place)
    out = {"day": unique}
    for key in ("net", "gross", "spread", "fee", "slip"):
        out[key] = (
            np.bincount(place, weights=np.concatenate([getattr(p, key) for p in items])) / count
        )
    return out


# {
#   "責務": {"_cell": "日の束の一部分の成績(期待値、日勝率、t、HAC、分解)を返す"},
#   "引数": {"b": "束", "keep": "残す日の真偽"},
#   "戻り値": {"row": "成績の辞書"}
# }
def _cell(b: dict, keep: np.ndarray) -> dict:
    if not keep.any():
        return {"n": 0}
    row = summary(b["day"][keep], b["net"][keep])
    for key in ("gross", "spread", "fee", "slip"):
        row[key] = float(b[key][keep].mean())
    if keep.sum() > 5:
        row["hac_t"] = float(hac_tstat(b["net"][keep])["t"])
    return row


# {
#   "責務": {"_span": "日付の範囲の真偽を返す"},
#   "引数": {"day": "日の番号", "a": "開始日", "b": "終了日(含まない)"},
#   "戻り値": {"mask": "真偽"}
# }
def _span(day: np.ndarray, a: dt.date, b: dt.date) -> np.ndarray:
    return (day >= (a - _EPOCH).days) & (day < (b - _EPOCH).days)


# {
#   "責務": {"_report": "1本の決まりの1つの価格の取得元での成績の表を作る"},
#   "引数": {"b": "束", "periods": "期間の辞書", "end": "データの終わり(含まない)"},
#   "戻り値": {"table": "期間・直近・年ごとの成績"}
# }
def _report(b: dict, periods: dict, end: dt.date) -> dict:
    out = {}
    for name, (a, z) in periods.items():
        out[name] = _cell(b, _span(b["day"], a, z))
    for size in (90, 180, 365):
        out[f"last{size}"] = _cell(b, _span(b["day"], end - dt.timedelta(days=size), end))
    years = np.array([(_EPOCH + dt.timedelta(days=int(d))).year for d in b["day"]])
    out["years"] = {
        str(y): {
            "n": int((years == y).sum()),
            "net": float(b["net"][years == y].mean()),
            "gross": float(b["gross"][years == y].mean()),
        }
        for y in np.unique(years)
    }
    return out


# {
#   "責務": {"_yen": "元手と倍率で、取引の円を日ごとに足し、年・最悪日・最大の落ち込み・日勝率を出す"},
#   "引数": {"parts": "組→Fills", "money": "設定の money", "multiple": "倍率", "n_pairs": "組の数", "start": "開始日", "end": "終了日"},
#   "戻り値": {"yen": "円の要約"}
# }
def _yen(
    parts: dict, money: dict, multiple: float, n_pairs: int, start: dt.date, end: dt.date
) -> dict:
    day = np.concatenate([p.day for p in parts.values()])
    yen = np.concatenate(
        [
            yen_per_trade(p, money["capital_jpy"], multiple, n_pairs, money["min_units"])
            for p in parts.values()
        ]
    )
    if day.size == 0:
        return {"days": 0}
    unique, place = np.unique(day, return_inverse=True)
    daily = np.bincount(place, weights=yen)
    total = np.cumsum(daily)
    fall = np.maximum.accumulate(np.maximum(total, 0)) - total
    span_years = (end - start).days / 365.25
    years = np.array([(_EPOCH + dt.timedelta(days=int(d))).year for d in unique])
    return {
        "multiple": multiple,
        "days": int(unique.size),
        "per_year_jpy": float(total[-1] / span_years),
        "per_calendar_day_jpy": float(total[-1] / (end - start).days),
        "per_traded_day_jpy": float(daily.mean()),
        "day_win": float((daily > 0).mean()),
        "worst_day_jpy": float(daily.min()),
        "max_drawdown_jpy": float(fall.max()),
        "years": {str(y): float(daily[years == y].sum()) for y in np.unique(years)},
    }


# {
#   "責務": {"main": "測って書く"},
#   "副作用": {"ファイル": "results/forced_flows/summary.json", "標準出力": "要約"}
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fx_trader.sqlite3")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    cfg = tomllib.loads((ROOT / "config" / "forced_flows.toml").read_text(encoding="utf-8"))
    pairs = cfg["pairs"]
    cost, money = cfg["cost"], cfg["money"]
    periods = {
        k: (dt.date.fromisoformat(a), dt.date.fromisoformat(b))
        for k, (a, b) in cfg["periods"].items()
    }
    periods["confirm+recent"] = (periods["confirm"][0], periods["recent"][1])
    sources = {}
    for key in ("history", "venue"):
        src = cfg[key]
        a, z = dt.date.fromisoformat(src["start"]), dt.date.fromisoformat(src["end"])
        quotes = {
            p: load_quotes(args.db, src["source"], p, _ms(a), _ms(z), args.cache) for p in pairs
        }
        sources[key] = (src["source"], a, z, quotes)
    need_t = bonferroni_t(int(cfg["trials"]))
    out = {"need_t": need_t, "rules": {}}
    hist_daily = {}
    for raw in cfg["rule"]:
        spec = _spec(raw)
        item = {"why": raw["why"]}
        for key, (name, a, z, quotes) in sources.items():
            days = day_set(raw["days"], a, z)

            # {"責務": {"run": "滑りと時刻のずれを指定して束を作る"}}
            def run(slip: float, shift: int = 0, use_days=days):
                return {
                    p: fills(quotes[p], spec, use_days, cost["fee_bp"], slip, shift) for p in pairs
                }

            parts = run(cost["slip_bp"])
            b = _basket(parts)
            spans = periods if key == "history" else {"venue": (a, z)}
            block = {"source": name, "table": _report(b, spans, z)}
            block["pairs"] = {
                p: summary(f.day, f.net)
                | {
                    "gross": float(f.gross.mean()) if f.gross.size else None,
                    "spread": float(f.spread.mean()) if f.spread.size else None,
                }
                for p, f in parts.items()
            }
            whole = (a, z) if key == "venue" else periods["confirm+recent"]
            block["slip"] = {}
            for s in cost["slip_grid"]:
                sb = _basket(run(s))
                block["slip"][str(s)] = _cell(sb, _span(sb["day"], *whole))
            shifted = _basket(run(cost["slip_bp"], 180))
            block["shift180"] = _cell(shifted, _span(shifted["day"], *whole))
            if raw.get("control_days"):
                control = _basket(run(cost["slip_bp"], 0, day_set(raw["control_days"], a, z)))
                block["control"] = _cell(control, _span(control["day"], *whole))
            if key == "venue":
                block["yen"] = {
                    str(m): _yen(parts, money, m, len(pairs), a, z) for m in money["multiples"]
                }
            else:
                hist_daily[spec.name] = b
                block["yen_confirm_recent_20x"] = _yen(
                    {p: _sub(f, *periods["confirm+recent"]) for p, f in parts.items()},
                    money,
                    20,
                    len(pairs),
                    *periods["confirm+recent"],
                )
            item[key] = block
        h, v = item["history"]["table"], item["venue"]["table"]["venue"]
        item["passed"] = bool(
            h["confirm"].get("n")
            and h["recent"].get("n")
            and v.get("n")
            and h["confirm"]["mean"] > 0
            and h["recent"]["mean"] > 0
            and h["confirm+recent"]["t"] >= need_t
            and v["mean"] > 0
        )
        out["rules"][spec.name] = item
    out["overfit"] = _overfit(hist_daily, periods, int(cfg["family_trials"]))
    out["any_passed"] = any(r["passed"] for r in out["rules"].values())
    target = ROOT / "results" / "forced_flows"
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print(out)


# {
#   "責務": {"_sub": "Fillsを日付の範囲で切る"},
#   "引数": {"f": "Fills", "a": "開始日", "b": "終了日(含まない)"},
#   "戻り値": {"fills": "切ったFills"}
# }
def _sub(f, a: dt.date, b: dt.date):
    keep = _span(f.day, a, b)
    return type(f)(*(getattr(f, k)[keep] for k in f.__dataclass_fields__))


# {
#   "責務": {"_overfit": "5本の日の束から、DSR(系統の試した数)とCSCVのPBOを出す"},
#   "引数": {"hist": "名前→束(FXCM)", "periods": "期間", "family": "系統の試した数"},
#   "戻り値": {"result": "DSRとPBO"}
# }
def _overfit(hist: dict, periods: dict, family: int) -> dict:
    a, z = periods["confirm+recent"]
    srs, series = {}, {}
    for name, b in hist.items():
        keep = _span(b["day"], a, z)
        x = b["net"][keep]
        series[name] = (b["day"][keep], x)
        srs[name] = float(x.mean() / x.std(ddof=1)) if x.size > 2 else 0.0
    var_sr = float(np.var(list(srs.values()), ddof=1))
    dsrs = {}
    for name, (_, x) in series.items():
        skew, kurt = moments(x)
        dsrs[name] = float(dsr(srs[name], family, var_sr, x.size, skew, kurt))
    # 全部の日の和集合で、建てない日は0にした表
    union = np.unique(np.concatenate([d for d, _ in series.values()]))
    m = np.zeros((union.size, len(series)))
    for j, (d, x) in enumerate(series.values()):
        m[np.searchsorted(union, d), j] = x
    try:
        p = cscv_pbo(m, 16)
        pbo = {k: float(p[k]) for k in ("pbo", "is_oos_slope", "prob_loss", "median_oos_of_best")}
    except ValueError as err:
        pbo = {"error": str(err)}
    return {"day_sharpe": srs, "var_sr": var_sr, "dsr": dsrs, "pbo": pbo, "family_trials": family}


# {
#   "責務": {"_print": "要約を標準出力へ短く出す"},
#   "引数": {"out": "結果"}
# }
def _print(out: dict) -> None:
    print(f"補正したt値の基準 {out['need_t']:.2f}")
    for name, r in out["rules"].items():
        h = r["history"]["table"]
        v = r["venue"]["table"]
        cells = []
        for p in ("discovery", "confirm", "recent", "confirm+recent"):
            c = h[p]
            if c.get("n"):
                cells.append(
                    f"{p} n={c['n']} 粗{c['gross']:+.2f} 費{c['spread'] + c['fee'] + c['slip']:.2f} 純{c['mean']:+.2f} t={c['t']:.2f} 日勝{c['day_win']:.0%}"
                )
        g = v["venue"]
        cells.append(
            f"GMO n={g.get('n')} 粗{g.get('gross', 0):+.2f} 費{g.get('spread', 0) + g.get('fee', 0) + g.get('slip', 0):.2f} 純{g.get('mean', 0):+.2f} t={g.get('t', 0):.2f} 日勝{g.get('day_win', 0):.0%}"
        )
        y20 = r["venue"]["yen"]["20"]
        cells.append(
            f"20倍 年{y20.get('per_year_jpy', 0):+,.0f}円 最悪日{y20.get('worst_day_jpy', 0):+,.0f} 落込{y20.get('max_drawdown_jpy', 0):,.0f}"
        )
        print(f"{name} {'合格' if r['passed'] else '不合格'} | " + " | ".join(cells))
    print(
        "DSR",
        {k: round(v, 3) for k, v in out["overfit"]["dsr"].items()},
        "PBO",
        out["overfit"]["pbo"],
    )


if __name__ == "__main__":
    main()
