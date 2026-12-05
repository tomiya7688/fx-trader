"""R46: 外国為替FXの費用の表の期間を替えて、ペソ円キャリーを測り直す。

固定値: config/r46_fx_cost_period.toml(結果を見る前に固定)。
入力: 価格の保存先の1分足(買値と売値)、results/fx_em_carry/daily.csv、results/streams/flow_settlement.csv。
出力: results/analysis/r46_fx_cost_period.json(集計の値だけ)。
正本の表と、固定済みの結果・前向きの記録は書き換えない。表は一時フォルダに作る。
"""

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import sqlite3
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterable
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r29_carry_leverage as r29  # noqa: E402
import r30_one_account as r30  # noqa: E402
import risk_budget_run as rb  # noqa: E402
import spread_profile_gmo_fx_bars as bars  # noqa: E402
import stream_money_table as smt  # noqa: E402

from fx_trader.costs import load_fx_cost_model  # noqa: E402

ROOT = HERE.parents[1]
TABLE = "spread_profile_gmo_fx_jst.toml"
KEPT = ("gmo_symbols.toml", "cost_model.toml")
YEAR_KEYS = ("固定の建玉の年の円", "固定の建玉の最悪日の円", "固定の建玉の最大の落ち込みの円")
YEAR_KEYS += ("日の円のHACのt値",)
DIST_KEYS = ("1年後の円_中央", "1年後の円_5%点", "途中で半分を割る確率")


# {
#   "責務": {"build_profiles": "指定の期間の1分足から、銘柄×日本時間の時の価格差の表を作る"},
#   "処理": ["正本の表と同じ問い合わせで買値と売値を読み、同じ分で結ぶ", "同じ関数で時ごとの中央値と75%点を出す"],
#   "引数": {"db": "価格の保存先", "symbols": "銘柄", "after": "期間の始め", "before": "期間の終わり(含まない)"},
#   "戻り値": ["銘柄ごとの表"],
#   "エラー": ["銘柄の記録がない時(ValueError)"]
# }
def build_profiles(db: Path, symbols: Iterable[str], after: str, before: str) -> dict:
    a, b = (int(pd.Timestamp(x, tz="UTC").value // 10**6) for x in (after, before))
    out = {}
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as con:
        for symbol in symbols:
            bid, ask = (
                pd.read_sql(bars.QUERY, con, params=(symbol, kind, a, b)) for kind in ("bid", "ask")
            )
            both = bid.merge(ask, on="start_ms", suffixes=("_bid", "_ask"))
            if both.empty:
                raise ValueError(f"記録がありません: {symbol} {after}〜{before}")
            out[symbol] = bars.hourly_profile(both["start_ms"], both["open_bid"], both["open_ask"])
    return out


# {
#   "責務": {"variant_dir": "価格差の表だけを差し替えた設定のフォルダを作る"},
#   "処理": ["手数料と費用の設定は正本を写す", "価格差の表は渡した値で書く"],
#   "引数": {"config_dir": "正本の設定", "profiles": "銘柄ごとの表", "period": "表の期間(始め, 終わり)", "out": "作るフォルダ"},
#   "戻り値": ["作ったフォルダ"],
#   "エラー": ["作る先が正本のフォルダの時(ValueError)"],
#   "副作用": {"ファイル": "out の下に3つの設定を書く"}
# }
def variant_dir(config_dir: Path, profiles: dict, period: tuple[str, str], out: Path) -> Path:
    if Path(out).resolve() == Path(config_dir).resolve():
        raise ValueError("正本の設定のフォルダへは書きません")
    Path(out).mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        shutil.copy(Path(config_dir) / name, Path(out) / name)
    body = bars.render(profiles, *period)
    (Path(out) / TABLE).write_text(body, encoding="utf-8", newline="\n")
    return Path(out)


# {
#   "責務": "取引の年(UTC)の価格差の表を選んで費用を出す",
#   "フィールド": {"models": "年ごとの費用の模型", "fallback": "表のない年に使う模型"}
# }
class YearlyModel:
    # {
    #   "責務": {"__init__": "年ごとの模型と予備の模型を持つ"},
    #   "引数": {"models": "年ごとの模型", "fallback": "予備の模型"},
    #   "戻り値": []
    # }
    def __init__(self, models: dict, fallback) -> None:
        self.models = models
        self.fallback = fallback

    # {
    #   "責務": {"table": "費用の模型のtableと同じ形で、行ごとに取引の年の表を使う"},
    #   "処理": ["時刻を行の数へ広げる", "年ごとに分けて費用を出し、元の行の順へ戻す"],
    #   "引数": {"symbols": "銘柄の列", "ts_ms": "建てた時刻(ms)", "hold_ms": "保有(ms)", "notional": "建玉(円)", "options": "費用の模型のtableへ渡す名前付きの値"},
    #   "戻り値": ["費用の内訳の表"]
    # }
    def table(self, symbols, ts_ms, hold_ms, notional, **options) -> pd.DataFrame:
        names = np.asarray(symbols, dtype=object)
        n = len(names)
        ts = np.broadcast_to(np.asarray(ts_ms, dtype=np.int64), n)
        hold = np.broadcast_to(np.asarray(hold_ms, dtype=np.int64), n)
        size = np.broadcast_to(np.asarray(notional, dtype=np.float64), n)
        years = ts.astype("datetime64[ms]").astype("datetime64[Y]").astype(int) + 1970
        parts = []
        for year in np.unique(years):
            at = np.nonzero(years == year)[0]
            model = self.models.get(int(year), self.fallback)
            part = model.table(names[at], ts[at], hold[at], size[at], **options)
            part.index = at
            parts.append(part)
        return pd.concat(parts).sort_index()


# {
#   "責務": {"swapped": "指定の部品の費用の模型の読み込みを、一時的に差し替える"},
#   "処理": ["各部品の load_fx_cost_model を、滑りを受けて模型を返す関数へ替える", "終わりと失敗の時に元へ戻す"],
#   "引数": {"modules": "差し替える部品", "factory": "往復の滑り(bp)から模型を返す関数"},
#   "戻り値": ["文脈"]
# }
@contextlib.contextmanager
def swapped(modules: list, factory: Callable):
    kept = [m.load_fx_cost_model for m in modules]
    try:
        for m in modules:
            m.load_fx_cost_model = lambda slip_roundtrip_bp=None: factory(slip_roundtrip_bp)
        yield
    finally:
        for m, original in zip(modules, kept, strict=True):
            m.load_fx_cost_model = original


# {
#   "責務": {"table_gap": "2つの価格差の表の差の最大(bp)を返す"},
#   "処理": ["中央値と75%点を時ごとに比べる", "片方だけが欠けている時は無限大にする"],
#   "引数": {"built": "作り直した表", "reference": "比べる相手の表"},
#   "戻り値": ["差の最大(bp)"]
# }
def table_gap(built: dict, reference: dict) -> float:
    worst = 0.0
    for symbol, row in built.items():
        for key in ("median_bp", "p75_bp"):
            x = np.asarray(row[key], dtype=np.float64)
            y = np.asarray(reference[symbol][key], dtype=np.float64)
            if np.any(np.isnan(x) != np.isnan(y)):
                return float("inf")
            both = ~np.isnan(x)
            if both.any():
                worst = max(worst, float(np.max(np.abs(x[both] - y[both]))))
    return worst


# {
#   "責務": {"anchor_gap": "公開済みの値の全部の項目と、今の値の相対の差の最大を返す"},
#   "処理": ["公開の側にある項目だけを辿る", "数は差を max(1, 公開の値の大きさ)で割る", "項目の欠けと文字の不一致は無限大にする"],
#   "引数": {"ours": "今の値", "published": "公開済みの値"},
#   "戻り値": ["相対の差の最大"]
# }
def anchor_gap(ours, published) -> float:
    if isinstance(published, dict):
        if not isinstance(ours, dict) or any(k not in ours for k in published):
            return float("inf")
        return max((anchor_gap(ours[k], v) for k, v in published.items()), default=0.0)
    if isinstance(published, list):
        if not isinstance(ours, list) or len(ours) != len(published):
            return float("inf")
        return max((anchor_gap(a, b) for a, b in zip(ours, published, strict=True)), default=0.0)
    if isinstance(published, (int, float)) and not isinstance(published, bool):
        if not isinstance(ours, (int, float)):
            return float("inf")
        return abs(ours - published) / max(1.0, abs(published))
    return 0.0 if ours == published else float("inf")


# {
#   "責務": {"published_values": "公開済みの結果から、正本の表の値で再現すべき項目を、測った値と同じ形にする"},
#   "引数": {"measured": "正本の表で測った値"},
#   "戻り値": ["公開済みの値の辞書"],
#   "エラー": ["公開の結果に項目がない時(KeyError)"]
# }
def published_values(measured: dict) -> dict:
    def read(name: str) -> dict:
        return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))

    r27 = read("flows/stream_money_table.json")["表"]
    r30_pairs = read("flows/r30_one_account.json")["組"]
    paths = read("analysis/r29_carry_leverage.json")["道筋"]
    return {
        "R27キャリー": {
            label: {
                "区分": r27[label]["区分"],
                "主の版": short(r27[label]["主の版"]),
                "辛い版": short(r27[label]["辛い版"]),
            }
            for label in measured["R27キャリー"]
        },
        "R30一口座": {
            label: {
                "判定": r30_pairs[label]["判定"],
                **{
                    key: {
                        name: short(r30_pairs[label][key][name])
                        for name in ("キャリー単独", "1口座の和")
                    }
                    for key in ("主の版", "辛い版")
                },
            }
            for label in measured["R30一口座"]
        },
        "R29の道筋": {k: paths[k] for k in measured["R29の道筋"]},
        "仮想の口座": read("allocation/risk_budget.json")["仮想の口座"]["版"],
    }


# {
#   "責務": {"short": "年の円の辞書から、報告に使う値だけを抜く"},
#   "引数": {"money": "money_rowの辞書"},
#   "戻り値": ["値の辞書"]
# }
def short(money: dict) -> dict:
    return {k: money[k] for k in YEAR_KEYS} | {k: money["分布"][k] for k in DIST_KEYS}


# {
#   "責務": {"carry_report": "R27のキャリーの行を、表の値のまま抜き出す"},
#   "引数": {"rows": "行の辞書", "parts": "分解の辞書"},
#   "戻り値": ["行ごとの区分と円"]
# }
def carry_report(rows: dict, parts: dict) -> dict:
    return {
        label: {
            "区分": row["区分"],
            "主の版": short(row["主の版"]),
            "辛い版": short(row["辛い版"]),
            "費用の分解": {k: v for k, v in parts[label].items() if k != "年ごとの固定の建玉の円"},
            "年ごとの固定の建玉の円": parts[label]["年ごとの固定の建玉の円"],
        }
        for label, row in rows.items()
    }


# {
#   "責務": {"run_main": "研究の台本の main を引数つきで実行し、書き出した結果を読む"},
#   "引数": {"module": "台本の部品", "arguments": "引数の列", "out": "結果の書き先"},
#   "戻り値": ["結果の辞書"]
# }
def run_main(module, arguments: list[str], out: Path) -> dict:
    kept = sys.argv
    try:
        sys.argv = [module.__name__, *arguments, "--out", str(out)]
        # 台本の表示は、この台本の要約と混ぜない。表示の文字コードの設定を受けられる入れ物へ流す
        with contextlib.redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
            module.main()
    finally:
        sys.argv = kept
    return json.loads(out.read_text(encoding="utf-8"))


# {
#   "責務": {"measure": "1つの価格差の表で、R27のキャリー、R29、R30、仮想の口座を測る"},
#   "引数": {"factory": "滑りから模型を返す関数", "args": "入力の場所", "work": "一時フォルダ"},
#   "戻り値": ["測った値の辞書"]
# }
def measure(factory: Callable, args: argparse.Namespace, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    read = lambda name: tomllib.loads((ROOT / "config" / name).read_text(encoding="utf-8"))  # noqa: E731
    r27 = read("stream_money_table.toml")
    with swapped([smt, r29, r30, rb], factory):
        rows, parts = smt.carry_rows(r27, args.carry)
        one = run_main(
            r30,
            ["--carry", str(args.carry), "--settlement", str(args.settlement)],
            work / "r30.json",
        )
        lev = run_main(
            r29, ["--carry", str(args.carry), "--data", str(args.db.parent)], work / "r29.json"
        )
        virtual = rb.virtual_account(read("risk_budget.toml"), r27, args.carry, args.settlement)
    return {
        "R27キャリー": carry_report(rows, parts),
        "R30一口座": {
            label: {
                "判定": pair["判定"],
                **{
                    key: {name: short(pair[key][name]) for name in ("キャリー単独", "1口座の和")}
                    for key in ("主の版", "辛い版")
                },
            }
            for label, pair in one["組"].items()
        },
        "R29の道筋": {k: v for k, v in lev["道筋"].items() if k.endswith(("|1倍", "|2倍", "|3倍"))},
        "仮想の口座": virtual["版"],
    }


# {
#   "責務": {"unchanged_sections": "表を替えても値がまるごと同じままの節を挙げる(差し替えの漏れの検査)"},
#   "補足": ["節の中の一部の呼び出しの漏れは見つけられない"],
#   "引数": {"full": "全期間の表の節ごとの値", "recent": "直近の表の節ごとの値"},
#   "戻り値": ["全期間の値と同じままの節の名前の列"]
# }
def unchanged_sections(full: dict, recent: dict) -> list[str]:
    return [name for name in full if full[name] == recent.get(name)]


# {
#   "責務": {"main": "表を作り直して正本と一致するかを確かめ、期間を替えた測り直しを書き出す"},
#   "処理": [
#     "全期間の表を作り直し、正本の表との差が上限を超えたら止める",
#     "全期間・直近12か月・直近3か月の表で、同じ台本を測り直す",
#     "正本の表の値が公開済みの結果を再現することと、直近の表へ差し替わったことを確かめる",
#     "年ごとの表がある期間だけ、全期間の表と年ごとの表(年内の後の月を含むその年の費用)のキャリーを比べる"
#   ],
#   "引数": [],
#   "戻り値": ["終了コード"],
#   "エラー": ["全期間の表を再現できない時(AssertionError)"],
#   "副作用": {"ファイル": "--out の結果を書く"}
# }
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=ROOT / "data/fx_trader.sqlite3")
    ap.add_argument("--carry", type=Path, default=ROOT / "results/fx_em_carry/daily.csv")
    ap.add_argument("--settlement", type=Path, default=ROOT / "results/streams/flow_settlement.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/analysis/r46_fx_cost_period.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg_path = ROOT / "config/r46_fx_cost_period.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    t = cfg["tables"]
    config_dir = ROOT / "config"
    canonical = tomllib.loads((config_dir / TABLE).read_text(encoding="utf-8"))["symbols"]
    periods = {name: tuple(t[name]) for name in ("full", "recent12", "recent3")}
    periods |= {str(y): (f"{y}-01-01", min(f"{y + 1}-01-01", t["data_end"])) for y in t["years"]}
    profiles = {name: build_profiles(args.db, t["symbols"], *p) for name, p in periods.items()}
    written = tomllib.loads(bars.render(profiles["full"], *periods["full"]))["symbols"]
    gap = table_gap(written, canonical)
    if gap > t["reproduce_tolerance_bp"]:
        raise AssertionError(f"全期間の表を再現できません: 差の最大 {gap}bp")
    out: dict = {
        "固定値のSHA256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "入力のSHA256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (args.carry, args.settlement)
        },
        "全期間の表と正本の差の最大bp": gap,
        "表のペソ円の日本時間1時": {
            name: {
                "期間": list(periods[name]),
                "中央値bp": round(row["MXN_JPY"]["median_bp"][1], 3),
                "75%点bp": round(row["MXN_JPY"]["p75_bp"][1], 3),
                "件数": row["MXN_JPY"]["count"][1],
            }
            for name, row in profiles.items()
        },
        "表ごと": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        dirs = {
            name: variant_dir(config_dir, profiles[name], periods[name], work / name)
            for name in profiles
        }

        # 滑りの値ごとに模型を作る関数を、表の名前から作る
        def factory_of(name: str) -> Callable:
            return lambda slip: load_fx_cost_model(dirs[name], slip_roundtrip_bp=slip)

        for name in ("full", "recent12", "recent3"):
            out["表ごと"][name] = measure(factory_of(name), args, work / f"run-{name}")
            print(f"{name}: 測りました", flush=True)
            if name == "full":
                # 差し替えの仕組みが公開済みの値を再現しなければ、他の期間の値は意味がありません
                anchor = anchor_gap(out["表ごと"]["full"], published_values(out["表ごと"]["full"]))
                if anchor > cfg["tables"]["anchor_tolerance"]:
                    raise AssertionError(f"公開済みの値を再現できません: 相対の差の最大 {anchor}")
                out["公開済みの値との相対の差の最大"] = anchor
                print(f"公開済みの値との相対の差の最大: {anchor}", flush=True)

        # 差し替えが効いていれば、直近の表のキャリーの費用は全期間の表と違います
        costs = [
            [
                row["費用の分解"]["正本の費用の年の円"]
                for row in out["表ごと"][n]["R27キャリー"].values()
            ]
            for n in ("full", "recent12")
        ]
        if any(abs(a - b) < 1e-9 for a, b in zip(*costs, strict=True)):
            raise AssertionError("直近の表へ差し替わっていません")
        # どの節もキャリーの費用を含むので、1つでも同じままなら差し替えの漏れを疑います
        same = unchanged_sections(out["表ごと"]["full"], out["表ごと"]["recent12"])
        if same:
            raise AssertionError(f"直近の表で値が変わらない節があります: {same}")

        def yearly(slip):
            return YearlyModel(
                {y: factory_of(str(y))(slip) for y in t["years"]}, factory_of("full")(slip)
            )

        r27 = tomllib.loads((config_dir / "stream_money_table.toml").read_text(encoding="utf-8"))
        window = cfg["compare"]["asof_window"]
        r27["carry"] = r27["carry"] | {
            "periods": [window],
            "leverages": cfg["compare"]["asof_leverages"],
        }
        out["年ごとの表がある期間"] = {"期間": window}
        for name, factory in (
            ("full", factory_of("full")),
            ("yearly", yearly),
            ("recent12", factory_of("recent12")),
        ):
            with swapped([smt], factory):
                out["年ごとの表がある期間"][name] = carry_report(*smt.carry_rows(r27, args.carry))
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, got in out["表ごと"].items():
        print(f"== {name} {out['表のペソ円の日本時間1時'][name]}")
        for label, row in got["R27キャリー"].items():
            print(
                f"  {label}: {row['区分']} 主 {row['主の版']['固定の建玉の年の円']:+,.0f}円 "
                f"辛い {row['辛い版']['固定の建玉の年の円']:+,.0f}円"
            )
        for label, pair in got["R30一口座"].items():
            print(
                f"  {label}: 主 {pair['主の版']['1口座の和']['固定の建玉の年の円']:+,.0f}円 "
                f"辛い {pair['辛い版']['1口座の和']['固定の建玉の年の円']:+,.0f}円 {pair['判定']}"
            )
        for label, row in got["仮想の口座"].items():
            print(
                f"  仮想 {label}: 主 {row['主の版']['年の円']:+,.0f} 辛い {row['辛い版']['年の円']:+,.0f}"
            )
    for name in ("full", "yearly", "recent12"):
        for label, row in out["年ごとの表がある期間"][name].items():
            print(f"窓 {name} {label}: 主 {row['主の版']['固定の建玉の年の円']:+,.0f}円")
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
