"""先行遅行の固定済みの規則を、費用の正本で測り直す(R23、Issue #66の残り)。

固定値は config/xlag_canonical.toml(結果を見る前にコミット)。生の約定(手元だけ)から
R18の「返しの上限なし」の行を作り直し、R18の値を再現してから、費用の版ごとに円と合否を出す。
新しい規則は探さない。発注はしない。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fx_trader.analysis.inference_overfit import hac_tstat  # noqa: E402
from fx_trader.costs import load_cost_model  # noqa: E402

DAY_S = 86_400


# {"責務": "同じ場所の研究スクリプトを部品として読み込む",
#  "処理": ["ファイル名からモジュールを作る"],
#  "引数": {"name": "拡張子なしのファイル名"},
#  "戻り値": "モジュール"}
def sibling(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


exit_split = sibling("r18_exit_split")
r18 = exit_split.r18
r17 = r18.r17


# {"責務": "R18の固定のしきい値の口座と同じ取り方で、取る取引を選ぶ",
#  "処理": ["同じ表の検証前の合図からしきい値を決める", "全銘柄で1つの口座にして、返しが終わるまで次を取らない"],
#  "引数": {"tables": "銘柄の表", "rule": "分位", "hold": "保有秒", "cfg": "R18の固定値"},
#  "戻り値": "取った取引の銘柄・建てと返しの秒・費用前の損益bpを含む辞書"}
def take(tables: dict, rule: dict, hold: int, cfg: dict) -> dict:
    no_fee = {name: 0.0 for name in tables}
    return exit_split.account_fixed(tables, tables, no_fee, rule, hold, cfg)


# {"責務": "取った取引へ、費用の正本を掛ける",
#  "処理": ["建ての時刻と実際の保有の長さで費用を引く", "価格差が値に入っている版は価格差の項を0にする"],
#  "引数": {"taken": "takeの結果", "model": "費用の模型", "notional": "1件の建玉(円)",
#           "spread_in_price": "価格差を足さない版はTrue", "quantile": "価格差の分位"},
#  "戻り値": "(費用後bpの列, 費用の内訳の表)"}
def canonical_net(
    taken: dict, model, notional: float, spread_in_price: bool, quantile: str = "median"
):
    parts = model.table(
        taken["symbol"],
        taken["entry_s"] * 1000,
        (taken["close_s"] - taken["entry_s"]) * 1000,
        np.full(taken["entry_s"].size, notional),
        quantile=quantile,
        spread_in_price=spread_in_price,
    )
    return taken["pnl_bp"] - parts["total_bp"].to_numpy(), parts


# {"責務": "費用後の取引の列を、固定の建玉の円と日次の強さにまとめる",
#  "処理": ["検証の全部の暦日を並べ、返した日へ円を計上する", "合計、1年あたり、最悪の日、累積の最大の落ち込みを出す",
#           "日の円の平均を、自己相関を考えたt値にする", "選択と確認の期間の指定があれば、日の平均を分ける"],
#  "引数": {"net": "費用後bpの列", "close_s": "返しの秒の列", "cfg": "R18の固定値", "notional": "1件の建玉(円)"},
#  "戻り値": "円と指標の辞書"}
def money(net: np.ndarray, close_s: np.ndarray, cfg: dict, notional: float) -> dict:
    start, end = r18.epoch(cfg["test_start"]), r18.epoch(cfg["test_end"])
    days = (end - start) // DAY_S
    # 期間の後に返した取引は、最後の日へ入れる(落とすと成績が選ばれる)
    day = np.minimum((close_s - start) // DAY_S, days - 1)
    yen = np.zeros(days)
    np.add.at(yen, day, net * 1e-4 * notional)
    total = np.concatenate([[0.0], np.cumsum(yen)])
    out = {
        "件数": int(net.size),
        "日数": int(days),
        "1件の費用後bp": float(net.mean()) if net.size else None,
        "勝ち件の割合": float(np.mean(net > 0)) if net.size else None,
        "期間の円": float(yen.sum()),
        "年の円": float(yen.mean() * 365.0),
        "日の中央の円": float(np.median(yen)),
        "勝ち日の割合": float(np.mean(yen > 0)),
        "最悪日の円": float(yen.min()),
        "固定の建玉の最大の落ち込みの円": float(np.max(np.maximum.accumulate(total) - total)),
        "日の円のHACのt値": float(hac_tstat(yen)["t"]),
    }
    if "select_end" in cfg:
        cut = (r18.epoch(cfg["select_end"]) - start) // DAY_S
        out["日平均円_選択"] = float(yen[:cut].mean())
        out["日平均円_確認"] = float(yen[cut:].mean())
    return out


# {"責務": "固定した合否の区分を返す",
#  "処理": ["主の版の1件が正でなければ対象外", "主の版と全額の版の両方が正でt値が下限以上なら候補", "それ以外は保留"],
#  "引数": {"primary": "主の版のmoney", "full": "全額の版のmoney", "min_t": "t値の下限"},
#  "戻り値": "区分の文字列"}
def decide(primary: dict, full: dict, min_t: float) -> str:
    def passes(row: dict) -> bool:
        mean = row["1件の費用後bp"]
        return mean is not None and mean > 0 and row["日の円のHACのt値"] >= min_t

    mean = primary["1件の費用後bp"]
    if mean is None or not mean > 0:
        return "対象外"
    return "候補" if passes(primary) and passes(full) else "保留"


# {"責務": "元手に対する1年後の分布を、元手が増減すると建玉と滑りも変わる形で出す",
#  "処理": ["滑りを除いた費用を引いた暦日の日次bpと件数を作る", "取った取引の銘柄の構成で平均した滑りの曲線を作る",
#           "R17の定常ブートストラップで、毎日の建玉の滑りを引いて複利にする"],
#  "引数": {"taken": "takeの結果", "model": "費用の模型", "cfg": "R18の固定値", "notional": "元手10万円の時の1件の建玉(円)",
#           "spread_in_price": "価格差を足さない版はTrue", "quantile": "価格差の分位"},
#  "戻り値": "分布の辞書"}
def compound(
    taken: dict,
    model,
    cfg: dict,
    notional: float,
    spread_in_price: bool = True,
    quantile: str = "median",
) -> dict:
    start, end = r18.epoch(cfg["test_start"]), r18.epoch(cfg["test_end"])
    days = (end - start) // DAY_S
    day = np.minimum((taken["close_s"] - start) // DAY_S, days - 1)
    net, parts = canonical_net(taken, model, notional, spread_in_price, quantile)
    # R17は固定の滑り1bpを超える分を建玉ごとに引くので、日次には1bpだけを残す
    base = net + parts["slip_bp"].to_numpy() - r17.BASE_SLIP_BP
    daily, count = np.zeros(days), np.zeros(days)
    np.add.at(daily, day, base * 1e-4)
    np.add.at(count, day, 1.0)
    grid = np.asarray(model.slip_notional, dtype=float)
    curve = [
        canonical_net(taken, model, size, spread_in_price, quantile)[1]["slip_bp"].mean()
        for size in grid
    ]
    return r17.year_distribution(daily, count, 365.0, notional / r17.CAPITAL_JPY, (grid, curve))


# {"責務": "探索(合否に使わない): 主の版の費用で、1件の建玉を変えた時の円を並べる",
#  "処理": ["建玉ごとに滑りを引き直して円にする"],
#  "引数": {"taken": "takeの結果", "model": "費用の模型", "cfg": "R18の固定値", "grid": "建玉(円)の列"},
#  "戻り値": "建玉ごとの行の列"}
def notional_curve(taken: dict, model, cfg: dict, grid) -> list:
    rows = []
    for size in grid:
        net, _ = canonical_net(taken, model, float(size), True)
        rows.append({"建玉円": size} | money(net, taken["close_s"], cfg, float(size)))
    return rows


# {"責務": "選択の期間の円が最も大きい建玉を選ぶ",
#  "処理": ["選択の期間の日の平均が最大の行を取り、正でなければ建てない"],
#  "引数": {"rows": "notional_curveの結果"},
#  "戻り値": "選んだ行、建てない時はNone"}
def choose(rows: list) -> dict | None:
    best = max(rows, key=lambda r: r["日平均円_選択"])
    return best if best["日平均円_選択"] > 0 else None


# {"責務": "1つの口座を、固定した費用の版の全部で採点する",
#  "処理": ["返しの上限なしの版を主にし、元の版は参考にする", "費用の内訳と、仮定の値を使った割合を出す",
#           "銘柄ごとの費用前と費用後を出し、合否を付ける"],
#  "引数": {"fixed": "返しの上限なしの表", "original": "元の版の表", "fees": "旧の片道手数料",
#           "rule": "分位", "hold": "保有秒", "model": "費用の模型", "cfg": "R18の固定値", "plan": "本研究の固定値"},
#  "戻り値": "口座の集計の辞書"}
def score(fixed: dict, original: dict, fees: dict, rule: dict, hold: int, model, cfg, plan) -> dict:
    size, small = float(plan["notional_jpy"]), float(plan["small_notional_jpy"])
    taken, old = take(fixed, rule, hold, cfg), take(original, rule, hold, cfg)
    median, p75 = plan["quantiles"]
    versions = {
        "主の版": (taken, size, True, median),
        "全額_中央値": (taken, size, False, median),
        "全額_75%点": (taken, size, False, p75),
        "参考_元の版_主の費用": (old, size, True, median),
        "参考_小さい建玉_主の費用": (taken, small, True, median),
    }
    out, parts, nets = {"版": {}}, {}, {}
    for label, (rows, notional, inside, quantile) in versions.items():
        nets[label], parts[label] = canonical_net(rows, model, notional, inside, quantile)
        out["版"][label] = money(nets[label], rows["close_s"], cfg, notional)
    # 旧の研究の費用(手数料の往復と固定の滑り)。R18との照合と、差の分解に使う
    before = exit_split.account_fixed(fixed, fixed, fees, rule, hold, cfg)["net"]
    out["版"]["旧の費用"] = money(before, taken["close_s"], cfg, size)
    out["内訳bp"] = {"費用前": float(taken["pnl_bp"].mean())} | {
        label: {
            k: float(parts[label][k].mean())
            for k in ("fee_bp", "spread_bp", "slip_bp", "carry_bp", "total_bp")
        }
        for label in ("主の版", "全額_中央値", "全額_75%点")
    }
    out["仮定の値を使った割合"] = {
        k: float(parts["全額_中央値"][k].mean())
        for k in ("fee_assumed", "spread_assumed", "slip_assumed", "carry_assumed")
        if k in parts["全額_中央値"]
    }
    out["分布"] = {
        "主の版": compound(taken, model, cfg, size),
        "全額_中央値": compound(taken, model, cfg, size, False, median),
    }
    out["銘柄"] = {
        str(s): {
            "件数": int(m.sum()),
            "費用前bp": float(taken["pnl_bp"][m].mean()),
            "主の版bp": float(nets["主の版"][m].mean()),
            "全額_中央値bp": float(nets["全額_中央値"][m].mean()),
        }
        for s in np.unique(taken["symbol"])
        for m in [taken["symbol"] == s]
    }
    # 合否の後に足した探索: 建玉を小さくすると正になるかと、損益分岐の滑り
    curve = notional_curve(taken, model, cfg, plan["explore"]["grid_jpy"])
    cost = out["内訳bp"]["主の版"]
    out["探索"] = {
        "建玉の曲線": curve,
        "選択の期間で選んだ建玉": choose(curve),
        "損益分岐の滑りbp": out["内訳bp"]["費用前"] - cost["fee_bp"] - cost["carry_bp"],
    }
    picked = out["探索"]["選択の期間で選んだ建玉"]
    if picked:
        out["探索"]["選んだ建玉の分布"] = compound(taken, model, cfg, float(picked["建玉円"]))
    out["区分"] = decide(out["版"]["主の版"], out["版"]["全額_中央値"], plan["min_t"])
    return out


# {"責務": "R18の値を再現できることを確かめる",
#  "処理": ["旧の費用の件数と1件の値幅を、固定した値と比べる"],
#  "引数": {"results": "口座ごとの集計", "expected": "固定した件数と値幅"},
#  "戻り値": "口座ごとの照合の辞書"}
def reproduce(results: dict, expected: dict) -> dict:
    out = {}
    for name, want in expected.items():
        got = results[name]["版"]["旧の費用"]
        out[name] = {
            "件数": got["件数"],
            "1件bp": round(got["1件の費用後bp"], 1),
            "一致": got["件数"] == want["trades"]
            and round(got["1件の費用後bp"], 1) == want["net_bp"],
        }
    return out


# {"責務": "行を作り直して照合し、固定した口座を採点して保存する",
#  "処理": ["固定値を読む", "行を作り直す", "口座を採点する", "R18の値が再現できなければ保存せず止める"],
#  "引数": [],
#  "戻り値": []}
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/flows/xlag_canonical.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    plan = tomllib.loads((ROOT / "config/xlag_canonical.toml").read_text(encoding="utf-8"))
    cfg = tomllib.loads((ROOT / plan["r18_config"]).read_text(encoding="utf-8"))
    trade_cfg = tomllib.loads((ROOT / "config/xlag_trades.toml").read_text(encoding="utf-8"))
    fees = {s["name"]: s["fee_bp_side"] for s in trade_cfg["symbols"]}
    groups = {
        "all": sorted(fees),
        "ex_bch": [s for s in sorted(fees) if s != "BCH"],
        "narrow": cfg["rule4"]["narrow"],
    }
    made = exit_split.rows_500(args.data, args.db, trade_cfg, cfg)
    model = load_cost_model(ROOT / "config")
    results = {}
    for item in plan["accounts"]:
        pick = lambda kind: {s: made[kind][s] for s in groups[item["symbols"]]}  # noqa: B023, E731
        results[item["name"]] = score(
            pick(plan["fill_primary"]),
            pick(plan["fill_reference"]),
            fees,
            cfg[item["rule"]],
            item["hold_s"],
            model,
            cfg,
            plan,
        )
        print(f"scored {item['name']}", flush=True)
    check = reproduce(results, plan["reproduce"])
    print(json.dumps(check, ensure_ascii=False), flush=True)
    if not all(row["一致"] for row in check.values()):
        raise SystemExit("R18の値を再現できないので止めます")
    out = {"固定値": plan, "R18との照合": check, "口座": results}
    args.out.write_text(
        json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8"
    )
    print(json.dumps({k: v["区分"] for k, v in results.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
