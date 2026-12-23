"""SB4（期待値が費用の倍率を超える時だけ建てる）を、元の規則のまま再現してから測り直す。

設計と判定の決まりは docs/verification/20261223-sb4-remeasure.md。
保留（2026-08-29以降）の行は読んでも使わない。費用と規則は予想の控えのまま使う。
  python scripts/research/sb4_remeasure.py --cache <予想の控えの作業フォルダ> --out results/scoreboard/sb4-remeasure.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fx_trader.predict import scoreboard as sb
from fx_trader.predict.sessions import FX_CRYPTO_RULE

ROOT = Path(__file__).resolve().parents[2]
# 保留の開始（この時刻以降の行は使わない）。UTC。
HOLDOUT_MS = int(np.datetime64("2026-08-29T00:00:00").astype("datetime64[ms]").astype("int64"))
# 早い期間と遅い期間の境目（UTC）。
SPLIT_MS = int(np.datetime64("2022-01-01T00:00:00").astype("datetime64[ms]").astype("int64"))
CAPITAL_JPY = 100_000
BLOCK_DAYS = 5
REPS = 2000
SEED = 20261223
# 比べる倍率（期待値と費用の比の下限）。再現は台帳の記録のある倍率で行う。
COMPARE = (1, 2, 3, 5)
REPRODUCE = (1, 2, 3, 4, 6)
# 記録の値（件数と、1取引あたりの費用の後のbp）。再現の基準。
RECORDED = {
    "v0_current": {"early": (7406, 0.36), "late": (6139, -1.43)},
    "v3_pooled": {"early": (1572, 0.11), "late": (3724, -1.62)},
}
VARIANTS = ("v0_current", "v3_pooled")


# {
#   "責務": {"select_mask": "物差しの建てる条件と、期待値÷費用の下限を満たし、保留より前の行を選ぶ"},
#   "処理": [
#     "期待値 = |2p-1| × 大きさ ÷ 終値。費用より大きい行だけ残す（物差しと同じ）",
#     "期待値 ≥ 倍率 × 費用 の行だけ残す。割り算を避けるため積の形で比べる",
#     "行の時刻が保留の開始より前の行だけ残す"
#   ],
#   "引数": {"p": "予想", "multiple": "期待値と費用の比の下限", "cut_ms": "使ってよい最後の時刻の直前（ミリ秒）"},
#   "戻り値": {"mask": "建てる行の真偽値の列"}
# }
def select_mask(p: sb.Predictions, multiple: float, cut_ms: int) -> np.ndarray:
    edge = np.abs(2 * p.p_up - 1) * p.size / p.close
    return (edge > p.cost) & (edge >= multiple * p.cost) & (p.ts_ms < cut_ms)


# {
#   "責務": {"trades": "選んだ行の1取引あたりの損益（費用の前、費用、費用の後、bp）と日の区切りを作る"},
#   "処理": [
#     "向きは p_up - 0.5 の符号。変化率は 変化 ÷ 終値",
#     "費用の前 = 向き × 変化率 × 1e4。費用 = 費用 × 1e4。費用の後 = 前 - 費用",
#     "取引日は物差しの規則（FX_CRYPTO_RULE）で数える"
#   ],
#   "引数": {"p": "予想", "mask": "建てる行の真偽値の列"},
#   "戻り値": {"table": "ts、gross_bp、cost_bp、net_bp、day、overlap を持つ辞書"}
# }
def trades(p: sb.Predictions, mask: np.ndarray) -> dict:
    pos = np.sign(p.p_up - 0.5)[mask]
    ret = (p.change / p.close)[mask]
    gross = pos * ret * 1e4
    cost = p.cost[mask] * 1e4
    return {
        "ts": p.ts_ms[mask],
        "gross_bp": gross,
        "cost_bp": cost,
        "net_bp": gross - cost,
        "day": FX_CRYPTO_RULE.trading_day(p.ts_ms[mask]),
        "symbol": p.symbol[mask],
        "overlap": p.overlap,
    }


# {
#   "責務": {"block_interval": "日の損益の和と件数から、5取引日の循環ブロックの復元抽出で1取引あたりの平均の95%区間を出す"},
#   "処理": [
#     "日ごとの和と件数を組にして、ブロック単位で復元抽出する（循環）",
#     "反復ごとに、和の合計 ÷ 件数の合計 を求める",
#     "2.5%点と97.5%点を返す。乱数の種は固定"
#   ],
#   "引数": {
#     "sums": "日ごとの損益の和（bp）",
#     "counts": "日ごとの件数",
#     "block": "ブロックの日数",
#     "reps": "反復の回数",
#     "seed": "乱数の種"
#   },
#   "戻り値": {"interval": "(下限, 上限)。日が0なら(nan, nan)"}
# }
def block_interval(sums, counts, block=BLOCK_DAYS, reps=REPS, seed=SEED) -> tuple[float, float]:
    n_days = len(sums)
    if n_days == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n_days // block)
    starts = rng.integers(0, n_days, size=(reps, n_blocks))
    index = ((starts[:, :, None] + np.arange(block)).reshape(reps, -1) % n_days)[:, :n_days]
    means = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return (float(low), float(high))


# {
#   "責務": {"period_stats": "全期間、2021年以前、2022年以降ごとに件数・損益・円・区間をまとめる"},
#   "処理": [
#     "期間の中の取引を選び、費用の前・費用・費用の後の平均（bp）を出す",
#     "円 = 費用の後の和 × 元手 ÷ 1e4 ÷ 同時の数（倍率1倍、単利）",
#     "費用の前と費用の後について、日単位の区間を出す"
#   ],
#   "引数": {"table": "trades の戻り値", "split_ms": "期間の境目（ミリ秒）", "capital_jpy": "元手（円）"},
#   "戻り値": {"stats": "all、early、late をキーにした辞書"}
# }
def aligned_day_sums(universe: np.ndarray, day: np.ndarray, values: np.ndarray):
    # 日の一覧に合わせて、日ごとの和と件数を作る。取引の無い日は和0・件数0。
    at = np.searchsorted(universe, day)
    counts = np.bincount(at, minlength=len(universe)).astype(float)
    sums = np.bincount(at, weights=values, minlength=len(universe))
    return sums, counts


def period_stats(
    table: dict,
    split_ms: int = SPLIT_MS,
    capital_jpy: float = CAPITAL_JPY,
    all_ts: np.ndarray | None = None,
) -> dict:
    # all_ts は取引の候補になった全予想の時刻（保留より前）。取引日の一覧に使う。
    if all_ts is None:
        all_ts = table["ts"]
    all_day = FX_CRYPTO_RULE.trading_day(np.asarray(all_ts))
    windows = {
        "all": lambda ts: np.ones(len(ts), bool),
        "early": lambda ts: ts < split_ms,
        "late": lambda ts: ts >= split_ms,
    }
    out = {}
    for name, rule in windows.items():
        keep = rule(table["ts"])
        n = int(keep.sum())
        if n == 0:
            out[name] = {"n": 0}
            continue
        universe = np.unique(all_day[rule(np.asarray(all_ts))])
        day = table["day"][keep]
        counts = aligned_day_sums(universe, day, np.ones(n))[1]
        gross_sums = aligned_day_sums(universe, day, table["gross_bp"][keep])[0]
        net_sums = aligned_day_sums(universe, day, table["net_bp"][keep])[0]
        gross_low, gross_high = block_interval(gross_sums, counts)
        net_low, net_high = block_interval(net_sums, counts)
        # 円は日ごとに、その日の銘柄数で割ってから合計する（scoreboard.py の money と同じ配分）
        at = np.searchsorted(universe, day)
        codes = np.unique(table["symbol"][keep], return_inverse=True)[1]
        pairs = np.unique(np.column_stack([at, codes]), axis=0)
        symbols_per_day = np.bincount(pairs[:, 0], minlength=len(universe))
        yen = float(
            (net_sums / np.maximum(symbols_per_day, 1)).sum() * capital_jpy / 1e4 / table["overlap"]
        )
        net = table["net_bp"][keep]
        out[name] = {
            "n": n,
            "days": int(len(universe)),
            "gross_bp": float(table["gross_bp"][keep].mean()),
            "cost_bp": float(table["cost_bp"][keep].mean()),
            "net_bp": float(net.mean()),
            "yen": yen,
            "gross_ci": [gross_low, gross_high],
            "net_ci": [net_low, net_high],
        }
    return out


# {
#   "責務": {"classify": "遅い期間の結果から、建てる倍率が効かない理由を1つに分類する"},
#   "処理": [
#     "1. 早い期間の費用の前が正、遅い期間が0以下 → 調整不足の疑い",
#     "2. 両方の期間の費用の前が0以下 → 関係ない",
#     "3. 遅い期間の費用の前の区間の下限が正で、費用の後が負 → 他の要因に負けている",
#     "4. 遅い期間の費用の前が正で区間が0をまたぐ → 効果が小さい",
#     "5. 上のどれにも当たらない → 分からない"
#   ],
#   "引数": {
#     "early_gross": "早い期間の費用の前の平均（bp）",
#     "late_gross": "遅い期間の費用の前の平均（bp）",
#     "late_gross_low": "遅い期間の費用の前の区間の下限（bp）",
#     "late_net": "遅い期間の費用の後の平均（bp）"
#   },
#   "戻り値": {"reason": "分類の名前"}
# }
def classify(early_gross: float, late_gross: float, late_gross_low: float, late_net: float) -> str:
    if early_gross > 0 and late_gross <= 0:
        return "調整不足の疑い"
    if early_gross <= 0 and late_gross <= 0:
        return "関係ない"
    if late_gross_low > 0 and late_net < 0:
        return "他の要因に負けている"
    if late_gross > 0 and late_gross_low <= 0:
        return "効果が小さい"
    return "分からない"


# {
#   "責務": {"reproduce_ok": "3倍の結果が記録の件数と値に一致するかを確かめる"},
#   "処理": ["件数は完全一致、1取引あたりの値は記録との差が0.01bp未満かを見る（記録は小数第2位まで）"],
#   "引数": {"variant": "版の名前", "stats": "3倍の期間別の結果"},
#   "戻り値": {"ok": "一致すれば真"}
# }
def reproduce_ok(variant: str, stats: dict) -> bool:
    for period, (count, value) in RECORDED[variant].items():
        got = stats[period]
        if got["n"] != count or abs(got["net_bp"] - value) >= 0.01:
            return False
    return True


# {
#   "責務": {"main": "版ごとに再現を確かめ、比べる倍率の結果と分類を書き出す"},
#   "処理": [
#     "予想の控えを読む。保留の行は select_mask で外す",
#     "再現の倍率(1,2,3,4,6)で3倍の結果が記録と一致するかを見て、一致しなければ止める",
#     "比べる倍率(1,2,3,5)の期間別の結果と分類を出す"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results" / "scoreboard" / "sb4-remeasure.json"
    )
    args = parser.parse_args()
    result = {"holdout_ms": HOLDOUT_MS, "split_ms": SPLIT_MS, "variants": {}}
    for variant in VARIANTS:
        p = sb.load_predictions(args.cache / f"pred-fx-{variant}.npz")
        found = {}
        for multiple in sorted(set(REPRODUCE) | set(COMPARE)):
            table = trades(p, select_mask(p, multiple, HOLDOUT_MS))
            stats = period_stats(table, all_ts=p.ts_ms[p.ts_ms < HOLDOUT_MS])
            found[str(multiple)] = stats
        if not reproduce_ok(variant, found["3"]):
            raise SystemExit(f"再現が記録と一致しません: {variant} {found['3']}")
        decided = {}
        for multiple in COMPARE:
            s = found[str(multiple)]
            if s["early"]["n"] == 0 or s["late"]["n"] == 0:
                decided[str(multiple)] = "行なし"
                continue
            decided[str(multiple)] = classify(
                s["early"]["gross_bp"],
                s["late"]["gross_bp"],
                s["late"]["gross_ci"][0],
                s["late"]["net_bp"],
            )
        result["variants"][variant] = {
            "stats": {k: found[k] for k in map(str, COMPARE)},
            "reproduction_multiples": {k: found[k] for k in map(str, REPRODUCE)},
            "classification": decided,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(json.dumps(result["variants"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
