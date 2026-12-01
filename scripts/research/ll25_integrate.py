# 通年の流れの統合の測定: 費用の仮定ごとのCSVを integrate(--meta)と同じ方針で統合し、同じ日の等配分・単体上位と比べる
# 使い方: python ll25_integrate.py 流れCSVのフォルダ 報告JSON [実行名...]
# 方針は固定(--warmup 20 --min-active 10 --lookback 60 --halflife 20 --meta)。実行(費用の仮定)ごとに別に測り、混ぜて選ばない
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from fx_trader.engine.retests import wilson_lower
from fx_trader.integration.combiner import Policy, run_meta
from fx_trader.integration.metrics import daily_metrics
from fx_trader.integration.streams import build_book, load_streams

NCAL = 365
CASES = ("lev_sp0", "lev_sp50", "lev_sp100", "spot_fee0", "spot_fee5")


# {
#   "責務": {"stats": "日損益の系列の指標(稼働日の勝率と下限、全日分母の勝率と下限、日シャープ、平均、最悪)"},
#   "引数": {"x": "対象の日の損益(取引の無い日は0)", "n_all": "全日の分母"},
#   "戻り値": {"m": "辞書"}
# }
def stats(x: np.ndarray, n_all: int) -> dict:
    act = x != 0
    m = daily_metrics(x, act)
    wins = int((x > 0).sum())
    return {
        "active": int(act.sum()), "win": m["win_rate"], "lo": m["win_low"], "sharpe": m["sharpe"],
        "mean": m["mean_bp"], "worst": m["worst_bp"], "cal_win": wins / n_all,
        "cal_lo": max(wilson_lower(wins, n_all), 0.0),
    }  # fmt: skip


def fmt(m: dict) -> str:
    if not m["active"]:
        return "稼働なし"
    return (
        f"稼働{m['active']}日 日勝率{m['win'] * 100:.1f}%(下限{m['lo'] * 100:.1f}%) "
        f"シャープ{m['sharpe']:+.2f} 平均{m['mean']:+.1f}bp 最悪{m['worst']:+.0f}bp "
        f"| 全日分母 {m['cal_win'] * 100:.1f}%(下限{m['cal_lo'] * 100:.1f}%)"
    )


# {
#   "責務": {"integrate_case": "1つの費用の仮定のCSVを統合し、同じ日の等配分・単体上位と比べる"},
#   "引数": {"path": "流れのCSV"},
#   "戻り値": {"out": "辞書(統合・等配分・単体上位・上位5本の平均の、統合が稼働した日での指標)"}
# }
def integrate_case(path: Path) -> dict:
    book = build_book(load_streams(path))
    pol = Policy(lookback_days=60, min_active=10, warmup_days=20, halflife_days=20)
    res = run_meta(book, pol)[0]
    warm = np.arange(len(book.days)) >= pol.warmup_days
    s = res.active & warm
    n_all = NCAL - pol.warmup_days
    n_act = np.maximum(book.active.sum(1), 1)
    ew_all = np.where(book.active.any(1), book.pnl.sum(1) / n_act, 0.0)
    # 単体上位: 全期間(温め後)の日シャープが最大の流れ。事後の選び(統合に有利でない比較)
    sh = []
    for j in range(book.pnl.shape[1]):
        x = book.pnl[warm, j][book.active[warm, j]]
        sh.append(x.mean() / (x.std() + 1e-12) if len(x) >= 30 else -9.0)
    order = np.argsort(sh)[::-1]
    top1 = book.pnl[:, order[0]]
    top5 = book.pnl[:, order[:5]].sum(1) / 5.0
    out = {
        "n_streams": len(book.names), "days_scored": int(warm.sum()), "abstain_days": int((~res.active & warm).sum()),
        "top1": book.names[order[0]],
        "integrated": stats(res.pnl[s], n_all),
        "equal_all_active_days": stats(ew_all[warm & book.active.any(1)], n_all),
        "same_days": {
            "n": int(s.sum()),
            "integrated": stats(res.pnl[s], n_all),
            "equal": stats(ew_all[s], n_all),
            "top1": stats(top1[s], n_all),
            "top5_mean": stats(top5[s], n_all),
        },
    }  # fmt: skip
    return out


def main() -> None:
    folder, rep = Path(sys.argv[1]), Path(sys.argv[2])
    cases = sys.argv[3:] or CASES
    report = {}
    for c in cases:
        p = folder / f"ll25_{c}.csv.gz"
        r = integrate_case(p)
        report[c] = r
        sd = r["same_days"]
        print(
            f"\n===== 統合 {c} (流れ{r['n_streams']}本、採点{r['days_scored']}日、見送り{r['abstain_days']}日) ====="
        )
        print(f"[統合] {fmt(r['integrated'])}")
        print(f"[同じ{sd['n']}日の等配分] {fmt(sd['equal'])}")
        print(f"[同じ日の単体上位 {r['top1']}] {fmt(sd['top1'])}")
        print(f"[同じ日の上位5本の平均] {fmt(sd['top5_mean'])}")
        print(f"[等配分(稼働した全日)] {fmt(r['equal_all_active_days'])}")
        # 実際のコマンドでも測り、出力を保存する(同じ数かの確認)
        cmd = [
            sys.executable, "-m", "fx_trader", "integrate", "--streams", str(p), "--meta",
            "--warmup", "20", "--min-active", "10", "--lookback", "60", "--halflife", "20",
        ]  # fmt: skip
        cp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        lines = [
            ln
            for ln in cp.stdout.splitlines()
            if ln.startswith(("[等配分]", "[統合]", "  [統合・"))
        ]
        r["cli"] = lines
        for ln in lines:
            print("  CLI", ln[:230])
    rep.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
