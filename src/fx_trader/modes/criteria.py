# {
#   "責務": {"modes.criteria": "実践への昇格の基準C1〜C10の、統計の計算だけを行う(口座や登録台帳を読まない)"},
#   "補足": [
#     "各関数は、呼び出し側が作った系列(取引ごとの損益、取引日ごとの損益)だけを受け取ります",
#     "データが無くて計算できない時は、MISSING(欠損)を返します。欠損は合格にしません",
#     "設計の正本は docs/features/symbol-promotion.md です。数値の初期値は ModesConfig に置きます"
#   ]
# }
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime

import numpy as np

# 判定の結果の文字。欠損(MISSING)は合格にしない
PASS = "pass"
FAIL = "fail"
MISSING = "missing"

C6_METHOD_DSR = "dsr"
C6_METHOD_SPA = "spa"

# 日の損益の平均の下限の計算で、C3の「半分」の基準
_HALF = 0.5
# 1日の長さ(ミリ秒)
_DAY_MS = 86_400_000
# 取引日の番号の起点の日
_EPOCH = date(1970, 1, 1)
# C3の登録列に要る暦の年の数
C3_MIN_YEARS = 3
# プロジェクトの保留期間の始め(2026-08-29)。これ以降の日は登録列に入れない
HOLDOUT_FIRST_DAY = (date(2026, 8, 29) - _EPOCH).days


# {
#   "責務": {"day_of_date": "暦の日付(日本時間の7時で区切る取引日の日付)を、取引日の番号にする"},
#   "処理": ["1970-01-01からの日数にする"],
#   "引数": {"value": "取引日の日付"},
#   "戻り値": {"day": "取引日の番号"}
# }
def day_of_date(value: date) -> int:
    return (value - _EPOCH).days


# {
#   "責務": {"date_of_day": "取引日の番号を、暦の日付に戻す"},
#   "引数": {"day": "取引日の番号"},
#   "戻り値": {"value": "取引日の日付"}
# }
def date_of_day(day: int) -> date:
    return date.fromordinal(_EPOCH.toordinal() + day)


# {
#   "責務": {"check_series": "版の登録列(取引日の番号と、費用の後の円)を検査して、辞書にする"},
#   "処理": [
#     "空の列、整数でない日や負の日、有限でない数、同じ日の重複を拒否する",
#     "before以降の日(未来の日や保留期間の日)を拒否する"
#   ],
#   "引数": {"rows": "(取引日の番号, 円)の組の一覧", "before": "この番号より前の日だけを許す"},
#   "戻り値": {"series": "取引日の番号から円へ(日の昇順)"},
#   "エラー": {"ValueError": "上の条件に当たる"}
# }
def check_series(rows: Iterable[Sequence[object]], before: int) -> dict[int, float]:
    series: dict[int, float] = {}
    for row in rows:
        day, yen = row
        if isinstance(day, bool) or not isinstance(day, int) or day < 0:
            raise ValueError(f"日は0以上の整数にします: {day!r}")
        if isinstance(yen, bool) or not isinstance(yen, int | float) or not math.isfinite(yen):
            raise ValueError(f"円は有限の数にします: {yen!r}")
        if day in series:
            raise ValueError(f"同じ日が重複しています: {date_of_day(day)}")
        if day >= before:
            raise ValueError(f"{date_of_day(before)}以降の日は登録できません: {day}")
        series[day] = float(yen)
    if not series:
        raise ValueError("日次の列が空です")
    return dict(sorted(series.items()))


# {
#   "責務": {"status_of": "真偽を判定の結果の文字にする。Noneは欠損"},
#   "引数": {"ok": "合格なら真、不合格なら偽、計算できなければNone"},
#   "戻り値": {"status": "pass、fail、missing のいずれか"}
# }
def status_of(ok: bool | None) -> str:
    if ok is None:
        return MISSING
    return PASS if ok else FAIL


# {
# {
#   "責務": {"version_id": "設計の内容から版IDを作る。同じ内容なら同じIDになる。版IDの作り方の唯一の定義"},
#   "処理": [
#     "内容をキーの昇順、空白なしのJSON(UTF-8)にする。NaNや無限大は受け付けない",
#     "そのSHA-256の先頭16文字を版IDとする"
#   ],
#   "引数": {"design": "予想の型・手法・パラメーター・費用の条件を正規化した内容"},
#   "戻り値": {"version": "版ID(16文字の16進数)"},
#   "エラー": {"ValueError": "内容にNaNや無限大、JSONにできない値がある"}
# }
def version_id(design: Mapping[str, object]) -> str:
    text = json.dumps(
        design, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# {
#   "責務": {"year_of": "取引日の番号から、日本時間の暦の年を返す"},
#   "処理": ["取引日の7時(日本時間)は UTC の前日22時。その日の中央(日本時間19時)の年を使う"],
#   "引数": {"day": "取引日の番号"},
#   "戻り値": {"year": "暦の年"}
# }
def year_of(day: int) -> int:
    # 取引日の始まり(UTC)に10時間を足すと、日本時間の同じ日の19時になる
    return datetime.fromtimestamp((day * _DAY_MS + 10 * 3_600_000) / 1000, UTC).year


# {
#   "責務": {"newey_west_variance": "Newey-West(Bartlett核)の長期分散を返す。自己相関を考えた平均の分散の推定"},
#   "処理": ["遅れの数は 4(n/100)^(2/9) を床にし、標本数-1を上限にする", "平均からの偏差の自己共分散を重み付きで足す"],
#   "引数": {"x": "系列"},
#   "戻り値": {"variance": "長期分散(1観測あたり)。系列が短すぎる時は0"}
# }
def newey_west_variance(x: Sequence[float]) -> float:
    values = np.asarray(x, dtype=float)
    n = len(values)
    if n < 2:
        return 0.0
    lags = min(int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))), n - 1)
    dev = values - values.mean()
    total = float(dev @ dev) / n
    for k in range(1, lags + 1):
        total += 2.0 * (1.0 - k / (lags + 1.0)) * float(dev[k:] @ dev[:-k]) / n
    return total


# {
#   "責務": {"c1_status": "C1: 費用の後の損益の平均のNewey-West下限が0より大きいかを判定する"},
#   "処理": [
#     "下限 = 平均 - z × √(長期分散 ÷ 件数)。zは設定(両側95%なら1.96)",
#     "件数が2未満なら欠損。分散が0の時は平均をそのまま下限にする"
#   ],
#   "引数": {"pnls": "取引ごとの費用の後の損益(決済の時刻順)", "z": "下限の倍率"},
#   "戻り値": {"status": "pass、fail、missing", "lower": "下限(円)。欠損ならNone"}
# }
def c1_status(pnls: Sequence[float], z: float) -> tuple[str, float | None]:
    if len(pnls) < 2:
        return MISSING, None
    values = np.asarray(pnls, dtype=float)
    mean = float(values.mean())
    lower = mean - z * math.sqrt(newey_west_variance(values) / len(values))
    return status_of(lower > 0), lower


# {
#   "責務": {"c2_status": "C2: 評価期間が暦の日数で基準以上あるかを判定する"},
#   "引数": {"first": "始めの取引日", "last": "終わりの取引日", "min_days": "必要な暦の日数"},
#   "戻り値": {"status": "pass、fail、missing"}
# }
def c2_status(first: int | None, last: int, min_days: int) -> str:
    if first is None or first > last:
        return MISSING
    return status_of(last - first + 1 >= min_days)


# {
#   "責務": {"second_half_total": "評価期間の後半(中央以降の取引日)の利益の合計を返す"},
#   "処理": ["期間の暦の日数の半分の日を中央とし、それ以降の日の損益を足す"],
#   "引数": {
#     "days": "評価の取引日の一覧", "daily": "取引日の番号から損益へ(無い日は0)",
#     "first": "始めの取引日", "last": "終わりの取引日"
#   },
#   "戻り値": {"total": "後半の損益の合計(円)"}
# }
def second_half_total(
    days: Sequence[int], daily: Mapping[int, float], first: int, last: int
) -> float:
    middle = first + (last - first + 1) // 2
    return sum(daily.get(day, 0.0) for day in days if day >= middle)


# {
#   "責務": {"c3_series_status": "C3: 版の登録列(歩進検証の日次損益)で、年ごとの利益の安定を判定する"},
#   "処理": [
#     "列が無い、または暦の年がC3_MIN_YEARS未満なら欠損",
#     "列の始めから終わりを評価期間として c3_status で判定する"
#   ],
#   "引数": {"series": "取引日の番号から費用の後の円へ。無ければNone"},
#   "戻り値": {"status": "pass、fail、missing", "detail": "判定の内訳"}
# }
def c3_series_status(series: Mapping[int, float] | None) -> tuple[str, dict[str, object]]:
    if not series or len({year_of(day) for day in series}) < C3_MIN_YEARS:
        return MISSING, {}
    days = sorted(series)
    return c3_status(days, series, days[0], days[-1])


# {
#   "責務": {"c3_status": "C3: 年ごとの利益の安定を判定する"},
#   "処理": [
#     "年ごとの利益が正の年が半分以上",
#     "評価期間の後半(中央より後の取引日)の利益が正",
#     "1年の利益が、合計の半分を超えない(合計が0以下なら不合格)"
#   ],
#   "引数": {
#     "days": "評価の取引日の一覧(休場日を除く)", "daily": "取引日の番号から損益へ(無い日は0)",
#     "first": "始めの取引日", "last": "終わりの取引日"
#   },
#   "戻り値": {"status": "pass、fail、missing", "detail": "判定の内訳(年ごとの利益など)"}
# }
def c3_status(
    days: Sequence[int], daily: Mapping[int, float], first: int, last: int
) -> tuple[str, dict[str, object]]:
    if not days:
        return MISSING, {}
    years: dict[int, float] = {}
    for day in days:
        year = year_of(day)
        years[year] = years.get(year, 0.0) + daily.get(day, 0.0)
    total = sum(daily.get(day, 0.0) for day in days)
    second_half = second_half_total(days, daily, first, last)
    positive_years = sum(1 for value in years.values() if value > 0)
    largest = max(years.values())
    checks = {
        "positive_years": positive_years * 2 >= len(years),
        "second_half": second_half > 0,
        "largest_year": total > 0 and largest <= _HALF * total,
    }
    detail = {"years": years, "total": total, "second_half": second_half, **checks}
    return status_of(all(checks.values())), detail


# {
#   "責務": {"c4_status": "C4: 資産残高の最大の下落が、基準予算の上限以内かを判定する"},
#   "処理": ["日の損益を足した資産残高の、最大の山からの下落を求め、上限(予算×割合)以下かを見る"],
#   "引数": {"daily": "取引日ごとの損益の一覧(休場日と取引のない日は0)", "budget": "基準予算(円)", "share": "上限の割合"},
#   "戻り値": {"status": "pass、fail、missing", "drawdown": "最大の下落(円)。欠損ならNone"}
# }
def c4_status(daily: Sequence[float], budget: float, share: float) -> tuple[str, float | None]:
    if not daily:
        return MISSING, None
    total = peak = worst = 0.0
    for value in daily:
        total += float(value)
        peak = max(peak, total)
        worst = max(worst, peak - total)
    return status_of(worst <= share * budget), worst


# {
#   "責務": {"c5_status": "C5: 循環ブロック・ブートストラップで、資産が0以下になる割合を判定する"},
#   "処理": [
#     "日の損益の系列を、ブロック長の循環ブロックで並べ替え(回数と乱数の種は設定)",
#     "各回で、予算に損益を足した資産残高が0以下になったかを数え、その割合を上限と比べる"
#   ],
#   "引数": {
#     "daily": "取引日ごとの損益(休場日と取引のない日は0)", "budget": "基準予算(円)",
#     "share": "破産の割合の上限", "block": "循環ブロックの長さ(日)", "runs": "回数", "seed": "乱数の種"
#   },
#   "戻り値": {"status": "pass、fail、missing", "ruin": "破産の割合。欠損ならNone"}
# }
def c5_status(
    daily: Sequence[float], budget: float, share: float, block: int, runs: int, seed: int
) -> tuple[str, float | None]:
    n = len(daily)
    if n < 1:
        return MISSING, None
    values = np.asarray(daily, dtype=float)
    size = min(block, n)
    rng = np.random.default_rng(seed)
    blocks = math.ceil(n / size)
    starts = rng.integers(0, n, size=(runs, blocks))
    # 循環: 末尾を超えた添字は先頭へ戻る
    index = (starts[:, :, None] + np.arange(size)[None, None, :]) % n
    sample = values[index.reshape(runs, blocks * size)[:, :n]]
    path = budget + np.cumsum(sample, axis=1)
    ruin = float(np.mean(path.min(axis=1) <= 0))
    return status_of(ruin <= share), ruin


# {
#   "責務": {"c6_status": "C6: 試行の数を入れたDSRが、有意水準を満たすかを判定する"},
#   "処理": [
#     "日の損益の平均÷標準偏差を、選んだ試行のシャープとする",
#     "試行の数と試行間の分散は登録台帳から渡す。無い時は欠損",
#     "DSRが1−有意水準以上なら合格"
#   ],
#   "引数": {
#     "daily": "取引日ごとの損益", "trials": "試行の数(登録台帳)", "var_sr": "試行間のシャープの分散",
#     "pvalue": "有意水準"
#   },
#   "戻り値": {"status": "pass、fail、missing", "dsr": "DSR(確率)。欠損ならNone"}
# }
def c6_status(
    daily: Sequence[float], trials: int | None, var_sr: float | None, pvalue: float
) -> tuple[str, float | None]:
    from fx_trader.analysis.inference_overfit import dsr

    n = len(daily)
    if trials is None or var_sr is None or n < 2:
        return MISSING, None
    values = np.asarray(daily, dtype=float)
    spread = float(values.std())
    if spread <= 0:
        return MISSING, None
    sr_hat = float(values.mean()) / spread
    centered = (values - values.mean()) / spread
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))
    value = float(dsr(sr_hat, trials, var_sr, n, skew, kurt))
    return status_of(value >= 1.0 - pvalue), value


# {
#   "責務": {"c6_spa_status": "C6: Hansen(2005)のSPA検定で、候補が試行の中で最良かつ有意かを判定する"},
#   "処理": [
#     "行は取引日、列は試行の日次の損益。候補は列の番号candidateで指定する(欠損のある行列は欠損)",
#     "p値は p_consistent(Hansenの推奨の統計量)を使う",
#     "最良の列が候補でなければ不合格。候補が最良で、p値が有意水準以下なら合格"
#   ],
#   "引数": {
#     "returns": "行が取引日、列が試行の日次の損益の行列。台帳に無い時はNone",
#     "candidate": "候補の列の番号", "pvalue": "有意水準", "b": "再抽出の回数",
#     "block": "平均ブロック長(日)", "seed": "乱数の種"
#   },
#   "戻り値": {"status": "pass、fail、missing", "p": "SPAのp値。欠損ならNone"},
#   "補足": ["系列は登録台帳の日次の列から作る。列を持たない試行の版が1つでもあれば欠損になる"]
# }
def c6_spa_status(
    returns: Sequence[Sequence[float]] | None,
    candidate: int,
    pvalue: float,
    b: int,
    block: int,
    seed: int,
) -> tuple[str, float | None]:
    from fx_trader.analysis.inference_overfit import hansen_spa

    if returns is None:
        return MISSING, None
    matrix = np.asarray(returns, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return MISSING, None
    if not np.all(np.isfinite(matrix)) or not 0 <= candidate < matrix.shape[1]:
        return MISSING, None
    out = hansen_spa(matrix, b=b, mean_block=block, seed=seed)
    value = float(out["p_consistent"])
    if out["best"] != candidate:
        return FAIL, value
    return status_of(value <= pvalue), value


# {
#   "責務": {"c6_by_method": "C6は、登録で固定した手法(DSRかSPA)の判定だけで決める"},
#   "処理": [
#     "固定した手法がdsrならDSR、spaならSPAの判定をそのまま返す",
#     "もう一方の判定は見ない。固定した手法の判定が欠損なら欠損のまま(合格にしない)",
#     "手法の名前が dsr と spa 以外なら欠損"
#   ],
#   "引数": {"method": "固定した手法(dsr か spa)", "dsr": "DSRの判定の文字", "spa": "SPAの判定の文字"},
#   "戻り値": {"status": "pass、fail、missing"}
# }
def c6_by_method(method: str, dsr: str, spa: str) -> str:
    if method == C6_METHOD_DSR:
        return dsr
    if method == C6_METHOD_SPA:
        return spa
    return MISSING


# {
#   "責務": {"c7_status": "C7: 2つの仮想口座が、どちらも口座の条件(C1と後半の利益)を満たすかを判定する"},
#   "処理": ["口座が2つ未満なら欠損。どの口座も満たさなければ不合格"],
#   "引数": {"per_account": "口座の識別子ごとの、C1が合格で後半の利益が正か(真偽)"},
#   "戻り値": {"status": "pass、fail、missing"}
# }
def c7_status(per_account: Mapping[str, bool]) -> str:
    if len(per_account) < 2:
        return MISSING
    return status_of(all(per_account.values()))


# {
#   "責務": {"c8_status": "C8: 費用率(費用の合計÷費用の前の損益の合計)が上限以下かを判定する"},
#   "処理": ["費用の前の損益は、費用の後の損益に費用を足したもの", "分母が0以下なら不合格"],
#   "引数": {"costs": "決済ごとの費用", "pnls": "決済ごとの費用の後の損益", "share": "費用率の上限"},
#   "戻り値": {"status": "pass、fail、missing", "ratio": "費用率。分母が0以下ならNone"}
# }
def c8_status(
    costs: Sequence[float], pnls: Sequence[float], share: float
) -> tuple[str, float | None]:
    if not costs:
        return MISSING, None
    gross = sum(pnl + cost for pnl, cost in zip(pnls, costs, strict=True))
    if gross <= 0:
        return FAIL, None
    ratio = sum(costs) / gross
    return status_of(ratio <= share), ratio


# {
#   "責務": {"c10_status": "C10: 候補を全体に足すと、日の勝率と利益が下がらないかを判定する"},
#   "処理": [
#     "評価日は、候補と実践中の銘柄の取引日の和。銘柄ごとの損益は、その銘柄の取引日のみ(無い日は0)",
#     "全体は銘柄を等配分した日の損益。候補を足す前と後で、勝った日の割合と利益の合計を比べる",
#     "実践中が0件の時の「足す前」は現金(すべて0円)"
#   ],
#   "引数": {
#     "candidate": "候補の(取引日の集合, 日ごとの損益)", "existing": "実践中の銘柄ごとの(取引日の集合, 日ごとの損益)の一覧"
#   },
#   "戻り値": {"status": "pass、fail、missing", "before": "足す前の(勝率, 利益)", "after": "足した後の(勝率, 利益)"}
# }
def c10_status(
    candidate: tuple[set[int], Mapping[int, float]],
    existing: Sequence[tuple[set[int], Mapping[int, float]]],
) -> tuple[str, tuple[float, float] | None, tuple[float, float] | None]:
    # 候補の評価日が無ければ、足す前後を比べられないので欠損
    if not candidate[0]:
        return MISSING, None, None
    days = set(candidate[0])
    for calendar, _ in existing:
        days |= calendar
    ordered = sorted(days)

    def portfolio(members: Iterable[tuple[set[int], Mapping[int, float]]]) -> tuple[float, float]:
        members = list(members)
        if not members:
            return 0.0, 0.0
        values = []
        for day in ordered:
            total = sum(pnl.get(day, 0.0) if day in cal else 0.0 for cal, pnl in members)
            values.append(total / len(members))
        wins = sum(1 for value in values if value > 0) / len(ordered)
        return wins, float(sum(values))

    before = portfolio(existing)
    after = portfolio([*existing, candidate])
    ok = after[0] >= before[0] and after[1] >= before[1]
    return status_of(ok), before, after
