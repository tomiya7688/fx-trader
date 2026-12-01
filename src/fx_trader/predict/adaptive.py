# {
#   "責務": {"adaptive": "確定した成績だけで、手法×場面×銘柄の期待値を縮め、見送りを状態にする"},
#   "補足": [
#     "縮めは、手法×場面×銘柄 → 手法×場面(銘柄をまたぐ) → 手法(全場面) → 0 の3段です",
#     "銘柄をまたぐ件数は、相関の高い銘柄を独立と数えない有効な件数にします",
#     "半減期、基準のz、縮める件数は、内側の前向き検証(その時点までに確定した成績)で選びます",
#     "どの候補も下限が0を超えない時は建てず、理由つきの状態にします",
#     "結果が確定した時刻(avail_ms)が今の時刻以前の行だけを、成績に入れます",
#     "設計は docs/features/adaptive-weighting.md です"
#   ]
# }
import heapq
import math
from dataclasses import dataclass
from itertools import product

import numpy as np

from fx_trader.predict import criteria
from fx_trader.predict.blend import Blended

_DAY_MS = 86_400_000
_HOUR_MS = 3_600_000
_JST_HOURS = 9
# 半減期の数がこれを超えると、指数の重みが溢れるので断る
_MAX_HALF_LIVES = 800.0
# 分散の下限(bpの二乗)
_VAR_FLOOR = 1e-6
# 相関を求め直すまでに増える、そろった組の数
_CORR_REFRESH = 500

# 行の状態。建てる、合図がない(候補でない)、データ不足、基準未達、内側の検証で全候補が基準未達
STATE_NO_SIGNAL = 0
STATE_TRADE = 1
STATE_NO_DATA = 2
STATE_BELOW_BAR = 3
STATE_SELECT_IDLE = 4
_STATE_TEXT = {
    STATE_NO_SIGNAL: "合図なし(候補ではない)",
    STATE_TRADE: "建てる",
    STATE_NO_DATA: "データ不足: 確定した成績が足りず、判断できない",
    STATE_BELOW_BAR: "基準未達: どの手法も、費用後の平均の信頼下限が0を超えない",
    STATE_SELECT_IDLE: "内側の検証で見送り: どの候補も、確定した成績の下限が0を超えない",
}
_ABSTAIN = (STATE_NO_DATA, STATE_BELOW_BAR, STATE_SELECT_IDLE)


# {
#   "責務": {"state_text": "行の状態の番号から、理由つきの説明を返す"},
#   "引数": {"code": "STATE_で始まる定数"},
#   "戻り値": {"text": "説明の文"}
# }
def state_text(code: int) -> str:
    return _STATE_TEXT[int(code)]


# {
#   "責務": {"Params": "ハイパーパラメータの1組を保持する"},
#   "フィールド": {"hl_days": "半減期(日)", "z": "信頼下限の倍率", "n0": "0へ縮める件数"}
# }
@dataclass(frozen=True)
class Params:
    hl_days: float
    z: float
    n0: float


# {
#   "責務": {"AdaptiveSettings": "適応の設定値(候補の格子、内側の検証、立ち上がり)を保持する"},
#   "フィールド": {
#     "hl_days": "半減期の候補(日)", "z": "信頼下限の倍率の候補", "n0": "縮める件数の候補",
#     "select_half_life_days": "候補の成績を薄める半減期(日)",
#     "select_z": "候補の成績の下限に使う倍率",
#     "select_min_rows": "候補を比べるのに必要な、確定した候補の行の重みの合計",
#     "min_weight": "手法を使うのに必要な、全場面の確定した重みの合計",
#     "warmup_days": "最初の行から、建て始めるまでの日数",
#     "corr_min_pairs": "銘柄間の相関を使うのに必要な、そろった行の数。足りない間は完全な相関と見る"
#   }
# }
@dataclass(frozen=True)
class AdaptiveSettings:
    hl_days: tuple[float, ...] = (20.0, 60.0, 180.0)
    z: tuple[float, ...] = (0.0, 1.0, 2.0)
    n0: tuple[float, ...] = (30.0, 100.0, 300.0)
    select_half_life_days: float = 120.0
    select_z: float = 2.0
    select_min_rows: float = 30.0
    min_weight: float = 5.0
    warmup_days: int = 180
    corr_min_pairs: int = 100

    # {
    #   "責務": {"combos": "半減期×縮める件数×zの候補を、決まった順に並べる"},
    #   "引数": {},
    #   "戻り値": {"combos": "Paramsの並び。番号は半減期、縮める件数、zの順に増える"}
    # }
    def combos(self) -> list[Params]:
        return [Params(h, z, n) for h, n, z in product(self.hl_days, self.n0, self.z)]

    # {
    #   "責務": {"trial_count": "選ぶ候補の数を返す。過学習の関門の試した数に数える"},
    #   "引数": {},
    #   "戻り値": {"count": "候補の数"}
    # }
    def trial_count(self) -> int:
        return len(self.hl_days) * len(self.z) * len(self.n0)

    # {
    #   "責務": {"conservative_index": "最も保守的な候補(最長の半減期、最大のn0とz)の番号を返す"},
    #   "引数": {},
    #   "戻り値": {"index": "combosの番号"}
    # }
    def conservative_index(self) -> int:
        combos = self.combos()
        return max(range(len(combos)), key=lambda i: (combos[i].hl_days, combos[i].n0, combos[i].z))


# {
#   "責務": {"Panel": "1銘柄の、行ごとの合図と費用後の損益を保持する"},
#   "フィールド": {
#     "symbol": "銘柄", "ts_ms": "予測の時刻(昇順)", "avail_ms": "結果が確定する時刻",
#     "scene": "場面の番号(0以上)。負の行は候補にしない", "active": "手法×行の、合図があるか",
#     "net": "手法×行の、予測の向きで建てた費用後の損益(bp)。結果がない行はnan",
#     "ret_bp": "行ごとの先のリターン(bp)。銘柄間の相関に使う"
#   }
# }
@dataclass(frozen=True, eq=False)
class Panel:
    symbol: str
    ts_ms: np.ndarray
    avail_ms: np.ndarray
    scene: np.ndarray
    active: np.ndarray
    net: np.ndarray
    ret_bp: np.ndarray


# {
#   "責務": {"AdaptiveResult": "銘柄ごとの、選んだ手法、状態、選んだ候補を保持する"},
#   "フィールド": {
#     "choice": "銘柄ごとの、行ごとの手法の番号。建てない行は-1",
#     "state": "銘柄ごとの、行ごとの状態(STATE_)",
#     "combo": "銘柄ごとの、行ごとの候補の番号。ない行は-1",
#     "combos": "候補の並び"
#   }
# }
@dataclass(frozen=True, eq=False)
class AdaptiveResult:
    choice: list[np.ndarray]
    state: list[np.ndarray]
    combo: list[np.ndarray]
    combos: list[Params]


# {
#   "責務": {"shrink_levels": "3段の平均を、上の段へ、最後は0へ縮めた値にする(経験ベイズ)"},
#   "処理": [
#     "段1は、全場面の平均を n1÷(n1+n0) 倍して0へ縮める",
#     "段2は、銘柄をまたぐ場面の平均を、段1へ縮める",
#     "段3は、その組の平均を、段2へ縮める"
#   ],
#   "引数": {
#     "n1": "段1の有効な件数", "mean1": "段1の平均", "n2": "段2の有効な件数", "mean2": "段2の平均",
#     "n3": "段3の件数", "mean3": "段3の平均", "n0": "縮める件数"
#   },
#   "戻り値": {"levels": "縮めた段1、段2、段3の平均"}
# }
def shrink_levels(n1, mean1, n2, mean2, n3, mean3, n0):
    m1 = mean1 * n1 / (n1 + n0)
    m2 = (n2 * mean2 + n0 * m1) / (n2 + n0)
    m3 = (n3 * mean3 + n0 * m2) / (n3 + n0)
    return m1, m2, m3


# {
#   "責務": {"effective_count": "相関のある銘柄の件数を、独立な標本の数に直す"},
#   "処理": ["(件数の合計)の2乗 ÷ (件数の合計 + 銘柄の組の、相関×小さい方の件数の和) を返す"],
#   "引数": {"weights": "銘柄ごとの件数(末尾の軸が銘柄でもよい)", "corr": "銘柄×銘柄の相関行列"},
#   "戻り値": {"count": "有効な件数。完全な相関は1銘柄分、無相関は合計"}
# }
def effective_count(weights, corr):
    w = np.asarray(weights, dtype=np.float64)
    total = w.sum(axis=-1)
    shared = np.minimum(w[..., :, None], w[..., None, :]) * (corr * (1.0 - np.eye(len(corr))))
    quad = total + shared.sum(axis=(-1, -2))
    safe = np.where(quad > 0, quad, 1.0)
    return np.where(quad > 0, total * total / safe, 0.0)


# {
#   "責務": {"margin_carry_bp": "証拠金取引の持ち越し費用を、区切りをまたぐ回数から求める"},
#   "処理": ["建てた後、決済以前にある区切りの数に、1日の費用(bp)を掛ける"],
#   "引数": {
#     "entry_ms": "建てた時刻", "exit_ms": "決済の時刻", "rate": "1日の費用の割合(0.0004は4bp)",
#     "hour_jst": "区切りの日本時間の時"
#   },
#   "戻り値": {"cost": "行ごとの費用(bp)"}
# }
def margin_carry_bp(entry_ms, exit_ms, *, rate: float, hour_jst: int = 6) -> np.ndarray:
    offset = ((hour_jst - _JST_HOURS) % 24) * _HOUR_MS
    crossings = (np.asarray(exit_ms) - offset) // _DAY_MS - (
        np.asarray(entry_ms) - offset
    ) // _DAY_MS
    return crossings.astype(np.float64) * rate * 1e4


# {
#   "責務": {"abstain_summary": "見送りの数と割合を、理由別にまとめる"},
#   "処理": ["候補の行(合図がある行)のうち、建てた数と、理由別の見送りの数を数える"],
#   "引数": {"result": "run_adaptiveの結果"},
#   "戻り値": {"summary": "candidates、trades、abstained、share(見送りの割合)、by_reason"}
# }
def abstain_summary(result: AdaptiveResult) -> dict:
    states = np.concatenate(result.state) if result.state else np.zeros(0, dtype=int)
    counts = {code: int((states == code).sum()) for code in _STATE_TEXT}
    trades = counts[STATE_TRADE]
    abstained = sum(counts[code] for code in _ABSTAIN)
    candidates = trades + abstained
    return {
        "candidates": candidates,
        "trades": trades,
        "abstained": abstained,
        "share": abstained / candidates if candidates else 0.0,
        "by_reason": {state_text(code): counts[code] for code in _ABSTAIN},
    }


# {
#   "責務": {"_Corr": "銘柄間のリターンの相関を、確定した行だけから求める"},
#   "フィールド": {"_pairs": "銘柄の組ごとの累積和", "_last": "組ごとの直近に求めた数と値"}
# }
class _Corr:
    # {
    #   "責務": {"__init__": "銘柄の組ごとに、そろった時刻の累積和を作る"},
    #   "処理": ["時刻がそろい、両方のリターンが有限な行を、両方が確定する時刻の順に並べる"],
    #   "引数": {"panels": "銘柄の行", "min_pairs": "相関を使うのに必要な、そろった行の数"},
    #   "戻り値": []
    # }
    def __init__(self, panels, min_pairs: int) -> None:
        self.size = len(panels)
        self.min_pairs = min_pairs
        self._pairs = {}
        self._last = {}
        for a in range(self.size):
            for b in range(a + 1, self.size):
                _, ia, ib = np.intersect1d(panels[a].ts_ms, panels[b].ts_ms, return_indices=True)
                x, y = panels[a].ret_bp[ia], panels[b].ret_bp[ib]
                keep = np.isfinite(x) & np.isfinite(y)
                confirm = np.maximum(panels[a].avail_ms[ia], panels[b].avail_ms[ib])[keep]
                order = np.argsort(confirm, kind="stable")
                x, y = x[keep][order], y[keep][order]
                cum = np.cumsum(np.column_stack([x, y, x * x, y * y, x * y]), axis=0)
                self._pairs[(a, b)] = (confirm[order], np.vstack([np.zeros(5), cum]))
                self._last[(a, b)] = (-(10**9), 1.0)

    # {
    #   "責務": {"matrix": "今の時刻までに確定した行から、相関行列を返す"},
    #   "処理": ["そろった行が足りない組は、完全な相関(1)と見る", "負の相関は0にする"],
    #   "引数": {"now_ms": "今の時刻"},
    #   "戻り値": {"corr": "銘柄×銘柄の相関行列"}
    # }
    def matrix(self, now_ms: int) -> np.ndarray:
        corr = np.eye(self.size)
        for (a, b), (confirm, cum) in self._pairs.items():
            count = int(np.searchsorted(confirm, now_ms, side="right"))
            last_count, value = self._last[(a, b)]
            if count - last_count >= _CORR_REFRESH or (count != last_count and count < 50):
                value = 1.0
                if count >= self.min_pairs:
                    sx, sy, sxx, syy, sxy = cum[count]
                    cov = sxy / count - sx * sy / count**2
                    var_x, var_y = sxx / count - (sx / count) ** 2, syy / count - (sy / count) ** 2
                    if var_x > 0 and var_y > 0:
                        value = float(min(max(cov / math.sqrt(var_x * var_y), 0.0), 1.0))
                self._last[(a, b)] = (count, value)
            corr[a, b] = corr[b, a] = value
        return corr


# {
#   "責務": {"_check_settings": "設定の値が使えるかを調べる"},
#   "引数": {"settings": "設定", "span_ms": "行の期間(ミリ秒)"},
#   "戻り値": [],
#   "エラー": {"ValueError": "候補が空、値が不正、半減期に対して期間が長すぎる"}
# }
def _check_settings(settings: AdaptiveSettings, span_ms: float) -> None:
    if not (settings.hl_days and settings.z and settings.n0):
        raise ValueError("半減期、z、縮める件数の候補は空にできません")
    if min(settings.hl_days) < 1 or min(settings.n0) <= 0 or min(settings.z) < 0:
        raise ValueError("半減期は1日以上、縮める件数は正、zは0以上にします")
    shortest = min(min(settings.hl_days), settings.select_half_life_days)
    if span_ms / (shortest * _DAY_MS) > _MAX_HALF_LIVES:
        raise ValueError("半減期に対して期間が長すぎます")


# {
#   "責務": {"run_adaptive": "時刻の順に、確定した成績だけで縮めた期待値を更新し、手法を選ぶ"},
#   "処理": [
#     "全銘柄の行を時刻の順に進め、結果が確定した行の成績を、半減期ごとの表に入れる",
#     "行ごとに、全候補(半減期×縮める件数×z)で、下限が0を超え最大の手法を求める",
#     "候補ごとの損益(建てなければ0)を、確定した時刻に候補の成績へ入れる",
#     "確定した成績の下限が最大の候補を使う。どれも0以下なら見送り。成績がない間は最も保守的な候補"
#   ],
#   "引数": {"panels": "銘柄の行(手法の数と並びは同じ)", "settings": "設定"},
#   "戻り値": {"result": "銘柄ごとの手法、状態、候補"},
#   "エラー": {"ValueError": "設定が不正、銘柄の手法の数が違う"},
#   "補足": ["今の時刻より後に確定する行は、どの判断にも入りません"]
# }
def run_adaptive(panels: list[Panel], settings: AdaptiveSettings) -> AdaptiveResult:
    combos = settings.combos()
    out_choice = [np.full(len(p.ts_ms), -1, dtype=int) for p in panels]
    out_state = [np.zeros(len(p.ts_ms), dtype=np.int8) for p in panels]
    out_combo = [np.full(len(p.ts_ms), -1, dtype=int) for p in panels]
    result = AdaptiveResult(out_choice, out_state, out_combo, combos)
    if not panels or not any(len(p.ts_ms) for p in panels):
        return result
    methods = panels[0].active.shape[0]
    if any(p.active.shape[0] != methods for p in panels):
        raise ValueError("銘柄ごとの手法の数が違います")
    all_ts = np.concatenate([p.ts_ms for p in panels])
    origin = int(all_ts.min())
    _check_settings(settings, float(all_ts.max() - origin))
    scenes = max(int(p.scene.max()) for p in panels if len(p.scene)) + 1
    count_k = len(panels)
    hls, n0s, zs = settings.hl_days, np.array(settings.n0), np.array(settings.z)
    lam = np.log(2.0) / (np.array(hls) * _DAY_MS)
    lam_sel = np.log(2.0) / (settings.select_half_life_days * _DAY_MS)
    shape = (len(hls), methods, scenes, count_k)
    cell_w, cell_x, cell_q = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    total_w = np.zeros((len(hls), methods, count_k))
    total_x, total_q = np.zeros_like(total_w), np.zeros_like(total_w)
    size = len(combos)
    meta_w, meta_x, meta_q = np.zeros(size), np.zeros(size), np.zeros(size)
    conservative = settings.conservative_index()
    corr = _Corr(panels, settings.corr_min_pairs)
    start = origin + settings.warmup_days * _DAY_MS
    order = np.lexsort(
        (np.concatenate([np.arange(len(p.ts_ms)) for p in panels]),
         np.concatenate([np.full(len(p.ts_ms), k) for k, p in enumerate(panels)]), all_ts)
    )  # fmt: skip
    owner = np.concatenate([np.full(len(p.ts_ms), k) for k, p in enumerate(panels)])
    offset = np.concatenate([[0], np.cumsum([len(p.ts_ms) for p in panels])])
    pending: list = []
    sequence = 0
    for event in order:
        k = int(owner[event])
        i = int(event - offset[k])
        panel = panels[k]
        now = int(panel.ts_ms[i])
        # 結果が確定した行の成績を、表に入れる
        while pending and pending[0][0] <= now:
            _, _, pk, pj, realized = heapq.heappop(pending)
            _absorb(
                panels[pk], pk, pj, realized, origin, lam, lam_sel,
                (cell_w, cell_x, cell_q, total_w, total_x, total_q, meta_w, meta_x, meta_q),
            )  # fmt: skip
        scene = int(panel.scene[i])
        act = panel.active[:, i] if scene >= 0 else np.zeros(methods, dtype=bool)
        realized = None
        if act.any() and now >= start:
            choice_c, reason_c = _decide(
                panel, k, i, scene, act, now, origin, lam, n0s, zs, settings,
                (cell_w, cell_x, cell_q, total_w, total_x, total_q), corr.matrix(now),
            )  # fmt: skip
            sel = _select(meta_w, meta_x, meta_q, now, origin, lam_sel, settings, conservative)
            if sel < 0:
                out_state[k][i] = STATE_SELECT_IDLE
            else:
                out_combo[k][i] = sel
                if choice_c[sel] >= 0:
                    out_choice[k][i] = choice_c[sel]
                    out_state[k][i] = STATE_TRADE
                else:
                    out_state[k][i] = reason_c[sel]
            values = np.where(choice_c >= 0, panel.net[np.maximum(choice_c, 0), i], 0.0)
            realized = values if np.isfinite(values).all() else None
        # 合図のある行は、結果が確定したら、手法の成績(と候補の成績)を表に入れる
        if act.any() and np.isfinite(panel.ret_bp[i]):
            sequence += 1
            heapq.heappush(pending, (int(panel.avail_ms[i]), sequence, k, i, realized))
    return result


# {
#   "責務": {"_absorb": "確定した行の成績を、半減期ごとの表と候補の成績に入れる"},
#   "処理": [
#     "新しい行ほど大きい重み(半減期ごとの指数)を持たせる。比で使うので同じ結果",
#     "合図のある手法の費用後の損益を、手法×場面×銘柄の表と、手法×銘柄の合計に加える",
#     "候補の損益があれば、候補の成績に加える"
#   ],
#   "引数": {
#     "panel": "銘柄の行", "k": "銘柄の番号", "j": "行", "realized": "候補ごとの損益。なければNone",
#     "origin": "時刻の基準", "lam": "半減期ごとの減衰", "lam_sel": "候補の成績の減衰",
#     "tables": "表の配列(場面の3つ、合計の3つ、候補の3つ)"
#   },
#   "戻り値": [],
#   "副作用": {"表": "加える"}
# }
def _absorb(panel, k, j, realized, origin, lam, lam_sel, tables) -> None:
    cell_w, cell_x, cell_q, total_w, total_x, total_q, meta_w, meta_x, meta_q = tables
    ts, scene = int(panel.ts_ms[j]), int(panel.scene[j])
    factor = np.exp(lam * (ts - origin))
    net = panel.net[:, j]
    act = panel.active[:, j] & np.isfinite(net)
    value = np.where(act, net, 0.0)
    for table, amount in ((cell_w, act * 1.0), (cell_x, value), (cell_q, value * value)):
        table[:, :, scene, k] += factor[:, None] * amount[None, :]
    for table, amount in ((total_w, act * 1.0), (total_x, value), (total_q, value * value)):
        table[:, :, k] += factor[:, None] * amount[None, :]
    if realized is not None:
        weight = math.exp(lam_sel * (ts - origin))
        meta_w += weight
        meta_x += weight * realized
        meta_q += weight * realized * realized


# {
#   "責務": {"_decide": "1行で、全候補が選ぶ手法と、建てない理由を求める"},
#   "処理": [
#     "半減期ごとに、今の時刻までの減衰をかけて、組の件数と平均を求める",
#     "銘柄をまたぐ段と全場面の段は、相関から有効な件数にする",
#     "縮めた平均から、標準誤差×zを引いた下限が0を超え最大の手法を、候補ごとに選ぶ"
#   ],
#   "引数": {
#     "panel": "銘柄の行", "k": "銘柄の番号", "i": "行", "scene": "場面", "act": "手法ごとの合図",
#     "now": "今の時刻", "origin": "時刻の基準", "lam": "半減期ごとの減衰",
#     "n0s": "縮める件数の候補",
#     "zs": "zの候補", "settings": "設定", "tables": "表の配列(場面の3つ、合計の3つ)",
#     "corr": "銘柄間の相関行列"
#   },
#   "戻り値": {"choice": "候補ごとの手法の番号。建てなければ-1", "reason": "建てない理由の状態"}
# }
def _decide(panel, k, i, scene, act, now, origin, lam, n0s, zs, settings, tables, corr):
    cell_w, cell_x, cell_q, total_w, total_x, total_q = tables
    decay = np.exp(-lam * (now - origin))
    g2, g3 = decay[:, None], decay[:, None, None]
    w3, x3 = cell_w[:, :, scene, k] * g2, cell_x[:, :, scene, k] * g2
    wk, xk, qk = (t[:, :, scene, :] * g3 for t in (cell_w, cell_x, cell_q))
    w2, x2, q2 = wk.sum(-1), xk.sum(-1), qk.sum(-1)
    n2 = effective_count(wk, corr)
    tw, tx, tq = total_w * g3, total_x * g3, total_q * g3
    w1, x1, q1 = tw.sum(-1), tx.sum(-1), tq.sum(-1)
    n1 = effective_count(tw, corr)
    mean1, mean2, mean3 = _ratio(x1, w1), _ratio(x2, w2), _ratio(x3, w3)
    var1 = np.maximum(_ratio(q1, w1) - mean1**2, _VAR_FLOOR)
    var2 = np.maximum(_ratio(q2, w2) - mean2**2, _VAR_FLOOR)
    variance = np.where(w2 >= settings.min_weight, var2, var1)
    up = (slice(None), slice(None), None)
    _, _, level3 = shrink_levels(
        n1[up], mean1[up], n2[up], mean2[up], w3[up], mean3[up], n0s[None, None, :]
    )
    error = np.sqrt(variance[up] / (w3[up] + n0s[None, None, :]))
    lower = level3[..., None] - zs * error[..., None]
    valid = act[None, :] & (w1 >= settings.min_weight)
    lower = np.where(valid[:, :, None, None], lower, -np.inf)
    best, top = lower.argmax(axis=1), lower.max(axis=1)
    trade = top > 0
    choice = np.where(trade, best, -1)
    known = np.broadcast_to(valid.any(axis=1)[:, None, None], trade.shape)
    reason = np.where(known, STATE_BELOW_BAR, STATE_NO_DATA)
    return choice.reshape(-1), reason.reshape(-1)


# {
#   "責務": {"_ratio": "分母が0の所は0にして、割り算をする"},
#   "引数": {"top": "分子", "bottom": "分母"},
#   "戻り値": {"value": "比"}
# }
def _ratio(top, bottom):
    return np.divide(top, bottom, out=np.zeros_like(top, dtype=np.float64), where=bottom > 0)


# {
#   "責務": {"_select": "確定した成績を、下限・平均・シャープ・標本の重みの順位の集約で、最良の候補を選ぶ(内側の前向き検証)"},
#   "処理": [
#     "候補の損益(建てなければ0)の、半減期で薄めた平均から、select_z×標準誤差を引いた下限を求める",
#     "確定した重みが足りない間は、最も保守的な候補を使う",
#     "下限が正の候補だけを足切りで残し、criteria.select_multiで選ぶ。選んだ候補の下限が0以下なら見送りにする"
#   ],
#   "引数": {
#     "meta_w": "候補の成績の重みの合計", "meta_x": "損益の合計", "meta_q": "二乗の合計",
#     "now": "今の時刻", "origin": "基準", "lam_sel": "減衰", "settings": "設定",
#     "conservative": "最も保守的な候補の番号"
#   },
#   "戻り値": {"index": "候補の番号。見送りは-1"}
# }
def _select(meta_w, meta_x, meta_q, now, origin, lam_sel, settings, conservative) -> int:
    decay = math.exp(-lam_sel * (now - origin))
    weight = meta_w * decay
    ready = weight >= settings.select_min_rows
    if not ready.any():
        return conservative
    mean = _ratio(meta_x, meta_w)
    variance = np.maximum(_ratio(meta_q, meta_w) - mean**2, 0.0)
    error = np.sqrt(variance / np.where(weight > 0, weight, 1.0))
    score = np.where(ready, mean - settings.select_z * error, -np.inf)
    # 信頼下限だけでなく、平均・取引ごとのシャープ・標本の重みも合わせ、順位の集約で選ぶ。足切りは下限が正
    sharpe = mean / np.sqrt(variance + _VAR_FLOOR)
    matrix = np.column_stack([score, mean, sharpe, weight])
    best = criteria.select_multi(matrix, score > 0)[0]
    return best if score[best] > 0 else -1


# {
#   "責務": {"adaptive_blend": "予想役の重みを、縮めた費用後の平均の信頼下限で決めて合算する"},
#   "処理": [
#     "結果が確定した時刻が今の時刻以前の行だけから、予想役ごとの場面と全場面の成績を求める",
#     "全場面の平均を0へ、場面の平均を全場面へ、件数に応じて縮める",
#     "縮めた平均から、標準誤差×zを引いた下限の正の部分を重みにして、期待値を平均する",
#     "重みが全部0の行は建てない(nan)"
#   ],
#   "引数": {
#     "ts_ms": "予測の時刻(昇順)", "forecasts": "行×予想役の期待値", "cost": "往復の費用",
#     "outcome": "実際の変化", "known_ms": "結果が確定する時刻", "scene": "場面の番号",
#     "half_life_days": "半減期", "shrink_count": "縮める件数", "z": "信頼下限の倍率",
#     "min_count": "予想役を使うのに必要な、全場面の確定した件数"
#   },
#   "戻り値": {"blended": "合算した期待値と、合計1の重み"},
#   "エラー": {"ValueError": "半減期が1日未満、または半減期に対して期間が長すぎる(指数が溢れる)"},
#   "補足": [
#     "的中率や順位相関は使いません。費用を引いた損益の平均の下限だけで決めます",
#     "blend.performance_blendと同じ引数の形で、既存の関数は変えません"
#   ]
# }
def adaptive_blend(
    *,
    ts_ms: np.ndarray,
    forecasts: np.ndarray,
    cost: np.ndarray,
    outcome: np.ndarray,
    known_ms: np.ndarray,
    scene: np.ndarray,
    half_life_days: float = 20.0,
    shrink_count: float = 100.0,
    z: float = 1.0,
    min_count: float = 10.0,
) -> Blended:
    rows, experts = forecasts.shape
    if half_life_days < 1:
        raise ValueError("半減期は1日以上にします")
    if (
        rows > 1
        and (float(ts_ms[-1]) - float(ts_ms[0])) / (half_life_days * _DAY_MS) > _MAX_HALF_LIVES
    ):
        raise ValueError("半減期に対して期間が長すぎます")
    side = np.sign(forecasts)
    net = side * np.asarray(outcome)[:, None] - np.asarray(cost)[:, None]
    present = (side != 0) & np.isfinite(net)
    value = np.where(present, net, 0.0)
    scenes = int(np.max(scene)) + 1 if rows else 1
    cell = np.zeros((3, scenes, experts))
    total = np.zeros((3, experts))
    order = np.argsort(known_ms, kind="stable")
    known = np.searchsorted(known_ms[order], ts_ms, side="right")
    origin = int(ts_ms[0]) if rows else 0
    lam = math.log(2.0) / (half_life_days * _DAY_MS)
    weights = np.zeros((rows, experts))
    added = 0
    for row in range(rows):
        if known[row] > added:
            batch = order[added : known[row]]
            factor = np.exp(lam * (ts_ms[batch] - origin))[:, None]
            for number, amount in enumerate(
                (present[batch] * 1.0, value[batch], value[batch] ** 2)
            ):
                np.add.at(cell[number], scene[batch], factor * amount)
                total[number] += (factor * amount).sum(axis=0)
            added = int(known[row])
        decay = math.exp(-lam * (int(ts_ms[row]) - origin))
        code = int(scene[row])
        w3, x3 = cell[0, code] * decay, cell[1, code] * decay
        w1, x1, q1 = total[0] * decay, total[1] * decay, total[2] * decay
        mean1, mean3 = _ratio(x1, w1), _ratio(x3, w3)
        variance = np.maximum(_ratio(q1, w1) - mean1**2, _VAR_FLOOR)
        _, _, level = shrink_levels(w1, mean1, w1, mean1, w3, mean3, shrink_count)
        lower = level - z * np.sqrt(variance / (w3 + shrink_count))
        weights[row] = np.where(w1 >= min_count, np.maximum(lower, 0.0), 0.0)
    used = np.where(np.isfinite(forecasts), weights, 0.0)
    norm = used.sum(axis=1)
    normal = np.divide(used, norm[:, None], out=np.zeros_like(used), where=norm[:, None] > 0)
    ev = np.where(norm > 0, (normal * np.nan_to_num(forecasts)).sum(axis=1), np.nan)
    return Blended(ev, normal)
