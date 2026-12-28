# {
#   "責務": {"xlag_ev_run": "合図ごとの期待値モデル(成績・値動き・外部要因)を前向きに学習し、固定の規則と同じ口座で比べる"},
#   "補足": [
#     "版は結果を見る前に固定(docs/features/integration-redesign.md の3.4)。外部要因は、ずらした対照(7日前の値)も付ける",
#     "取引の表は xlag_trades_run.py が作る(手元のみ)。結果は集計だけを results/flows/xlag_ev.json に書く"
#   ]
# }
import argparse
import datetime as dt
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

from fx_trader.flows import ev_model

_spec = importlib.util.spec_from_file_location(
    "regime", Path(__file__).with_name("flow_xlag_regime_run.py")
)
_regime = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_regime)

SLIP_BP = 1.0
MARGIN_BP = 1.0
WAIT_S = 10
CAPITAL = 100_000.0
CAL_FLOOR_BP = (
    1.0  # 較正した基準: 過去の前向きの予想で、超えた行の実現の平均がこの値以上になる最も低い予想
)
CURVE_SHRINK_K = 200.0  # 曲線を同じ条件の全銘柄の曲線へ寄せる強さ(固定)
GATE_DAYS = 10  # 開始ゲートの窓(日)。結果を見る前に固定
LADDER_TRADES = 200  # 昇格に必要な決済済みの取引(config/modes.toml の promote_trades)
LADDER_PF = 1.2  # 昇格に必要な利益合計÷損失合計(同 min_profit_factor)
EXTERNAL = ["oi_change", "taker_ratio", "ls_ratio", "top_ratio", "funding"]


# {
#   "責務": {"external_matrix": "取引ごとに、前日(UTC)までの外部要因を作る。placebo_days日ずらした対照も作れる"},
#   "引数": {
#     "metrics": "指標の保存先", "lead": "先行側の銘柄名", "entry_s": "建てた秒", "way": "向き",
#     "placebo_days": "ずらす日数(0なら前日)"
#   },
#   "戻り値": ["特徴量(行×列。向きを掛けた列を含む)"]
# }
def external_matrix(metrics: Path, lead: str, signal_s, way, placebo_days: int) -> np.ndarray:
    table = _regime.daily_features(metrics, lead)
    table = table[_regime.FEATURES].copy()
    table["taker_ratio"] = np.log(table["taker_ratio"].where(table["taker_ratio"] > 0))
    table["ls_ratio"] = np.log(table["ls_ratio"].where(table["ls_ratio"] > 0))
    table["top_ratio"] = np.log(table["top_ratio"].where(table["top_ratio"] > 0))
    table["funding"] = table["funding"] * 1e4
    lag = 1 + placebo_days
    days = [dt.date(1970, 1, 1) + dt.timedelta(days=int(s // 86400)) for s in signal_s]
    known = table.shift(lag)
    cols = []
    for name in EXTERNAL:
        values = known[name].reindex(days).to_numpy(dtype=float)
        cols.append(values)
        cols.append(values * way)
    return np.stack(cols, 1)


# {
#   "責務": {"month_edges_of": "指定した年の各月の境の秒を作る。12か月分の区間を作るため、翌年1月1日を末尾に含める"},
#   "引数": {"year": "対象の年(UTC)"},
#   "戻り値": ["月の境の秒の配列(13個、昇順。区間は12か月分)"]
# }
def month_edges_of(year: int) -> np.ndarray:
    # 1月1日から12月1日までの12個と、末尾の翌年1月1日。末尾が無いと12月の区間が作られず予想がNaNになる
    starts = [dt.datetime(year, m, 1, tzinfo=dt.UTC) for m in range(1, 13)]
    starts.append(dt.datetime(year + 1, 1, 1, tzinfo=dt.UTC))
    return np.array([int(s.timestamp()) for s in starts])


# {
#   "責務": {"account": "建てた取引から、10万円の口座の日ごとの収益率(bp)を作る"},
#   "引数": {"net_bp": "費用後の値幅", "close_s": "決済の秒", "lev": "倍率"},
#   "戻り値": ["日の番号", "日ごとの収益率(bp)"]
# }
def account(net_bp, close_s, lev: float):
    day = (close_s // 86400).astype(np.int64)
    first, last = day.min(), day.max()
    out = np.zeros(last - first + 1)
    np.add.at(out, day - first, net_bp * lev)
    return np.arange(first, last + 1), out


# {
#   "責務": {"summarize": "日ごとの収益率(bp)から、複利の倍率と指標を出す"},
#   "引数": {"daily": "日ごとの収益率(bp)", "trades": "建てた件数"},
#   "戻り値": ["指標の辞書"]
# }
def summarize(daily: np.ndarray, trades: int) -> dict:
    growth = np.cumprod(1.0 + daily / 1e4)
    peak = np.maximum.accumulate(growth)
    traded = daily != 0
    return {
        "trades": int(trades),
        "days": int(daily.size),
        "mean_bp_per_day": float(daily.mean()),
        "multiple_period": float(growth[-1]),
        "multiple_per_year": float(growth[-1] ** (365.0 / daily.size)),
        "sharpe_daily": float(daily.mean() / daily.std()) if daily.std() > 0 else 0.0,
        "win_rate_all_days": float((daily > 0).mean()),
        "win_rate_traded_days": float((daily[traded] > 0).mean()) if traded.any() else None,
        "max_drawdown": float((growth / peak - 1.0).min()),
        "trades_per_day": float(trades / daily.size),
    }


# {
#   "責務": {"main": "取引の表を読み、版ごとに前向きの予想と口座の成績を出して保存する"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果の集計のJSONを書く"]
# }
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/xlag_trades.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/flows/xlag_ev.json"))
    parser.add_argument("--min-thr", type=float, default=0.0, help="候補にする閾値の下限(bp)")
    parser.add_argument("--zoo", action="store_true", help="非線形・銘柄別・平均の手法の比較")
    parser.add_argument(
        "--zoo3", action="store_true", help="2段(勝つ確率×値幅)・中央値・順位の目的の比較"
    )
    parser.add_argument(
        "--zoo4", action="store_true", help="動8(中央値の目的)の周辺: 分位・銘柄別・木の大きさ"
    )
    parser.add_argument("--macro-db", type=Path, default=None, help="日単位の外部要因のDB")
    parser.add_argument("--alpha", type=float, default=300.0)
    parser.add_argument("--halflife", type=float, default=90.0)
    parser.add_argument("--min-train", type=int, default=800)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    items = [s for s in cfg["symbols"] if (args.trades / f"{s['name']}.npz").exists()]
    parts = []
    for k, item in enumerate(items):
        z = np.load(args.trades / f"{item['name']}.npz")
        n = z["pnl_bp"].size
        d = {key: z[key] for key in z.files}
        d["sym"] = np.full(n, k)
        d["fee"] = np.full(n, item["fee_bp_side"])
        d["min_units"] = np.full(n, item["min_units"])
        d["ext"] = external_matrix(args.metrics, item["lead"], d["signal_s"], d["way"], 0)
        d["ext_placebo"] = external_matrix(args.metrics, item["lead"], d["signal_s"], d["way"], 7)
        parts.append(d)
    for p in parts:
        keep = p["thr"] >= args.min_thr
        for key in list(p.keys()):
            p[key] = p[key][keep]
    keys = parts[0].keys()
    t = {key: np.concatenate([p[key] for p in parts]) for key in keys}
    order = np.argsort(t["signal_s"], kind="stable")
    t = {key: v[order] for key, v in t.items()}
    net = t["pnl_bp"] - 2.0 * t["fee"] - SLIP_BP
    close_s = t["entry_s"] + t["hold"] + WAIT_S
    way = t["way"]
    # 成績の特徴(合図より前に決済した取引だけ)
    tmean, tcount = ev_model.trailing_performance(t["sym"], t["signal_s"], close_s, net, 50)
    perf = np.stack([tmean, np.log1p(tcount), t["fee"]], 1)
    hour = t["hour_jst"] / 24.0 * 2 * np.pi
    day = t["weekday"] / 7.0 * 2 * np.pi
    motion = np.stack(
        [
            t["abs_dev"], np.log(t["look"]), t["hold"] / 300.0, t["thr"], t["vol10m"], t["vol1h"],
            t["spread60"], t["intensity60"], t["lead_move60"] * way,
            t["follow_move60"] * way, t["usd_move1h"] * way,
            np.sin(hour), np.cos(hour), np.sin(day), np.cos(day),
        ],
        1,
    )  # fmt: skip
    versions = {
        "基準2:成績だけ": perf,
        "提案1:成績+値動き": np.concatenate([perf, motion], 1),
        "提案2:成績+値動き+外部要因": np.concatenate([perf, motion, t["ext"]], 1),
        "対照:外部要因を7日ずらす": np.concatenate([perf, motion, t["ext_placebo"]], 1),
    }
    month_edges = month_edges_of(2026)
    able = CAPITAL * 1.0 / t["price"] >= t["min_units"]  # 倍率1での最小注文
    results: dict = {"symbols": [i["name"] for i in items], "rows": int(net.size), "versions": {}}
    window = None
    preds = {}
    for name, x in versions.items():
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        preds[name] = ev_model.walk_forward(
            x, net, t["signal_s"], close_s, month_edges, args.alpha, args.halflife, args.min_train
        )
    full = np.nan_to_num(versions["提案2:成績+値動き+外部要因"], nan=0.0, posinf=0.0, neginf=0.0)
    gb = dict(halflife_days=args.halflife, min_train=args.min_train)
    preds["提案3:GBDT 成績+値動き+外部要因"] = ev_model.walk_forward_gbdt(
        full, net, t["signal_s"], close_s, month_edges, **gb
    )
    preds["提案3q:GBDT下方25%分位>0"] = ev_model.walk_forward_gbdt(
        full, net, t["signal_s"], close_s, month_edges, quantile=0.25, **gb
    )
    # 強さ(偏差÷直近1時間の変動)と偏差そのものの、銘柄別の単調な曲線
    cell = (t["look"] == 3600).astype(int) * 2 + (t["hold"] == 300).astype(int)
    z = np.nan_to_num(t["abs_dev"] / np.where(t["vol1h"] > 0, t["vol1h"], np.nan), nan=0.0)
    curve_args = dict(
        symbol=t["sym"], cell=cell, y=net, signal_s=t["signal_s"], close_s=close_s,
        month_edges=month_edges, halflife_days=args.halflife, shrink_k=CURVE_SHRINK_K,
        min_train=args.min_train,
    )  # fmt: skip
    curve_z = ev_model.walk_forward_curve(strength=z, **curve_args)
    curve_dev = ev_model.walk_forward_curve(strength=t["abs_dev"], **curve_args)
    # 成績だけで規則(銘柄×見る長さ×閾値×保有)を選ぶ版。これまでの統合を規則の単位へ細かくしたもの
    rule_id = (
        t["sym"] * 1000
        + (t["look"] == 3600).astype(int) * 100
        + (t["hold"] == 300).astype(int) * 10
        + np.searchsorted(np.array([8.0, 12.0, 16.0, 24.0, 32.0]), t["thr"])
    ).astype(int)
    _, rule_id = np.unique(rule_id, return_inverse=True)
    preds["基準3:規則ごとの過去の成績だけ"] = ev_model.walk_forward_cellmean(
        rule_id, net, t["signal_s"], close_s, month_edges, args.halflife, 50.0, 20.0
    )
    preds["提案4:銘柄別の強さ曲線(偏差÷変動)"] = curve_z
    preds["提案4b:銘柄別の強さ曲線(偏差)"] = curve_dev
    base_x = np.concatenate([perf, motion, z[:, None], curve_z[:, None]], 1)
    for label, ext in (
        ("提案5:曲線+GBDT 成績+値動き+外部要因", t["ext"]),
        ("提案5x:曲線+GBDT 成績+値動き(外部要因なし)", None),
        ("提案5p:曲線+GBDT 外部要因を7日ずらす", t["ext_placebo"]),
    ):
        x = base_x if ext is None else np.concatenate([base_x, ext], 1)
        x = np.nan_to_num(x, nan=-999.0, posinf=0.0, neginf=0.0)
        preds[label] = ev_model.walk_forward_gbdt(x, net, t["signal_s"], close_s, month_edges, **gb)
    if args.macro_db is not None:
        # 日単位の外部要因(原油・ドル・株・金利・VIXなど)。同じ日の取引は同じ値を持つ
        spec = importlib.util.spec_from_file_location(
            "day_macro", Path(__file__).with_name("xlag_day_macro_run.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        day_of_trade = t["signal_s"] // 86400
        uniq = np.unique(day_of_trade)
        for label, shift, mcs in (
            ("提案6:提案5x+日単位の外部要因", 0, 200),
            ("提案6s:提案5x+日単位の外部要因(木を粗く)", 0, 3000),
            ("提案6p:提案5x+日単位の外部要因を7日ずらす", 7, 200),
            ("提案6r1:提案5x+日単位の外部要因を日ごと入れ替え(乱数1)", -1, 200),
            ("提案6r2:提案5x+日単位の外部要因を日ごと入れ替え(乱数2)", -2, 200),
            ("提案6r3:提案5x+日単位の外部要因を日ごと入れ替え(乱数3)", -3, 200),
        ):
            m, _ = mod.macro_matrix(args.macro_db, uniq, shift=shift)
            if shift < 0:
                # 置換の対照: 日と値の対応だけを壊す(値の分布・時間の並びの情報は日の入れ替えで消える)
                m = m[np.random.default_rng(-shift).permutation(uniq.size)]
            xm = m[np.searchsorted(uniq, day_of_trade)]
            x = np.nan_to_num(np.concatenate([base_x, xm], 1), nan=-999.0, posinf=0.0, neginf=0.0)
            preds[label] = ev_model.walk_forward_gbdt(
                x, net, t["signal_s"], close_s, month_edges, min_child_samples=mcs, **gb
            )
    if args.zoo:
        # 線形・単純な木以外の手法の動物園。同じ特徴で、非線形・銘柄別・平均の合成を比べる
        from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
        from sklearn.neural_network import MLPRegressor

        onehot = np.eye(len(items))[t["sym"]]
        xz = np.nan_to_num(np.concatenate([base_x, onehot], 1), nan=0.0, posinf=0.0, neginf=0.0)
        xs = np.nan_to_num(base_x, nan=0.0, posinf=0.0, neginf=0.0)

        def et():
            return ExtraTreesRegressor(
                n_estimators=150, min_samples_leaf=100, max_features=0.5, random_state=0, n_jobs=2
            )

        def hgb():
            return HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                l2_regularization=10.0, random_state=0,
            )  # fmt: skip

        def mlp():
            return MLPRegressor(
                hidden_layer_sizes=(64, 32), alpha=1e-2, early_stopping=True, max_iter=60,
                random_state=0,
            )  # fmt: skip

        common = dict(
            signal_s=t["signal_s"], close_s=close_s, month_edges=month_edges,
            halflife_days=args.halflife, min_train=args.min_train,
        )  # fmt: skip
        zoo = {
            "動1:ExtraTrees(全銘柄)": ev_model.walk_forward_model(et, xz, net, **common),
            "動2:ヒストグラムGBDT(全銘柄)": ev_model.walk_forward_model(hgb, xz, net, **common),
            "動3:多層ニューラルネット(全銘柄)": ev_model.walk_forward_model(
                mlp, xz, net, scale_x=True, **common
            ),
            "動4:ExtraTrees(銘柄別)": ev_model.walk_forward_model(
                et, xs, net, symbol=t["sym"], **common
            ),
            "動5:ヒストグラムGBDT(銘柄別)": ev_model.walk_forward_model(
                hgb, xs, net, symbol=t["sym"], **common
            ),
        }
        # 動2の設定の感度: 木の大きさ・本数・最小葉を変えても、同じ向きの成績かを見る(固定の別設定。結果を見て選ばない)
        for tag, kw in (
            ("a:大きい木", dict(max_iter=300, max_leaf_nodes=31, min_samples_leaf=100)),
            ("b:小さい木", dict(max_iter=100, max_leaf_nodes=7, min_samples_leaf=400)),
            (
                "c:学習率2倍",
                dict(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, min_samples_leaf=200),
            ),
        ):

            def make(kw=kw):
                base = dict(
                    max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
                    l2_regularization=10.0, random_state=0,
                )  # fmt: skip
                base.update(kw)
                return HistGradientBoostingRegressor(**base)

            zoo[f"動2{tag}"] = ev_model.walk_forward_model(make, xz, net, **common)
        stack = np.stack(
            [
                zoo[k]
                for k in list(zoo)
                if k[:2] in ("動1", "動2", "動3", "動4", "動5") and len(k) <= 20 and k[2] == ":"
            ],
            1,
        )
        zoo["動6:動1〜5の平均"] = np.where(np.isfinite(stack).all(1), stack.mean(1), np.nan)
        preds.update(zoo)
    if args.zoo3:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        onehot = np.eye(len(items))[t["sym"]]
        xz = np.nan_to_num(np.concatenate([base_x, onehot], 1), nan=0.0, posinf=0.0, neginf=0.0)
        hp = dict(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=10.0, random_state=0,
        )  # fmt: skip

        # 2段: 勝つ確率 × 勝った時の平均 + 負ける確率 × 負けた時の平均(別々に学ぶ)
        class TwoStage:
            def fit(self, x, y, sample_weight=None):
                win = y > 0
                self.clf = HistGradientBoostingClassifier(**hp).fit(
                    x, win, sample_weight=sample_weight
                )
                sw = sample_weight
                self.pos = HistGradientBoostingRegressor(**hp).fit(
                    x[win], y[win], sample_weight=None if sw is None else sw[win]
                )
                self.neg = HistGradientBoostingRegressor(**hp).fit(
                    x[~win], y[~win], sample_weight=None if sw is None else sw[~win]
                )
                return self

            def predict(self, x):
                p = self.clf.predict_proba(x)[:, 1]
                return p * self.pos.predict(x) + (1 - p) * self.neg.predict(x)

        common3 = dict(
            signal_s=t["signal_s"], close_s=close_s, month_edges=month_edges,
            halflife_days=args.halflife, min_train=args.min_train,
        )  # fmt: skip
        preds["動7:2段(確率×値幅)"] = ev_model.walk_forward_model(TwoStage, xz, net, **common3)
        preds["動8:中央値の目的(絶対誤差)"] = ev_model.walk_forward_model(
            lambda: HistGradientBoostingRegressor(loss="absolute_error", **hp), xz, net, **common3
        )
        preds["動9:Huber風(目的の幅を20bpに制限)"] = ev_model.walk_forward_model(
            lambda: HistGradientBoostingRegressor(**hp), xz, net, y_clip=20.0, **common3
        )
    if args.zoo4:
        from sklearn.ensemble import HistGradientBoostingRegressor

        onehot = np.eye(len(items))[t["sym"]]
        xz = np.nan_to_num(np.concatenate([base_x, onehot], 1), nan=0.0, posinf=0.0, neginf=0.0)
        xs = np.nan_to_num(base_x, nan=0.0, posinf=0.0, neginf=0.0)
        hp = dict(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200,
            l2_regularization=10.0, random_state=0,
        )  # fmt: skip
        c4 = dict(
            signal_s=t["signal_s"], close_s=close_s, month_edges=month_edges,
            halflife_days=args.halflife, min_train=args.min_train,
        )  # fmt: skip
        # 事前に固定した4つ(結果を見て足さない): 分位0.4・0.6、銘柄別の中央値、大きい木の中央値
        for q in (0.4, 0.6):
            preds[f"動10:分位{q}"] = ev_model.walk_forward_model(
                lambda q=q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **hp),
                xz, net, **c4,
            )  # fmt: skip
        preds["動11:中央値(銘柄別)"] = ev_model.walk_forward_model(
            lambda: HistGradientBoostingRegressor(loss="absolute_error", **hp),
            xs, net, symbol=t["sym"], **c4,
        )  # fmt: skip
        big = dict(hp, max_iter=300, max_leaf_nodes=31, min_samples_leaf=100)
        preds["動12:中央値(大きい木)"] = ev_model.walk_forward_model(
            lambda: HistGradientBoostingRegressor(loss="absolute_error", **big), xz, net, **c4
        )
    window = None
    for value in preds.values():
        window = np.isfinite(value) if window is None else window & np.isfinite(value)
        window = np.isfinite(preds[name]) if window is None else window & np.isfinite(preds[name])
    start = int(t["signal_s"][window].min()) if window.any() else 0
    results["test_start_day"] = str(dt.date(1970, 1, 1) + dt.timedelta(days=start // 86400))
    pool = (t["signal_s"] >= start) & able

    span = np.arange(start // 86400, int(close_s[pool].max() // 86400) + 1)

    # 取った取引から、検証期間の全日(建てない日も0)の収益率(bp)を作る
    def series_of(take, lev: float) -> np.ndarray:
        days, daily = account(net[take], close_s[take], lev)
        series = np.zeros(span.size)
        np.add.at(series, days - span[0], daily)
        return series

    # 開始ゲート: 前の10日の研究の口座(止めずに建てた場合)の平均が負なら、その日は閉じる
    def open_days(research_series: np.ndarray) -> np.ndarray:
        flags = np.ones(span.size, dtype=bool)
        for i in range(GATE_DAYS, span.size):
            flags[i] = research_series[i - GATE_DAYS : i].mean() >= 0.0
        return flags

    # 梯子(版の単位): 決済した件数と成績が昇格の条件を満たすまで研究、満たせば実践。直近30件のPFが0.9未満なら研究へ戻す
    def ladder_live(take) -> np.ndarray:
        order = take[np.argsort(close_s[take], kind="stable")]
        history: list[float] = []
        live_ids = []
        status = False
        done = 0
        for i in take[np.argsort(t["signal_s"][take], kind="stable")]:
            # 合図の秒より前に決済した取引だけで判定する
            while done < order.size and close_s[order[done]] <= t["signal_s"][i]:
                history.append(float(net[order[done]]))
                done += 1
                h = np.array(history)
                if not status and h.size >= LADDER_TRADES:
                    gain, loss = h[h > 0].sum(), -h[h < 0].sum()
                    status = bool(h.mean() > 0 and (loss == 0 or gain / loss >= LADDER_PF))
                elif status and h.size >= 30:
                    gain, loss = h[-30:][h[-30:] > 0].sum(), -h[-30:][h[-30:] < 0].sum()
                    if loss > 0 and gain / loss < 0.9:
                        status, history = False, []
            if status:
                live_ids.append(i)
        return np.array(live_ids, dtype=np.int64)

    def run(label: str, pred, gate: bool = False, margin: float = MARGIN_BP) -> None:
        pred = np.where(pool, pred, np.nan)
        take = ev_model.take_first(pred, t["signal_s"], close_s, margin)
        row = {"per_trade_bp": float(net[take].mean()) if take.size else None}
        if gate:
            flags = open_days(series_of(take, 1.0))
            day_of = (t["signal_s"] // 86400 - span[0]).clip(0, span.size - 1)
            closed = ~flags[day_of]
            gated = np.where(closed, np.nan, pred)
            take_all = take
            take = ev_model.take_first(gated, t["signal_s"], close_s, margin)
            skipped = take_all[closed[take_all]]
            rng = np.random.default_rng(0)
            kept = ~closed[take_all]
            random_sums = []
            for _ in range(200):
                shut = np.zeros(span.size, dtype=bool)
                shut[rng.choice(span.size, int((~flags).sum()), replace=False)] = True
                random_sums.append(float(net[take_all][~shut[day_of[take_all]]].sum()))
            row["gate_vs_random"] = {
                "gate_sum_bp": float(net[take_all][kept].sum()),
                "random_mean_bp": float(np.mean(random_sums)),
                "random_p05_bp": float(np.percentile(random_sums, 5)),
                "random_p95_bp": float(np.percentile(random_sums, 95)),
            }
            row["gate"] = {
                "closed_days": int((~flags).sum()),
                "skipped_trades": int(skipped.size),
                "skipped_sum_bp": float(net[skipped].sum()) if skipped.size else 0.0,
            }
            row["per_trade_bp"] = float(net[take].mean()) if take.size else None
        for lev in (1.0, 2.0):
            row[f"lev{lev:g}"] = summarize(series_of(take, lev), take.size)
        daily1 = series_of(take, 1.0)
        # 過学習の検定(DSR・PBO)に使う日ごとの収益率(倍率1、bp)
        row["daily_lev1_bp"] = [round(float(v), 4) for v in daily1]
        row["days_win_lose_zero"] = [
            int((daily1 > 0).sum()),
            int((daily1 < 0).sum()),
            int((daily1 == 0).sum()),
        ]
        ok = np.isfinite(pred)
        if ok.sum() > 100:
            edges = np.quantile(pred[ok], np.linspace(0, 1, 11))
            which = np.clip(np.searchsorted(edges, pred[ok], side="right") - 1, 0, 9)
            row["calibration_deciles"] = [
                [float(pred[ok][which == k].mean()), float(net[ok][which == k].mean())]
                for k in range(10)
            ]
            row["calibration_slope"] = float(np.polyfit(pred[ok], net[ok], 1)[0])
        live = ladder_live(take) if take.size else take
        row["ladder"] = {
            "live_trades": int(live.size),
            "live_multiple_per_year_lev2": summarize(series_of(live, 2.0), live.size)[
                "multiple_per_year"
            ]
            if live.size
            else None,
        }
        by_symbol = {}
        for k, item in enumerate(items):
            m = t["sym"][take] == k
            if m.any():
                by_symbol[item["name"]] = {"n": int(m.sum()), "mean": float(net[take][m].mean())}
        row["by_symbol"] = by_symbol
        results["versions"][label] = row

    # 基準の根拠: 閾値ごとの1取引の費用後の値幅(全部の合図。排他なし)。固定の24bpが、費用と値幅の釣り合いで説明できるかを見る
    results["by_threshold"] = {}
    for thr in sorted(set(t["thr"].tolist())):
        m = pool & (t["thr"] == thr) & (t["look"] == 3600) & (t["hold"] == 300)
        results["by_threshold"][f"{thr:g}"] = {
            "n": int(m.sum()),
            "mean_net_bp": float(net[m].mean()) if m.any() else None,
            "win_rate": float((net[m] > 0).mean()) if m.any() else None,
        }
    rule = (t["look"] == 3600) & (t["hold"] == 300) & (t["thr"] == 24.0)
    run("基準1:偏差24bp以上の固定の規則", np.where(rule, 10.0, -10.0))
    run("基準1+日ゲート", np.where(rule, 10.0, -10.0), gate=True)
    # 条件規則(追試9・10): 検証期間より前の取引だけで閾値を決め(未来を見ない)、静かな時(変動が下位1/3)かつ大きな偏差(上位1/3)の合図だけ建てる
    before = t["signal_s"] < start
    if before.sum() > 300:
        vq = np.quantile(t["vol1h"][before & rule], 1 / 3)
        dq = np.quantile(t["abs_dev"][before & rule], 2 / 3)
        cond = rule & (t["vol1h"] <= vq) & (t["abs_dev"] >= dq)
        run("条件規則:静か×大偏差(閾値は検証前だけで決定)", np.where(cond, 10.0, -10.0))
        # 条件規則2(全条件スキャンで前半選択・後半確認): 静かな時かつ先行側の直近60秒が合図の向きに大きく動いている
        lm = t["lead_move60"] * way
        lq = np.quantile(lm[before & rule], 2 / 3)
        cond2 = rule & (t["vol1h"] <= vq) & (lm >= lq)
        run(
            "条件規則2:静か×先行の直近60秒が向きに大(閾値は検証前だけ)",
            np.where(cond2, 10.0, -10.0),
        )
        run("条件規則3:規則1または規則2", np.where(cond | cond2, 10.0, -10.0))
        # 保有時間ごとの条件規則2(追試12の曲線: 短い保有ほど取引が増える)
        for hold_s in sorted(set(t["hold"].tolist())):
            rule_h = (t["look"] == 3600) & (t["thr"] == 24.0) & (t["hold"] == hold_s)
            if (rule_h & before).sum() < 300:
                continue
            vq_h = np.quantile(t["vol1h"][before & rule_h], 1 / 3)
            lq_h = np.quantile(lm[before & rule_h], 2 / 3)
            cond_h = rule_h & (t["vol1h"] <= vq_h) & (lm >= lq_h)
            run(f"条件規則2(保有{int(hold_s)}秒)", np.where(cond_h, 10.0, -10.0))
    run("参考:全部建てる(偏差8bp以上、最初の合図)", np.full(net.size, 10.0))
    for name in preds:
        cal = ev_model.calibrated_margin(
            preds[name], net, t["signal_s"], close_s, month_edges, floor_bp=CAL_FLOOR_BP
        )
        run(name + "[較正した基準]", preds[name], margin=cal)
        run(name + "[較正した基準]+日ゲート", preds[name], gate=True, margin=cal)
        run(name, preds[name], margin=0.0 if name.startswith("提案3q") else MARGIN_BP)
        run(
            name + "+日ゲート",
            preds[name],
            gate=True,
            margin=0.0 if name.startswith("提案3q") else MARGIN_BP,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for label, row in results["versions"].items():
        m = row["lev2"]
        print(
            f"{label}: 取引{m['trades']} 1取引{row['per_trade_bp']} "
            f"倍率2の1年換算{m['multiple_per_year']:.2f}倍 シャープ{m['sharpe_daily']:.2f} "
            f"勝率(全日){m['win_rate_all_days']:.2f} DD{m['max_drawdown']:.2f}"
        )


if __name__ == "__main__":
    main()
