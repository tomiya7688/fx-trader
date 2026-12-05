# {
#   "責務": {"xrp_forward_run": "急落後の反発(XRP)の模型を一度だけ固定し、受け取った気配で前向きに記録する"},
#   "補足": [
#     "--freeze: 学習の行をnpzに固定し、境目の予測の値とSHA256をmanifestへ書きます(1回だけ)",
#     "引数なし: manifestを確かめて学び直し、開始日以後の合図を作り、約定を台帳へ足します",
#     "条件と合否は config/xrp_forward.toml に固定しています。発注はしません"
#   ]
# }
import argparse
import csv
import datetime as dt
import hashlib
import json
import sqlite3
import sys
import time
import tomllib
from contextlib import closing
from pathlib import Path

import numpy as np

from fx_trader.predict import capitulation_forward as cf
from fx_trader.predict import diagnose_command as command
from fx_trader.predict import diagnose_capitulation as cap
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.diagnose_stages import DiagnoseOptions
from fx_trader.storage import Store
from fx_trader.strategies.command import _load

MIN_MS = 60_000
DAY_MS = cf.DAY_MS
FOLDER = Path("data/xrp_forward")
MANIFEST = Path("results/forward/xrp_manifest.json")
FIELDS = (
    "ts_ms", "side", "score", "status", "entry_ms", "exit_ms", "entry", "exit",
    "quote_gross_bp", "bar_gross_bp", "holding_bp", "cost_bp", "net_bp",
    "entry_spread_bp", "exit_spread_bp",
)  # fmt: skip


# {
#   "責務": {"_day_ms": "日付の文字列をUTCの日の始まりのミリ秒にする"},
#   "引数": {"text": "YYYY-MM-DD"},
#   "戻り値": ["ミリ秒"]
# }
def _day_ms(text: str) -> int:
    day = dt.datetime.fromisoformat(text).replace(tzinfo=dt.timezone.utc)
    return int(day.timestamp() * 1000)


# {
#   "責務": {"_sha": "ファイルのSHA256を返す"},
#   "引数": {"path": "ファイル"},
#   "戻り値": ["16進の文字列"]
# }
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# {
#   "責務": "diagnoseが作ったframeを、予測の前で呼び出し元へ返すための例外",
#   "フィールド": {"frame": "作られた行"}
# }
class _Captured(Exception):
    def __init__(self, frame):
        super().__init__("frame")
        self.frame = frame


# {
#   "責務": {"training_frame": "diagnoseと同じ作り方で、境目より前の行を作り、予測の前で止める"},
#   "引数": {"store": "保存先", "config": "予測の設定", "rule": "固定した条件"},
#   "戻り値": ["frame(peersを含む)"],
#   "エラー": {"RuntimeError": "diagnoseがframeを渡さなかった"}
# }
def training_frame(store, config, rule):
    original, boundary = command.diagnose, command._boundary
    end = _day_ms(rule["train_end"])

    def capture(frame, **_kwargs):
        raise _Captured(frame)

    command.diagnose = capture
    command._boundary = lambda *args: min(end, boundary(*args))
    try:
        command.run_diagnose(
            store,
            config,
            source=rule["source"],
            symbol=rule["symbol"],
            horizon_min=rule["horizon_min"],
            now_ms=int(time.time() * 1000),
            stages=("decile",),
            from_year=int(rule["train_end"][:4]) - rule["train_years"],
            methods=(cap.METHOD_NAME,),
            options=DiagnoseOptions(),
        )
    except _Captured as found:
        return found.frame
    finally:
        command.diagnose, command._boundary = original, boundary
    raise RuntimeError("学習の行を作れませんでした")


# {
#   "責務": {"training_rows": "4銘柄の学習の行と、XRPの行の特徴を作る"},
#   "引数": {"frame": "training_frameの結果", "end_ms": "境目"},
#   "戻り値": ["学習の特徴、上がったかの印、XRPの学習の行の特徴"]
# }
def training_rows(frame, end_ms: int):
    members, lead = cap.pool_members(frame)
    parts, up, own = [], [], None
    for name in sorted(members):
        item = members[name]
        table = cap.capitulation_features(item.series, lead, item.ts_ms, item.traded_ms)
        keep = (item.avail_ms <= end_ms) & np.isfinite(table).all(axis=1) & np.isfinite(item.ret_bp)
        parts.append(table[keep])
        up.append(item.ret_bp[keep] > 0)
        if name == frame.symbol:
            own = table[keep]
    return np.vstack(parts), np.concatenate(up).astype(int), own


# {
#   "責務": {"freeze": "学習の行を固定し、合図の境目の値とともに書く"},
#   "引数": {"db": "保存先", "config_path": "予測の設定", "rule": "固定した条件", "setup_sha": "条件のSHA256"},
#   "戻り値": ["manifest"],
#   "副作用": ["data/xrp_forward/train.npz と results/forward/xrp_manifest.json を書きます"],
#   "エラー": {"FileExistsError": "すでに固定している"}
# }
def freeze(db: Path, config_path: Path, rule: dict, setup_sha: str) -> dict:
    if MANIFEST.exists():
        raise FileExistsError(f"固定済みです: {MANIFEST}。作り直すと前向きの記録は無効になります")
    end = _day_ms(rule["train_end"])
    with Store(db) as store:
        frame = training_frame(store, load_predict_config(config_path), rule)
        matrix, up, own = training_rows(frame, end)
    model = cap.capitulation_fit(matrix, up)
    score = model(own)
    low, high = cf.thresholds(score, rule["share"])
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FOLDER / "train.npz", matrix=matrix, up=up, probe=own[-500:])
    manifest = {
        "train_end": rule["train_end"],
        "rows": int(len(up)),
        "own_rows": int(len(own)),
        "step_min": int(frame.step_min),
        "low": low,
        "high": high,
        "signal_share_in_training": float((cf.sides(score, low, high) != 0).mean()),
        "probe_scores": [float(v) for v in score[-500:]],
        "npz_sha256": _sha(FOLDER / "train.npz"),
        "config_sha256": setup_sha,
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# {
#   "責務": {"frozen_model": "固定した学習の行から模型を学び直し、固定した時と同じ予測かを確かめる"},
#   "引数": {"manifest": "固定した値"},
#   "戻り値": ["予測の関数"],
#   "エラー": {"ValueError": "学習の行のSHA256か、確かめの行の予測が合わない"}
# }
def frozen_model(manifest: dict):
    path = FOLDER / "train.npz"
    if _sha(path) != manifest["npz_sha256"]:
        raise ValueError("学習の行のSHA256が固定した値と違います")
    with np.load(path) as saved:
        model = cap.capitulation_fit(saved["matrix"], saved["up"])
        probe = model(saved["probe"])
    gap = float(np.max(np.abs(probe - np.array(manifest["probe_scores"]))))
    if gap > 1e-9:
        raise ValueError(f"学び直した予測が固定した時と違います(最大の差 {gap:.2e})")
    return model


# {
#   "責務": {"score_since": "開始以後の5分の格子の行を予測する"},
#   "引数": {
#     "store": "保存先", "config": "予測の設定", "rule": "固定した条件", "model": "予測の関数",
#     "step_min": "判断の間隔", "start_ms": "開始", "now_ms": "現在"
#   },
#   "戻り値": ["判断の時刻、予測(特徴が作れない行は0)、足の終わり"]
# }
def score_since(store, config, rule, model, step_min, start_ms, now_ms):
    first = start_ms - 3 * DAY_MS
    series = {}
    for name in (rule["symbol"], cap.LEAD_SYMBOL):
        series[name] = _load(store, rule["source"], name, first, now_ms, now_ms, config)
        if not len(series[name].ts_ms):
            raise ValueError(f"価格がありません: {name}")
    own = series[rule["symbol"]]
    traded = command._traded_minutes(store, config, rule["source"], rule["symbol"], first, now_ms)
    step = step_min * MIN_MS
    # 足がそろう時刻まで。両方の銘柄の最後の足の終わりより後の判断はしない
    ready = min(int(s.ts_ms[-1]) for s in series.values()) + MIN_MS
    ts = np.arange(start_ms, ready // step * step + 1, step, dtype=np.int64)
    if not len(ts):
        return ts, np.zeros(0), ready
    table = cap.capitulation_features(own, series[cap.LEAD_SYMBOL], ts, traded)
    good = np.isfinite(table).all(axis=1)
    score = np.zeros(len(ts))
    if good.any():
        score[good] = model(table[good])
    return ts, score, ready


# {
#   "責務": {"_tops": "期間の気配を読む"},
#   "引数": {"db": "気配の保存先", "symbol": "銘柄", "start_ms": "開始", "end_ms": "終わり"},
#   "戻り値": ["(受信時刻、買値、売値)の配列の組"]
# }
def _tops(db: Path, symbol: str, start_ms: int, end_ms: int):
    with closing(sqlite3.connect(f"file:{db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        rows = link.execute(
            "SELECT recv_ms, bid, ask FROM tops WHERE symbol=? AND recv_ms>=? AND recv_ms<=? "
            "ORDER BY recv_ms",
            (symbol, start_ms, end_ms),
        ).fetchall()
    table = np.array(rows, dtype=float).reshape(-1, 3)
    return table[:, 0].astype(np.int64), table[:, 1], table[:, 2]


# {
#   "責務": {"_open_after": "時刻以後の最初の約定の1分足の始値を返す"},
#   "引数": {"link": "価格の保存先", "source": "取得元", "symbol": "銘柄", "at_ms": "時刻", "wait_ms": "待つ上限"},
#   "戻り値": ["始値。無ければNone"]
# }
def _open_after(link, source, symbol, at_ms, wait_ms):
    row = link.execute(
        "SELECT CAST(open AS REAL) FROM bars WHERE source=? AND symbol=? AND timeframe='1m' "
        "AND price_type='trade' AND start_ms>=? AND start_ms<? ORDER BY start_ms LIMIT 1",
        (source, symbol, at_ms, at_ms + wait_ms),
    ).fetchone()
    return None if row is None else row[0]


# {
#   "責務": {"ready_ms": "全部の銘柄の1分足がそろっている時刻を返す"},
#   "引数": {"link": "価格の保存先", "source": "取得元", "symbols": "銘柄の一覧"},
#   "戻り値": ["最も遅れた銘柄の最後の足の終わり"],
#   "エラー": {"ValueError": "足の無い銘柄がある"}
# }
def ready_ms(link, source, symbols) -> int:
    ends = []
    for name in symbols:
        (last,) = link.execute(
            "SELECT max(start_ms) FROM bars WHERE source=? AND symbol=? AND timeframe='1m' "
            "AND price_type='trade'",
            (source, name),
        ).fetchone()
        if last is None:
            raise ValueError(f"価格がありません: {name}")
        ends.append(int(last) + MIN_MS)
    return min(ends)


# {
#   "責務": {"trade_row": "合図1件を、気配の約定と1分足の次の始値で数えた行にする"},
#   "引数": {
#     "link": "価格の保存先", "quotes_db": "気配の保存先", "rule": "固定した条件",
#     "ts_ms": "判断の時刻", "side": "向き", "score": "予測", "latency_ms": "遅れ"
#   },
#   "戻り値": ["台帳の1行。statusは約定、記録停止、気配なし、足なしのどれか"],
#   "補足": ["記録停止の行にも1分足の損益を残し、約定した行と偏りがないかを比べられるようにします"]
# }
def trade_row(link, quotes_db, rule, ts_ms, side, score, latency_ms):
    hold = rule["horizon_min"] * MIN_MS
    row = dict.fromkeys(FIELDS, "") | {"ts_ms": ts_ms, "side": side, "score": f"{score:.6f}"}
    outage = rule["outage_ms"]
    tops = _tops(quotes_db, rule["quote_symbol"], ts_ms, ts_ms + hold + latency_ms + outage)
    fill = cf.quote_fill(
        tops, ts_ms, side, hold, latency_ms=latency_ms, max_wait_ms=rule["max_wait_ms"]
    )
    wait = rule["bar_wait_min"] * MIN_MS
    opens = [
        _open_after(link, rule["source"], rule["quote_symbol"], at, wait)
        for at in (ts_ms, ts_ms + hold)
    ]
    bar = None if None in opens else float(side * np.log(opens[1] / opens[0]) * 1e4)
    if fill is None:
        down = cf.recorder_down(tops[0], ts_ms, hold, latency_ms=latency_ms, outage_ms=outage)
        if bar is not None:
            row["bar_gross_bp"] = round(bar, 4)
        return row | {"status": "記録停止" if down else "気配なし"}
    if bar is None:
        return row | {"status": "足なし"}
    fee = cf.holding_fee_bp(fill["entry_ms"], fill["exit_ms"], rule["holding_bp_per_day"])
    cost = bar - fill["gross_bp"] + fee
    return row | {
        "status": "約定",
        "entry_ms": fill["entry_ms"],
        "exit_ms": fill["exit_ms"],
        "entry": fill["entry"],
        "exit": fill["exit"],
        "quote_gross_bp": round(fill["gross_bp"], 4),
        "bar_gross_bp": round(bar, 4),
        "holding_bp": fee,
        "cost_bp": round(cost, 4),
        "net_bp": round(fill["gross_bp"] - fee, 4),
        "entry_spread_bp": round(fill["entry_spread_bp"], 4),
        "exit_spread_bp": round(fill["exit_spread_bp"], 4),
    }


# {
#   "責務": {"read_ledger": "台帳を読む"},
#   "引数": {"path": "台帳"},
#   "戻り値": ["行の一覧(文字列の対応)"]
# }
def read_ledger(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# {
#   "責務": {"summarize": "台帳から、判定と円の合計を作る"},
#   "処理": [
#     "最初にmin_trades件かつmin_days日がそろった所までの約定で判定する(後の行では変えない)",
#     "記録停止を除いた欠けの割合がmax_missing_shareを超えたら無効",
#     "記録停止の割合がmax_outage_shareを超えても無効"
#   ],
#   "引数": {"rows": "台帳の行", "rule": "固定した条件"},
#   "戻り値": ["件数、欠け、判定、円の合計の対応"]
# }
def summarize(rows: list[dict], rule: dict) -> dict:
    filled = [r for r in rows if r["status"] == "約定"]
    ts = np.array([int(r["ts_ms"]) for r in filled], dtype=np.int64)
    cost = np.array([float(r["cost_bp"]) for r in filled])
    net = np.array([float(r["net_bp"]) for r in filled])
    day = ts // DAY_MS
    reached = None
    for n in range(rule["rule"]["min_trades"], len(filled) + 1):
        if len(np.unique(day[:n])) >= rule["rule"]["min_days"]:
            reached = n
            break
    judged = len(filled) if reached is None else reached
    # 判定の件数がそろうまでは全部の行、そろった後はその取引までの行で欠けを数える
    used = rows if reached is None else [r for r in rows if int(r["ts_ms"]) <= int(ts[reached - 1])]
    down = sum(r["status"] == "記録停止" for r in used)
    alive = len(used) - down
    missing = sum(r["status"] not in ("約定", "記録停止") for r in used) / alive if alive else 0.0
    outage = down / len(used) if used else 0.0
    found = cf.verdict(cost[:judged], day[:judged], rule["rule"])
    gate = rule["rule"]
    broken = missing > gate["max_missing_share"] or outage > gate["max_outage_share"]
    if found["state"] != "件数不足" and broken:
        found["state"] = "無効"
    yen = rule["notional_jpy"] / 1e4
    return {
        "signals_taken": len(rows),
        "filled": len(filled),
        "missing_share": missing,
        "outage_share": outage,
        "judged_trades": judged,
        "verdict": found,
        "mean_cost_bp": float(cost.mean()) if len(cost) else None,
        "mean_net_bp": float(net.mean()) if len(net) else None,
        "total_yen": float(net.sum() * yen),
    }


# {
#   "責務": {"ledger_diff": "台帳と作り直した合図の食い違いを数える"},
#   "処理": ["台帳は足すだけなので、食い違いは直さずに知らせます"],
#   "引数": {"have": "{台帳の時刻: 向き}", "done": "作り直した(時刻、向き)の一覧"},
#   "戻り値": ["向きが違う行、作り直しに無い行、末尾より前に後から現れた合図の数"]
# }
def ledger_diff(have: dict, done: list) -> dict:
    last = max(have, default=-1)
    made = {when for when, _ in done}
    return {
        "changed_sides": sum(1 for when, side in done if when in have and have[when] != side),
        "vanished_rows": len(set(have) - made),
        "late_rows": sum(1 for when in made if when < last and when not in have),
    }


# {
#   "責務": {"record": "開始以後の合図を作り、終わった取引を台帳へ足して、まとめを返す"},
#   "処理": [
#     "同時に1本で合図を選ぶ。出の時刻の後の気配と足がそろった合図だけを足す",
#     "台帳にある行は変えない。作り直した合図と違う行があれば件数を出す"
#   ],
#   "引数": {"args": "コマンドの引数", "rule": "固定した条件", "manifest": "固定した値"},
#   "戻り値": ["まとめ"],
#   "副作用": ["台帳のCSVへ行を足します"]
# }
def record(args, rule: dict, manifest: dict) -> dict:
    start, now = _day_ms(rule["start"]), int(time.time() * 1000)
    ledger = FOLDER / "ledger.csv"
    rows = read_ledger(ledger)
    if now <= start:
        return {"state": "開始前", "start": rule["start"]} | summarize(rows, rule)
    model = frozen_model(manifest)
    hold = rule["horizon_min"] * MIN_MS
    with Store(args.db) as store:
        config = load_predict_config(args.predict_config)
        ts, score, ready = score_since(store, config, rule, model, manifest["step_min"], start, now)
    names = (rule["symbol"], cap.LEAD_SYMBOL, rule["quote_symbol"])
    with closing(sqlite3.connect(f"file:{args.db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        ready = min(ready, ready_ms(link, rule["source"], names))
    side = cf.sides(score, manifest["low"], manifest["high"])
    at = np.flatnonzero(side != 0)
    at = at[cf.one_at_a_time(ts[at], hold)]
    have = {int(r["ts_ms"]): r for r in rows}
    # 出の時刻の後、比べる足の待ち時間までがそろった合図だけを数える
    done = [i for i in at if ts[i] + hold + rule["bar_wait_min"] * MIN_MS <= ready]
    found = ledger_diff(
        {when: int(r["side"]) for when, r in have.items()},
        [(int(ts[i]), int(side[i])) for i in done],
    )
    added = []
    with closing(sqlite3.connect(f"file:{args.db.resolve().as_posix()}?mode=ro", uri=True)) as link:
        last = max(have, default=-1)
        for i in done:
            if int(ts[i]) > last:
                added.append(
                    trade_row(
                        link, args.quotes, rule, int(ts[i]), int(side[i]), float(score[i]),
                        rule["latency_ms"],
                    )
                )  # fmt: skip
    if added:
        fresh = not ledger.exists()
        with ledger.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS)
            if fresh:
                writer.writeheader()
            writer.writerows(added)
    return (
        {
            "state": "記録中",
            "start": rule["start"],
            "bars_ready_ms": ready,
            "decisions": int(len(ts)),
            "added": len(added),
        }
        | found
        | summarize(read_ledger(ledger), rule)
    )


# {
#   "責務": {"main": "固定か記録を実行し、まとめを書く"},
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["結果のJSONを書きます"],
#   "エラー": {"SystemExit": "固定の前に記録しようとした"}
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="急落後の反発(XRP)の前向き記録")
    parser.add_argument("--db", type=Path, default=Path("data/fx_trader.sqlite3"))
    parser.add_argument("--quotes", type=Path, default=Path("data/leadlag.sqlite3"))
    parser.add_argument("--predict-config", type=Path, default=Path("config/predict.toml"))
    parser.add_argument("--config", type=Path, default=Path("config/xrp_forward.toml"))
    parser.add_argument("--out", type=Path, default=Path("results/forward/xrp_forward.json"))
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rule = tomllib.loads(args.config.read_text(encoding="utf-8"))
    setup_sha = hashlib.sha256(args.config.read_text(encoding="utf-8").encode()).hexdigest()
    if args.freeze:
        found = freeze(args.db, args.predict_config, rule, setup_sha)
        print(
            json.dumps({k: v for k, v in found.items() if k != "probe_scores"}, ensure_ascii=False)
        )
        return
    if not MANIFEST.exists() or not (FOLDER / "train.npz").exists():
        raise SystemExit("模型が固定されていません。--freeze を1回実行してください")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["config_sha256"] != setup_sha:
        raise SystemExit("条件のファイルが固定した時から変わっています")
    result = record(args, rule, manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    if any(result.get(k) for k in ("changed_sides", "vanished_rows", "late_rows")):
        raise SystemExit("台帳の行と作り直した合図が合いません")


if __name__ == "__main__":
    main()
