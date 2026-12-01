# {
#   "責務": {"command": "engine コマンド。run=取り込み→特徴→走査→相互作用→因果→書き出し(差分で常に走らせる)、validate=発見を予測・場面に渡して before→after を測る、catalog=登録した系列の一覧"},
#   "補足": ["使い方: python -m fx_trader engine run [--sample N] [--k K] [--fast] [--force] / engine validate / engine catalog"]
# }
import argparse
import json
import time
from pathlib import Path

import numpy as np


# {
#   "責務": {"add_arguments": "engine のサブコマンドと引数を登録する"}, "引数": {"parser": "engine用のArgumentParser"}
# }
def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="engine_cmd", required=True)
    run = sub.add_parser(
        "run", help="取り込み→特徴→走査→相互作用→因果→書き出し(新しい日だけ差分で更新)"
    )
    run.add_argument("--sample", type=int, default=1, help="系列を間引く間隔(動作確認用。1は全部)")
    run.add_argument("--k", type=int, default=40, help="目的変数ごとの2段目の候補数")
    run.add_argument("--max-targets", type=int, default=None, help="目的変数の上限")
    run.add_argument("--fast", action="store_true", help="重い手法を軽くする(動作確認用)")
    run.add_argument("--force", action="store_true", help="新しい日が無くても走査をやり直す")
    run.add_argument("--no-docs", action="store_true", help="設計書・提案書を書き換えない")
    run.add_argument(
        "--store", default=None, help="sqlite3の保存先(省略は data/engine/engine.sqlite3)"
    )
    val = sub.add_parser(
        "validate",
        help="上位の関連を予測の特徴・場面に渡し、未来を使わない逐次で before→after を測る",
    )
    val.add_argument("--store", default=None)
    val.add_argument("--out", default=None, help="結果のJSONの出力先")
    cat = sub.add_parser(
        "catalog", help="登録した系列を、名前・頻度・期間・確定の説明つきで表示する"
    )
    cat.add_argument("--store", default=None)


# {
#   "責務": {"run": "engine サブコマンドを実行する"}, "引数": {"args": "解析済みの引数"}, "戻り値": {"code": "終了コード"}
# }
def run(args) -> int:
    from threadpoolctl import threadpool_limits

    from fx_trader.engine import interact as I
    from fx_trader.engine import report, runner
    from fx_trader.engine import screen as S

    # 計算機は他の処理と共有で負荷が高い。BLAS・OpenMPのスレッドが奪い合うと数十倍遅くなるので、
    # sklearnなどを読み込んだ後で、全部のスレッド数を1に固定する(読み込み前だとOpenMPに効かない)
    threadpool_limits(limits=1)

    paths = runner.default_paths()
    store = Path(args.store) if args.store else None
    if args.engine_cmd == "catalog":
        eng = runner.Engine(paths, store)
        for name, grp, freq, kind, first, last, rows, usable, conf in eng.store.con.execute(
            "select name, grp, freq, kind, first_day, last_day, rows, usable, confirm from series_state order by grp, name"
        ):
            print(
                f"{name}\t{grp}\t{freq}\t{kind}\t{first}..{last}\t{rows}\t{'使用' if usable else '目録のみ'}\t{conf}"
            )
        return 0
    if args.engine_cmd == "validate":
        return _validate(paths, store, args.out)
    t0 = time.time()
    eng = runner.Engine(paths, store, sample=args.sample)
    changed = eng.refresh()
    prev_last = eng.store.state_get("screen_last_day")
    nfeat, ntar = eng.build_features(changed if eng.store.series_state() and prev_last else None)
    last = int(eng.calendar()[-2])
    new_days = last - int(prev_last) if prev_last else 10**9
    if not args.force and prev_last and new_days < 1 and not changed:
        eng.log("[run] 新しい日が無いので、走査は省略")
        return 0
    out = runner.run_screen(eng, args.k, args.fast, args.max_targets)
    s1, cands = out["s1"], S.pick_candidates(out["s1"], args.k)
    best_t = []
    for r in out["rows"]:
        if r["j"] not in best_t:
            best_t.append(r["j"])
    inter, n_int = I.interaction_scan(
        out["X"],
        out["Y"],
        cands,
        out["fnames"],
        out["tnames"],
        n_top=10 if args.fast else 20,
        max_targets=10 if args.fast else 40,
        order=best_t,
    )
    rules = I.tree_rules(
        out["X"],
        out["Y"],
        cands,
        out["fnames"],
        out["tnames"],
        max_targets=10 if args.fast else 40,
        order=best_t,
    )
    rng = np.random.default_rng(0)
    gbm_rows = []
    for j in best_t[: 2 if args.fast else 6]:
        feats = [int(f) for f in cands[j][:10]]
        if len(feats) >= 4:
            gbm_rows += I.gbm_interactions(
                out["X"], out["Y"], j, feats, out["fnames"], out["tnames"][j], rng
            )[:10]
    daily = {
        sp.name: eng.store.read_daily(sp.name) for sp in eng.specs if sp.name in I.CORE_RETURNS
    }
    edges, enames = I.causal_edges(daily)
    rows = [
        (
            r["target"],
            r["kind"],
            r["a"],
            r["b"],
            r["stat"],
            r["p"],
            r.get("q"),
            json.dumps(r["detail"], ensure_ascii=False),
        )
        for r in inter + rules + gbm_rows
    ]
    eng.store.replace_table("interactions", rows, 8)
    eng.store.replace_table(
        "causal_edges",
        [
            (
                e["src"],
                e["dst"],
                e["kind"],
                e["stat"],
                e["p"],
                json.dumps(e["detail"], ensure_ascii=False),
            )
            for e in edges
        ],
        6,
    )
    n_ser = eng.store.con.execute("select count(*) from series_state where usable=1").fetchone()[0]
    n_all = eng.store.con.execute("select count(*) from series_state").fetchone()[0]
    n_tests = out["n_pairs"] * 3 + len(out["rows"]) * 8 + n_int + len(rules) + len(gbm_rows)
    meta = {
        "登録した系列（目録）": n_all,
        "日の格子で使う系列": n_ser,
        "生成した特徴": len(out["fnames"]),
        "目的変数": len(out["tnames"]),
        "試した対（1段目、目的変数×特徴）": out["n_pairs"],
        "2段目の対（複数手法）": len(out["rows"]),
        "試した検定の延べ数（概算）": n_tests,
        "相互作用の検定": n_int,
        "最後の確定日（取引日の番号）": last,
    }
    eng.store.state_set("meta", json.dumps(meta, ensure_ascii=False))
    if not args.no_docs:
        root = Path(__file__).resolve().parents[3]
        top = report.write_findings(eng.store, root / "docs/features/engine-findings.md", meta)
        report.write_proposals(top, root / "docs/features/proposals.md")
    eng.store.log_run(
        time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t0)),
        time.strftime("%Y-%m-%dT%H:%M:%S"),
        meta,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


# {
#   "責務": {"_validate": "検証3件(向きの予測×3資産・場面のゲート・実現変動の予測)を実行し、JSONで保存・表示する"},
#   "引数": {"paths": "Paths", "store": "sqlite3のパス", "out": "JSON出力先"}, "戻り値": {"code": "0"}
# }
def _validate(paths, store, out) -> int:
    from fx_trader.engine import runner, validate

    eng = runner.Engine(paths, store)
    cal, fnames, X, tnames, Y = eng.load_matrices()
    res = {"direction": [], "gate": None, "rv": []}
    for asset, cost in (("crypto:BTC", 10.0), ("crypto:ETH", 10.0), ("fx:USD_JPY", 1.0)):
        res["direction"].append(validate.validate_direction(cal, X, fnames, Y, tnames, asset, cost))
    streams = [t[2:-4] for t in tnames if t.startswith("T:pnl:") and t.endswith(":pnl")]
    res["gate"] = validate.validate_gate(cal, X, fnames, Y, tnames, streams)
    for asset in ("fx:USD_JPY", "crypto:BTC"):
        res["rv"].append(validate.validate_rv(cal, X, fnames, Y, tnames, asset))
    text = json.dumps(res, ensure_ascii=False, indent=1, default=float)
    path = Path(out) if out else paths.data / "engine" / "validation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(text)
    return 0
