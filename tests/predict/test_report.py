import re
from dataclasses import replace

import pytest
from pipeline_data import END_MS, REAL_CONFIG
from test_portfolio import (
    DAY_MS,
    T0,
    at,
    moving_series,
    save_train_trial,
    save_version,
    signal_arrays,
    store_quotes,
)

from fx_trader.config import load_config
from fx_trader.predict.config import load_predict_config
from fx_trader.predict.metrics import bootstrap_interval
from fx_trader.predict.portfolio import run_portfolio
from fx_trader.predict.report import horizon_text, render_report, write_report
from fx_trader.storage import Store

MOVED = "(値が動いた行のみ)"
DAILY_INTERVAL = "日の平均損益の90%の区間(取引がない日を含む)"
CRITERIA = (
    "基準1: 区間の下限が0より上",
    "基準2: 勝ちの日の割合が必要な値以上",
    "基準3: 損益の合計が多数決より上",
)
PAIRS = "手法と方式の組の数"
PORTFOLIO = "採用した版を合わせた日ごとの成績"
CHOSEN = "合わせた版"
LATEST = "組み合わせの最新の試行"
RULES = "全体の基準(確かめる期間)"
JUDGE = "判定の口座の成績"
RESEARCH = "研究の口座の成績(判定には使いません)"
SHORT = "足りない値(判定の口座)"
CONTENT = "組み合わせの中身"
STAGES = "銘柄の段階と理由"


# {
#   "責務": {"trade_results": "取引の成績の合成の値を作る"},
#   "処理": ["指定の件数と合計で値を作る"],
#   "引数": {"count": "件数", "total": "損益率の合計"},
#   "戻り値": {"results": "取引の成績"}
# }
def trade_results(count, total):
    return {
        "count": count,
        "win_rate": 0.5,
        "profit_factor": 1.25,
        "mean_pnl_rate": total / count,
        "max_drawdown": 0.004,
        "total_pnl_rate": total,
        "trading_days": 21,
        "daily_interval": [-0.000111, 0.000999],
    }


# {
#   "責務": {"ok_record": "見分けやすい値を持つ、成功した試行の内容を作る"},
#   "処理": ["値を作り、指定の項目を置き換える"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"record": "試行の内容"}
# }
def ok_record(**changes):
    record = {
        "kind": "train",
        "status": "ok",
        "reason": None,
        "symbol": "USD_JPY",
        "horizon_min": 15,
        "source": "fxcm",
        "method": "logistic",
        "input": {"source": "gmo_fx", "symbol": "USD_JPY", "others": {}},
        "folds": 7,
        "folds_skipped": 2,
        "excluded_others": ["AUD_JPY"],
        "version": "USD_JPY_15m_x",
        "adopted": True,
        "results": {
            "rows": 4321,
            "labelled_rows": 4321,
            "direction_count": 987,
            "accuracy": 0.5432,
            "brier": 0.2468,
            "calibration": [
                {
                    "low": 0.55,
                    "high": 0.6,
                    "count": 654,
                    "mean_confidence": 0.5713,
                    "accuracy": 0.5617,
                }
            ],
            "range_coverage": 0.7891,
            "trades": trade_results(123, 0.012345),
            "baseline": {"direction_count": 3000, "accuracy": 0.4987}
            | trade_results(456, -0.023456),
            "difference": 0.035801,
            "no_change": {
                "signals": 200,
                "count": 30,
                "ratio": 0.15,
                "trades": 11,
                "total_pnl_rate": -0.000777,
                "mean_pnl_rate": -0.0000706,
                "unlabelled_signals": 17,
                "unlabelled_trades": 5,
                "unlabelled_total_pnl_rate": 0.000333,
            },
        },
        "excluded": {
            "prediction_times": 5000,
            "no_features": 640,
            "no_features_ratio": 0.128,
            "feature_rows": 4360,
            "invalid_labels": 39,
            "invalid_labels_ratio": 0.0089,
        },
        "source_difference": {"mean_abs_ratio": 0.000213, "overlap_minutes": 76543},
    }
    return record | changes


# {
#   "責務": {"daily_record": "日ごとの成績と採用の基準を持つ、成功した試行の内容を作る"},
#   "処理": ["日ごとの値を持つ成績を加えて、指定の項目を置き換える"],
#   "引数": {
#     "ratio": "勝ちの日の割合", "mean": "日の平均損益", "daily": "[日, 損益]の一覧",
#     "changes": "置き換える項目"
#   },
#   "戻り値": {"record": "試行の内容"}
# }
def daily_record(ratio=0.8125, mean=0.000456, daily=((1, 0.01),), **changes):
    performance = {
        "days": 1234,
        "win_day_ratio": ratio,
        "mean": mean,
        "interval": [-0.000222, 0.000888],
        "worst": -0.012,
        "longest_losing_streak": 3,
        "max_drawdown": 0.023,
        "traded_day_ratio": 0.9375,
        "total": 0.0321,
        "daily": [list(item) for item in daily],
    }
    criteria = {
        "interval_low_positive": False,
        "win_days": True,
        "beats_baseline": True,
        "adopted": False,
    }
    results = ok_record()["results"] | {"daily": performance, "criteria": criteria}
    base = {"decision": "direction_size", "adopted": True, "results": results}
    return ok_record(**(base | changes))


# 合わせた版の表の、評価の期間の列
CHOSEN_PERIOD = ("評価の最初の日", "評価の最後の日", "市場が開いた日の数")


# {
#   "責務": {"cells": "HTMLの指定の見出しの表の、行ごとの文字を取り出す"},
#   "処理": ["表を探して、行と欄に分ける"],
#   "引数": {"html": "レポート", "caption": "表の見出し"},
#   "戻り値": {"rows": "見出しの列名と欄の対応の一覧"}
# }
def cells(html, caption):
    pattern = rf"<table>\s*<caption>{re.escape(caption)}</caption>(.*?)</table>"
    body = re.search(pattern, html, re.DOTALL).group(1)
    names = re.findall(r'<th scope="col">(.*?)</th>', body)
    rows = []
    for row in re.findall(r"<tr>(.*?)</tr>", body, re.DOTALL):
        values = re.findall(r"<td>(.*?)</td>", row)
        if values:
            rows.append(dict(zip(names, values, strict=True)))
    return rows


# {
#   "責務": {"test_report": "成績の表の値と見出し、注意の文を確かめる"},
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_report():
    record = ok_record(id=1, logged_at="2026-11-27T00:00:00+00:00")
    html = render_report([record])
    assert html.startswith("<!doctype html>")
    assert 'lang="ja"' in html
    for heading in ("<h1>", "<h2>試行の回数</h2>", "<h2>学習の検証の成績</h2>"):
        assert heading in html
    [row] = cells(html, "学習の検証の成績")
    assert row["検証の行"] == "4,321"
    assert row["方向を出した件数"] == "987"
    assert row[f"正解率{MOVED}"] == "54.32%"
    assert row[f"多数決の正解率{MOVED}"] == "49.87%"
    assert row[f"Brier{MOVED}"] == "0.2468"
    assert not {"正解率", "多数決の正解率", "Brier"} & set(row)
    assert row["取引件数"] == "123"
    assert row["費用後の損益の合計"] == "+1.2345%"
    assert row["取引日あたりの平均損益の90%の区間"] == "-0.0111% から +0.0999%"
    assert row["多数決の取引件数"] == "456"
    assert row["多数決の費用後の損益の合計"] == "-2.3456%"
    assert row["多数決との差"] == "+3.5801%"
    assert row["何もしないとの差"] == "+1.2345%"
    assert row["値幅の範囲に入った割合"] == "78.91%"
    assert row["採用"] == "する"
    [band] = cells(html, "自信の区分ごとの的中率")
    assert (band[f"件数{MOVED}"], band[f"的中率{MOVED}"]) == ("654", "56.17%")
    assert band[f"自信の平均{MOVED}"] == "57.13%"
    assert not {"件数", "自信の平均", "的中率"} & set(band)
    # 取引のない日を含まないのは、取引があった日だけで求める古い列
    [note] = [item for item in re.findall(r"<li>(.*?)</li>", html) if "含みません" in item]
    assert "「取引日あたりの平均損益の90%の区間」" in note
    assert "取引のない日を含みません" in note
    assert "約定価格を中値とみなす" in html
    assert "利益になる保証はありません" in html


def test_report_trials():
    records = [
        ok_record(id=1, logged_at="2026-11-27T00:00:00+00:00"),
        {
            "id": 2,
            "logged_at": "2026-11-27T01:00:00+00:00",
            "kind": "train",
            "status": "failed",
            "reason": "ValueError: <script>alert(1)</script>",
            "symbol": "BTC<b>",
            "horizon_min": 60,
            "source": "gmo_crypto",
            "method": "boosting",
        },
        ok_record(
            id=3,
            logged_at="2026-11-27T02:00:00+00:00",
            kind="final_check",
            adopted=None,
            quote_coverage=0.9987,
            periods={"start_ms": 0, "end_ms": 86_400_001},
        ),
    ]
    html = render_report(records)
    assert "試行の回数: 3回" in html
    counts = cells(html, "銘柄と時間幅ごとの試行の回数")
    assert {(row["銘柄"], row["時間幅(分)"], row["回数"]) for row in counts} == {
        ("USD_JPY", "15", "2"),
        ("BTC&lt;b&gt;", "60", "1"),
    }
    listed = cells(html, "試行の一覧")
    assert [row["番号"] for row in listed] == ["1", "2", "3"]
    assert listed[1]["状態"] == "失敗"
    assert "<script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in listed[1]["理由"]
    # 失敗した試行は、成績の表に出さない
    assert [row["番号"] for row in cells(html, "学習の検証の成績")] == ["1"]
    [difference, _] = cells(html, "取得元の差")
    assert difference["学習の取得元"] == "fxcm"
    assert difference["入力の取得元"] == "gmo_fx"
    assert difference["終値の差の割合の平均"] == "0.0213%"
    assert difference["重なる分の数"] == "76,543"
    [final] = cells(html, "最終確認の結果")
    assert final["番号"] == "3"
    assert final["費用後の損益の合計"] == "+1.2345%"
    assert "両方の基準を上回る" not in final
    assert final["買値と売値がそろう割合"] == "99.87%"
    assert final["期間(日本時間)"] == "1970-01-01 09:00 から 1970-01-02 09:00"


def test_report_excluded():
    html = render_report([ok_record(id=1, logged_at="x")])
    [row] = cells(html, "欠けで除いた行")
    assert row["特徴が作れない数"] == "640"
    assert row["特徴が作れない割合"] == "12.80%"
    assert row["正解が無効な行の数"] == "39"
    assert row["正解が無効な割合"] == "0.89%"
    assert (row["分割の数"], row["飛ばした分割"]) == ("7", "2")
    assert row["足がなく除いた他の銘柄"] == "AUD_JPY"
    [signals] = cells(html, "実績が変化なしだった合図")
    assert signals["合図の数"] == "200"
    assert signals["変化なしの数"] == "30"
    assert signals["変化なしの割合"] == "15.00%"
    assert signals["変化なしの合図の取引件数"] == "11"
    assert signals["その費用後の損益の合計"] == "-0.0777%"
    assert signals["正解がない合図の数"] == "17"
    assert signals["正解がない合図の取引件数"] == "5"
    assert signals["正解がない合図の費用後の損益の合計"] == "+0.0333%"


def test_report_without_trials():
    html = render_report([])
    assert "試行の回数: 0回" in html
    assert "記録がありません" in html


# {
#   "責務": {"test_report_of_real_trials": "実際の学習の試行のレポートを確かめる"},
#   "処理": ["出力して値を比べる"],
#   "引数": {"trained": "学習の結果の写し", "tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_report_of_real_trials(trained, tmp_path):
    with Store(trained.db) as store:
        path = write_report(store, tmp_path / "reports", END_MS)
    # END_MSは日本時間の2026年3月12日9時
    assert path == tmp_path / "reports" / "predict-20260312.html"
    html = path.read_text(encoding="utf-8")
    # 試行は方式ごとに1件。最初の行が最初の方式
    rows = cells(html, "学習の検証の成績")
    assert len(rows) == len(trained.records)
    row = rows[0]
    results = trained.record["results"]
    daily, criteria = results["daily"], results["criteria"]
    assert row["方式"] == trained.record["decision"]
    assert row["市場が開いた日の数"] == f"{daily['days']:,}"
    assert row["勝ちの日の割合"] == f"{daily['win_day_ratio']:.2%}"
    assert row["日の平均損益"] == f"{daily['mean']:+.4%}"
    assert row["最悪の日"] == f"{daily['worst']:+.4%}"
    assert row["取引した日の割合"] == f"{daily['traded_day_ratio']:.2%}"
    assert [row[name] for name in CRITERIA] == [
        "合格" if criteria[key] else "不合格"
        for key in ("interval_low_positive", "win_days", "beats_baseline")
    ]
    [count] = cells(html, "銘柄と時間幅ごとの試行の回数")
    assert count[PAIRS] == str(len(trained.records))
    assert row["取引件数"] == f"{results['trades']['count']:,}"
    assert row["費用後の損益の合計"] == f"{results['trades']['total_pnl_rate']:+.4%}"
    assert row["多数決との差"] == f"{results['difference']:+.4%}"
    assert "-" not in (row[f"正解率{MOVED}"], row["取引日あたりの平均損益の90%の区間"])
    excluded = cells(html, "欠けで除いた行")[0]
    assert excluded["特徴が作れない数"] == f"{trained.record['excluded']['no_features']:,}"
    difference = cells(html, "取得元の差")[0]
    assert difference["重なる分の数"] == (
        f"{trained.record['source_difference']['overlap_minutes']:,}"
    )
    assert trained.record["version"] in html


def test_daily_columns_and_criteria():
    records = [
        daily_record(id=1, logged_at="x"),
        daily_record(id=2, logged_at="x", decision="agree<b>", method="mlp"),
        # 同じ組は、1つに数える
        daily_record(id=3, logged_at="x", kind="final_check", adopted=None),
        {
            "id": 4,
            "logged_at": "x",
            "kind": "train",
            "status": "failed",
            "reason": "ValueError: x",
            "symbol": "USD_JPY",
            "horizon_min": 15,
            "methods": ["extra_trees", "<i>"],
            "versions": ["v1", "<u>"],
        },
        {
            "id": 5,
            "logged_at": "x",
            "kind": "train",
            "status": "failed",
            "symbol": "USD_JPY",
            "horizon_min": 60,
            "methods": ["boosting"],
            "versions": [],
        },
    ]
    html = render_report(records)
    expected = {
        "市場が開いた日の数": "1,234",
        "勝ちの日の割合": "81.25%",
        "日の平均損益": "+0.0456%",
        DAILY_INTERVAL: "-0.0222% から +0.0888%",
        "最悪の日": "-1.2000%",
        "損失の日の最長の連続": "3",
        "取引した日の割合": "93.75%",
        **dict(zip(CRITERIA, ("不合格", "合格", "合格"), strict=True)),
    }
    trained = cells(html, "学習の検証の成績")
    [final] = cells(html, "最終確認の結果")
    for row in (trained[0], final):
        assert {name: row[name] for name in expected} == expected
        assert row["方式"] == "direction_size"
    assert trained[1]["方式"] == "agree&lt;b&gt;"
    counts = cells(html, "銘柄と時間幅ごとの試行の回数")
    assert {row["時間幅(分)"]: row[PAIRS] for row in counts} == {"15": "2", "60": "-"}
    listed = cells(html, "試行の一覧")
    assert listed[0]["方式"] == "direction_size"
    assert listed[3]["手法"] == "extra_trees, &lt;i&gt;"
    assert listed[3]["版"] == "v1, &lt;u&gt;"
    assert (listed[4]["手法"], listed[4]["版"], listed[4]["方式"]) == ("boosting", "-", "-")


def test_portfolio_sums_best_adopted_version_per_pair():
    # {
    #   "責務": {"version": "版の名前と銘柄を指定して、日ごとの成績を持つ試行を作る"},
    #   "処理": ["試行を作る"],
    #   "引数": {
    #     "name": "版", "symbol": "銘柄", "ratio": "勝ちの日の割合", "mean": "日の平均損益",
    #     "daily": "[日, 損益]の一覧", "changes": "置き換える項目"
    #   },
    #   "戻り値": {"record": "試行の内容"}
    # }
    def version(name, symbol, ratio, mean, daily, **changes):
        return daily_record(
            ratio, mean, daily, version=name, symbol=symbol, logged_at="x", **changes
        )

    other = ((1, 0.5), (9, 0.5))
    records = [
        # 平均が高くても、勝ちの日の割合が低い版は選ばない
        version("usd_low", "USD_JPY", 0.5, 0.009, other),
        version("usd_best", "USD_JPY", 0.75, 0.001, ((1, 0.01), (2, -0.02), (3, 0.005))),
        version("usd_rejected", "USD_JPY", 1.0, 0.009, other, adopted=False),
        version("usd_checked", "USD_JPY", 1.0, 0.009, other, kind="final_check"),
        # 勝ちの日の割合が同じ場合は、日の平均が高い版
        version("eur_best", "EUR<b>", 0.5, 0.002, ((2, -0.01), (3, 0.01), (4, 0.0), (5, 0.002))),
        version("eur_low", "EUR<b>", 0.5, 0.001, other),
    ]
    html = render_report(records)
    chosen = cells(html, CHOSEN)
    assert {(row["銘柄"], row["版"]) for row in chosen} == {
        ("USD_JPY", "usd_best"),
        ("EUR&lt;b&gt;", "eur_best"),
    }
    [row] = cells(html, PORTFOLIO)
    # 日ごとの合計は、1日目から順に +1%、-3%、+1.5%、0、+0.2%
    low, high = bootstrap_interval([0.01, -0.03, 0.015, 0.0, 0.002])
    assert row == {
        "版の数": "2",
        "市場が開いた日の数": "5",
        "勝ちの日の割合": "60.00%",
        "日の平均損益": "-0.0600%",
        DAILY_INTERVAL: f"{low:+.4%} から {high:+.4%}",
        "最悪の日": "-3.0000%",
        "損失の日の最長の連続": "1",
        "日の損益の累計の最大の下落": "+3.0000%",
        "費用後の損益の合計": "-0.3000%",
    }
    assert "採用した版がありません" not in html
    # 版ごとの評価の期間。取引日の番号0は、日本時間の1970年1月1日
    periods = {row["版"]: tuple(row[name] for name in CHOSEN_PERIOD) for row in chosen}
    assert periods == {
        "usd_best": ("1970-01-02", "1970-01-04", "1,234"),
        "eur_best": ("1970-01-03", "1970-01-06", "1,234"),
    }
    for sentence in (
        "取引1回の金額に対する割合の和であり、資金に対する収益率ではありません",
        "同じ銘柄の違う時間幅も足します",
        "評価の期間が違う版は、重ならない日を0として足します",
    ):
        assert sentence in html


def test_portfolio_separates_horizons_and_prefers_later_version():
    records = [
        daily_record(version="old", logged_at="x"),
        daily_record(version="new", logged_at="x"),
        daily_record(version="hour", horizon_min=60, logged_at="x"),
    ]
    html = render_report(records)
    assert {row["版"] for row in cells(html, CHOSEN)} == {"new", "hour"}
    [row] = cells(html, PORTFOLIO)
    assert (row["版の数"], row["費用後の損益の合計"]) == ("2", "+2.0000%")


def test_portfolio_without_adopted_versions():
    records = [
        daily_record(adopted=False, logged_at="x"),
        daily_record(kind="final_check", logged_at="x"),
        # 日ごとの損益がない古い記録は、採用の印があっても合わせられない
        ok_record(logged_at="x"),
    ]
    for html in (render_report(records), render_report([])):
        assert "採用した版がありません" in html
        assert f"<caption>{PORTFOLIO}</caption>" not in html
        assert f"<caption>{CHOSEN}</caption>" not in html


def test_old_records_render():
    records = [
        ok_record(id=1, logged_at="x"),
        ok_record(id=2, logged_at="x", kind="final_check", adopted=None, beats_baseline=True),
    ]
    html = render_report(records)
    [trained] = cells(html, "学習の検証の成績")
    [final] = cells(html, "最終確認の結果")
    names = (
        "方式",
        "市場が開いた日の数",
        "勝ちの日の割合",
        "日の平均損益",
        DAILY_INTERVAL,
        "最悪の日",
        "損失の日の最長の連続",
        "取引した日の割合",
        *CRITERIA,
    )
    for row in (trained, final):
        assert {row[name] for name in names} == {"-"}
        assert row["手法"] == "logistic"
        assert row["費用後の損益の合計"] == "+1.2345%"
    [count] = cells(html, "銘柄と時間幅ごとの試行の回数")
    assert (count["回数"], count[PAIRS]) == ("2", "-")
    assert "採用した版がありません" in html


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"kind": "train", "status": "ok"},
        {"kind": "other"},
        {"kind": "portfolio"},
        {"kind": "portfolio", "status": "ok"},
    ],
)
def test_report_accepts_partial_records(record):
    assert "試行の回数: 1回" in render_report([record])


# {
#   "責務": {"test_report_costs": "費用と仮定の表の状態の表示を確かめる"},
#   "処理": ["記録の値を変えて、表の欄を調べる"],
#   "引数": {
#     "changes": "置き換える項目",
#     "venue": "期待する取引先の費用の表示",
#     "table": "期待する仮定の表の表示"
#   },
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "venue", "table"),
    [
        (
            {"venue_cost_missing_hours": [], "spread_table_includes_holdout": False},
            "反映",
            "境目より前の気配だけ",
        ),
        (
            {"venue_cost_missing_hours": [0, 23], "spread_table_includes_holdout": True},
            "取引先の費用を反映していない(日本時間の時: 0, 23)",
            "最終確認の期間の気配を含み得る",
        ),
        # 取引先が同じ場合と、仮定の表を使わない場合
        ({"venue_cost_missing_hours": None, "spread_table_includes_holdout": None}, "-", "-"),
        ({}, "-", "-"),
    ],
)
def test_report_costs(changes, venue, table):
    html = render_report([ok_record(id=1, logged_at="x", **changes)])
    [row] = cells(html, "学習の検証の成績")
    assert row["取引先の費用"] == venue
    assert row["仮定のスプレッドの表"] == table


# {
#   "責務": {"account_summary": "口座の模擬の成績の合成の値を、記録する試行の形で作る"},
#   "処理": ["値を作り、指定の項目を置き換える"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"summary": "成績"}
# }
def account_summary(**changes):
    summary = {
        "days": 20,
        "win_day_ratio": 0.55,
        "mean": 123.4,
        "interval": [-10.5, 250.0],
        "worst": -1200.0,
        "longest_losing_streak": 3,
        "max_drawdown": 2500.0,
        "traded_day_ratio": 0.9,
        "total": 2468.0,
        "daily": [[1, 2468.0]],
        "mean_loss_day": -400.0,
        "mean_win_day": 560.0,
        "trades": 50,
        "e": 49.4,
        "s": 300.0,
        "trades_per_day": 2.5,
        "needed_trades_per_day": 26.02,
        "placed_limits": 8,
        "filled_limits": 6,
        "limit_fill_ratio": 0.75,
        "sized_by": {"risk": 3, "limits": 9, "detail": {"risk": 3, "symbol": 9}},
        "skipped": {},
        "unlotted": 0,
        "contribution": {"v1": {"trades": 30, "pnl_yen": 1500.0}},
    }
    return summary | changes


# {
#   "責務": {"candidate_row": "組み合わせの試行の、候補の版の行の合成の値を作る"},
#   "処理": ["条件を満たして選ばれなかった行を作り、指定の項目を置き換える"],
#   "引数": {"version": "版", "changes": "置き換える項目"},
#   "戻り値": {"row": "行"}
# }
def candidate_row(version, **changes):
    row = {
        "version": version,
        "symbol": "USD_JPY",
        "source": "fxcm",
        "horizon_min": 15,
        "method": "logistic",
        "decision": "direction",
        "venue": "gmo_fx",
        "venue_symbol": "USD_JPY",
        "status": "ok",
        "select_trades": 40,
        "mean_trade_yen": 12.34,
        "std_trade_yen": 56.78,
        "daily_mean": 100.0,
        "positive": True,
        "total_yen": 493.6,
        "vote_trades": 40,
        "vote_total_yen": 100.0,
        "beats_baseline": True,
        "risk_share": 0.01,
        "eligible": True,
        "chosen": False,
    }
    return row | changes


# {
#   "責務": {"portfolio_record": "組み合わせの試行の合成の値を作る"},
#   "処理": ["確かめる期間が不合格の値を作り、指定の項目を置き換える"],
#   "引数": {"changes": "置き換える項目"},
#   "戻り値": {"record": "試行の内容"}
# }
def portfolio_record(**changes):
    criteria = {
        "win_days": False,
        "interval_low_positive": False,
        "worst_within_limit": True,
        "adopted": False,
    }
    chosen = {
        "version": "v1",
        "symbol": "USD_JPY",
        "source": "fxcm",
        "horizon_min": 15,
        "method": "logistic",
        "decision": "direction",
        "venue": "gmo_fx",
        "venue_symbol": "USD_JPY",
        "entry": "limit",
        "take_profit_atr": 1.5,
        "excluded_hours": [3, 22],
        "risk_share": 0.0125,
        "r_count": 30,
        "r_mean": 0.1,
        "r_var": 0.5,
    }
    confirm = account_summary(
        days=10, mean=-50.0, e=-4.0, needed_trades_per_day=None, contribution={}
    )
    record = {
        "id": 9,
        "logged_at": "2026-11-28T00:00:00+00:00",
        "kind": "portfolio",
        "status": "ok",
        "reason": None,
        "sources": ["fxcm", "gmo_crypto"],
        "config": {"budget_yen": 100000, "daily_loss_share": 0.1, "research_budget_yen": 1000000},
        "periods": {"start_ms": 0, "split_ms": 86_400_000, "end_ms": 172_800_000},
        "chosen": [chosen],
        "select": account_summary(win_day_ratio=0.75),
        "confirm": confirm | {"criteria": criteria},
        "research": {
            "select": account_summary(mean=3702.0, worst=-36000.0),
            "confirm": account_summary(mean=-1500.0, worst=-45000.0),
        },
        "tried_conditions": 1234,
        "adopted": False,
        "candidates": [candidate_row("v1", chosen=True)],
    }
    return record | changes


# {
#   "責務": {"by_item": "項目の列を持つ表を、項目ごとの行の対応にする"},
#   "処理": ["表を読み、項目の名前をキーにする"],
#   "引数": {"html": "レポート", "caption": "表の見出し"},
#   "戻り値": {"rows": "項目と行の対応"}
# }
def by_item(html, caption):
    return {row["項目"]: row for row in cells(html, caption)}


# {
#   "責務": {
#     "test_portfolio_section": "全体の判定の、基準、2つの口座、足りない値、中身の表を確かめる"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_section():
    old = portfolio_record(id=1, tried_conditions=7)
    html = render_report([old, portfolio_record()])
    assert "<h2>全体の判定</h2>" in html
    # 最新の試行だけを使う
    [latest] = cells(html, LATEST)
    assert latest["番号"] == "9"
    assert latest["取得元"] == "fxcm, gmo_crypto"
    assert latest["選んだ版の数"] == "1"
    assert latest["試した条件の数"] == "1,234"
    assert latest["調べた版の数(除いた版を含む)"] == "1"
    assert "判定: 不合格" in html
    assert "実践に進みません" in html
    rules = {row["基準"]: row for row in cells(html, RULES)}
    assert rules["勝ちの日の割合"] == {
        "基準": "勝ちの日の割合",
        "必要な値": "80%以上",
        "確かめる期間の値": "55.00%",
        "結果": "不合格",
    }
    interval = rules["1日の平均損益の90%の区間の下限"]
    assert interval["必要な値"] == "0円より大きい"
    assert (interval["確かめる期間の値"], interval["結果"]) == ("-10.5円", "不合格")
    worst = rules["最悪の日"]
    assert worst["必要な値"] == "損失が10,000円以内"
    assert (worst["確かめる期間の値"], worst["結果"]) == ("-1,200.0円", "合格")

    judge = by_item(html, JUDGE)
    expected = {
        "予算": ("100,000円", "100,000円"),
        "期間(日本時間)": (
            "1970-01-01 09:00 から 1970-01-02 09:00",
            "1970-01-02 09:00 から 1970-01-03 09:00",
        ),
        "市場が開いた日の数": ("20", "10"),
        "勝ちの日の割合": ("75.00%", "55.00%"),
        "1日の平均損益": ("+123.4円", "-50.0円"),
        "1日の平均損益の90%の区間": ("-10.5円 から +250.0円",) * 2,
        "最悪の日": ("-1,200.0円",) * 2,
        "負けた日の平均": ("-400.0円",) * 2,
        "勝った日の平均": ("+560.0円",) * 2,
        "損失の日の最長の連続": ("3",) * 2,
        "最大の下落": ("2,500.0円",) * 2,
        "損益の合計": ("+2,468.0円",) * 2,
        "取引数": ("50",) * 2,
        "1日の平均の取引数": ("2.50件",) * 2,
        "指値の約定の割合": ("75.00%(約定6 / 置いた数8)",) * 2,
        "損失の見込みで取引額が決まった割合": ("25.00%(3件)",) * 2,
        "上限で取引額が決まった割合": ("75.00%(9件)",) * 2,
    }
    assert {name: (row["選ぶ期間"], row["確かめる期間"]) for name, row in judge.items()} == expected
    research = by_item(html, RESEARCH)
    assert research["予算"]["選ぶ期間"] == "1,000,000円"
    assert research["1日の平均損益"]["選ぶ期間"] == "+3,702.0円"
    assert research["最悪の日"]["確かめる期間"] == "-45,000.0円"
    assert set(research) == set(judge)

    short = by_item(html, SHORT)
    values = {name: (row["選ぶ期間"], row["確かめる期間"]) for name, row in short.items()}
    assert values == {
        "勝ちの日の割合": ("75.00%", "55.00%"),
        "80%までの不足": ("5.00ポイント", "25.00ポイント"),
        "取引ごとの平均 e": ("+49.4円", "-4.0円"),
        "取引ごとのぶれ s": ("300.0円", "300.0円"),
        "1日の取引数 N": ("2.50件", "2.50件"),
        "80%に必要な N の目安": ("26.02件", "取引数を増やしても届きません"),
        "1日に足りない取引数の目安": ("23.52件", "-"),
    }
    assert "選ぶ期間: 1日の取引数は 2.50件で、目安の 26.02件に 23.52件足りません" in html
    assert "確かめる期間: 取引ごとの平均が0以下のため、取引数を増やしても80%に届きません" in html

    [content] = cells(html, CONTENT)
    assert content == {
        "版": "v1",
        "銘柄": "USD_JPY",
        "時間幅(分)": "15",
        "取得元": "fxcm",
        "取引先": "gmo_fx",
        "取引先の銘柄": "USD_JPY",
        "手法": "logistic",
        "方式": "direction",
        "約定の方式": "指値",
        "利益確定の幅": "ATRの1.5倍",
        "除いた時間帯(日本時間の時)": "3, 22",
        "1回の損失の見込みの割合": "1.25%",
        "取引数(選ぶ期間)": "30",
        "損益への寄与(選ぶ期間)": "+1,500.0円",
        # 寄与の記録があって版がない期間は、取引がない
        "取引数(確かめる期間)": "0",
        "損益への寄与(確かめる期間)": "+0.0円",
    }
    # 組み合わせの試行は、学習の成績の表に入れない
    assert "学習の検証の成績: 記録がありません" in html
    assert [row["種類"] for row in cells(html, "試行の一覧")] == ["組み合わせ"] * 2


# {
#   "責務": {
#     "test_portfolio_verdict_and_reached_target": "合格の判定と、目標に届いた場合の表示を確かめる"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_verdict_and_reached_target():
    reached = account_summary(win_day_ratio=0.8)
    criteria = dict.fromkeys(
        ("win_days", "interval_low_positive", "worst_within_limit", "adopted"), True
    )
    chosen = portfolio_record()["chosen"][0] | {
        "version": "<v>",
        "entry": "market",
        "take_profit_atr": 0,
        "excluded_hours": [],
    }
    record = portfolio_record(
        chosen=[chosen], select=reached, confirm=reached | {"criteria": criteria}, adopted=True
    )
    html = render_report([record])
    assert "判定: 合格" in html
    assert "最終確認と仮想口座の条件を通るまで、実践に進みません" in html
    assert f"<caption>{SHORT}</caption>" not in html
    assert "勝ちの日の割合は、両方の期間で80%以上です" in html
    [content] = cells(html, CONTENT)
    assert content["版"] == "&lt;v&gt;"
    assert content["約定の方式"] == "成行"
    assert content["利益確定の幅"] == "なし"
    assert content["除いた時間帯(日本時間の時)"] == "なし"


# {
#   "責務": {
#     "test_portfolio_shortfall_sentences": "足りない値がない場合などの文を確かめる"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {"changes": "成績の置き換える項目", "sentence": "期待する文"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    ("changes", "sentence"),
    [
        (
            {"trades": 0, "e": None, "s": None, "needed_trades_per_day": None},
            "取引がないため、足りない値を計算できません",
        ),
        (
            {"trades": 1, "s": None, "needed_trades_per_day": None},
            "取引が少ないため、ぶれと必要な取引数を計算できません",
        ),
        (
            {"needed_trades_per_day": 2.0},
            "1日の取引数は目安の 2.00件に届いていますが、勝ちの日の割合は届いていません",
        ),
    ],
)
def test_portfolio_shortfall_sentences(changes, sentence):
    summary = account_summary(**changes)
    html = render_report([portfolio_record(select=summary, confirm=summary)])
    assert f"確かめる期間: {sentence}" in html


# {
#   "責務": {"test_portfolio_without_chosen_versions": "選んだ版がない場合の表示を確かめる"},
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_without_chosen_versions():
    html = render_report([portfolio_record(chosen=[], candidates=[])])
    assert "選んだ版がありません" in html
    assert f"<caption>{CONTENT}</caption>" not in html
    assert cells(html, LATEST)[0]["選んだ版の数"] == "0"


# {
#   "責務": {
#     "test_portfolio_without_trials": "組み合わせの試行がない場合と、失敗した場合の表示を確かめる"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_without_trials():
    for html in (render_report([]), render_report([ok_record(id=1, logged_at="x")])):
        assert "<h2>全体の判定</h2>" in html
        assert "組み合わせの試行がありません" in html
        assert f"<caption>{JUDGE}</caption>" not in html
    # 最新の試行が失敗した場合は、前の成功した試行の成績を出さない
    failed = {
        "id": 10,
        "logged_at": "x",
        "kind": "portfolio",
        "status": "failed",
        "reason": "ValueError: <b>候補の版がありません",
        "sources": ["gmo_fx"],
        "candidates": [],
    }
    html = render_report([portfolio_record(), failed])
    assert "判定: できません" in html
    assert "ValueError: &lt;b&gt;候補の版がありません" in html
    assert cells(html, LATEST)[0]["状態"] == "失敗"
    for caption in (JUDGE, RESEARCH, RULES, SHORT, CONTENT):
        assert f"<caption>{caption}</caption>" not in html


# {
#   "責務": {"test_symbol_stage_table": "銘柄の段階、理由、代表の版を確かめる"},
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbol_stage_table():
    # {
    #   "責務": {"trained": "銘柄を指定して、学習の試行を作る"},
    #   "処理": ["成功した学習の試行の銘柄を置き換える"],
    #   "引数": {"symbol": "銘柄", "changes": "置き換える項目"},
    #   "戻り値": {"record": "試行の内容"}
    # }
    def trained(symbol, **changes):
        return ok_record(symbol=symbol, logged_at="x", **changes)

    # {
    #   "責務": {"failing": "条件を満たさない候補の行を作る"},
    #   "処理": ["条件を満たさない印を付ける"],
    #   "引数": {"version": "版", "changes": "置き換える項目"},
    #   "戻り値": {"row": "行"}
    # }
    def failing(version, **changes):
        return candidate_row(version, eligible=False, **changes)

    failed = {
        "kind": "train",
        "status": "failed",
        "reason": "NotEnoughHistory: <短い>",
        "symbol": "NEW",
        "horizon_min": 15,
        "source": "gmo_crypto",
        "logged_at": "x",
    }
    rows = [
        failing("m", symbol="MEAN", positive=False, select_trades=0, mean_trade_yen=None),
        failing("t", symbol="VOTE", beats_baseline=False),
        failing("b", symbol="BOTH", positive=False, beats_baseline=False, mean_trade_yen=-3.0),
        failing("z", symbol="ZERO", risk_share=0.0),
        candidate_row("n", symbol="NOGAIN"),
        failing("u0", positive=False),
        candidate_row("u1", chosen=True, select_trades=1234, mean_trade_yen=5.55),
        candidate_row("u2"),
        # 条件に最も近い版を代表にする
        failing("h0", horizon_min=60, positive=False, beats_baseline=False, mean_trade_yen=99.0),
        failing("h1", horizon_min=60, beats_baseline=False, mean_trade_yen=1.0),
        failing("h2", horizon_min=60, positive=False, mean_trade_yen=-1.0),
        {
            "version": "x",
            "symbol": "BROKEN",
            "source": "fxcm",
            "horizon_min": 15,
            "status": "rejected",
            "reason": "FileNotFoundError: <合図>",
        },
    ]
    symbols = ("MEAN", "VOTE", "BOTH", "ZERO", "NOGAIN", "USD_JPY", "BROKEN", "LATER")
    records = [
        *(trained(symbol) for symbol in symbols),
        # 同じ組の学習は、1行にまとめる
        trained("USD_JPY", method="mlp"),
        trained("USD_JPY", horizon_min=60),
        failed,
        portfolio_record(candidates=rows, adopted=True),
    ]
    html = render_report(records)
    assert "<h2>銘柄の段階と理由</h2>" in html
    shown_rows = cells(html, STAGES)
    table = {(row["銘柄"], row["時間幅(分)"]): row for row in shown_rows}
    assert len(shown_rows) == len(table) == 10
    # 取引の段階の行を先に並べる
    assert shown_rows[0]["銘柄"] == "USD_JPY"
    shown = {
        key: (row["段階"], row["版"], row["版の取引数(選ぶ期間)"], row["1件の平均損益(選ぶ期間)"])
        for key, row in table.items()
    }
    assert shown == {
        ("MEAN", "15"): ("研究", "m", "0", "-"),
        ("VOTE", "15"): ("研究", "t", "40", "+12.3円"),
        ("BOTH", "15"): ("研究", "b", "40", "-3.0円"),
        ("ZERO", "15"): ("研究", "z", "40", "+12.3円"),
        ("NOGAIN", "15"): ("研究", "n", "40", "+12.3円"),
        ("USD_JPY", "15"): ("取引", "u1", "1,234", "+5.5円"),
        ("USD_JPY", "60"): ("研究", "h1", "40", "+1.0円"),
        ("BROKEN", "15"): ("研究", "x", "-", "-"),
        ("LATER", "15"): ("研究", "-", "-", "-"),
        ("NEW", "15"): ("記録", "-", "-", "-"),
    }
    reasons = {key: row["理由"] for key, row in table.items()}
    assert reasons[("MEAN", "15")] == "選ぶ期間の平均損益がプラスでない"
    assert reasons[("VOTE", "15")] == "多数決を上回らない"
    assert reasons[("BOTH", "15")] == "選ぶ期間の平均損益がプラスでない、多数決を上回らない"
    assert reasons[("ZERO", "15")].startswith("取引額が0")
    assert reasons[("NOGAIN", "15")] == "組み合わせで目的を良くしない"
    assert reasons[("USD_JPY", "15")] == (
        "組み合わせに選ばれました。確かめる期間の基準は合格です。"
        "最終確認と仮想口座の条件が残っています"
    )
    assert reasons[("BROKEN", "15")] == "候補にできない: FileNotFoundError: &lt;合図&gt;"
    assert reasons[("LATER", "15")] == "最新の組み合わせの試行の対象にありません"
    assert (
        reasons[("NEW", "15")] == "学習に成功した試行がありません: NotEnoughHistory: &lt;短い&gt;"
    )
    usd = table[("USD_JPY", "15")]
    assert usd["取得元"] == "fxcm"
    assert usd["調べた版の数"] == "3"
    assert usd["版ごとの理由の内訳"] == (
        "選ばれた: 1版 / 組み合わせで目的を良くしない: 1版 / 選ぶ期間の平均損益がプラスでない: 1版"
    )
    assert table[("LATER", "15")]["調べた版の数"] == "0"
    assert table[("LATER", "15")]["版ごとの理由の内訳"] == "-"


# {
#   "責務": {
#     "test_symbol_stage_without_successful_portfolio": "成功した試行がなければ研究にする"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbol_stage_without_successful_portfolio():
    trained = ok_record(logged_at="x")
    [row] = cells(render_report([trained]), STAGES)
    assert (row["段階"], row["理由"]) == ("研究", "組み合わせの試行がありません")
    # 失敗した最新の試行より前の選択は使わない
    failed = portfolio_record(status="failed", reason="KeyError: x", candidates=[])
    [row] = cells(render_report([trained, portfolio_record(), failed]), STAGES)
    assert (row["段階"], row["理由"]) == (
        "研究",
        "最新の組み合わせの試行が失敗しました: KeyError: x",
    )
    # 選んだ後で失敗した試行の行は、選ばれていても取引にしない
    failed["candidates"] = [candidate_row("v1", chosen=True)]
    [row] = cells(render_report([trained, failed]), STAGES)
    assert (row["段階"], row["版"]) == ("研究", "v1")
    assert row["理由"] == "最新の組み合わせの試行が失敗しました: KeyError: x"


# {
#   "責務": {
#     "test_report_of_real_portfolio": "実際の試行の値の表示を確かめる"
#   },
#   "処理": ["合成の試行のレポートを調べる"],
#   "引数": {"tmp_path": "テストの一時フォルダ"},
#   "戻り値": []
# }
def test_report_of_real_portfolio(tmp_path):
    days = 6
    trades = {at(day, 10): 1 for day in range(days)}
    moves = {at(day, 10, 6): rise for day, rise in enumerate((0.5, 0.4, 0.6, 0.5, -0.3, 0.4))}
    root = tmp_path / "models"
    with Store(tmp_path / "db.sqlite3") as store:
        store_quotes(store, moving_series(days, moves=moves, spread=0.002), "gmo_fx", "USD_JPY")
        save_version(root, "v1", signal_arrays(days, trades))
        save_train_trial(store, "v1")
        config = load_predict_config(REAL_CONFIG)
        record = run_portfolio(store, root, config, "gmo_fx", T0 + 10 * DAY_MS)
        html = render_report(store.trials())
    assert record["status"] == "ok"
    assert record["chosen"]
    judge = by_item(html, JUDGE)
    research = by_item(html, RESEARCH)
    for key, name in (("select", "選ぶ期間"), ("confirm", "確かめる期間")):
        summary = record[key]
        assert judge["勝ちの日の割合"][name] == f"{summary['win_day_ratio']:.2%}"
        assert judge["1日の平均損益"][name] == f"{summary['mean']:+,.1f}円"
        assert judge["取引数"][name] == f"{summary['trades']:,}"
        assert research["最悪の日"][name] == f"{record['research'][key]['worst']:+,.1f}円"
    [content] = cells(html, CONTENT)
    assert content["版"] == "v1"
    assert content["取引数(選ぶ期間)"] == f"{record['select']['contribution']['v1']['trades']:,}"
    [stage] = cells(html, STAGES)
    expected = "取引" if record["adopted"] else "研究"
    assert (stage["銘柄"], stage["段階"], stage["版"]) == ("USD_JPY", expected, "v1")
    assert stage["版の取引数(選ぶ期間)"] == f"{record['candidates'][0]['select_trades']:,}"


# {
#   "責務": {
#     "test_symbol_stage_is_research_without_whole_criteria": "全体の基準に未達の段階を確かめる"
#   },
#   "処理": ["不合格の試行と、候補の版の上限で外れた版の、段階と理由を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_symbol_stage_is_research_without_whole_criteria():
    trained = ok_record(logged_at="x")
    record = portfolio_record(candidates=[candidate_row("v1", chosen=True)])
    [row] = cells(render_report([trained, record]), STAGES)
    assert row["段階"] == "研究"
    assert row["理由"].startswith("全体の基準に未達")
    # 組み合わせの候補の上限で外れた版は、その理由を出す
    record = portfolio_record(candidates=[candidate_row("v1", reason="over_max_candidates")])
    [row] = cells(render_report([trained, record]), STAGES)
    assert row["理由"] == "組み合わせの候補の版の数の上限を超えた"


# {
#   "責務": {"test_portfolio_uses_recorded_criteria_values": "記録した基準の値の表示を確かめる"},
#   "処理": ["80%と違う下限と、日の損失の上限を持つ試行の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_uses_recorded_criteria_values():
    values = {"adopt_win_day_ratio": 0.7, "daily_loss_limit_yen": 5000}
    html = render_report([portfolio_record(criteria_values=values)])
    rules = {row["基準"]: row for row in cells(html, RULES)}
    assert rules["勝ちの日の割合"]["必要な値"] == "70%以上"
    assert rules["最悪の日"]["必要な値"] == "損失が5,000円以内"
    short = by_item(html, SHORT)
    assert short["70%までの不足"]["確かめる期間"] == "15.00ポイント"
    assert short["70%までの不足"]["選ぶ期間"] == "不足なし"
    assert "70%に必要な N の目安" in short
    assert "勝ちの日70%には、e×√N÷s が約0.52必要です" in html
    section = html.split("<h2>全体の判定</h2>")[1].split("<h2>試行の回数</h2>")[0]
    assert "80%" not in section


# {
#   "責務": {"test_reached_period_shows_no_shortfall": "下限に届いた期間の不足の表示を確かめる"},
#   "処理": ["選ぶ期間だけが届き、確かめる期間が届かない試行の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_reached_period_shows_no_shortfall():
    reached = account_summary(win_day_ratio=0.85, e=-1.0, needed_trades_per_day=None)
    other = account_summary(win_day_ratio=0.85)
    for select in (reached, other):
        short = by_item(render_report([portfolio_record(select=select)]), SHORT)
        assert short["80%に必要な N の目安"]["選ぶ期間"] == "不足なし"
        assert short["1日に足りない取引数の目安"]["選ぶ期間"] == "不足なし"
        assert short["80%に必要な N の目安"]["確かめる期間"] == "取引数を増やしても届きません"


# {
#   "責務": {"verdict_section": "レポートの全体の判定の節を取り出す"},
#   "処理": ["全体の判定の見出しから、銘柄の段階の見出しまでを返す"],
#   "引数": {"html": "レポート"},
#   "戻り値": {"section": "節の文字"}
# }
def verdict_section(html):
    return html.split("<h2>全体の判定</h2>")[1].split("<h2>銘柄の段階と理由</h2>")[0]


# {
#   "責務": {"test_portfolio_marks_near_the_verdict": "判定の近くの印と件数の表示を確かめる"},
#   "処理": ["印と、価格の足がない合図の件数がある試行、ない試行の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_marks_near_the_verdict():
    rows = [
        candidate_row("v1", chosen=True, missing_price_signals=1200),
        candidate_row("v2", missing_price_signals=34),
        {"version": "v3", "status": "rejected", "reason": "x"},
    ]
    record = portfolio_record(candidates=rows, spread_table_includes_confirm=True)
    section = verdict_section(render_report([record]))
    # 成績の表より前に表示する
    head = section.split(f"<caption>{LATEST}</caption>")[0]
    assert "spread_table_includes_confirm: あり" in head
    assert "確かめる期間の気配を含み得ます" in head
    assert "missing_price_signals の合計: 1,234件" in head
    rows = [candidate_row("v1", missing_price_signals=0)]
    record = portfolio_record(candidates=rows, spread_table_includes_confirm=False)
    section = verdict_section(render_report([record]))
    assert "spread_table_includes_confirm: なし" in section
    assert "missing_price_signals の合計: 0件" in section
    # 記録がない古い試行は、断定しない
    section = verdict_section(render_report([portfolio_record()]))
    assert "spread_table_includes_confirm: 記録なし" in section
    assert "missing_price_signals の合計: 記録なし" in section
    # 失敗した試行でも、記録があれば表示する
    record = portfolio_record(
        status="failed",
        reason="ValueError: x",
        candidates=[candidate_row("v1", missing_price_signals=5)],
        spread_table_includes_confirm=True,
    )
    section = verdict_section(render_report([record]))
    assert "判定: できません" in section
    assert "spread_table_includes_confirm: あり" in section
    assert "missing_price_signals の合計: 5件" in section


# {
#   "責務": {"test_short_confirm_period_is_shown": "確かめる期間が短い試行の表示を確かめる"},
#   "処理": ["判定しなかった印がある試行の、判定と段階の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_short_confirm_period_is_shown():
    unjudged = {"reason": "確かめる期間が短い", "days": 24, "min_days": 60}
    html = render_report([ok_record(logged_at="x"), portfolio_record(unjudged=unjudged)])
    section = verdict_section(html)
    assert "判定できません" in section
    assert "確かめる期間が短い" in section
    assert "24日" in section and "60日" in section
    assert "判定: 不合格" not in section and "判定: 合格" not in section
    [row] = cells(html, STAGES)
    assert row["段階"] == "研究"
    assert "判定できません" in row["理由"] and "24日" in row["理由"]
    assert "未達" not in row["理由"]


# {
#   "責務": {"test_research_failure_is_shown": "研究の口座の失敗の理由の表示を確かめる"},
#   "処理": ["研究の口座の期間が失敗した試行の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_research_failure_is_shown():
    research = {"select": {"reason": "RuntimeError: <壊>"}, "confirm": account_summary()}
    section = verdict_section(render_report([portfolio_record(research=research)]))
    assert "研究の口座の模擬に失敗しました(選ぶ期間): RuntimeError: &lt;壊&gt;" in section
    assert "研究の口座の模擬に失敗しました(確かめる期間)" not in section
    assert "判定: 不合格" in section


# {
#   "責務": {"test_portfolio_without_values_is_not_judged": "値のない試行を断定しないと確かめる"},
#   "処理": ["採用の印と期間の値がない試行の表示を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_without_values_is_not_judged():
    rows = [candidate_row("v1", chosen=True)]
    record = portfolio_record(confirm={}, select={}, candidates=rows)
    del record["adopted"]
    html = render_report([ok_record(logged_at="x"), record])
    assert "判定: できません" in html
    assert "判定: 不合格" not in html
    assert "確かめる期間: 値の記録がないため、判定できません" in html
    assert "取引が少ないため" not in html
    [row] = cells(html, STAGES)
    assert row["段階"] == "研究"
    assert "判定できません" in row["理由"]
    assert "不合格" not in row["理由"]


# {
#   "責務": {"test_shortfall_never_shows_zero_lacking_trades": "丸めで同じ値の表示を確かめる"},
#   "処理": ["必要な数と現在の数が表示上同じ試行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_shortfall_never_shows_zero_lacking_trades():
    summary = account_summary(trades_per_day=2.5, needed_trades_per_day=2.503)
    html = render_report([portfolio_record(select=summary, confirm=summary)])
    assert "0.00件" not in html
    assert by_item(html, SHORT)["1日に足りない取引数の目安"]["確かめる期間"] == "0.01件未満"
    assert "確かめる期間: 1日の取引数は 2.50件で、目安の 2.50件との差は0.01件未満です" in html


def test_horizon_text():
    assert [horizon_text(value) for value in (15, 60, 240, 1440, 11440)] == [
        "15",
        "60",
        "240",
        "当日の終わり",
        "1日後",
    ]


# 時間幅を表示する全部の表で、1440は当日の終わりと表示する
def test_report_shows_end_of_day_horizon():
    records = [
        daily_record(id=1, horizon_min=1440, logged_at="x"),
        daily_record(id=2, horizon_min=240, version="four", logged_at="x"),
        portfolio_record(
            candidates=[candidate_row("n", horizon_min=1440)],
            chosen=[portfolio_record()["chosen"][0] | {"horizon_min": 1440}],
        ),
    ]
    html = render_report(records)
    titles = ("銘柄と時間幅ごとの試行の回数", "試行の一覧", "学習の検証の成績", CHOSEN, STAGES)
    for title in (*titles, CONTENT):
        shown = {row["時間幅(分)"] for row in cells(html, title) if row["時間幅(分)"] != "-"}
        assert "当日の終わり" in shown, title
        assert shown <= {"当日の終わり", "240"}, title


# {
#   "責務": {"quality_entry": "1つの銘柄の品質の判定の記録を作る"},
#   "処理": ["指定の判定と理由を持つ、1系列の記録にする"],
#   "引数": {"source": "取得元", "symbol": "銘柄", "verdict": "判定", "reasons": "理由"},
#   "戻り値": {"entry": "判定の記録"}
# }
def quality_entry(source, symbol, verdict="yes", reasons=()):
    series = {
        "price_type": "bid",
        "days": 730,
        "expected": 1000,
        "present": 985,
        "missing_ratio": 0.015,
        "reasons": list(reasons),
    }
    return {"source": source, "symbol": symbol, "verdict": verdict, "series": [series]}


# {
#   "責務": {
#     "test_stage_table_shows_quality_data_and_spread":
#       "段階の表の品質、データの量、ぶれを確かめる"
#   },
#   "処理": ["試行の記録の判定、新しいレポートの判定、古い試行を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_stage_table_shows_quality_data_and_spread():
    trained = ok_record(logged_at="x")
    record = portfolio_record(
        candidates=[candidate_row("v1")],
        quality=[quality_entry("gmo_fx", "USD_JPY", "no", ["欠けが<多い>"])],
    )
    [row] = cells(render_report([trained, record]), STAGES)
    # 学習の取得元がfxcmでも、予測の入力の取引先の判定を出す
    assert row["品質"] == "対象外: bid: 欠けが&lt;多い&gt;"
    assert row["データの量"] == "bid 985/1,000分(欠け1.50%、直近730日)"
    assert row["1件の損益のぶれ(選ぶ期間)"] == "56.8円"
    # 新しい品質のレポートがあれば、その値を出す
    [row] = cells(
        render_report([trained, record], quality=[quality_entry("gmo_fx", "USD_JPY")]), STAGES
    )
    assert row["品質"] == "合格"
    # 記録がない古い試行
    old = portfolio_record(candidates=[candidate_row("v1", std_trade_yen=None)])
    [row] = cells(render_report([trained, old]), STAGES)
    assert (row["品質"], row["データの量"], row["1件の損益のぶれ(選ぶ期間)"]) == (
        "記録なし",
        "-",
        "-",
    )


# {
#   "責務": {
#     "test_stage_table_lists_recording_only_symbols":
#       "学習した版がない銘柄を記録の段階にすることを確かめる"
#   },
#   "処理": ["品質の状況ごとの理由と行の順を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_stage_table_lists_recording_only_symbols():
    symbols = [
        ("gmo_fx", "USD_JPY"),
        ("gmo_crypto", "XRP"),
        ("gmo_crypto", "ADA"),
        ("bitflyer", "ETH_BTC"),
        ("gmo_crypto", "SOL"),
    ]
    quality = [
        quality_entry("gmo_crypto", "XRP"),
        quality_entry("gmo_crypto", "ADA", "no", ["期間が足りません(必要730日)"]),
        quality_entry("bitflyer", "ETH_BTC", "reference"),
    ]
    html = render_report([ok_record(logged_at="x")], quality=quality, symbols=symbols)
    rows = {(row["銘柄"], row["取得元"]): row for row in cells(html, STAGES)}
    # 学習の入力に使う取引先の銘柄は、記録だけの行にしない
    assert set(rows) == {
        ("USD_JPY", "fxcm"),
        ("XRP", "gmo_crypto"),
        ("ADA", "gmo_crypto"),
        ("ETH_BTC", "bitflyer"),
        ("SOL", "gmo_crypto"),
    }
    assert rows[("USD_JPY", "fxcm")]["段階"] == "研究"
    for key in (("XRP", "gmo_crypto"), ("ADA", "gmo_crypto"), ("SOL", "gmo_crypto")):
        assert rows[key]["段階"] == "記録"
        assert rows[key]["理由"].startswith("学習した版がありません")
    assert "品質の判定は合格" in rows[("XRP", "gmo_crypto")]["理由"]
    assert "品質の判定を通っていません" in rows[("ADA", "gmo_crypto")]["理由"]
    assert "参考の判定" in rows[("ETH_BTC", "bitflyer")]["理由"]
    assert "品質の判定の記録がありません" in rows[("SOL", "gmo_crypto")]["理由"]
    assert rows[("ETH_BTC", "bitflyer")]["品質"] == "参考の判定"
    assert rows[("XRP", "gmo_crypto")]["時間幅(分)"] == "-"
    # 記録の段階の行は、後ろに並べる
    assert [row["段階"] for row in cells(html, STAGES)][0] == "研究"


# {
#   "責務": {
#     "test_written_report_reads_the_quality_report":
#       "出力するレポートが品質のCSVと設定の銘柄を使うことを確かめる"
#   },
#   "処理": ["CSVを置いて出力し、段階の表を調べる"],
#   "引数": {"tmp_path": "一時フォルダ"},
#   "戻り値": []
# }
def test_written_report_reads_the_quality_report(tmp_path):
    config = replace(
        load_config(REAL_CONFIG.parent / "default.toml"),
        gmo_fx_symbols=("USD_JPY",),
        gmo_crypto_symbols=("XRP",),
        bitflyer_products=("ETH_BTC",),
        yahoo_jp_symbols=(),
        yahoo_us_symbols=(),
    )
    directory = tmp_path / "reports"
    directory.mkdir()
    (directory / "quality-20261127.csv").write_text(
        "source,symbol,price_type,days,expected,present,missing_ratio,symbol_eligible,reasons\n"
        "gmo_crypto,XRP,trade,730,1000,999,0.0010,yes,\n",
        encoding="utf-8-sig",
    )
    with Store(tmp_path / "db.sqlite3") as store:
        path = write_report(store, directory, END_MS, config)
    html = path.read_text(encoding="utf-8")
    rows = {row["銘柄"]: row for row in cells(html, STAGES)}
    assert set(rows) == {"USD_JPY", "XRP", "ETH_BTC"}
    assert rows["XRP"]["品質"] == "合格"
    assert rows["USD_JPY"]["品質"] == "記録なし"
    assert "quality-20261127.csv" in html


CARRY = "持ち越しの費用"
UNVERIFIED = "持ち越しの費用は未確認"


# 1日後の版の成績の横に、持ち越しの費用の状態を表示する。他の時間幅だけの表は変えない
@pytest.mark.parametrize(
    ("results", "text"),
    [
        ({"carry_verified": False}, UNVERIFIED),
        ({"carry_verified": True}, "確認済み"),
        ({"carry_verified": None}, "持ち越しの費用は引いていません"),
        ({}, "持ち越しの費用は引いていません"),
    ],
)
def test_report_marks_the_carry_cost(results, text):
    day = daily_record(horizon_min=11440, logged_at="x")
    day["results"] = day["results"] | results
    checked = day | {"kind": "final_check"}
    short = daily_record(logged_at="x", symbol="EUR_JPY", version="eur")
    html = render_report([day, checked, short])
    for caption in ("学習の検証の成績", "最終確認の結果"):
        rows = cells(html, caption)
        assert rows[0][CARRY] == text
    assert cells(html, "学習の検証の成績")[1][CARRY] == "-"
    combined = html.split(f"<h2>{PORTFOLIO}</h2>")[1].split("<h2>")[0]
    assert (UNVERIFIED in combined) == (text != "確認済み")


def test_report_without_day_versions_has_no_carry_column():
    html = render_report([daily_record(logged_at="x")])
    assert CARRY not in html


def test_report_marks_the_carry_cost_of_a_comparison():
    pair = {"symbol": "USD_JPY", "horizon_min": 11440, "carry_verified": False}
    record = {"kind": "compare", "status": "ok", "pairs": [pair], "groups": []}
    html = render_report([record])
    assert cells(html, "前と後の比較の組")[0][CARRY] == UNVERIFIED
    short = record | {"pairs": [{"symbol": "USD_JPY", "horizon_min": 240}]}
    assert CARRY not in render_report([short])


# {
#   "責務": {
#     "test_portfolio_contents_show_the_exit_method":
#       "決済の方式を記録した組み合わせの中身と、持ち越しの費用の注意を確かめる"
#   },
#   "処理": ["追いかける決済の1日後の版を持つ試行のレポートを調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_portfolio_contents_show_the_exit_method():
    record = portfolio_record()
    chosen = record["chosen"][0] | {
        "horizon_min": 11440,
        "exit_rule": "trail",
        "take_profit_atr": 0.0,
        "trail_start_atr": 1.0,
        "trail_gap_atr": 0.5,
        "day_entry": "any",
    }
    html = render_report([record | {"chosen": [chosen], "carry_verified": False}])
    [row] = cells(html, "組み合わせの中身")
    assert row["決済の方式"] == "利益を追いかける"
    assert (row["追いかけ始める利益"], row["追いかける幅"]) == ("ATRの1倍", "ATRの0.5倍")
    assert row["1日後を建てる時刻"] == "予想する時刻の全部"
    assert "1日後の版を含みます。持ち越しの費用は未確認です。" in html
    assert "持ち越しの費用は未確認" not in render_report([portfolio_record()])


# {
#   "責務": {"orchestration_record": "確かめる期間の使用を持つ、合算の比較の試行を作る"},
#   "処理": ["番号、状態、期間、使用の印を入れる"],
#   "引数": {
#     "number": "番号", "split": "確かめる期間の開始。Noneは期間なし",
#     "started": "使用の印。Noneは項目なし", "status": "状態"
#   },
#   "戻り値": {"record": "試行の内容"}
# }
def orchestration_record(number, split=100, started=True, status="ok"):
    record = {
        "kind": "compare_orchestration",
        "status": status,
        "id": number,
        "orchestration": {"pbo_max": 0.5},
        "overfit": {
            "probability": 0.75,
            "determinable": True,
            "all": {"probability": 0.125, "days": 70, "conditions": 22},
            "selectable": {"probability": 0.75, "days": 70, "conditions": 12},
        },
    }
    if split is not None:
        record["periods"] = {"start_ms": 0, "split_ms": split, "end_ms": split + 100}
    if started is not None:
        record["confirm_started"] = started
    return record


# {
#   "責務": {"test_report_shows_both_probabilities": "2つの偶然の確率の表示を確認する"},
#   "処理": ["判定の表の欄を調べる"],
#   "引数": {},
#   "戻り値": []
# }
def test_report_shows_both_probabilities():
    html = render_report([orchestration_record(1)])
    [row] = cells(html, "合算の比較の判定")
    assert row["偶然の確率"] == "75.00%"
    assert row["全部の条件の偶然の確率"] == "12.50%"
    assert row["合算の条件だけの偶然の確率"] == "75.00%"
    assert (row["確率を求めた日の数"], row["確率を求めた条件の数"]) == ("70", "22")


# {
#   "責務": {"test_report_shows_earlier_confirm_use": "前の確かめる期間の使用の表示を確認する"},
#   "処理": [
#     "使った試行、使う前に失敗した試行、使った後に失敗した試行、期間が重ならない試行、",
#     "印のない古い試行、期間のない試行を並べて、行ごとの表示を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_report_shows_earlier_confirm_use():
    column = "同じ確かめる期間を前に使った試行"
    records = [
        orchestration_record(1),
        orchestration_record(2, started=False, status="failed"),
        orchestration_record(3, split=150, status="failed"),
        orchestration_record(4, split=150),
        orchestration_record(5, split=1000),
        orchestration_record(6, split=1050, started=None),
        orchestration_record(7, split=None, status="failed"),
        orchestration_record(8, split=5000),
    ]
    rows = cells(render_report(records), "合算の比較の判定")
    shown = {row["番号"]: row[column] for row in rows}
    assert shown == {"1": "なし", "4": "1、3", "5": "なし", "6": "5", "8": "7"}


# {
#   "責務": {
#     "test_report_shows_expert_sets_and_extra_experts":
#       "選んだ予想役の組と、組ごとの追加の予想役の表示を確認する"
#   },
#   "処理": [
#     "追加を含む組の条件を選んだ試行と、組の追加の予想役の記録を作る",
#     "判定の表、条件の言葉、追加の予想役の表を調べる"
#   ],
#   "引数": {},
#   "戻り値": []
# }
def test_report_shows_expert_sets_and_extra_experts():
    record = orchestration_record(1) | {
        "selected": "performance_meta0.55_ext",
        "selected_set": "ext",
        "groups": [
            {
                "venue": "gmo_fx",
                "venue_symbol": "USD_JPY",
                "horizon_min": 60,
                "extra": {
                    "experts": ["rating"],
                    "unavailable": {"cot": "建玉のファイルがありません: cot.csv"},
                    "rows": {"rating": 1234},
                    "value_share": {"rating": 0.5},
                },
            }
        ],
    }
    html = render_report([record, orchestration_record(2)])
    first, second = cells(html, "合算の比較の判定")
    assert first["選んだ条件"] == "成績で重み付け、二段目0.55以上、追加の予想役あり"
    assert first["選んだ予想役の組"] == "追加の予想役あり"
    # 組の記録がない前の試行は、指標までの組
    assert second["選んだ予想役の組"] == "指標まで"
    used, missing = cells(html, "合算の比較の追加の予想役")
    assert (used["予想役"], used["状態"], used["元の行の数"]) == ("rating", "使用", "1,234")
    assert used["値がある行の割合"] == "50.00%" and used["銘柄"] == "USD_JPY"
    assert (missing["予想役"], missing["状態"]) == ("cot", "値なし")
    assert missing["理由"] == "建玉のファイルがありません: cot.csv"
