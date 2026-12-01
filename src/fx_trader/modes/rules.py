# {
#   "責務": {
#     "modes.rules": "全体の停止ルール(G1からG8)と銘柄の停止ルール(S1からS3)の該当を判定する"
#   },
#   "補足": [
#     "判定だけを行い、モードは変えません。当てはまったルールの番号の一覧を返します",
#     "金額は円です。日は predict.sessions.trading_day の取引日(日本時間7時区切り)の整数です",
#     "予測の結果で数えるのは、方向の自信が基準以上で、方向を出した予測です",
#     "注文しなかった予測も含みます",
#     "正解率は当たり÷(当たり＋外れ)で、変化なしは件数に入れません(predict.metrics.accuracy)",
#     "G1、G2、G7、G8(global_live)と S1、S2(symbol_live)は、価格や結果が出るたびに判定します",
#     "G3からG6(global_pnl_day_end、global_accuracy_day_end)と",
#     "S3(symbol_day_end)は、取引日の終わりに判定します"
#   ]
# }
from collections.abc import Mapping, Sequence

from fx_trader.ledger.analytics import Pair, confidence_of
from fx_trader.ledger.records import Trade
from fx_trader.modes.config import ModesConfig
from fx_trader.predict.guard import wilson_lower
from fx_trader.predict.metrics import accuracy
from fx_trader.predict.sessions import trading_day


# {
#   "責務": {"wilson_upper": "勝ちの日の割合の、片側の信頼上限(ウィルソンの区間)を返す"},
#   "引数": {"wins": "勝ちの日の数", "days": "日数(1以上)", "z": "標準偏差の倍数"},
#   "戻り値": {"upper": "0から1の上限"},
#   "補足": ["下限は predict.guard.wilson_lower。上限は、勝ちと負けを入れ替えた下限を1から引いて求める"]
# }
def wilson_upper(wins: int, days: int, z: float) -> float:
    return 1.0 - float(wilson_lower(days - wins, days, z))


# {
#   "責務": {"day_of": "時刻を取引日の整数にする"},
#   "引数": {"ts_ms": "UTCのエポックミリ秒"},
#   "戻り値": {"day": "取引日の整数"}
# }
def day_of(ts_ms: int) -> int:
    return int(trading_day(int(ts_ms)))


# {
#   "責務": {"daily_pnl": "1つの口座の取引を、決済の取引日ごとに合計する"},
#   "処理": ["口座と銘柄で絞り、決済の取引日で足し合わせる"],
#   "引数": {"trades": "取引の一覧", "account": "virtualかreal", "symbol": "銘柄。Noneなら全銘柄"},
#   "戻り値": {"daily": "取引があった日だけの、日の損益(円)"}
# }
def daily_pnl(trades: Sequence[Trade], account: str, symbol: str | None = None) -> dict[int, float]:
    totals: dict[int, float] = {}
    for item in trades:
        if item.account == account and (symbol is None or item.symbol == symbol):
            day = day_of(item.exit_ms)
            totals[day] = totals.get(day, 0.0) + item.pnl
    return totals


# {
#   "責務": {"global_live": "日の損益で、G1、G2、G7、G8に当てはまるかを調べる"},
#   "処理": [
#     "損失がG1の上限以上か、基準予算のG2の割合以上かを調べる",
#     "利益がG7の上限を超えたか、基準予算のG8の割合を超えたかを調べる"
#   ],
#   "引数": {
#     "config": "設定",
#     "pnl": "その取引日の、確定損益と含み損益の合計(円。手数料とスプレッドを含む)"
#   },
#   "戻り値": {"codes": "当てはまった番号。G1、G2、G7、G8の順"}
# }
def global_live(config: ModesConfig, pnl: float) -> list[str]:
    codes = []
    if -pnl >= config.g1_loss_yen:
        codes.append("G1")
    if -pnl >= config.g2_loss_share * config.budget_yen:
        codes.append("G2")
    if pnl > config.g7_profit_yen:
        codes.append("G7")
    if pnl > config.g8_profit_share * config.budget_yen:
        codes.append("G8")
    return codes


# {
#   "責務": {"global_pnl_day_end": "取引日の終わりに、G3、G4、G5に当てはまるかを調べる"},
#   "補足": ["G3は、連続の負けでなく、直近g3_window日の日勝率のWilson上限がg3_target未満(日勝率80%が真なら約0.1%)の時"],
#   "処理": [
#     "取引があった日だけを、判定する日までの順に並べる",
#     "判定する日に取引がなければ何も判定しない",
#     "G3は直近のg3_window日の勝ち日数のWilson上限が、g3_target(0.6)未満(二項検定。真の日勝率80%の誤発動は10日窓で約0.1%)、",
#     "G4とG5は直近のg4_days日がすべて、G4は設定の金額以上、G5は基準予算の割合以上の損失"
#   ],
#   "引数": {"config": "設定", "daily": "取引があった日の損益", "day": "判定する取引日"},
#   "戻り値": {"codes": "当てはまった番号。G3、G4、G5の順"}
# }
def global_pnl_day_end(config: ModesConfig, daily: Mapping[int, float], day: int) -> list[str]:
    if day not in daily:
        return []
    values = [daily[key] for key in sorted(daily) if key <= day]
    codes = []
    last = values[-config.g3_window :]
    if len(last) == config.g3_window:
        wins = sum(value > 0 for value in last)
        if wilson_upper(wins, len(last), config.g3_z) < config.g3_target:
            codes.append("G3")
    last = values[-config.g4_days :]
    if len(last) == config.g4_days:
        if all(-value >= config.g4_loss_yen for value in last):
            codes.append("G4")
        if all(-value >= config.g5_loss_share * config.budget_yen for value in last):
            codes.append("G5")
    return codes


# {
#   "責務": {"judged_results": "停止ルールの正解率に数える予測の結果を選ぶ"},
#   "処理": [
#     "方向を出し、方向の自信が基準以上の予測を選ぶ",
#     "実際の向きが変化なしの結果を除く",
#     "結果が分かった時刻の順に並べる"
#   ],
#   "引数": {"pairs": "(予測, 結果)の一覧", "min_confidence": "方向の自信の下限"},
#   "戻り値": {"pairs": "数える組"}
# }
def judged_results(pairs: Sequence[Pair], min_confidence: float) -> list[Pair]:
    kept = [
        pair
        for pair in pairs
        if pair[0].direction != 0
        and pair[1].direction != 0
        and confidence_of(pair[0]) >= min_confidence
    ]
    return sorted(kept, key=lambda pair: pair[1].resolved_ms)


# {
#   "責務": {"_accuracy": "数える組の正解率を求める"},
#   "引数": {"pairs": "judged_resultsの結果"},
#   "戻り値": {"summary": "(件数, 正解率。件数が0ならNone)"}
# }
def _accuracy(pairs: Sequence[Pair]) -> tuple[int, float | None]:
    return accuracy([made.direction for made, _ in pairs], [out.direction for _, out in pairs])


# {
#   "責務": {"_day_accuracy": "その取引日の予測の、件数と正解率を求める"},
#   "処理": ["予測の時刻の取引日が同じ組だけを数える"],
#   "引数": {
#     "pairs": "組の一覧", "min_confidence": "自信の下限", "day": "取引日",
#     "symbol": "銘柄かNone"
#   },
#   "戻り値": {"summary": "(件数, 正解率)"}
# }
def _day_accuracy(
    pairs: Sequence[Pair], min_confidence: float, day: int, symbol: str | None
) -> tuple[int, float | None]:
    chosen = [
        pair
        for pair in judged_results(pairs, min_confidence)
        if day_of(pair[0].ts_ms) == day and (symbol is None or pair[0].symbol == symbol)
    ]
    return _accuracy(chosen)


# {
#   "責務": {"global_accuracy_day_end": "取引日の終わりに、G6に当てはまるかを調べる"},
#   "処理": ["全銘柄のその日の予測で、件数がg6_min_count以上で正解率がg6_accuracy未満かを調べる"],
#   "引数": {"config": "設定", "pairs": "(予測, 結果)の一覧", "day": "判定する取引日"},
#   "戻り値": {"codes": "当てはまれば[G6]"}
# }
def global_accuracy_day_end(config: ModesConfig, pairs: Sequence[Pair], day: int) -> list[str]:
    count, ratio = _day_accuracy(pairs, config.min_confidence, day, None)
    if count >= config.g6_min_count and ratio is not None and ratio < config.g6_accuracy:
        return ["G6"]
    return []


# {
#   "責務": {"symbol_day_end": "取引日の終わりに、銘柄のS3に当てはまるかを調べる"},
#   "引数": {"config": "設定", "symbol": "銘柄", "pairs": "(予測, 結果)の一覧", "day": "取引日"},
#   "戻り値": {"codes": "当てはまれば[S3]"}
# }
def symbol_day_end(config: ModesConfig, symbol: str, pairs: Sequence[Pair], day: int) -> list[str]:
    count, ratio = _day_accuracy(pairs, config.min_confidence, day, symbol)
    if count >= config.s3_min_count and ratio is not None and ratio < config.s3_accuracy:
        return ["S3"]
    return []


# {
#   "責務": {"_profit_factor_low": "直近の取引で、利益合計÷損失合計が下限未満かを調べる"},
#   "処理": [
#     "件数が窓に満たなければ判定しない",
#     "直近の窓の件数で、損失の合計が0なら当てはまらないとする"
#   ],
#   "引数": {"trades": "1つの口座、1つの銘柄の取引", "config": "設定"},
#   "戻り値": {"low": "当てはまればTrue"}
# }
def _profit_factor_low(trades: Sequence[Trade], config: ModesConfig) -> bool:
    if len(trades) < config.s2_window:
        return False
    recent = sorted(trades, key=lambda item: item.exit_ms)[-config.s2_window :]
    profit = sum(item.pnl for item in recent if item.pnl > 0)
    loss = -sum(item.pnl for item in recent if item.pnl < 0)
    return loss > 0 and profit / loss < config.s2_profit_factor


# {
#   "責務": {"symbol_live": "結果が出るたびに、銘柄のS1とS2に当てはまるかを調べる"},
#   "処理": [
#     "S1は、直近のs1_window件の正解率がs1_accuracy未満か(件数に満たなければ判定しない)",
#     "S2は、仮想の取引と実の取引を別々に数え、窓の件数に達した側の利益合計÷損失合計を調べる",
#     "どちらかで当てはまれば、S2に当てはまる"
#   ],
#   "引数": {
#     "config": "設定", "symbol": "銘柄", "trades": "取引の一覧(口座が混ざってよい)",
#     "pairs": "(予測, 結果)の一覧"
#   },
#   "戻り値": {"codes": "当てはまった番号。S1、S2の順"}
# }
def symbol_live(
    config: ModesConfig, symbol: str, trades: Sequence[Trade], pairs: Sequence[Pair]
) -> list[str]:
    codes = []
    own = [
        pair for pair in judged_results(pairs, config.min_confidence) if pair[0].symbol == symbol
    ]
    recent = own[-config.s1_window :]
    count, ratio = _accuracy(recent)
    if count >= config.s1_window and ratio is not None and ratio < config.s1_accuracy:
        codes.append("S1")
    mine = [item for item in trades if item.symbol == symbol]
    for account in ("virtual", "real"):
        if _profit_factor_low([item for item in mine if item.account == account], config):
            codes.append("S2")
            break
    return codes
