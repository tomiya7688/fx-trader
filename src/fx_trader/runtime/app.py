# {
#   "責務": {"runtime.app": "保存した気配と版を使う、仮想運用の常駐を組み立てて動かす"},
#   "補足": [
#     "実際の業者へは注文を送りません。口座は仮想口座だけです",
#     "二重起動の防止とログは、呼ぶ側(cli)が行います",
#     "停止の操作(Ctrl+C)を受けたら、新規注文を止めて建玉を決済してから止まります",
#     "仮想口座は設定で複数持てます(accounts)。指定がなければ識別子mainの1口座です",
#     "もう一度停止の操作を受けると、決済を待たずに止まります。",
#     "決済されなかった建玉は、次の起動の照合で緊急停止になります"
#   ]
# }
import logging
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path

from fx_trader.macro import macro_store
from fx_trader.modes.config import ModesConfig
from fx_trader.modes.promotion_ledger import PromotionLedger
from fx_trader.predict.backtest import Costs
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.sessions import rule_of
from fx_trader.runtime import resident
from fx_trader.runtime.accounts import AccountSpec, ExternalStrategy
from fx_trader.runtime.live_wire import LiveSettings
from fx_trader.runtime.runtime import Providers, Runtime, RuntimeConfig, run_loop
from fx_trader.runtime.settlement_sell import (
    SettlementLeg,
    SettlementSettings,
    WithSettlement,
)
from fx_trader.runtime.sources import (
    atr_from_store,
    ledger_ids_from_versions,
    predict_from_registry,
    spread_limit_from_quotes,
    store_quote_feed,
    targets_from_versions,
)
from fx_trader.status.store import StatusStore
from fx_trader.storage import Store
from fx_trader.strategies.external import build_strategies, series_from_store
from fx_trader.trading.risk import RiskConfig
from fx_trader.trading.virtual import jpy_only

_logger = logging.getLogger("fx_trader")
# 記録を書く別の処理(価格の記録)と同じファイルを使うので、書き込みを待つ長さ(秒)
_BUSY_TIMEOUT_S = 30


# {
#   "責務": {"run_virtual": "採用した版で、仮想運用を停止の操作まで続ける"},
#   "処理": [
#     "版が無ければ、取引をしない運転を続け、版が決まったら建玉0件の運転を作り直す",
#     "版の情報から対象を作り、保存した気配と版を使う部品を用意する",
#     "設定の戦略の名前から、保存した足を読む生成戦略を作って渡す(実口座には流さない)",
#     "起動時の照合をして、結果をログに残す",
#     "運転を続け、停止の操作で建玉を決済してから止まる"
#   ],
#   "引数": {
#     "db_path": "価格と記録の保存先", "status_path": "状態の保存先", "models_root": "模型の保存先",
#     "versions": "採用した版の名前の一覧。空は取引をしない運転から始める",
#     "clock": "現在の時刻を返す関数", "sleep": "待つ関数",
#     "predict_config": "予測の設定", "modes_config": "運用モードの設定",
#     "fx_holidays": "FXの休日(MM-DD)", "tick_s": "運転の間隔(秒)",
#     "accounts": "仮想口座の設定の一覧。Noneは識別子mainの1口座",
#     "macro_db_path": "外部市場の日足の保存先。群macroの版に使う。Noneは価格の保存先から読む",
#     "strategies": "口座の識別子から外部の戦略への辞書。方針externalの口座に必要。",
#     "strategies(続き)": "設定に戦略の名前があれば、渡さなくても作る。渡した戦略が優先",
#     "promotion_path": "昇格の台帳の場所", "paper_db_path": "paperの記録の場所",
#     "idle_symbols": "版が無い間に承認と画面の対象にする(取得元, 銘柄)",
#     "find_versions": "版が無い間に版を調べる関数。Noneは調べない",
#     "live": "実口座の組み立ての設定。Noneは試さない",
#     "settlement": "決済日の売りの脚の固定値。Noneは脚を動かさない(既定)"
#   },
#   "戻り値": {"code": "停止の操作で0"},
#   "エラー": {
#     "FileNotFoundError": "版がない", "ValueError": "版の情報が足りない、取得元が複数",
#     "Exception": "運転が続けて失敗した"
#   }
# }
def run_virtual(
    *,
    db_path: Path,
    status_path: Path,
    models_root: Path,
    versions: Sequence[str],
    clock: Callable[[], int],
    sleep: Callable[[float], None],
    predict_config: PredictConfig,
    modes_config: ModesConfig,
    fx_holidays: Sequence[str],
    tick_s: float = 1.0,
    accounts: Sequence[AccountSpec] | None = None,
    strategies: Mapping[str, ExternalStrategy] | None = None,
    macro_db_path: Path | None = None,
    promotion_path: Path | None = None,
    paper_db_path: Path | None = None,
    idle_symbols: Sequence[tuple[str, str]] = (),
    find_versions: Callable[[], list[str]] | None = None,
    live: LiveSettings | None = None,
    settlement: SettlementSettings | None = None,
) -> int:
    versions = list(versions)
    if not versions and not idle_symbols:
        raise ValueError("版も、版が無い間の対象の銘柄もありません")
    # 昇格の登録台帳(試行、確認期間)。既定は記録の保存先と同じフォルダの1ファイル
    promotion_file = (
        db_path.parent / "promotion_ledger.jsonl" if promotion_path is None else promotion_path
    )
    with (
        Store(db_path, busy_timeout_s=_BUSY_TIMEOUT_S) as ledger,
        StatusStore(status_path, busy_timeout_s=_BUSY_TIMEOUT_S) as status,
        macro_store(macro_db_path) if macro_db_path is not None else nullcontext() as macro,
    ):
        feed = store_quote_feed(ledger)
        providers = Providers(
            fetch_quotes=feed,
            predict=predict_from_registry(ledger, models_root, macro),
            spread_limit=spread_limit_from_quotes(feed),
            atr=atr_from_store(ledger),
            rate=jpy_only,
        )
        config = RuntimeConfig(
            RiskConfig.from_predict(predict_config),
            modes_config,
            predict_config,
            tuple(fx_holidays),
        )
        # 決済日の脚は指定した時だけ。版の切り替えで運転を作り直しても、脚は引き継ぐ
        leg = None
        if settlement is not None:
            costs = Costs(predict_config.fee_rates["gmo_fx"], predict_config.slippage_spreads)
            leg = SettlementLeg(ledger, settlement, feed, modes_config, costs, config.fx_holidays)
            _logger.info("決済日の売りの脚を仮想口座で動かします: %s", settlement.account_id)
        # 版が無い運転から引き継ぐ、口座ごとの評価の動作の指定
        evaluating: dict[str, bool] = {}
        while True:
            targets = targets_from_versions(models_root, versions) if versions else []
            generated = (
                build_strategies(
                    accounts or (),
                    series_from_store(ledger),
                    rule_of(targets[0].source, targets[0].symbol, None, predict_config.sessions),
                )
                if targets
                else {}
            )
            runtime = Runtime(
                ledger,
                status,
                config,
                targets,
                providers,
                accounts=accounts,
                strategies={**generated, **(strategies or {})} if targets else None,
                promotion=PromotionLedger(promotion_file),
                # 運用の版の名前から台帳の版IDへの対応。登録と判定が同じ関数で作る
                model_ids=ledger_ids_from_versions(models_root, versions) if targets else None,
                # 昇格の基準C7の2つ目の口座(paper)の記録
                paper_db=paper_db_path,
                source=None if targets else idle_symbols[0][0],
                listed_symbols=[symbol for _, symbol in idle_symbols],
                live=live,
            )
            for account_id, running in evaluating.items():
                runtime.slots[account_id].evaluating = running
            problems = runtime.start(clock())
            for problem in problems:
                _logger.error("起動時の照合で不一致: %s", problem)
            if targets:
                _logger.info("仮想運用を開始します: %s", ", ".join(t.version for t in targets))
            else:
                _logger.warning("採用された版が無いため、取引をせずに依頼だけを受け付けます")
            _logger.info("口座: %s", ", ".join(runtime.account_ids))
            watch = (
                None
                if targets or find_versions is None
                else resident.VersionWatch(find_versions, clock)
            )
            unit = runtime if leg is None else WithSettlement(runtime, leg)
            try:
                run_loop(
                    unit,
                    clock,
                    sleep,
                    tick_s=tick_s,
                    should_stop=watch or (lambda: False),
                )
            except KeyboardInterrupt:
                _logger.info("停止の操作を受けました。建玉を決済してから止まります")
                run_loop(unit, clock, sleep, tick_s=tick_s, should_stop=lambda: True)
                return 0
            if watch is None or not watch.versions:
                return 0
            versions = watch.versions
            evaluating = {name: slot.evaluating for name, slot in runtime.slots.items()}
