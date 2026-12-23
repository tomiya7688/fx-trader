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
from fx_trader.predict.config import PredictConfig
from fx_trader.predict.sessions import rule_of
from fx_trader.runtime.accounts import AccountSpec, ExternalStrategy
from fx_trader.runtime.runtime import Providers, Runtime, RuntimeConfig, run_loop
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
#     "版の情報から対象を作り、保存した気配と版を使う部品を用意する",
#     "設定の戦略の名前から、保存した足を読む生成戦略を作って渡す(実口座には流さない)",
#     "起動時の照合をして、結果をログに残す",
#     "運転を続け、停止の操作で建玉を決済してから止まる"
#   ],
#   "引数": {
#     "db_path": "価格と記録の保存先", "status_path": "状態の保存先", "models_root": "模型の保存先",
#     "versions": "採用した版の名前の一覧", "clock": "現在の時刻を返す関数", "sleep": "待つ関数",
#     "predict_config": "予測の設定", "modes_config": "運用モードの設定",
#     "fx_holidays": "FXの休日(MM-DD)", "tick_s": "運転の間隔(秒)",
#     "accounts": "仮想口座の設定の一覧。Noneは識別子mainの1口座",
#     "macro_db_path": "外部市場の日足の保存先。群macroの版に使う。Noneは価格の保存先から読む",
#     "strategies": "口座の識別子から外部の戦略への辞書。方針externalの口座に必要。",
#     "strategies(続き)": "設定に戦略の名前がある口座は、渡さなくても設定から作る。渡した戦略が優先"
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
) -> int:
    targets = targets_from_versions(models_root, versions)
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
        generated = build_strategies(
            accounts or (),
            series_from_store(ledger),
            rule_of(targets[0].source, targets[0].symbol, None, predict_config.sessions),
        )
        runtime = Runtime(
            ledger,
            status,
            config,
            targets,
            providers,
            accounts=accounts,
            strategies={**generated, **(strategies or {})},
            promotion=PromotionLedger(promotion_file),
            # 運用の版の名前から台帳の版IDへの対応。登録と判定が同じ関数で作る
            model_ids=ledger_ids_from_versions(models_root, versions),
            # 昇格の基準C7の2つ目の口座(paper)の記録
            paper_db=paper_db_path,
        )
        problems = runtime.start(clock())
        for problem in problems:
            _logger.error("起動時の照合で不一致: %s", problem)
        _logger.info("仮想運用を開始します: %s", ", ".join(t.version for t in targets))
        _logger.info("口座: %s", ", ".join(runtime.account_ids))
        try:
            run_loop(runtime, clock, sleep, tick_s=tick_s)
        except KeyboardInterrupt:
            _logger.info("停止の操作を受けました。建玉を決済してから止まります")
            run_loop(runtime, clock, sleep, tick_s=tick_s, should_stop=lambda: True)
    return 0
