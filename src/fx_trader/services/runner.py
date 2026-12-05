"""サービスの操作(status・start・stop・restart・watch)を、シェルとGUIの両方から呼ぶ入口。"""

import time
from pathlib import Path
from typing import NoReturn

from fx_trader import freshness
from fx_trader.services import control
from fx_trader.services.registry import Service, load_registry


# {
#   "責務": {"snapshot": "今のプロセスと保存の新しさを読み、サービスごとの状態を返す"},
#   "処理": ["プロセスの一覧を取る", "保存の新しさを調べる(データベースが無ければ空)", "statusで状態を作る"],
#   "引数": {"services": "サービスの一覧", "data": "保存先", "max_age_s": "止まりとみなす秒"},
#   "戻り値": ["ServiceStatusのリスト"]
# }
def snapshot(services: list[Service], data: Path, max_age_s: int = 300):
    procs = control.list_processes()
    try:
        fresh = freshness.check(data, time.time_ns() // 1_000_000, max_age_s)
    except Exception:  # noqa: BLE001  保存先が読めない時は状態を「固まり」にせず、見えない分は無視する
        fresh = []
    return control.status(services, procs, fresh, max_age_s), procs, fresh


# {
#   "責務": {"act": "指定したサービス(空なら全部)に、start・stop・restart・watchを行う"},
#   "処理": ["名前を選ぶ(未知の名前はエラー)", "プロセスの一覧が取れない時は何もしない", "actionごとに起動・終了を呼ぶ", "結果を1行ずつの文字列にする"],
#   "引数": {"action": "start・stop・restart・watch", "names": "サービス名(空なら全部)", "services": "サービスの一覧", "root": "リポジトリの根", "data": "保存先"},
#   "戻り値": ["結果の行のリスト"],
#   "副作用": ["プロセスを起動・終了する"],
#   "エラー": ["未知のサービス名は ValueError"]
# }
def act(
    action: str, names: list[str], services: list[Service], root: Path, data: Path
) -> list[str]:
    known = {s.name: s for s in services}
    bad = [n for n in names if n not in known]
    if bad:
        raise ValueError(f"未知のサービス: {', '.join(bad)}(一覧: {', '.join(known)})")
    chosen = [known[n] for n in names] if names else list(services)
    lines = []
    if action == "watch":
        _, procs, fresh = snapshot(chosen, data)
        # この見張り自身がpythonなので、取れた一覧は空になりません。空は取得の失敗で、起動すると記録が二重になります
        if not procs:
            return ["プロセスの一覧が取れないため、今回は何もしません"]
        done = control.watch_once(
            chosen,
            procs,
            fresh,
            kill=control.kill_pid,
            start=lambda s: control.start_service(s, root, data),
        )
        return [f"{n}: {before}だったので再起動しました" for n, before in done] or [
            "全て稼働中です"
        ]
    for svc in chosen:
        procs = control.list_processes()
        # 呼び出し元がpythonなので、空は取得の失敗です。動いている記録を見落として二重に起動しないようにします
        if not procs:
            lines.append(f"{svc.name}: プロセスの一覧が取れないため、何もしません")
            continue
        pids = control.find_pids(svc, procs)
        if action in ("stop", "restart"):
            for pid in pids:
                control.kill_pid(pid)
            lines.append(f"{svc.name}: 停止しました({len(pids)}個)")
        if action == "start" and pids:
            lines.append(f"{svc.name}: すでに動いています")
        elif action in ("start", "restart"):
            pid = control.start_service(svc, root, data)
            lines.append(f"{svc.name}: 起動しました(PID {pid})")
    return lines


# {
#   "責務": {"render": "状態を、1サービス1行の文字列にする"},
#   "引数": {"rows": "ServiceStatusのリスト"},
#   "戻り値": ["行のリスト"]
# }
def render(rows) -> list[str]:
    return [
        f"{r.state} {r.name} {r.title} 最後の保存 {'-' if r.age_s is None else f'{r.age_s}s'} PID {','.join(map(str, r.pids)) or '-'}"
        for r in rows
    ]


# {
#   "責務": {"run": "コマンドの入口。status・start・stop・restart・watch(--loopで繰り返し)を実行する"},
#   "引数": {"action": "操作", "names": "サービス名", "registry": "一覧のTOML", "root": "リポジトリの根", "data": "保存先", "loop_s": "watchの繰り返し間隔(秒。0なら1回)"},
#   "戻り値": ["終了コード(statusで停止・固まりがあれば1)"],
#   "副作用": ["標準出力に表示する", "プロセスを操作する"]
# }
def run(
    action: str, names: list[str], registry: Path, root: Path, data: Path, loop_s: int = 0
) -> int:
    services = load_registry(registry)
    if action == "status":
        rows, _, _ = snapshot(services, data)
        chosen = [r for r in rows if not names or r.name in names]
        print("\n".join(render(chosen)))
        return int(any(r.state != "稼働" for r in chosen))
    if action != "watch" or loop_s <= 0:
        print("\n".join(act(action, names, services, root, data)), flush=True)
        return 0
    watch_forever(names or [s.name for s in services], services, root, data, loop_s)


# 起動した直後の記録は保存がまだ古く見えるため、この秒数は見張りの対象から外します
START_GRACE_S = 300


# {
#   "責務": {"watch_forever": "見張りを止まらずに繰り返し、行ったことと失敗を記録する"},
#   "処理": ["起動して間もないサービスを除く", "1回見張る", "失敗しても次の回へ進む", "全て稼働の回以外をwatch.logへ追記する", "loop_s秒待つ"],
#   "引数": {"names": "見張るサービス名", "services": "サービスの一覧", "root": "リポジトリの根", "data": "保存先", "loop_s": "間隔(秒)"},
#   "戻り値": [],
#   "副作用": ["プロセスを起動・終了する", "data/logs/watch.log に追記する", "標準出力に表示する"]
# }
def watch_forever(
    names: list[str], services: list[Service], root: Path, data: Path, loop_s: int
) -> NoReturn:
    started: dict[str, float] = {}
    while True:
        now = time.monotonic()
        eligible = [n for n in names if now - started.get(n, -START_GRACE_S) >= START_GRACE_S]
        if eligible:
            try:
                lines = act("watch", eligible, services, root, data)
            except Exception as error:  # noqa: BLE001  見張りが落ちると、記録の停止を誰も直せません
                lines = [f"見張りに失敗しました: {type(error).__name__}: {error}"]
            for line in lines:
                if "再起動しました" in line:
                    started[line.split(":", 1)[0]] = now
            if lines != ["全て稼働中です"]:
                _append_log(data, lines)
        time.sleep(loop_s)


# {
#   "責務": {"_append_log": "見張りの結果を時刻つきで表示し、watch.logへ追記する"},
#   "引数": {"data": "保存先", "lines": "結果の行"},
#   "戻り値": [],
#   "副作用": ["標準出力に表示する", "data/logs/watch.log に追記する"],
#   "補足": ["保存先のドライブが切れて書けない時は、表示だけにします"]
# }
def _append_log(data: Path, lines: list[str]) -> None:
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    text = "".join(f"{stamp} {line}\n" for line in lines)
    print(text, end="", flush=True)
    try:
        (data / "logs").mkdir(parents=True, exist_ok=True)
        with (data / "logs" / "watch.log").open("a", encoding="utf-8") as out:
            out.write(text)
    except OSError as error:
        print(f"watch.log へ書けません: {error}", flush=True)
