"""常駐する処理の確認・起動・停止・再起動・見張り。GUIとシェルが同じ関数を使う。

プロセスの一覧と、保存の新しさは引数で受ける。そのため、実際のプロセスを使わずに試せる。
"""

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fx_trader.freshness import Status as Freshness
from fx_trader.services.registry import Service

# 画面の無い見張り(pythonw)から呼んでも、黒い窓を出さないための指定です
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# {
#   "責務": {"ServiceStatus": "サービス1つの今の状態"},
#   "フィールド": {"name": "識別名", "title": "表示名", "state": "稼働・停止・固まりのどれか", "pids": "該当するプロセスの番号", "age_s": "最後の保存からの秒(保存を見ない場合はNone)"}
# }
@dataclass(frozen=True)
class ServiceStatus:
    name: str
    title: str
    state: str
    pids: tuple[int, ...]
    age_s: int | None


# {
#   "責務": {"list_processes": "実行中のpythonプロセスの番号とコマンド行を返す"},
#   "処理": ["PowerShellの出力をUTF-8にしてGet-CimInstanceでJSONを得る(Windows)", "読めない文字は置き換えて続ける", "1件でも辞書にそろえる"],
#   "引数": [],
#   "戻り値": ["{'ProcessId', 'CommandLine'} の辞書のリスト。取得できなければ空"]
# }
def list_processes() -> list[dict]:
    # 出力の文字コードを指定しないと、日本語を含むコマンド行がCP932で返り、読み取りが失敗します
    command = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
        "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
            creationflags=NO_WINDOW,
        )
    except OSError, subprocess.SubprocessError:
        return []
    out = (result.stdout or "").strip()
    if not out:
        return []
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        return []
    return [data] if isinstance(data, dict) else data


# {
#   "責務": {"find_pids": "サービスのコマンドに一致するプロセスの番号を返す"},
#   "処理": ["`-m fx_trader <args>` の直後が空白か行末の行だけを選ぶ(record が record-book に一致しない)", "起動の外側と内側の2つのプロセスは両方返す"],
#   "引数": {"service": "サービス", "procs": "プロセスの一覧"},
#   "戻り値": ["プロセス番号の昇順のリスト"]
# }
def find_pids(service: Service, procs: list[dict]) -> list[int]:
    pattern = re.compile(
        r"-m\s+fx_trader\s+" + r"\s+".join(map(re.escape, service.args)) + r"(\s|$)"
    )
    return sorted(
        int(p["ProcessId"])
        for p in procs
        if p.get("CommandLine") and pattern.search(p["CommandLine"])
    )


# 先方の停止とみなすのは、この秒数までです。超えたら固まりとして起動し直します(気づかない固まりを残さないため)
QUIET_LIMIT_S = 6 * 3600


# {
#   "責務": {"_venue_quiet": "止まっている保存の行が、取引所の側の停止によるものかを判定する"},
#   "処理": ["照合の組が無い行は違う", "止まりが上限を超えたら違う", "別の記録の同じ取得元も同じ上限を超えて古ければ先方の停止"],
#   "引数": {"svc": "サービス", "row": "止まっている行", "by_name": "名前ごとの行", "max_age_s": "古いとみなす秒数"},
#   "戻り値": ["真偽"]
# }
def _venue_quiet(svc: Service, row: Freshness, by_name: dict, max_age_s: int) -> bool:
    for own, target, source in svc.quiet_with:
        if own != row.name or row.age_s is None or row.age_s > QUIET_LIMIT_S:
            continue
        peer = by_name.get(target)
        age = peer.groups.get((source,)) if peer else None
        if age is not None and age > max_age_s:
            return True
    return False


# {
#   "責務": {"status": "各サービスを、稼働・停止・固まり・先方停止に分ける"},
#   "処理": ["プロセスが無ければ停止", "止まった行が全部先方の停止なら先方停止", "ほかに止まった行があれば固まり", "それ以外は稼働"],
#   "引数": {"services": "サービスの一覧", "procs": "プロセスの一覧", "fresh": "保存の新しさの行", "max_age_s": "古いとみなす秒数"},
#   "戻り値": ["ServiceStatusのリスト(一覧の順)"]
# }
def status(
    services: list[Service], procs: list[dict], fresh: list[Freshness], max_age_s: int = 300
) -> list[ServiceStatus]:
    by_name = {row.name: row for row in fresh}
    out = []
    for svc in services:
        pids = tuple(find_pids(svc, procs))
        rows = [by_name[n] for n in svc.freshness if n in by_name]
        ages = [r.age_s for r in rows if r.age_s is not None]
        if not pids:
            state = "停止"
        elif stalled := [r for r in rows if r.stopped]:
            quiet = all(_venue_quiet(svc, r, by_name, max_age_s) for r in stalled)
            state = "先方停止" if quiet else "固まり"
        else:
            state = "稼働"
        out.append(ServiceStatus(svc.name, svc.title, state, pids, max(ages) if ages else None))
    return out


# {
#   "責務": {"start_service": "サービスを、親のない別プロセスとして起動する(画面を出さず、閉じても止まらない)"},
#   "処理": ["ログのフォルダを作る", "標準出力・標準エラーをサービス名のログへ向ける", "Windowsでは分離したプロセスにする"],
#   "引数": {"service": "サービス", "root": "リポジトリの根", "data": "保存先"},
#   "戻り値": ["起動したプロセスの番号"],
#   "副作用": ["プロセスを起動する", "data/logs/<name>.log と .err.log に追記する"]
# }
def start_service(service: Service, root: Path, data: Path) -> int:
    logs = data / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    python = root / ".venv" / "Scripts" / "python.exe"
    if not python.exists():
        python = Path(sys.executable)
    flags = 0
    if os.name == "nt":
        flags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | subprocess.CREATE_NO_WINDOW
        )
    with (
        (logs / f"{service.name}.log").open("ab") as out,
        (logs / f"{service.name}.err.log").open("ab") as err,
    ):
        proc = subprocess.Popen(  # noqa: S603
            [str(python), "-X", "utf8", "-u", "-m", "fx_trader", *service.args],
            cwd=root,
            stdout=out,
            stderr=err,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    return proc.pid


# {
#   "責務": {"kill_pid": "プロセスを終了する(Windowsはtaskkillで子も含めて)"},
#   "引数": {"pid": "プロセス番号"},
#   "戻り値": [],
#   "副作用": ["プロセスを終了する"]
# }
def kill_pid(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            check=False,
            creationflags=NO_WINDOW,
        )
    else:
        os.kill(pid, 9)


# {
#   "責務": {"watch_once": "停止または固まりのサービスを、1回だけ再起動する"},
#   "処理": ["statusで悪いものを選ぶ", "固まりは該当プロセスを終了してから起動する", "停止は起動だけ"],
#   "引数": {"services": "サービスの一覧", "procs": "プロセスの一覧", "fresh": "保存の新しさ", "kill": "終了の関数", "start": "起動の関数(Serviceを受ける)"},
#   "戻り値": ["(サービス名, 元の状態)のリスト"],
#   "副作用": ["killとstartを呼ぶ"]
# }
def watch_once(
    services: list[Service],
    procs: list[dict],
    fresh: list[Freshness],
    kill: Callable[[int], None],
    start: Callable[[Service], object],
) -> list[tuple[str, str]]:
    by_name = {s.name: s for s in services}
    acts = []
    for row in status(services, procs, fresh):
        if row.state in ("稼働", "先方停止"):
            continue
        for pid in row.pids:
            kill(pid)
        start(by_name[row.name])
        acts.append((row.name, row.state))
    return acts
