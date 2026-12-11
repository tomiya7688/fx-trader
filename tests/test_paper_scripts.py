"""仮想取引の開始、停止、自動起動のスクリプトの確認。スクリプトは実行せず、内容を読む。"""

import codecs
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


# {
#   "責務": {"read_script": "スクリプトの内容を読む"},
#   "処理": ["scripts フォルダのファイルを読み、行の継続をつないで1行にする"],
#   "引数": {"name": "スクリプトの名前"},
#   "戻り値": {"text": "スクリプトの内容"}
# }
def read_script(name):
    text = (ROOT / "scripts" / name).read_text(encoding="utf-8-sig")
    return re.sub(r"`\r?\n\s*", "", text)


# {
#   "責務": {
#     "test_start_paper_script_runs_paper_hidden":
#       "開始のスクリプトが、仮想取引を画面なしで起動することを確かめる"
#   },
#   "処理": [
#     "起動の指定、画面の指定、標準エラーの行き先を調べる",
#     "この画面で実行する指定と、すぐ終わった場合の終了コードを調べる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_start_paper_script_runs_paper_hidden():
    text = read_script("start-paper.ps1")
    assert "param([switch]$Foreground)" in text
    [start] = re.findall(r"Start-Process .*", text)
    assert "-ArgumentList '-m', 'fx_trader', 'paper' " in start
    assert "-WindowStyle Hidden" in start
    assert "-WorkingDirectory $root" in start
    assert "-PassThru" in start
    assert '-RedirectStandardError "$logs/paper.err.log"' in start
    assert '$logs = "$root/data/logs"' in text
    assert re.search(r"& \$python -m fx_trader paper\s+exit \$LASTEXITCODE", text)
    # 5秒以内に終わった場合は、同じ終了コードで終わる
    assert re.search(
        r"if \(\$process\.WaitForExit\(5000\)\) \{[^{}]*exit \$process\.ExitCode\s+\}", text
    )


# {
#   "責務": {
#     "test_stop_paper_script_matches_only_paper":
#       "停止のスクリプトが、仮想取引の処理だけを選ぶことを確かめる"
#   },
#   "処理": [
#     "スクリプトの照合の式と処理番号のファイルを読む",
#     "他のコマンドの起動の行に当てて、仮想取引だけが一致することを調べる",
#     "処理番号と実行内容の両方が一致する場合だけ停止することを調べる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_stop_paper_script_matches_only_paper():
    text = read_script("stop-paper.ps1")
    assert '"$root/data/paper.pid"' in text
    [pattern] = re.findall(r"CommandLine -match '([^']+)'", text)
    assert pattern == r"-m\s+fx_trader\s+paper\s*$"
    starts = ('"E:/app/.venv/Scripts/python.exe" ', "pythonw.exe ")
    for start in starts:
        for other in ("paper", "record", "record-book", "paper-report", "backfill", "papers"):
            line = f"{start}-m fx_trader {other}"
            # PowerShellの-matchは、大文字と小文字を区別しない
            assert bool(re.search(pattern, line, re.IGNORECASE)) == (other == "paper"), line
    assert 'Get-CimInstance Win32_Process -Filter "ProcessId=$id"' in text
    assert re.search(
        r"if \(\$found -and \$found\.Name -match '\^pythonw\?\\\.exe\$' -and\s+"
        r"\$found\.CommandLine -match '[^']+'\) \{\s+Stop-Process -Id \$id\s",
        text,
    )
    assert text.count("Stop-Process") == 1


# {
#   "責務": {
#     "test_autostart_registers_five_tasks":
#       "自動起動が5つのタスクを登録し、解除も同じ一覧を使うことを確かめる"
#   },
#   "処理": [
#     "タスクの一覧の名前とコマンドを読む(見張りの対象は記録の4つで、仮想取引は含まない)",
#     "解除の部分と登録の部分が、同じ一覧を順に処理することを調べる",
#     "見張りだけを登録する指定が、解除の後で一覧を絞ることを調べる",
#     "-Only の指定が、解除の前に一覧を絞り、登録の後で開始することを調べる"
#   ],
#   "引数": [],
#   "戻り値": []
# }
def test_autostart_registers_five_tasks():
    text = read_script("register-autostart.ps1")
    assert re.findall(r"@\{ Name = '([^']+)'; Command = '([^']+)'", text) == [
        ("fx_trader-recorder", "record"),
        ("fx_trader-book", "record-book"),
        ("fx_trader-leadlag", "record-leadlag"),
        ("fx_trader-paper", "paper"),
        ("fx_trader-watch", "services watch price book leadlag --loop 60"),
    ]
    # 一覧の定義は1つ。後の代入は、同じ一覧を絞る -WatchOnly と -Only だけ
    assert re.findall(r"\$tasks\s*=\s*(\S+)", text) == ["@(", "$tasks", "$tasks"]
    assert "[string[]]$Only" in text.split("$ErrorActionPreference")[0]
    head, rest = text.split("if ($Remove) {", 1)
    assert "if ($Only) { $tasks = $tasks | Where-Object { $_.Name -in $Only } }" in head
    remove, register = rest.split("exit 0", 1)
    for part, call in ((remove, "Unregister-ScheduledTask"), (register, "Register-ScheduledTask")):
        assert part.count("foreach ($task in $tasks) {") == 1
        assert call in part.split("foreach ($task in $tasks) {")[1]
    assert '-Argument "-m fx_trader $($task.Command)"' in register
    assert "if ($WatchOnly) { $tasks = $tasks | Where-Object" in register
    assert "if ($name -eq 'fx_trader-watch' -or $Only) { Start-ScheduledTask -TaskName $name }" in (
        register
    )


# {
#   "責務": {
#     "test_powershell_scripts_start_with_bom":
#       "Windows PowerShell 5.1 でも日本語を読めるように、BOMがあることを確かめる"
#   },
#   "処理": ["全部のスクリプトの先頭のバイトを調べる"],
#   "引数": {"name": "スクリプトの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize("name", sorted(path.name for path in (ROOT / "scripts").glob("*.ps1")))
def test_powershell_scripts_start_with_bom(name):
    assert (ROOT / "scripts" / name).read_bytes().startswith(codecs.BOM_UTF8)


# {
#   "責務": {
#     "test_start_scripts_keep_process_handle":
#       "Windows PowerShell 5.1 で、すぐ終わった処理の終了コードが空にならないことを確かめる"
#   },
#   "処理": ["開始のスクリプトが、待つ前に処理のHandleを参照していることを調べる"],
#   "引数": {"name": "開始のスクリプトの名前"},
#   "戻り値": []
# }
@pytest.mark.parametrize(
    "name",
    sorted(
        path.name
        for path in (ROOT / "scripts").glob("start-*.ps1")
        if "WaitForExit(" in path.read_text(encoding="utf-8-sig")
    ),
)
def test_start_scripts_keep_process_handle(name):
    text = (ROOT / "scripts" / name).read_text(encoding="utf-8-sig")
    handle = text.find("$null = $process.Handle")
    assert 0 <= handle < text.find("$process.WaitForExit(")
