"""指定のプロセスにデバッガとして付き、強制終了の場所と終了コードを記録します(Windows x64)。

テストが全部合格した後に、プロセスがネイティブコードの強制終了で落ちる原因を特定するための道具です。
このPCはWindowsのエラー報告が無効で、落ちた場所が残らないため、自分で記録します。
使い方: `python scripts/ops/exit_crash_probe.py <プロセス番号> <記録の場所>`(付け終えると ready を出します)。
`--wait <記録の場所>` は、終了コードの行が書かれるまで待ちます。
"""

import ctypes
import sys
import time
from ctypes import wintypes
from pathlib import Path

EXCEPTION_EVENT, CREATE_PROCESS_EVENT, EXIT_PROCESS_EVENT, LOAD_DLL_EVENT = 1, 3, 5, 6
BREAKPOINT = 0x80000003
FAIL_FAST = 0xC0000409
DBG_CONTINUE, DBG_NOT_HANDLED = 0x00010002, 0x80010001
# x64のCONTEXT構造体の大きさと、使う欄の位置
CONTEXT_SIZE, FLAGS_AT, RSP_AT, RIP_AT = 1232, 0x30, 0x98, 0xF8
CONTEXT_CONTROL = 0x100001
# 呼び出し元の候補を探すスタックの読み取りの上限と、記録する行の上限
STACK_BYTES, STACK_LINES = 256 * 1024, 60
PAGE = 4096


# {
#   "責務": {"DebugEvent": "デバッグの出来事1件の受け皿"},
#   "フィールド": {"code": "種類", "pid": "プロセス番号", "tid": "スレッド番号", "u": "種類ごとの中身"}
# }
class DebugEvent(ctypes.Structure):
    _fields_ = [
        ("code", wintypes.DWORD),
        ("pid", wintypes.DWORD),
        ("tid", wintypes.DWORD),
        ("u", ctypes.c_uint64 * 20),
    ]


# {
#   "責務": {"ModuleInfo": "読み込み済みのDLLの範囲の受け皿"},
#   "フィールド": {"base": "先頭の番地", "size": "大きさ", "entry": "開始の番地"}
# }
class ModuleInfo(ctypes.Structure):
    _fields_ = [("base", ctypes.c_void_p), ("size", wintypes.DWORD), ("entry", ctypes.c_void_p)]


# {
#   "責務": {"kernel": "引数と戻り値の型を決めたkernel32を返す"},
#   "引数": {},
#   "戻り値": ["kernel32"]
# }
def kernel():
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    handle, dword, ptr = wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p
    k.OpenProcess.restype = k.OpenThread.restype = handle
    k.CloseHandle.argtypes = [handle]
    k.GetThreadContext.argtypes = [handle, ptr]
    k.ReadProcessMemory.argtypes = [handle, ptr, ptr, ctypes.c_size_t, ptr]
    k.K32EnumProcessModulesEx.argtypes = [handle, ptr, dword, ptr, dword]
    k.K32GetModuleInformation.argtypes = [handle, handle, ptr, dword]
    k.K32GetModuleFileNameExW.argtypes = [handle, handle, wintypes.LPWSTR, dword]
    return k


# {
#   "責務": {"modules": "対象のプロセスに読み込まれたDLLの範囲と名前を返す"},
#   "引数": {"k": "kernel32", "process": "プロセスのハンドル"},
#   "戻り値": ["(先頭, 末尾, 名前)の一覧"]
# }
def modules(k, process) -> list[tuple[int, int, str]]:
    handles = (wintypes.HANDLE * 2048)()
    needed = wintypes.DWORD()
    if not k.K32EnumProcessModulesEx(
        process, handles, ctypes.sizeof(handles), ctypes.byref(needed), 3
    ):
        return []
    found = []
    for h in handles[: min(needed.value // ctypes.sizeof(wintypes.HANDLE), len(handles))]:
        info, name = ModuleInfo(), ctypes.create_unicode_buffer(520)
        k.K32GetModuleInformation(process, h, ctypes.byref(info), ctypes.sizeof(info))
        k.K32GetModuleFileNameExW(process, h, name, len(name))
        # 記録に利用者名などの場所が残らないように、末尾の2段だけにする
        short = "/".join(Path(name.value).parts[-2:])
        found.append((info.base or 0, (info.base or 0) + info.size, short))
    return found


# {
#   "責務": {"place": "番地を「DLL名+位置」にする"},
#   "引数": {"found": "DLLの一覧", "address": "番地"},
#   "戻り値": ["文字列。どのDLLでもなければNone"]
# }
def place(found: list[tuple[int, int, str]], address: int) -> str | None:
    for low, high, name in found:
        if low <= address < high:
            return f"{name}+0x{address - low:X}"
    return None


# {
#   "責務": {"stack": "落ちたスレッドのスタックから、DLLの中を指す値を上から拾う"},
#   "処理": ["正確な巻き戻しではない。呼び出し元の候補として、同じ位置の重複を除いて返す"],
#   "引数": {"k": "kernel32", "process": "プロセスのハンドル", "tid": "スレッド番号", "found": "DLLの一覧"},
#   "戻り値": ["「DLL名+位置」の一覧"]
# }
def stack(k, process, tid: int, found: list[tuple[int, int, str]]) -> list[str]:
    thread = k.OpenThread(0x0008 | 0x0040, False, tid)
    raw = ctypes.create_string_buffer(CONTEXT_SIZE + 16)
    at = (ctypes.addressof(raw) + 15) & ~15  # CONTEXTは16バイト境界が必要
    ctypes.c_uint32.from_address(at + FLAGS_AT).value = CONTEXT_CONTROL
    ok = k.GetThreadContext(thread, at)
    k.CloseHandle(thread)
    if not ok:
        return []
    top = ctypes.c_uint64.from_address(at + RSP_AT).value
    lines = [place(found, ctypes.c_uint64.from_address(at + RIP_AT).value) or "?"]
    # ページの境界までずつ読む。浅いスタックは底の先が読めず、まとめて読むと1件も取れないため
    at_byte = top
    while at_byte < top + STACK_BYTES:
        size = PAGE - at_byte % PAGE
        chunk = (ctypes.c_uint64 * (size // 8))()
        if not k.ReadProcessMemory(process, at_byte, chunk, size, None):
            break
        at_byte += size
        for value in chunk:
            name = place(found, value)
            if name and name not in lines:
                lines.append(name)
                if len(lines) >= STACK_LINES:
                    return lines
    return lines


# {
#   "責務": {"watch": "プロセスに付き、強制終了の場所と終了コードを記録の場所へ足す"},
#   "処理": [
#     "付けた時の区切り(ブレークポイント)だけを処理済みにし、他の例外は対象へ返す",
#     "処理されない例外と強制終了(0xC0000409)だけを記録する"
#   ],
#   "引数": {"pid": "対象のプロセス番号", "out": "記録の場所"},
#   "戻り値": [],
#   "副作用": ["対象のプロセスを出来事のたびに短く止めます。道具が落ちても対象は終了させません"],
#   "エラー": ["付けられない場合はOSError"]
# }
def watch(pid: int, out: Path) -> None:
    k = kernel()
    if not k.DebugActiveProcess(pid):
        raise ctypes.WinError(ctypes.get_last_error())
    k.DebugSetProcessKillOnExit(False)
    process = k.OpenProcess(0x0400 | 0x0010, False, pid)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"watch pid={pid}\n", encoding="utf-8")
    print("ready", flush=True)
    event = DebugEvent()
    while k.WaitForDebugEvent(ctypes.byref(event), 0xFFFFFFFF):
        status, lines = DBG_CONTINUE, []
        data = ctypes.addressof(event.u)
        if event.code == EXCEPTION_EVENT:
            code = ctypes.c_uint32.from_address(data).value
            first = ctypes.c_uint32.from_address(data + 152).value
            if code != BREAKPOINT:
                status = DBG_NOT_HANDLED
            if code == FAIL_FAST or (not first and code != BREAKPOINT):
                found = modules(k, process)
                address = ctypes.c_uint64.from_address(data + 16).value
                param = ctypes.c_uint64.from_address(data + 32).value
                lines.append(
                    f"exception code=0x{code:08X} first={first} param0={param} "
                    f"at={place(found, address)}"
                )
                lines.append("stack: " + " | ".join(stack(k, process, event.tid, found)))
        elif event.code in (CREATE_PROCESS_EVENT, LOAD_DLL_EVENT):
            file = ctypes.c_void_p.from_address(data).value
            if file:
                k.CloseHandle(file)
        elif event.code == EXIT_PROCESS_EVENT:
            lines.append(f"exit code=0x{ctypes.c_uint32.from_address(data).value:08X}")
        if lines:
            with out.open("a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        k.ContinueDebugEvent(event.pid, event.tid, status)
        if event.code == EXIT_PROCESS_EVENT:
            return


# {
#   "責務": {"wait": "終了コードの行が書かれるまで、短い間隔で確かめる"},
#   "引数": {"out": "記録の場所", "limit_s": "待つ上限の秒"},
#   "戻り値": ["書かれれば0、上限を超えれば1"]
# }
def wait(out: Path, limit_s: float = 30.0) -> int:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if out.exists() and "exit code=" in out.read_text(encoding="utf-8"):
            return 0
        time.sleep(0.05)
    return 1


if __name__ == "__main__":
    if sys.argv[1] == "--wait":
        sys.exit(wait(Path(sys.argv[2])))
    watch(int(sys.argv[1]), Path(sys.argv[2]))
