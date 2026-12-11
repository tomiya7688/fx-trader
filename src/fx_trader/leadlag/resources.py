# {
#   "責務": {"resources": "先行遅行の記録が他の処理の邪魔をしないように、優先度とCPUの数を抑える"},
#   "補足": ["設計は docs/features/lead-lag.md です", "失敗しても例外にせず、警告を残して続けます"]
# }
import ctypes
import logging
import os
import sys

_logger = logging.getLogger(__name__)

# Windowsの優先度の種類。最も低い(他の処理がある時だけ動く)
_IDLE_PRIORITY_CLASS = 0x40
# POSIXの優先度の値。大きいほど低い(19が最も低い)
_NICE_LOWEST = 19


# {
#   "責務": {"highest_cpu_bit": "CPUの割り当てのマスクから、最上位の1ビットだけを選ぶ"},
#   "処理": ["ビットが1つもなければ0を返す", "最上位の立っているビットの値だけを返す"],
#   "引数": {"mask": "プロセスが使えるCPUのマスク(ビットごとに1つのCPU)"},
#   "戻り値": {"bit": "最上位の1ビットの値。なければ0"}
# }
def highest_cpu_bit(mask: int) -> int:
    if mask <= 0:
        return 0
    return 1 << (mask.bit_length() - 1)


# {
#   "責務": {"_last_error": "Windowsの直前のエラー番号を返す(取れなければ0)"},
#   "処理": ["ctypesがエラー番号を持つ環境ならそれを返す", "持たなければ0を返す"],
#   "引数": [],
#   "戻り値": {"code": "エラー番号"}
# }
def _last_error() -> int:
    getter = getattr(ctypes, "get_last_error", None)
    return getter() if getter is not None else 0


# {
#   "責務": {"_load_kernel32": "Windowsのkernel32を読み、使う関数の型を決める"},
#   "処理": [
#     "エラー番号を取れるように読む",
#     "現在のプロセスの取得、優先度の設定、割り当てのマスクの取得と設定の型を決める"
#   ],
#   "引数": [],
#   "戻り値": {"kernel32": "Windowsのkernel32"},
#   "副作用": {"ctypes": "関数の引数と戻り値の型を設定する"}
# }
def _load_kernel32():
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.GetProcessAffinityMask.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    )
    kernel32.SetProcessAffinityMask.argtypes = (wintypes.HANDLE, ctypes.c_size_t)
    return kernel32


# {
#   "責務": {"_limit_windows": "Windowsで優先度を最も低くし、CPUを1つだけ使うようにする"},
#   "処理": [
#     "優先度を IDLE にする。失敗したら警告する",
#     "現在のCPUのマスクを読む。失敗したら警告して終える",
#     "マスクの最上位ビット1つだけを割り当てる。失敗したら警告する"
#   ],
#   "引数": {"kernel32": "Windowsのkernel32(差し替え可能)"},
#   "戻り値": [],
#   "副作用": {"process": "優先度と割り当てのマスクを変える"}
# }
def _limit_windows(kernel32) -> None:
    handle = kernel32.GetCurrentProcess()
    if not kernel32.SetPriorityClass(handle, _IDLE_PRIORITY_CLASS):
        _logger.warning("優先度を下げられません: %d", _last_error())
    process_mask = ctypes.pointer(ctypes.c_size_t())
    system_mask = ctypes.pointer(ctypes.c_size_t())
    if not kernel32.GetProcessAffinityMask(handle, process_mask, system_mask):
        _logger.warning("CPUの割り当てを読めません: %d", _last_error())
        return
    bit = highest_cpu_bit(process_mask.contents.value)
    if bit == 0:
        _logger.warning("使えるCPUが分からないため、割り当てを変えません")
        return
    if not kernel32.SetProcessAffinityMask(handle, bit):
        _logger.warning("CPUを1つにできません: %d", _last_error())


# {
#   "責務": {"_limit_posix": "POSIXで優先度を最も低くし、使えるCPUのうち最大番号の1つだけにする"},
#   "処理": [
#     "nice(19) を設定する。失敗したら警告する",
#     "sched_setaffinityがあれば、現在使えるCPUの最大番号だけにする。失敗したら警告する"
#   ],
#   "引数": {"module": "osの代わり(差し替え可能)"},
#   "戻り値": [],
#   "副作用": {"process": "優先度と割り当てを変える"}
# }
def _limit_posix(module) -> None:
    try:
        module.nice(_NICE_LOWEST)
    except OSError as error:
        _logger.warning("優先度を下げられません: %s", error)
    if not hasattr(module, "sched_setaffinity"):
        return
    try:
        cpus = module.sched_getaffinity(0)
        if cpus:
            module.sched_setaffinity(0, {max(cpus)})
    except OSError as error:
        _logger.warning("CPUを1つにできません: %s", error)


# {
#   "責務": {"limit_to_one_core_low_priority": "記録の処理を優先度最低・CPU1つだけにする"},
#   "処理": ["Windowsならkernel32で制限し、それ以外はPOSIXの呼び出しで制限する"],
#   "引数": [],
#   "戻り値": [],
#   "副作用": {"process": "優先度とCPUの割り当てを変える。失敗は警告だけ"}
# }
def limit_to_one_core_low_priority() -> None:
    if sys.platform == "win32":
        _limit_windows(_load_kernel32())
    else:
        _limit_posix(os)
