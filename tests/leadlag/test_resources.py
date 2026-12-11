"""記録の資源の制限の確認。実際のOSの優先度や割り当ては変えず、呼び出しを差し替えて調べる。"""

import logging

from fx_trader.leadlag import resources


# {
#   "責務": {"FakeKernel32": "Windowsの呼び出しを記録だけする代わりの物"},
#   "フィールド": {
#     "affinity": "GetProcessAffinityMaskが返すマスク",
#     "priority_ok": "SetPriorityClassの成否",
#     "affinity_ok": "GetProcessAffinityMaskの成否",
#     "calls": "呼ばれた関数と引数の記録"
#   }
# }
class FakeKernel32:
    def __init__(self, affinity: int, priority_ok: bool = True, affinity_ok: bool = True):
        self.affinity = affinity
        self.priority_ok = priority_ok
        self.affinity_ok = affinity_ok
        self.calls: list[tuple] = []

    def GetCurrentProcess(self):
        return 77

    def SetPriorityClass(self, handle, priority):
        self.calls.append(("SetPriorityClass", handle, priority))
        return self.priority_ok

    def GetProcessAffinityMask(self, handle, process_mask, system_mask):
        self.calls.append(("GetProcessAffinityMask", handle))
        process_mask.contents.value = self.affinity
        system_mask.contents.value = self.affinity
        return self.affinity_ok

    def SetProcessAffinityMask(self, handle, mask):
        self.calls.append(("SetProcessAffinityMask", handle, mask))
        return True


# {
#   "責務": {"FakePosixOs": "POSIXのosの呼び出しを記録だけする代わりの物(割り当てあり)"},
#   "フィールド": {
#     "cpus": "sched_getaffinityが返すCPU番号",
#     "nice_error": "niceを失敗させるか",
#     "calls": "呼ばれた記録"
#   }
# }
class FakePosixOs:
    def __init__(self, cpus: set[int], nice_error: bool = False):
        self.cpus = cpus
        self.nice_error = nice_error
        self.calls: list[tuple] = []

    def nice(self, increment):
        self.calls.append(("nice", increment))
        if self.nice_error:
            raise OSError("nice failed")

    def sched_getaffinity(self, pid):
        self.calls.append(("sched_getaffinity", pid))
        return set(self.cpus)

    def sched_setaffinity(self, pid, cpus):
        self.calls.append(("sched_setaffinity", pid, set(cpus)))


# {
#   "責務": {"FakePosixNoAffinity": "割り当ての呼び出しがないOSの代わりの物"},
#   "フィールド": {"calls": "呼ばれた記録"}
# }
class FakePosixNoAffinity:
    def __init__(self):
        self.calls: list[tuple] = []

    def nice(self, increment):
        self.calls.append(("nice", increment))


# {
#   "責務": {"test_highest_cpu_bit_picks_top_bit": "マスクの最上位ビット1つを選ぶことを確かめる"},
#   "処理": ["ビットが複数ある、1つだけ、0、大きい値の場合を調べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_highest_cpu_bit_picks_top_bit() -> None:
    assert resources.highest_cpu_bit(0b1011) == 0b1000
    assert resources.highest_cpu_bit(0b1) == 0b1
    assert resources.highest_cpu_bit(0) == 0
    assert resources.highest_cpu_bit((1 << 63) | 1) == 1 << 63


# {
#   "責務": {"test_windows_sets_idle_and_one_core": "Windowsで優先度を下げ、1コアだけにする"},
#   "処理": ["偽のカーネルで呼び出しを記録し、優先度と割り当てのマスクを調べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_windows_sets_idle_and_one_core() -> None:
    fake = FakeKernel32(affinity=0b1011)
    resources._limit_windows(fake)
    assert ("SetPriorityClass", 77, 0x40) in fake.calls
    assert ("SetProcessAffinityMask", 77, 0b1000) in fake.calls


# {
#   "責務": {"test_windows_failure_only_warns": "優先度の失敗は警告だけで、割り当てを続ける"},
#   "処理": ["SetPriorityClassを失敗させ、例外なしで割り当ての呼び出しまで進むことを調べる"],
#   "引数": {"caplog": "警告の記録"},
#   "戻り値": []
# }
def test_windows_failure_only_warns(caplog) -> None:
    fake = FakeKernel32(affinity=0b10, priority_ok=False)
    with caplog.at_level(logging.WARNING, logger=resources.__name__):
        resources._limit_windows(fake)
    assert ("SetProcessAffinityMask", 77, 0b10) in fake.calls
    assert any(record.levelno == logging.WARNING for record in caplog.records)


# {
#   "責務": {"test_windows_affinity_read_failure_skips_set": "マスクを読めなければ変えない"},
#   "処理": ["GetProcessAffinityMaskを失敗させ、Setを呼ばないことを調べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_windows_affinity_read_failure_skips_set() -> None:
    fake = FakeKernel32(affinity=0b10, affinity_ok=False)
    resources._limit_windows(fake)
    assert not any(call[0] == "SetProcessAffinityMask" for call in fake.calls)


# {
#   "責務": {"test_posix_nice_and_highest_cpu": "POSIXで優先度19と最大番号の1コアにする"},
#   "処理": ["偽のosで呼び出しを記録し、nice(19)とsched_setaffinityの値を調べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_posix_nice_and_highest_cpu() -> None:
    fake = FakePosixOs(cpus={0, 2, 5})
    resources._limit_posix(fake)
    assert ("nice", 19) in fake.calls
    assert ("sched_setaffinity", 0, {5}) in fake.calls


# {
#   "責務": {"test_posix_without_affinity_only_nice": "割り当てがないOSは優先度だけ下げる"},
#   "処理": ["sched_getaffinityのない偽のosで、niceだけ呼ばれることを調べる"],
#   "引数": [],
#   "戻り値": []
# }
def test_posix_without_affinity_only_nice() -> None:
    fake = FakePosixNoAffinity()
    resources._limit_posix(fake)
    assert fake.calls == [("nice", 19)]


# {
#   "責務": {"test_posix_nice_error_is_not_raised": "優先度の失敗は例外にせず警告を出す"},
#   "処理": ["niceを失敗させ、例外なしで続くことを調べる"],
#   "引数": {"caplog": "警告の記録"},
#   "戻り値": []
# }
def test_posix_nice_error_is_not_raised(caplog) -> None:
    fake = FakePosixOs(cpus={0, 1}, nice_error=True)
    with caplog.at_level(logging.WARNING, logger=resources.__name__):
        resources._limit_posix(fake)
    assert ("sched_setaffinity", 0, {1}) in fake.calls
    assert any(record.levelno == logging.WARNING for record in caplog.records)
