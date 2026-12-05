# {
#   "責務": {"xlag_forward_timing": "先行遅行の前向き確認の所要時間を、日・銘柄・処理の区分ごとに測る"},
#   "補足": [
#     "flow_xlag_forward_run をそのまま呼び、読み取りと計算の関数を時間の測定で包みます",
#     "結果の損益は指定した出力先へ書きます。本番の results/ を指定しないでください",
#     "保存のフォルダを指定しなければ、全部の日を計算して測ります",
#     "ピークのメモリは Windows だけで測ります。他の環境では null です"
#   ]
# }
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


# {
#   "責務": {"_peak_mb": "このプロセスのピークの作業セットをMBで返す"},
#   "処理": ["WindowsのAPIで読む。他の環境ではNoneを返す"],
#   "引数": {},
#   "戻り値": {"peak": "MB。測れなければNone"}
# }
def _peak_mb() -> float | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t)
            for name in ("peak", "now", "a", "b", "c", "d", "page", "peak_page")
        ]

    found = Counters()
    found.cb = ctypes.sizeof(found)
    kernel = ctypes.WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    if not kernel.K32GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(found), found.cb
    ):
        return None
    return found.peak / 1024 / 1024


# {
#   "責務": {"_timed": "関数を包み、経過時間とCPU時間と呼び出し回数を区分ごとに足す"},
#   "処理": ["呼び出しの前後の時計の差を足す"],
#   "引数": {"table": "区分ごとの合計", "name": "区分の名前", "func": "包む関数"},
#   "戻り値": {"wrapped": "同じ引数と戻り値の関数"}
# }
def _timed(table: dict, name: str, func):
    def wrapped(*args, **kwargs):
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            return func(*args, **kwargs)
        finally:
            cell = table.setdefault(name, {"wall_s": 0.0, "cpu_s": 0.0, "calls": 0})
            cell["wall_s"] += time.perf_counter() - wall
            cell["cpu_s"] += time.process_time() - cpu
            cell["calls"] += 1

    return wrapped


# {
#   "責務": {"main": "前向き確認を1回実行し、区分ごとの所要時間を書く"},
#   "処理": [
#     "前向き確認の台本を読み込み、米ドル円・先行側・追随側の読み取り、板の格子化、模擬を包む",
#     "追随側の読み取りは、板の格子化の時間を含みます。差し引いて読み取りだけの時間を出します",
#     "全体の時間とピークのメモリを足して書き出す"
#   ],
#   "引数": {},
#   "戻り値": [],
#   "副作用": ["前向き確認の結果と、時間の表のファイルを書きます"]
# }
def main() -> None:
    parser = argparse.ArgumentParser(description="先行遅行の前向き確認の所要時間を測ります")
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="前向きの結果の出力先")
    parser.add_argument("--timing", type=Path, required=True, help="時間の表の出力先")
    parser.add_argument("--cache", type=Path, help="日の保存のフォルダ。無指定は保存を使わず測る")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "forward", Path(__file__).with_name("flow_xlag_forward_run.py")
    )
    forward = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(forward)
    table: dict = {}
    forward._hist._usdjpy = _timed(table, "usdjpy_read", forward._hist._usdjpy)
    forward._lead = _timed(table, "lead_read", forward._lead)
    forward._follow = _timed(table, "follow_read_and_book", forward._follow)
    forward.xlag.standing_book = _timed(table, "book_grid", forward.xlag.standing_book)
    forward.xlag.trades_exit_wait = _timed(table, "simulate", forward.xlag.trades_exit_wait)
    sys.argv = [
        "forward",
        "--records",
        str(args.records),
        "--db",
        str(args.db),
        "--config",
        str(args.config),
        "--out",
        str(args.out),
    ]
    sys.argv += ["--cache", str(args.cache)] if args.cache else ["--no-cache"]
    wall, cpu = time.perf_counter(), time.process_time()
    forward.main()
    found = {
        "total_wall_s": time.perf_counter() - wall,
        "total_cpu_s": time.process_time() - cpu,
        "peak_mb": _peak_mb(),
        "parts": table,
    }
    args.timing.parent.mkdir(parents=True, exist_ok=True)
    args.timing.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(found, ensure_ascii=False))


if __name__ == "__main__":
    main()
