import os
import ctypes
import warnings
# must be set before torch initialises CUDA (deterministic cuBLAS workspace; review feasibility-[6])
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# User requested maximum experiment priority (2026-12-11). Apply in each new
# interpreter so subprocesses in every stage and resumed runs get the same policy.
# High is the highest ordinary scheduling class; Realtime can starve Windows I/O.
if os.name == "nt":
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    _kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    _kernel32.SetPriorityClass.restype = ctypes.c_int
    if not _kernel32.SetPriorityClass(_kernel32.GetCurrentProcess(), 0x80):
        warnings.warn(f"Could not set experiment High priority: {ctypes.get_last_error()}")
