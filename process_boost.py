import sys
import ctypes
import psutil


class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", ctypes.c_ulong),
                ("ControlMask", ctypes.c_ulong),
                ("StateMask", ctypes.c_ulong)]


def boost_process():
    if sys.platform != "win32":
        return
    try:
        psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
        s = PROCESS_POWER_THROTTLING_STATE(1, 1, 0)
        k = ctypes.windll.kernel32
        ok = k.SetProcessInformation(k.GetCurrentProcess(), 4,
                                     ctypes.byref(s), ctypes.sizeof(s))
    except Exception as e:
        print("Error: ", e)