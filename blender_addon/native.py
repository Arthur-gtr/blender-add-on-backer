"""Native ctypes bridge to the TurboBake C++20/Vulkan shared library."""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

TB_OK = 0

DEVICE_TYPE_NAMES = {
    0: "Other",
    1: "Integrated GPU",
    2: "Discrete GPU",
    3: "Virtual GPU",
    4: "CPU (Software Vulkan)",
}


class TbVersion(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_uint32),
        ("minor", ctypes.c_uint32),
        ("patch", ctypes.c_uint32),
    ]


class TbInitDesc(ctypes.Structure):
    _fields_ = [
        ("shader_dir", ctypes.c_char_p),
        ("enable_validation", ctypes.c_uint32),
        ("prefer_cpu_device", ctypes.c_uint32),
    ]


class TbDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 256),
        ("device_type", ctypes.c_int32),
        ("api_version_major", ctypes.c_uint32),
        ("api_version_minor", ctypes.c_uint32),
        ("api_version_patch", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    device_type: str
    api_version: str
    vendor_id: int


class TurboBakeError(RuntimeError):
    """Raised when the native TurboBake library reports an error."""


def _resolve_library_path() -> Path:
    env_override = os.environ.get("TURBOBAKE_LIB_PATH")
    if env_override:
        return Path(env_override)

    addon_dir = Path(__file__).resolve().parent
    system = platform.system().lower()
    machine = platform.machine().lower()

    if machine not in ("x86_64", "amd64"):
        raise TurboBakeError(f"Unsupported CPU architecture: {platform.machine()}")

    if system == "linux":
        return addon_dir / "bin" / "linux_x64" / "libturbobake.so"
    if system == "windows":
        return addon_dir / "bin" / "win_x64" / "turbobake.dll"

    raise TurboBakeError(f"Unsupported operating system: {platform.system()}")


def _resolve_shader_dir() -> Path:
    env_override = os.environ.get("TURBOBAKE_SHADER_DIR")
    if env_override:
        return Path(env_override)
    return Path(__file__).resolve().parent / "shaders"


class TurboBakeEngine:
    """Manages the lifetime of the native library and Vulkan compute context."""

    def __init__(self, enable_validation: bool = False, prefer_cpu: bool = False) -> None:
        self._lib_path = _resolve_library_path()
        self._shader_dir = _resolve_shader_dir()

        if not self._lib_path.is_file():
            raise TurboBakeError(f"Native library not found: {self._lib_path}")

        self._lib = ctypes.CDLL(str(self._lib_path))
        self._configure_signatures()

        self._ctx = ctypes.c_void_p()
        desc = TbInitDesc(
            shader_dir=str(self._shader_dir).encode("utf-8"),
            enable_validation=1 if enable_validation else 0,
            prefer_cpu_device=1 if prefer_cpu else 0,
        )
        res = self._lib.tb_init_vulkan(ctypes.byref(desc), ctypes.byref(self._ctx))
        if res != TB_OK or not self._ctx:
            code_str = self._result_str(res)
            raise TurboBakeError(f"Vulkan initialization failed ({code_str})")

    def _configure_signatures(self) -> None:
        lib = self._lib
        lib.tb_get_version.argtypes = []
        lib.tb_get_version.restype = TbVersion

        lib.tb_result_to_string.argtypes = [ctypes.c_int32]
        lib.tb_result_to_string.restype = ctypes.c_char_p

        lib.tb_init_vulkan.argtypes = [
            ctypes.POINTER(TbInitDesc),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tb_init_vulkan.restype = ctypes.c_int32

        lib.tb_shutdown_vulkan.argtypes = [ctypes.c_void_p]
        lib.tb_shutdown_vulkan.restype = None

        lib.tb_get_device_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(TbDeviceInfo)]
        lib.tb_get_device_info.restype = ctypes.c_int32

        lib.tb_get_last_error.argtypes = [ctypes.c_void_p]
        lib.tb_get_last_error.restype = ctypes.c_char_p

        lib.tb_test_compute.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.tb_test_compute.restype = ctypes.c_int32

    def _result_str(self, code: int) -> str:
        raw = self._lib.tb_result_to_string(code)
        return raw.decode("utf-8", errors="replace") if raw else f"code={code}"

    def _last_error(self) -> str:
        if not self._ctx:
            return ""
        raw = self._lib.tb_get_last_error(self._ctx)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def get_version(self) -> Tuple[int, int, int]:
        ver = self._lib.tb_get_version()
        return (int(ver.major), int(ver.minor), int(ver.patch))

    def get_device_info(self) -> DeviceInfo:
        info = TbDeviceInfo()
        res = self._lib.tb_get_device_info(self._ctx, ctypes.byref(info))
        if res != TB_OK:
            raise TurboBakeError(f"tb_get_device_info failed ({self._result_str(res)})")
        return DeviceInfo(
            name=info.device_name.decode("utf-8", errors="replace"),
            device_type=DEVICE_TYPE_NAMES.get(int(info.device_type), "Unknown"),
            api_version=(
                f"{info.api_version_major}.{info.api_version_minor}.{info.api_version_patch}"
            ),
            vendor_id=int(info.vendor_id),
        )

    def run_compute_test(self, width: int, height: int) -> Tuple[np.ndarray, float]:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive integers")

        pixels = np.empty((height, width, 4), dtype=np.float32, order="C")
        elapsed_ms = ctypes.c_double(0.0)

        res = self._lib.tb_test_compute(
            self._ctx,
            ctypes.c_uint32(width),
            ctypes.c_uint32(height),
            pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(elapsed_ms),
        )
        if res != TB_OK:
            detail = self._last_error()
            msg = f"tb_test_compute failed ({self._result_str(res)})"
            if detail:
                msg = f"{msg}: {detail}"
            raise TurboBakeError(msg)

        return pixels, float(elapsed_ms.value)

    def shutdown(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.tb_shutdown_vulkan(self._ctx)
            self._ctx = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.shutdown()
        except Exception:
            pass


_DEFAULT_ENGINE: Optional[TurboBakeEngine] = None
_DEFAULT_INIT_ERROR: Optional[str] = None


def get_engine() -> Tuple[Optional[TurboBakeEngine], Optional[str]]:
    global _DEFAULT_ENGINE, _DEFAULT_INIT_ERROR
    if _DEFAULT_ENGINE is None and _DEFAULT_INIT_ERROR is None:
        try:
            _DEFAULT_ENGINE = TurboBakeEngine()
        except Exception as exc:
            _DEFAULT_INIT_ERROR = str(exc)
    return _DEFAULT_ENGINE, _DEFAULT_INIT_ERROR


def reinit_engine() -> Tuple[Optional[TurboBakeEngine], Optional[str]]:
    shutdown_engine()
    return get_engine()


def shutdown_engine() -> None:
    global _DEFAULT_ENGINE, _DEFAULT_INIT_ERROR
    if _DEFAULT_ENGINE is not None:
        _DEFAULT_ENGINE.shutdown()
        _DEFAULT_ENGINE = None
    _DEFAULT_INIT_ERROR = None
