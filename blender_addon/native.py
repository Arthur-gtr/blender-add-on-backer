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

TB_MAP_AMBIENT_OCCLUSION = 0
TB_MAP_NORMAL_TANGENT = 1
TB_MAP_CURVATURE = 2
TB_MAP_MATERIAL_ID = 3
TB_MAP_CHANNEL_PACK = 4
TB_MAP_HEIGHT = 5

TB_NORMAL_OPENGL = 0
TB_NORMAL_DIRECTX = 1

TB_CHAN_ZERO = 0
TB_CHAN_ONE = 1
TB_CHAN_AMBIENT_OCCLUSION = 2
TB_CHAN_CURVATURE = 3
TB_CHAN_HEIGHT = 4
TB_CHAN_MATERIAL_ID_R = 5
TB_CHAN_MATERIAL_ID_G = 6
TB_CHAN_MATERIAL_ID_B = 7

TB_JOB_PENDING = 0
TB_JOB_RUNNING = 1
TB_JOB_COMPLETED = 2
TB_JOB_CANCELLED = 3
TB_JOB_FAILED = 4

TB_FORMAT_PNG_16 = 0
TB_FORMAT_PNG_8_DITHERED = 1
TB_FORMAT_EXR_32 = 2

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


class TbMeshDesc(ctypes.Structure):
    _fields_ = [
        ("positions", ctypes.POINTER(ctypes.c_float)),
        ("normals", ctypes.POINTER(ctypes.c_float)),
        ("uvs", ctypes.POINTER(ctypes.c_float)),
        ("indices", ctypes.POINTER(ctypes.c_uint32)),
        ("vertex_count", ctypes.c_uint32),
        ("index_count", ctypes.c_uint32),
        ("face_material_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("face_group_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("material_colors", ctypes.POINTER(ctypes.c_float)),
        ("material_color_count", ctypes.c_uint32),
    ]


class TbBakeDesc(ctypes.Structure):
    _fields_ = [
        ("map_type", ctypes.c_int32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("samples_per_texel", ctypes.c_uint32),
        ("msaa_samples", ctypes.c_uint32),
        ("max_distance", ctypes.c_float),
        ("ray_bias", ctypes.c_float),
        ("cage_extrusion", ctypes.c_float),
        ("max_ray_distance", ctypes.c_float),
        ("padding_pixels", ctypes.c_uint32),
        ("output_format", ctypes.c_int32),
        ("output_path", ctypes.c_char_p),
        ("normal_space", ctypes.c_int32),
        ("curvature_radius", ctypes.c_float),
        ("curvature_strength", ctypes.c_float),
        ("match_by_group", ctypes.c_uint32),
        ("channel_r", ctypes.c_int32),
        ("channel_g", ctypes.c_int32),
        ("channel_b", ctypes.c_int32),
        ("channel_a", ctypes.c_int32),
        ("channel_invert_mask", ctypes.c_uint32),
        ("skew_map", ctypes.POINTER(ctypes.c_float)),
        ("skew_width", ctypes.c_uint32),
        ("skew_height", ctypes.c_uint32),
        ("offset_map", ctypes.POINTER(ctypes.c_float)),
        ("offset_width", ctypes.c_uint32),
        ("offset_height", ctypes.c_uint32),
    ]


class TbJobStatus(ctypes.Structure):
    _fields_ = [
        ("state", ctypes.c_int32),
        ("progress", ctypes.c_float),
        ("error_code", ctypes.c_int32),
        ("elapsed_ms", ctypes.c_double),
        ("stage", ctypes.c_char * 64),
        ("error_message", ctypes.c_char * 256),
    ]


@dataclass(frozen=True)
class DeviceInfo:
    name: str
    device_type: str
    api_version: str
    vendor_id: int


@dataclass(frozen=True)
class JobStatus:
    state: int
    progress: float
    error_code: int
    elapsed_ms: float
    stage: str
    error_message: str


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


def _make_mesh_desc(
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: Optional[np.ndarray],
    indices: np.ndarray,
    face_material_ids: Optional[np.ndarray] = None,
    face_group_ids: Optional[np.ndarray] = None,
    material_colors: Optional[np.ndarray] = None,
) -> tuple[TbMeshDesc, tuple[np.ndarray, ...]]:
    pos_c = np.ascontiguousarray(positions, dtype=np.float32)
    nrm_c = np.ascontiguousarray(normals, dtype=np.float32)
    idx_c = np.ascontiguousarray(indices, dtype=np.uint32)
    keepalive: list[np.ndarray] = [pos_c, nrm_c, idx_c]

    uv_ptr = ctypes.POINTER(ctypes.c_float)()
    if uvs is not None:
        uv_c = np.ascontiguousarray(uvs, dtype=np.float32)
        keepalive.append(uv_c)
        uv_ptr = uv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    mat_ptr = ctypes.POINTER(ctypes.c_uint32)()
    if face_material_ids is not None:
        mat_c = np.ascontiguousarray(face_material_ids, dtype=np.uint32)
        keepalive.append(mat_c)
        mat_ptr = mat_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    grp_ptr = ctypes.POINTER(ctypes.c_uint32)()
    if face_group_ids is not None:
        grp_c = np.ascontiguousarray(face_group_ids, dtype=np.uint32)
        keepalive.append(grp_c)
        grp_ptr = grp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))

    col_ptr = ctypes.POINTER(ctypes.c_float)()
    col_count = 0
    if material_colors is not None and material_colors.size > 0:
        col_c = np.ascontiguousarray(material_colors, dtype=np.float32)
        keepalive.append(col_c)
        col_ptr = col_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        col_count = col_c.size // 3

    vertex_count = pos_c.size // 3
    index_count = idx_c.size

    desc = TbMeshDesc(
        positions=pos_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        normals=nrm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        uvs=uv_ptr,
        indices=idx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        vertex_count=ctypes.c_uint32(vertex_count),
        index_count=ctypes.c_uint32(index_count),
        face_material_ids=mat_ptr,
        face_group_ids=grp_ptr,
        material_colors=col_ptr,
        material_color_count=ctypes.c_uint32(col_count),
    )
    return desc, tuple(keepalive)


def _make_bake_desc(
    *,
    map_type: int,
    width: int,
    height: int,
    samples_per_texel: int,
    msaa_samples: int,
    max_distance: float,
    ray_bias: float,
    cage_extrusion: float,
    max_ray_distance: float,
    padding_pixels: int,
    output_format: int,
    output_path: str,
    normal_space: int,
    curvature_radius: float,
    curvature_strength: float,
    match_by_group: bool,
    channel_r: int,
    channel_g: int,
    channel_b: int,
    channel_a: int,
    channel_invert_mask: int,
    skew_map: Optional[np.ndarray],
    offset_map: Optional[np.ndarray],
) -> tuple[TbBakeDesc, tuple[object, ...]]:
    keepalive: list[object] = []
    out_path_bytes = output_path.encode("utf-8") if output_path else None
    if out_path_bytes is not None:
        keepalive.append(out_path_bytes)

    skew_ptr = ctypes.POINTER(ctypes.c_float)()
    skew_w = 0
    skew_h = 0
    if skew_map is not None and skew_map.ndim == 2 and skew_map.size > 0:
        skew_c = np.ascontiguousarray(skew_map, dtype=np.float32)
        keepalive.append(skew_c)
        skew_ptr = skew_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        skew_h, skew_w = int(skew_c.shape[0]), int(skew_c.shape[1])

    offset_ptr = ctypes.POINTER(ctypes.c_float)()
    offset_w = 0
    offset_h = 0
    if offset_map is not None and offset_map.ndim == 2 and offset_map.size > 0:
        offset_c = np.ascontiguousarray(offset_map, dtype=np.float32)
        keepalive.append(offset_c)
        offset_ptr = offset_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        offset_h, offset_w = int(offset_c.shape[0]), int(offset_c.shape[1])

    desc = TbBakeDesc(
        map_type=map_type,
        width=width,
        height=height,
        samples_per_texel=samples_per_texel,
        msaa_samples=msaa_samples,
        max_distance=max_distance,
        ray_bias=ray_bias,
        cage_extrusion=cage_extrusion,
        max_ray_distance=max_ray_distance,
        padding_pixels=padding_pixels,
        output_format=output_format,
        output_path=out_path_bytes,
        normal_space=normal_space,
        curvature_radius=curvature_radius,
        curvature_strength=curvature_strength,
        match_by_group=1 if match_by_group else 0,
        channel_r=channel_r,
        channel_g=channel_g,
        channel_b=channel_b,
        channel_a=channel_a,
        channel_invert_mask=channel_invert_mask,
        skew_map=skew_ptr,
        skew_width=skew_w,
        skew_height=skew_h,
        offset_map=offset_ptr,
        offset_width=offset_w,
        offset_height=offset_h,
    )
    return desc, tuple(keepalive)


class BakeJob:
    """Handle to an asynchronous native GPU bake job."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: ctypes.c_void_p,
        width: int,
        height: int,
        map_type: int,
        output_path: str,
    ) -> None:
        self._lib = lib
        self._handle = handle
        self.width = width
        self.height = height
        self.map_type = map_type
        self.output_path = output_path

    def get_status(self) -> JobStatus:
        st = TbJobStatus()
        res = self._lib.tb_bake_get_status(self._handle, ctypes.byref(st))
        if res != TB_OK:
            raise TurboBakeError(f"tb_bake_get_status failed (code={res})")
        return JobStatus(
            state=int(st.state),
            progress=float(st.progress),
            error_code=int(st.error_code),
            elapsed_ms=float(st.elapsed_ms),
            stage=st.stage.decode("utf-8", errors="replace"),
            error_message=st.error_message.decode("utf-8", errors="replace"),
        )

    def cancel(self) -> None:
        if self._handle:
            self._lib.tb_bake_cancel(self._handle)

    def wait(self) -> None:
        if self._handle:
            self._lib.tb_bake_wait(self._handle)

    def get_pixels(self) -> np.ndarray:
        pixels = np.empty((self.height, self.width, 4), dtype=np.float32, order="C")
        res = self._lib.tb_bake_get_pixels(
            self._handle,
            pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(pixels.size),
        )
        if res != TB_OK:
            raise TurboBakeError(f"tb_bake_get_pixels failed (code={res})")
        return pixels

    def destroy(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tb_bake_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass


class BakeScene:
    """Handle to a persistent GPU-resident bake scene for quasi-real-time previews."""

    def __init__(self, engine: "TurboBakeEngine", handle: ctypes.c_void_p) -> None:
        self._engine = engine
        self._lib = engine._lib
        self._handle = handle

    def render_preview(
        self,
        *,
        map_type: int = TB_MAP_NORMAL_TANGENT,
        width: int = 256,
        height: int = 256,
        samples_per_texel: int = 16,
        msaa_samples: int = 1,
        max_distance: float = 1.0,
        ray_bias: float = 0.0,
        cage_extrusion: float = 0.05,
        max_ray_distance: float = 0.0,
        padding_pixels: int = 4,
        normal_space: int = TB_NORMAL_OPENGL,
        curvature_radius: float = 0.0,
        curvature_strength: float = 1.5,
        match_by_group: bool = False,
        channel_r: int = TB_CHAN_AMBIENT_OCCLUSION,
        channel_g: int = TB_CHAN_CURVATURE,
        channel_b: int = TB_CHAN_HEIGHT,
        channel_a: int = TB_CHAN_ONE,
        channel_invert_mask: int = 0,
        skew_map: Optional[np.ndarray] = None,
        offset_map: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        desc, _keep = _make_bake_desc(
            map_type=map_type,
            width=width,
            height=height,
            samples_per_texel=samples_per_texel,
            msaa_samples=msaa_samples,
            max_distance=max_distance,
            ray_bias=ray_bias,
            cage_extrusion=cage_extrusion,
            max_ray_distance=max_ray_distance,
            padding_pixels=padding_pixels,
            output_format=TB_FORMAT_PNG_16,
            output_path="",
            normal_space=normal_space,
            curvature_radius=curvature_radius,
            curvature_strength=curvature_strength,
            match_by_group=match_by_group,
            channel_r=channel_r,
            channel_g=channel_g,
            channel_b=channel_b,
            channel_a=channel_a,
            channel_invert_mask=channel_invert_mask,
            skew_map=skew_map,
            offset_map=offset_map,
        )
        pixels = np.empty((height, width, 4), dtype=np.float32, order="C")
        elapsed_ms = ctypes.c_double(0.0)
        res = self._lib.tb_scene_render_preview(
            self._handle,
            ctypes.byref(desc),
            pixels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(pixels.size),
            ctypes.byref(elapsed_ms),
        )
        if res != TB_OK:
            detail = self._engine._last_error()
            msg = f"tb_scene_render_preview failed ({self._engine._result_str(res)})"
            if detail:
                msg = f"{msg}: {detail}"
            raise TurboBakeError(msg)
        return pixels, float(elapsed_ms.value)

    def start_bake(
        self,
        *,
        map_type: int = TB_MAP_AMBIENT_OCCLUSION,
        width: int = 1024,
        height: int = 1024,
        samples_per_texel: int = 64,
        msaa_samples: int = 4,
        max_distance: float = 1.0,
        ray_bias: float = 0.0,
        cage_extrusion: float = 0.05,
        max_ray_distance: float = 0.0,
        padding_pixels: int = 16,
        output_format: int = TB_FORMAT_PNG_16,
        output_path: str = "",
        normal_space: int = TB_NORMAL_OPENGL,
        curvature_radius: float = 0.0,
        curvature_strength: float = 1.5,
        match_by_group: bool = False,
        channel_r: int = TB_CHAN_AMBIENT_OCCLUSION,
        channel_g: int = TB_CHAN_CURVATURE,
        channel_b: int = TB_CHAN_HEIGHT,
        channel_a: int = TB_CHAN_ONE,
        channel_invert_mask: int = 0,
        skew_map: Optional[np.ndarray] = None,
        offset_map: Optional[np.ndarray] = None,
    ) -> BakeJob:
        desc, _keep = _make_bake_desc(
            map_type=map_type,
            width=width,
            height=height,
            samples_per_texel=samples_per_texel,
            msaa_samples=msaa_samples,
            max_distance=max_distance,
            ray_bias=ray_bias,
            cage_extrusion=cage_extrusion,
            max_ray_distance=max_ray_distance,
            padding_pixels=padding_pixels,
            output_format=output_format,
            output_path=output_path,
            normal_space=normal_space,
            curvature_radius=curvature_radius,
            curvature_strength=curvature_strength,
            match_by_group=match_by_group,
            channel_r=channel_r,
            channel_g=channel_g,
            channel_b=channel_b,
            channel_a=channel_a,
            channel_invert_mask=channel_invert_mask,
            skew_map=skew_map,
            offset_map=offset_map,
        )
        job_handle = ctypes.c_void_p()
        res = self._lib.tb_scene_bake_start(
            self._handle,
            ctypes.byref(desc),
            ctypes.byref(job_handle),
        )
        if res != TB_OK or not job_handle:
            detail = self._engine._last_error()
            msg = f"tb_scene_bake_start failed ({self._engine._result_str(res)})"
            if detail:
                msg = f"{msg}: {detail}"
            raise TurboBakeError(msg)
        return BakeJob(self._lib, job_handle, width, height, map_type, output_path)

    def destroy(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tb_scene_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.destroy()
        except Exception:
            pass


class TurboBakeEngine:
    """Manages the lifetime of the native library and Vulkan compute context."""

    def __init__(self, enable_validation: bool = False, prefer_cpu: bool = False) -> None:
        self._lib_path = _resolve_library_path()
        self._shader_dir = _resolve_shader_dir()
        self._dll_dir = None

        if not self._lib_path.is_file():
            raise TurboBakeError(f"Native library not found: {self._lib_path}")

        if platform.system().lower() == "windows" and hasattr(os, "add_dll_directory"):
            self._dll_dir = os.add_dll_directory(str(self._lib_path.parent))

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

        lib.tb_bake_start.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TbMeshDesc),
            ctypes.POINTER(TbMeshDesc),
            ctypes.POINTER(TbBakeDesc),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tb_bake_start.restype = ctypes.c_int32

        lib.tb_bake_get_status.argtypes = [ctypes.c_void_p, ctypes.POINTER(TbJobStatus)]
        lib.tb_bake_get_status.restype = ctypes.c_int32

        lib.tb_bake_cancel.argtypes = [ctypes.c_void_p]
        lib.tb_bake_cancel.restype = ctypes.c_int32

        lib.tb_bake_wait.argtypes = [ctypes.c_void_p]
        lib.tb_bake_wait.restype = ctypes.c_int32

        lib.tb_bake_get_pixels.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
        ]
        lib.tb_bake_get_pixels.restype = ctypes.c_int32

        lib.tb_bake_destroy.argtypes = [ctypes.c_void_p]
        lib.tb_bake_destroy.restype = None

        lib.tb_scene_create.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TbMeshDesc),
            ctypes.POINTER(TbMeshDesc),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tb_scene_create.restype = ctypes.c_int32

        lib.tb_scene_destroy.argtypes = [ctypes.c_void_p]
        lib.tb_scene_destroy.restype = None

        lib.tb_scene_render_preview.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TbBakeDesc),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.tb_scene_render_preview.restype = ctypes.c_int32

        lib.tb_scene_bake_start.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(TbBakeDesc),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.tb_scene_bake_start.restype = ctypes.c_int32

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

    def create_scene(
        self,
        low_positions: np.ndarray,
        low_normals: np.ndarray,
        low_uvs: np.ndarray,
        low_indices: np.ndarray,
        *,
        low_material_ids: Optional[np.ndarray] = None,
        low_group_ids: Optional[np.ndarray] = None,
        low_material_colors: Optional[np.ndarray] = None,
        high_positions: Optional[np.ndarray] = None,
        high_normals: Optional[np.ndarray] = None,
        high_indices: Optional[np.ndarray] = None,
        high_material_ids: Optional[np.ndarray] = None,
        high_group_ids: Optional[np.ndarray] = None,
        high_material_colors: Optional[np.ndarray] = None,
    ) -> BakeScene:
        low_desc, _low_keep = _make_mesh_desc(
            low_positions,
            low_normals,
            low_uvs,
            low_indices,
            face_material_ids=low_material_ids,
            face_group_ids=low_group_ids,
            material_colors=low_material_colors,
        )
        high_ptr = ctypes.POINTER(TbMeshDesc)()
        _high_keep = ()
        if high_positions is not None and high_normals is not None and high_indices is not None:
            high_desc, _high_keep = _make_mesh_desc(
                high_positions,
                high_normals,
                None,
                high_indices,
                face_material_ids=high_material_ids,
                face_group_ids=high_group_ids,
                material_colors=high_material_colors,
            )
            high_ptr = ctypes.pointer(high_desc)

        scene_handle = ctypes.c_void_p()
        res = self._lib.tb_scene_create(
            self._ctx,
            ctypes.byref(low_desc),
            high_ptr,
            ctypes.byref(scene_handle),
        )
        if res != TB_OK or not scene_handle:
            detail = self._last_error()
            msg = f"tb_scene_create failed ({self._result_str(res)})"
            if detail:
                msg = f"{msg}: {detail}"
            raise TurboBakeError(msg)
        return BakeScene(self, scene_handle)

    def start_bake(
        self,
        low_positions: np.ndarray,
        low_normals: np.ndarray,
        low_uvs: np.ndarray,
        low_indices: np.ndarray,
        *,
        low_material_ids: Optional[np.ndarray] = None,
        low_group_ids: Optional[np.ndarray] = None,
        low_material_colors: Optional[np.ndarray] = None,
        high_positions: Optional[np.ndarray] = None,
        high_normals: Optional[np.ndarray] = None,
        high_indices: Optional[np.ndarray] = None,
        high_material_ids: Optional[np.ndarray] = None,
        high_group_ids: Optional[np.ndarray] = None,
        high_material_colors: Optional[np.ndarray] = None,
        map_type: int = TB_MAP_AMBIENT_OCCLUSION,
        width: int = 1024,
        height: int = 1024,
        samples_per_texel: int = 64,
        msaa_samples: int = 4,
        max_distance: float = 1.0,
        ray_bias: float = 0.0,
        cage_extrusion: float = 0.05,
        max_ray_distance: float = 0.0,
        padding_pixels: int = 16,
        output_format: int = TB_FORMAT_PNG_16,
        output_path: str = "",
        normal_space: int = TB_NORMAL_OPENGL,
        curvature_radius: float = 0.0,
        curvature_strength: float = 1.5,
        match_by_group: bool = False,
        channel_r: int = TB_CHAN_AMBIENT_OCCLUSION,
        channel_g: int = TB_CHAN_CURVATURE,
        channel_b: int = TB_CHAN_HEIGHT,
        channel_a: int = TB_CHAN_ONE,
        channel_invert_mask: int = 0,
        skew_map: Optional[np.ndarray] = None,
        offset_map: Optional[np.ndarray] = None,
    ) -> BakeJob:
        low_desc, _low_keep = _make_mesh_desc(
            low_positions,
            low_normals,
            low_uvs,
            low_indices,
            face_material_ids=low_material_ids,
            face_group_ids=low_group_ids,
            material_colors=low_material_colors,
        )

        high_ptr = ctypes.POINTER(TbMeshDesc)()
        _high_keep = ()
        if high_positions is not None and high_normals is not None and high_indices is not None:
            high_desc, _high_keep = _make_mesh_desc(
                high_positions,
                high_normals,
                None,
                high_indices,
                face_material_ids=high_material_ids,
                face_group_ids=high_group_ids,
                material_colors=high_material_colors,
            )
            high_ptr = ctypes.pointer(high_desc)

        bake_desc, _bake_keep = _make_bake_desc(
            map_type=map_type,
            width=width,
            height=height,
            samples_per_texel=samples_per_texel,
            msaa_samples=msaa_samples,
            max_distance=max_distance,
            ray_bias=ray_bias,
            cage_extrusion=cage_extrusion,
            max_ray_distance=max_ray_distance,
            padding_pixels=padding_pixels,
            output_format=output_format,
            output_path=output_path,
            normal_space=normal_space,
            curvature_radius=curvature_radius,
            curvature_strength=curvature_strength,
            match_by_group=match_by_group,
            channel_r=channel_r,
            channel_g=channel_g,
            channel_b=channel_b,
            channel_a=channel_a,
            channel_invert_mask=channel_invert_mask,
            skew_map=skew_map,
            offset_map=offset_map,
        )

        job_handle = ctypes.c_void_p()
        res = self._lib.tb_bake_start(
            self._ctx,
            ctypes.byref(low_desc),
            high_ptr,
            ctypes.byref(bake_desc),
            ctypes.byref(job_handle),
        )
        if res != TB_OK or not job_handle:
            detail = self._last_error()
            msg = f"tb_bake_start failed ({self._result_str(res)})"
            if detail:
                msg = f"{msg}: {detail}"
            raise TurboBakeError(msg)

        return BakeJob(self._lib, job_handle, width, height, map_type, output_path)

    def shutdown(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.tb_shutdown_vulkan(self._ctx)
            self._ctx = ctypes.c_void_p()
        if getattr(self, "_dll_dir", None) is not None:
            try:
                self._dll_dir.close()
            except Exception:
                pass
            self._dll_dir = None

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
