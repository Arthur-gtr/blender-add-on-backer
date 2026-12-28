#!/usr/bin/env python3
"""Reproducible headless benchmark: Cycles GPU (OptiX/CUDA) vs TurboBake (Vulkan Compute).

Run inside Blender 4.2+ LTS:
    blender --background --python scripts/benchmark_vs_cycles.py
"""

from __future__ import annotations

import time
from typing import Tuple

import bpy
import numpy as np

from bl_ext.user_default.turbobake import mesh_extract, native


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)


def rescale_uvs(obj: bpy.types.Object, u0: float, v0: float, u1: float, v1: float) -> None:
    uv_layer = obj.data.uv_layers.active
    n = len(obj.data.loops)
    uvs = np.empty(n * 2, dtype=np.float32)
    uv_layer.uv.foreach_get("vector", uvs)
    uvs = uvs.reshape(-1, 2)
    umin, vmin = uvs.min(axis=0)
    umax, vmax = uvs.max(axis=0)
    uvs[:, 0] = u0 + ((uvs[:, 0] - umin) / max(float(umax - umin), 1e-6)) * (u1 - u0)
    uvs[:, 1] = v0 + ((uvs[:, 1] - vmin) / max(float(vmax - vmin), 1e-6)) * (v1 - v0)
    uv_layer.uv.foreach_set("vector", uvs.ravel())


def smart_unwrap(obj: bpy.types.Object) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")


def build_benchmark_scene() -> Tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object, bpy.types.Object]:
    clear_scene()

    # Pair 1: Suzanne (~4K low / ~500K+ high)
    bpy.ops.mesh.primitive_monkey_add(size=2.0, location=(0.0, 0.0, 1.1))
    suz_low = bpy.context.active_object
    suz_low.name = "Suzanne_low"
    bpy.ops.object.shade_smooth()
    sub_l = suz_low.modifiers.new("Subsurf", "SUBSURF")
    sub_l.levels = 1
    sub_l.render_levels = 1
    bpy.ops.object.modifier_apply(modifier=sub_l.name)
    smart_unwrap(suz_low)
    rescale_uvs(suz_low, 0.04, 0.34, 0.96, 0.96)

    suz_high = suz_low.copy()
    suz_high.data = suz_low.data.copy()
    suz_high.name = "Suzanne_high"
    bpy.context.collection.objects.link(suz_high)
    sub_h = suz_high.modifiers.new("Subsurf", "SUBSURF")
    sub_h.levels = 4
    sub_h.render_levels = 4
    tex = bpy.data.textures.new("BenchClouds", type="CLOUDS")
    tex.noise_scale = 0.14
    tex.noise_depth = 4
    disp = suz_high.modifiers.new("Displace", "DISPLACE")
    disp.texture = tex
    disp.strength = 0.045
    disp.mid_level = 0.5

    # Pair 2: Pedestal (~256 low / ~130K+ high)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=1.2, depth=0.45, location=(0.0, 0.0, 0.0))
    ped_low = bpy.context.active_object
    ped_low.name = "Pedestal_low"
    bpy.ops.object.shade_smooth()
    smart_unwrap(ped_low)
    rescale_uvs(ped_low, 0.04, 0.04, 0.96, 0.28)

    ped_high = ped_low.copy()
    ped_high.data = ped_low.data.copy()
    ped_high.name = "Pedestal_high"
    bpy.context.collection.objects.link(ped_high)
    bev = ped_high.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.05
    bev.segments = 3
    sub_p = ped_high.modifiers.new("Subsurf", "SUBSURF")
    sub_p.levels = 4
    sub_p.render_levels = 4
    tex2 = bpy.data.textures.new("BenchVoronoi", type="VORONOI")
    tex2.noise_scale = 0.22
    disp2 = ped_high.modifiers.new("Displace", "DISPLACE")
    disp2.texture = tex2
    disp2.strength = 0.025
    disp2.mid_level = 0.5

    return suz_low, suz_high, ped_low, ped_high


def configure_cycles_gpu() -> str:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_names = []
            for dev in prefs.devices:
                if dev.type == backend:
                    dev.use = True
                    gpu_names.append(dev.name)
                else:
                    dev.use = False
            if gpu_names:
                scene.cycles.device = "GPU"
                scene.cycles.use_denoising = False
                scene.cycles.use_adaptive_sampling = False
                return f"Cycles {backend} ({gpu_names[0]})"
        except Exception:
            continue

    scene.cycles.device = "CPU"
    return "Cycles CPU"


def attach_cycles_bake_image(objs: list[bpy.types.Object], img: bpy.types.Image) -> None:
    mat = bpy.data.materials.get("CyclesBakeTarget")
    if mat is None:
        mat = bpy.data.materials.new("CyclesBakeTarget")
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node
    for obj in objs:
        if len(obj.data.materials) == 0:
            obj.data.materials.append(mat)
        else:
            obj.data.materials[0] = mat


def run_cycles_bake(
    pairs: list[Tuple[bpy.types.Object, bpy.types.Object]],
    bake_type: str,
    target_res: int,
    supersample: int,
    samples: int,
    margin: int,
) -> float:
    scene = bpy.context.scene
    scene.cycles.samples = samples
    render_res = target_res * supersample

    img = bpy.data.images.new(
        name=f"Cycles_{bake_type}_{render_res}",
        width=render_res,
        height=render_res,
        alpha=False,
        float_buffer=True,
    )
    low_objs = [low for low, _ in pairs]
    attach_cycles_bake_image(low_objs, img)

    scene.render.bake.use_selected_to_active = True
    scene.render.bake.cage_extrusion = 0.08
    scene.render.bake.margin = margin * supersample
    scene.render.bake.use_clear = False

    t0 = time.perf_counter()
    for idx, (low, high) in enumerate(pairs):
        scene.render.bake.use_clear = (idx == 0)
        bpy.ops.object.select_all(action="DESELECT")
        high.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        bpy.ops.object.bake(type=bake_type)

    if supersample > 1:
        img.scale(target_res, target_res)
    elapsed = time.perf_counter() - t0
    bpy.data.images.remove(img)
    return elapsed


def main() -> None:
    print("=== Benchmark: Cycles GPU vs TurboBake (Vulkan Compute) ===")
    print(f"Blender: {bpy.app.version_string}")

    suz_low, suz_high, ped_low, ped_high = build_benchmark_scene()
    cycles_label = configure_cycles_gpu()

    engine, err = native.get_engine()
    if engine is None:
        raise RuntimeError(f"TurboBake unavailable: {err}")
    tb_info = engine.get_device_info()
    print(f"Cycles Backend   : {cycles_label}")
    print(f"TurboBake Backend: Vulkan {tb_info.api_version} ({tb_info.name})")

    depsgraph = bpy.context.evaluated_depsgraph_get()
    pairs = mesh_extract.find_name_matched_pairs(bpy.context.scene, "_low", "_high")
    t_ext0 = time.perf_counter()
    low_m, high_m = mesh_extract.extract_matched_pairs(pairs, depsgraph)
    ext_s = time.perf_counter() - t_ext0
    print(
        f"Scene Geometry   : Low = {low_m.indices.size // 3:,} tris | "
        f"High = {high_m.indices.size // 3:,} tris (extract {ext_s * 1000:.0f} ms)"
    )

    cycles_pairs = [(suz_low, suz_high), (ped_low, ped_high)]

    # --- 1. Normal 2K (equivalent 4x AA: Cycles 4K->2K vs TurboBake 2K 4x MSAA) ---
    c_nrm_2k = run_cycles_bake(cycles_pairs, "NORMAL", 2048, supersample=2, samples=1, margin=16)

    t0 = time.perf_counter()
    job = engine.start_bake(
        low_m.positions, low_m.normals, low_m.uvs, low_m.indices,
        low_group_ids=low_m.face_group_ids,
        high_positions=high_m.positions, high_normals=high_m.normals, high_indices=high_m.indices,
        high_group_ids=high_m.face_group_ids,
        map_type=native.TB_MAP_NORMAL_TANGENT, width=2048, height=2048,
        msaa_samples=4, cage_extrusion=0.08, padding_pixels=16, match_by_group=True,
    )
    job.wait()
    _ = job.get_pixels()
    job.destroy()
    tb_nrm_2k = time.perf_counter() - t0

    # --- 2. Normal 4K (Cycles 4K 1x vs TurboBake 4K 4x MSAA; Cycles 8K->4K would use ~2GB+ VRAM) ---
    c_nrm_4k = run_cycles_bake(cycles_pairs, "NORMAL", 4096, supersample=1, samples=1, margin=32)

    t0 = time.perf_counter()
    job = engine.start_bake(
        low_m.positions, low_m.normals, low_m.uvs, low_m.indices,
        low_group_ids=low_m.face_group_ids,
        high_positions=high_m.positions, high_normals=high_m.normals, high_indices=high_m.indices,
        high_group_ids=high_m.face_group_ids,
        map_type=native.TB_MAP_NORMAL_TANGENT, width=4096, height=4096,
        msaa_samples=4, cage_extrusion=0.08, padding_pixels=32, match_by_group=True,
    )
    job.wait()
    _ = job.get_pixels()
    job.destroy()
    tb_nrm_4k = time.perf_counter() - t0

    # --- 3. Ambient Occlusion 2K (64 samples) ---
    c_ao_2k = run_cycles_bake(cycles_pairs, "AO", 2048, supersample=1, samples=64, margin=16)

    t0 = time.perf_counter()
    job = engine.start_bake(
        low_m.positions, low_m.normals, low_m.uvs, low_m.indices,
        low_group_ids=low_m.face_group_ids,
        high_positions=high_m.positions, high_normals=high_m.normals, high_indices=high_m.indices,
        high_group_ids=high_m.face_group_ids,
        map_type=native.TB_MAP_AMBIENT_OCCLUSION, width=2048, height=2048,
        samples_per_texel=64, msaa_samples=1, max_distance=1.5,
        cage_extrusion=0.08, padding_pixels=16, match_by_group=True,
    )
    job.wait()
    _ = job.get_pixels()
    job.destroy()
    tb_ao_2k = time.perf_counter() - t0

    # --- 4. Batch (Normal 2K 4x MSAA + AO 2K 64 spp) reusing GpuBakeScene ---
    c_batch = c_nrm_2k + c_ao_2k

    t0 = time.perf_counter()
    gpu_scene = engine.create_scene(
        low_m.positions, low_m.normals, low_m.uvs, low_m.indices,
        low_group_ids=low_m.face_group_ids,
        high_positions=high_m.positions, high_normals=high_m.normals, high_indices=high_m.indices,
        high_group_ids=high_m.face_group_ids,
    )
    j1 = gpu_scene.start_bake(
        map_type=native.TB_MAP_NORMAL_TANGENT, width=2048, height=2048,
        msaa_samples=4, cage_extrusion=0.08, padding_pixels=16, match_by_group=True,
    )
    j1.wait()
    _ = j1.get_pixels()
    j1.destroy()
    j2 = gpu_scene.start_bake(
        map_type=native.TB_MAP_AMBIENT_OCCLUSION, width=2048, height=2048,
        samples_per_texel=64, msaa_samples=1, max_distance=1.5,
        cage_extrusion=0.08, padding_pixels=16, match_by_group=True,
    )
    j2.wait()
    _ = j2.get_pixels()
    j2.destroy()
    gpu_scene.destroy()
    tb_batch = time.perf_counter() - t0

    print("\n| Benchmark (1.13M tris) | Cycles GPU | TurboBake Vulkan | Speedup |")
    print("| :--- | :---: | :---: | :---: |")
    rows = [
        ("Normal 2K (Cycles 4K->2K AA vs TB 4x MSAA)", c_nrm_2k, tb_nrm_2k),
        ("Normal 4K (Cycles 1x vs TB 4x MSAA)", c_nrm_4k, tb_nrm_4k),
        ("Ambient Occlusion 2K (64 spp)", c_ao_2k, tb_ao_2k),
        ("Batch: Normal 2K + AO 2K (cached BVH)", c_batch, tb_batch),
    ]
    for name, c_t, tb_t in rows:
        speedup = c_t / max(tb_t, 1e-6)
        print(f"| {name} | {c_t:.2f} s | {tb_t:.2f} s | **x{speedup:.1f} faster** |")


if __name__ == "__main__":
    main()
