"""Fast NumPy-based Blender mesh extraction, Match by Mesh Name, and Virtual Cage builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import bpy
import numpy as np


@dataclass
class ExtractedMesh:
    positions: np.ndarray                 # (N, 3) float32 contiguous, world space
    normals: np.ndarray                   # (N, 3) float32 contiguous, world space
    uvs: Optional[np.ndarray]             # (N, 2) float32 contiguous, or None for high-poly
    indices: np.ndarray                   # (T * 3,) uint32 contiguous
    face_material_ids: np.ndarray         # (T,) uint32 contiguous
    face_group_ids: np.ndarray            # (T,) uint32 contiguous
    material_colors: Optional[np.ndarray] # (M, 3) float32 contiguous RGB in [0, 1]


def _world_transform_positions_and_normals(
    positions: np.ndarray,
    normals: np.ndarray,
    matrix_world: bpy.types.bpy_prop_array,
) -> tuple[np.ndarray, np.ndarray, bool]:
    mat = np.array(matrix_world, dtype=np.float32)
    rot_scale = mat[:3, :3]
    trans = mat[:3, 3]
    is_mirrored = float(np.linalg.det(rot_scale)) < 0.0

    world_pos = positions @ rot_scale.T + trans

    try:
        normal_mat = np.linalg.inv(rot_scale).T
    except np.linalg.LinAlgError:
        normal_mat = rot_scale

    world_nrm = normals @ normal_mat.T
    lengths = np.linalg.norm(world_nrm, axis=1, keepdims=True)
    world_nrm = np.divide(
        world_nrm,
        np.maximum(lengths, 1e-8),
        out=np.zeros_like(world_nrm),
    )
    return (
        np.ascontiguousarray(world_pos, dtype=np.float32),
        np.ascontiguousarray(world_nrm, dtype=np.float32),
        is_mirrored,
    )


def _extract_uv_array(mesh: bpy.types.Mesh, loop_count: int) -> np.ndarray:
    uv_layer = mesh.uv_layers.active
    if uv_layer is None:
        raise ValueError(f"Low-poly mesh '{mesh.name}' has no active UV map.")

    uvs = np.empty(loop_count * 2, dtype=np.float32)
    if hasattr(uv_layer, "uv"):
        uv_layer.uv.foreach_get("vector", uvs)
    else:
        uv_layer.data.foreach_get("uv", uvs)
    return np.ascontiguousarray(uvs.reshape(-1, 2), dtype=np.float32)


def _extract_material_color(mat: Optional[bpy.types.Material], fallback_index: int) -> tuple[float, float, float]:
    if mat is not None:
        if mat.use_nodes and mat.node_tree is not None:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    base_color = node.inputs.get("Base Color")
                    if base_color is not None and not base_color.is_linked:
                        c = base_color.default_value
                        return (float(c[0]), float(c[1]), float(c[2]))
        c = mat.diffuse_color
        return (float(c[0]), float(c[1]), float(c[2]))

    # Deterministic vivid fallback color
    hue = (0.11 + fallback_index * 0.61803398875) % 1.0
    hh = hue * 6.0
    i = int(hh) % 6
    f = hh - int(hh)
    v, s = 0.92, 0.78
    p, q, t = v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f))
    table = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    return table[i]


def _extract_single_mesh(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    require_uvs: bool,
    group_id: int,
    mat_palette: list[tuple[float, float, float]],
    mat_lookup: dict[int, int],
) -> Optional[tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]]:
    if obj is None or obj.type != "MESH":
        return None

    obj_eval = obj.evaluated_get(depsgraph)
    mesh = obj_eval.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vert_count = len(mesh.vertices)
        loop_count = len(mesh.loops)
        tri_count = len(mesh.loop_triangles)
        if vert_count == 0 or loop_count == 0 or tri_count == 0:
            if require_uvs:
                raise ValueError(f"Low-poly mesh '{obj.name}' has no triangles.")
            return None

        verts = np.empty(vert_count * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3)

        loop_verts = np.empty(loop_count, dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loop_verts)
        loop_pos = verts[loop_verts]

        loop_nrm = np.empty(loop_count * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", loop_nrm)
        loop_nrm = loop_nrm.reshape(-1, 3)

        world_pos, world_nrm, is_mirrored = _world_transform_positions_and_normals(
            loop_pos, loop_nrm, obj.matrix_world
        )
        uvs = _extract_uv_array(mesh, loop_count) if require_uvs else None

        tri_loops = np.empty(tri_count * 3, dtype=np.uint32)
        mesh.loop_triangles.foreach_get("loops", tri_loops)
        if is_mirrored:
            # Flip winding order for mirrored transforms (det < 0) so geometric & cage normals stay outward
            tri_loops = tri_loops.reshape(-1, 3)[:, [0, 2, 1]].ravel()

        # Extract per-triangle material index and map into global palette
        local_mat_ids = np.empty(tri_count, dtype=np.int32)
        mesh.loop_triangles.foreach_get("material_index", local_mat_ids)

        slot_count = max(1, len(mesh.materials))
        slot_to_global = np.empty(slot_count, dtype=np.uint32)
        for slot_idx in range(slot_count):
            mat = mesh.materials[slot_idx] if slot_idx < len(mesh.materials) else None
            key = mat.as_pointer() if mat is not None else -(obj.as_pointer() + slot_idx)
            if key not in mat_lookup:
                gid = len(mat_palette)
                mat_lookup[key] = gid
                mat_palette.append(_extract_material_color(mat, gid))
            slot_to_global[slot_idx] = np.uint32(mat_lookup[key])

        clamped_local = np.clip(local_mat_ids, 0, slot_count - 1)
        global_mat_ids = np.ascontiguousarray(slot_to_global[clamped_local], dtype=np.uint32)
        group_ids = np.full(tri_count, np.uint32(group_id), dtype=np.uint32)

        return (
            world_pos,
            world_nrm,
            uvs,
            np.ascontiguousarray(tri_loops, dtype=np.uint32),
            global_mat_ids,
            group_ids,
        )
    finally:
        obj_eval.to_mesh_clear()


def _merge_extracted(
    parts: list[tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray, np.ndarray]],
    mat_palette: list[tuple[float, float, float]],
    has_uvs: bool,
) -> ExtractedMesh:
    all_pos, all_nrm, all_uvs, all_idx, all_mat, all_grp = [], [], [], [], [], []
    vert_offset = 0
    for pos, nrm, uvs, idx, mat_ids, grp_ids in parts:
        all_pos.append(pos)
        all_nrm.append(nrm)
        if has_uvs and uvs is not None:
            all_uvs.append(uvs)
        all_idx.append(idx + np.uint32(vert_offset) if vert_offset > 0 else idx)
        all_mat.append(mat_ids)
        all_grp.append(grp_ids)
        vert_offset += pos.shape[0]

    colors = (
        np.ascontiguousarray(np.array(mat_palette, dtype=np.float32), dtype=np.float32)
        if mat_palette
        else None
    )
    return ExtractedMesh(
        positions=np.ascontiguousarray(np.concatenate(all_pos, axis=0), dtype=np.float32),
        normals=np.ascontiguousarray(np.concatenate(all_nrm, axis=0), dtype=np.float32),
        uvs=(
            np.ascontiguousarray(np.concatenate(all_uvs, axis=0), dtype=np.float32)
            if has_uvs
            else None
        ),
        indices=np.ascontiguousarray(np.concatenate(all_idx, axis=0), dtype=np.uint32),
        face_material_ids=np.ascontiguousarray(np.concatenate(all_mat, axis=0), dtype=np.uint32),
        face_group_ids=np.ascontiguousarray(np.concatenate(all_grp, axis=0), dtype=np.uint32),
        material_colors=colors,
    )


def extract_low_poly(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> ExtractedMesh:
    """Extract a single evaluated low-poly mesh."""
    if obj is None or obj.type != "MESH":
        raise ValueError("Low-poly target must be a Mesh object.")
    palette: list[tuple[float, float, float]] = []
    lookup: dict[int, int] = {}
    part = _extract_single_mesh(obj, depsgraph, True, 0, palette, lookup)
    if part is None:
        raise ValueError(f"Low-poly mesh '{obj.name}' has no geometry.")
    return _merge_extracted([part], palette, has_uvs=True)


def extract_high_poly(
    objects: Iterable[bpy.types.Object], depsgraph: bpy.types.Depsgraph
) -> Optional[ExtractedMesh]:
    """Extract and merge one or more evaluated high-poly mesh objects (no UVs required)."""
    palette: list[tuple[float, float, float]] = []
    lookup: dict[int, int] = {}
    parts = []
    for obj in objects:
        part = _extract_single_mesh(obj, depsgraph, False, 0, palette, lookup)
        if part is not None:
            parts.append(part)
    if not parts:
        return None
    return _merge_extracted(parts, palette, has_uvs=False)


def find_name_matched_pairs(
    scene: bpy.types.Scene,
    low_suffix: str = "_low",
    high_suffix: str = "_high",
) -> List[Tuple[str, bpy.types.Object, List[bpy.types.Object]]]:
    """Find (_low, [_high...]) mesh object pairs in the scene by base name."""
    low_sfx = low_suffix.strip().lower()
    high_sfx = high_suffix.strip().lower()
    if not low_sfx or not high_sfx:
        return []

    mesh_objects = [
        obj for obj in scene.objects if obj.type == "MESH" and obj.name != "TurboBake_CagePreview"
    ]

    low_map: dict[str, bpy.types.Object] = {}
    for obj in mesh_objects:
        lname = obj.name.lower()
        if lname.endswith(low_sfx) and len(lname) > len(low_sfx):
            base = lname[: -len(low_sfx)]
            low_map[base] = obj

    pairs: List[Tuple[str, bpy.types.Object, List[bpy.types.Object]]] = []
    for base, low_obj in sorted(low_map.items()):
        high_prefix = base + high_sfx
        highs: List[bpy.types.Object] = []
        for obj in mesh_objects:
            if obj == low_obj:
                continue
            lname = obj.name.lower()
            if (
                lname == high_prefix
                or lname.startswith(high_prefix + ".")
                or lname.startswith(high_prefix + "_")
            ):
                highs.append(obj)
        if highs:
            display_base = low_obj.name[: -len(low_suffix.strip())]
            pairs.append((display_base, low_obj, highs))

    return pairs


def extract_matched_pairs(
    pairs: Sequence[Tuple[str, bpy.types.Object, List[bpy.types.Object]]],
    depsgraph: bpy.types.Depsgraph,
) -> tuple[ExtractedMesh, ExtractedMesh]:
    """Extract matched (_low, _high) pairs with matching face_group_ids for ray isolation."""
    low_palette: list[tuple[float, float, float]] = []
    low_lookup: dict[int, int] = {}
    high_palette: list[tuple[float, float, float]] = []
    high_lookup: dict[int, int] = {}
    low_parts = []
    high_parts = []

    for group_id, (_base, low_obj, high_objs) in enumerate(pairs):
        lp = _extract_single_mesh(low_obj, depsgraph, True, group_id, low_palette, low_lookup)
        if lp is None:
            continue
        matched_highs = []
        for hobj in high_objs:
            hp = _extract_single_mesh(hobj, depsgraph, False, group_id, high_palette, high_lookup)
            if hp is not None:
                matched_highs.append(hp)
        if matched_highs:
            low_parts.append(lp)
            high_parts.extend(matched_highs)

    if not low_parts or not high_parts:
        raise ValueError("No valid matched _low / _high mesh geometry found.")

    return (
        _merge_extracted(low_parts, low_palette, has_uvs=True),
        _merge_extracted(high_parts, high_palette, has_uvs=False),
    )


def compute_averaged_cage_vertices(
    obj: bpy.types.Object, extrusion: float, depsgraph: bpy.types.Depsgraph
) -> tuple[np.ndarray, np.ndarray]:
    """Build dilated cage vertices & triangle indices in world space for live viewport preview."""
    obj_eval = obj.evaluated_get(depsgraph)
    mesh = obj_eval.to_mesh()
    try:
        mesh.calc_loop_triangles()
        vert_count = len(mesh.vertices)
        tri_count = len(mesh.loop_triangles)
        if vert_count == 0 or tri_count == 0:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.int32)

        verts = np.empty(vert_count * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3)

        mat = np.array(obj.matrix_world, dtype=np.float32)
        rot_scale = mat[:3, :3]
        is_mirrored = float(np.linalg.det(rot_scale)) < 0.0
        world_verts = verts @ rot_scale.T + mat[:3, 3]

        tris = np.empty(tri_count * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(-1, 3)
        if is_mirrored:
            tris = tris[:, [0, 2, 1]]

        # Area-weighted averaged normals per vertex
        v0 = world_verts[tris[:, 0]]
        v1 = world_verts[tris[:, 1]]
        v2 = world_verts[tris[:, 2]]
        face_n = np.cross(v1 - v0, v2 - v0)

        avg_n = np.zeros_like(world_verts)
        np.add.at(avg_n, tris[:, 0], face_n)
        np.add.at(avg_n, tris[:, 1], face_n)
        np.add.at(avg_n, tris[:, 2], face_n)

        lengths = np.linalg.norm(avg_n, axis=1, keepdims=True)
        avg_n = np.divide(avg_n, np.maximum(lengths, 1e-8), out=np.zeros_like(avg_n))

        dilated = world_verts + avg_n * np.float32(extrusion)
        return dilated, tris
    finally:
        obj_eval.to_mesh_clear()


def extract_grayscale_image_mask(img: Optional[bpy.types.Image]) -> Optional[np.ndarray]:
    """Extract the red channel of a Blender image as a contiguous (H, W) float32 array."""
    if img is None:
        return None
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    rgba = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(rgba)
    red = rgba[0::4].reshape((h, w))
    return np.ascontiguousarray(red, dtype=np.float32)
