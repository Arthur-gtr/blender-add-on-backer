"""TurboBake Blender 4.2+ UI, AddonPreferences, Batch Bake, Live Preview & Auto-Apply."""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import mesh_extract, native

CAGE_PREVIEW_NAME = "TurboBake_CagePreview"
PREVIEW_IMAGE_NAME = "TurboBake_Preview"
PREVIEW_MATERIAL_NAME = "TurboBake_Preview"

MAP_IMAGE_NAMES = {
    native.TB_MAP_AMBIENT_OCCLUSION: "TurboBake_AO",
    native.TB_MAP_NORMAL_TANGENT: "TurboBake_Normal",
    native.TB_MAP_CURVATURE: "TurboBake_Curvature",
    native.TB_MAP_MATERIAL_ID: "TurboBake_MaterialID",
    native.TB_MAP_CHANNEL_PACK: "TurboBake_ORM",
    native.TB_MAP_HEIGHT: "TurboBake_Height",
}

MAP_FILE_SUFFIXES = {
    native.TB_MAP_AMBIENT_OCCLUSION: "AO",
    native.TB_MAP_NORMAL_TANGENT: "Normal",
    native.TB_MAP_CURVATURE: "Curvature",
    native.TB_MAP_MATERIAL_ID: "MatID",
    native.TB_MAP_CHANNEL_PACK: "ORM",
    native.TB_MAP_HEIGHT: "Height",
}

MAP_SHORT_LABELS = {
    native.TB_MAP_AMBIENT_OCCLUSION: "AO",
    native.TB_MAP_NORMAL_TANGENT: "Normal",
    native.TB_MAP_CURVATURE: "Curvature",
    native.TB_MAP_MATERIAL_ID: "MatID",
    native.TB_MAP_CHANNEL_PACK: "ORM",
    native.TB_MAP_HEIGHT: "Height",
}

MAP_ENUM_TO_INT = {
    "NORMAL_TANGENT": native.TB_MAP_NORMAL_TANGENT,
    "AMBIENT_OCCLUSION": native.TB_MAP_AMBIENT_OCCLUSION,
    "CURVATURE": native.TB_MAP_CURVATURE,
    "MATERIAL_ID": native.TB_MAP_MATERIAL_ID,
    "HEIGHT": native.TB_MAP_HEIGHT,
    "CHANNEL_PACK": native.TB_MAP_CHANNEL_PACK,
}

CHAN_ENUM_ITEMS = [
    ("ZERO", "0.0 (Black)", "Constant 0.0"),
    ("ONE", "1.0 (White)", "Constant 1.0"),
    ("AO", "AO", "Ray-traced Ambient Occlusion"),
    ("CURVATURE", "Curvature", "Surface curvature"),
    ("HEIGHT", "Height", "Normalized displacement height"),
    ("MAT_R", "Mat ID (R)", "Material ID Red channel"),
    ("MAT_G", "Mat ID (G)", "Material ID Green channel"),
    ("MAT_B", "Mat ID (B)", "Material ID Blue channel"),
]

CHAN_ENUM_TO_INT = {
    "ZERO": native.TB_CHAN_ZERO,
    "ONE": native.TB_CHAN_ONE,
    "AO": native.TB_CHAN_AMBIENT_OCCLUSION,
    "CURVATURE": native.TB_CHAN_CURVATURE,
    "HEIGHT": native.TB_CHAN_HEIGHT,
    "MAT_R": native.TB_CHAN_MATERIAL_ID_R,
    "MAT_G": native.TB_CHAN_MATERIAL_ID_G,
    "MAT_B": native.TB_CHAN_MATERIAL_ID_B,
}


@dataclass
class _BakeTask:
    map_type: int
    label: str
    image_name: str
    output_path: str
    bake_kwargs: dict


@dataclass
class _BatchState:
    scene: native.BakeScene
    tasks: List[_BakeTask]
    resolution: int
    low_object_names: List[str]
    auto_apply: bool
    start_time: float = field(default_factory=time.perf_counter)
    current_index: int = 0
    current_job: Optional[native.BakeJob] = None
    cancelled: bool = False
    baked_images: Dict[int, bpy.types.Image] = field(default_factory=dict)

    def destroy(self) -> None:
        if self.current_job is not None:
            self.current_job.destroy()
            self.current_job = None
        if self.scene is not None:
            self.scene.destroy()
            self.scene = None  # type: ignore[assignment]


_ACTIVE_BATCH: Optional[_BatchState] = None
_PREVIEW_SCENE: Optional[native.BakeScene] = None
_PREVIEW_DIRTY: bool = False


def _poll_mesh_object(_self: bpy.types.PropertyGroup, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH" and obj.name != CAGE_PREVIEW_NAME


def _tag_view3d_redraw() -> None:
    wm = bpy.context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type in ("VIEW_3D", "IMAGE_EDITOR"):
                area.tag_redraw()


def _res_label(res: int) -> str:
    if res >= 1024 and res % 1024 == 0:
        return f"{res // 1024}K"
    return f"{res}px"


def resolve_output_dir(raw_dir: str) -> Tuple[str, bool]:
    """Resolve output directory safely, falling back to temp dir for '//' on unsaved .blend."""
    cleaned = raw_dir.strip()
    if not cleaned:
        out = os.path.join(tempfile.gettempdir(), "turbobake")
        os.makedirs(out, exist_ok=True)
        return out, True

    if cleaned.startswith("//") and not bpy.data.is_saved:
        sub = cleaned[2:].lstrip("/\\")
        out = os.path.join(tempfile.gettempdir(), "turbobake", sub) if sub else os.path.join(
            tempfile.gettempdir(), "turbobake"
        )
        os.makedirs(out, exist_ok=True)
        return out, True

    out = bpy.path.abspath(cleaned)
    os.makedirs(out, exist_ok=True)
    return out, False


def _resolve_file_prefix(props: "TurboBakeProperties", low_objects: List[bpy.types.Object]) -> str:
    prefix = props.file_prefix.strip()
    if prefix:
        return prefix
    if low_objects:
        name = low_objects[0].name
        low_sfx = props.low_suffix.strip()
        if low_sfx and name.lower().endswith(low_sfx.lower()) and len(name) > len(low_sfx):
            return name[: -len(low_sfx)]
        return name
    return "turbobake"


def _remove_cage_preview() -> None:
    obj = bpy.data.objects.get(CAGE_PREVIEW_NAME)
    if obj is not None:
        mesh_data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if mesh_data is not None and mesh_data.users == 0:
            bpy.data.meshes.remove(mesh_data)


def _destroy_preview_scene() -> None:
    global _PREVIEW_SCENE, _PREVIEW_DIRTY
    if _PREVIEW_SCENE is not None:
        _PREVIEW_SCENE.destroy()
        _PREVIEW_SCENE = None
    _PREVIEW_DIRTY = False


def _cleanup_active_batch() -> None:
    global _ACTIVE_BATCH
    if _ACTIVE_BATCH is not None:
        _ACTIVE_BATCH.destroy()
        _ACTIVE_BATCH = None


def _get_target_low_objects(context: bpy.types.Context) -> List[bpy.types.Object]:
    scene = context.scene
    if scene is None or not hasattr(scene, "turbobake"):
        return []
    props = scene.turbobake
    if props.match_by_name:
        pairs = mesh_extract.find_name_matched_pairs(scene, props.low_suffix, props.high_suffix)
        return [low_obj for _base, low_obj, _highs in pairs]
    target = props.low_poly_obj or context.active_object
    if target is not None and target.type == "MESH" and target.name != CAGE_PREVIEW_NAME:
        return [target]
    return []


def _any_target_in_edit_mode(context: bpy.types.Context) -> bool:
    scene = context.scene
    if scene is None or not hasattr(scene, "turbobake"):
        return False
    props = scene.turbobake
    objs: List[bpy.types.Object] = []
    if props.match_by_name:
        pairs = mesh_extract.find_name_matched_pairs(scene, props.low_suffix, props.high_suffix)
        for _b, low_obj, highs in pairs:
            objs.append(low_obj)
            objs.extend(highs)
    else:
        if props.low_poly_obj is not None:
            objs.append(props.low_poly_obj)
        elif context.active_object is not None:
            objs.append(context.active_object)
        if props.high_poly_obj is not None:
            objs.append(props.high_poly_obj)

    for obj in objs:
        try:
            if obj.mode != "OBJECT":
                return True
        except ReferenceError:
            return True
    return False


def _extract_current_meshes(
    context: bpy.types.Context,
) -> Tuple[mesh_extract.ExtractedMesh, Optional[mesh_extract.ExtractedMesh], List[bpy.types.Object]]:
    props = context.scene.turbobake
    depsgraph = context.evaluated_depsgraph_get()
    if props.match_by_name:
        pairs = mesh_extract.find_name_matched_pairs(
            context.scene, props.low_suffix, props.high_suffix
        )
        if not pairs:
            raise ValueError(
                f"No '{props.low_suffix}' / '{props.high_suffix}' mesh pairs found in scene."
            )
        low_m, high_m = mesh_extract.extract_matched_pairs(pairs, depsgraph)
        low_objs = [low_obj for _b, low_obj, _hs in pairs]
        return low_m, high_m, low_objs

    low_obj = props.low_poly_obj or context.active_object
    if low_obj is None or low_obj.type != "MESH" or low_obj.name == CAGE_PREVIEW_NAME:
        raise ValueError("Select or assign a Low-Poly mesh object first.")
    low_mesh = mesh_extract.extract_low_poly(low_obj, depsgraph)
    high_mesh = None
    if props.high_poly_obj is not None and props.high_poly_obj != low_obj:
        high_mesh = mesh_extract.extract_high_poly([props.high_poly_obj], depsgraph)
    return low_mesh, high_mesh, [low_obj]


def _channel_invert_mask(props: "TurboBakeProperties") -> int:
    mask = 0
    if props.invert_r:
        mask |= 1
    if props.invert_g:
        mask |= 2
    if props.invert_b:
        mask |= 4
    if props.invert_a:
        mask |= 8
    return mask


def apply_preview_material(
    low_objects: List[bpy.types.Object],
    baked_images: Optional[Dict[int, bpy.types.Image]] = None,
) -> Tuple[bool, str]:
    """Create or update TurboBake_Preview Principled BSDF material and assign to low-poly meshes."""
    if not low_objects:
        return False, "No Low-Poly mesh object selected."

    images: Dict[int, bpy.types.Image] = {}
    if baked_images:
        images.update(baked_images)
    else:
        for mtype, iname in MAP_IMAGE_NAMES.items():
            img = bpy.data.images.get(iname)
            if img is not None:
                images[mtype] = img

    if not images:
        return False, "No baked TurboBake image found. Run a bake first."

    mat = bpy.data.materials.get(PREVIEW_MATERIAL_NAME)
    if mat is None:
        mat = bpy.data.materials.new(name=PREVIEW_MATERIAL_NAME)
    mat.use_nodes = True

    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (400, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = 0.35
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # 1. Normal Map -> Normal Map node -> BSDF Normal
    normal_img = images.get(native.TB_MAP_NORMAL_TANGENT)
    if normal_img is not None:
        normal_img.colorspace_settings.name = "Non-Color"
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.location = (-480, -240)
        tex_nrm.image = normal_img
        tex_nrm.label = "TurboBake Normal"

        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.location = (-180, -240)
        nrm_node.space = "TANGENT"

        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    # 2. AO -> Mix RGB Multiply with neutral (0.8, 0.8, 0.8) -> BSDF Base Color
    ao_img = images.get(native.TB_MAP_AMBIENT_OCCLUSION)
    if ao_img is not None:
        ao_img.colorspace_settings.name = "Non-Color"
        tex_ao = nt.nodes.new("ShaderNodeTexImage")
        tex_ao.location = (-480, 120)
        tex_ao.image = ao_img
        tex_ao.label = "TurboBake AO"

        mix_node = nt.nodes.new("ShaderNodeMix")
        mix_node.data_type = "RGBA"
        mix_node.blend_type = "MULTIPLY"
        mix_node.location = (-180, 120)
        mix_node.inputs["Factor"].default_value = 1.0
        mix_node.inputs[6].default_value = (0.8, 0.8, 0.8, 1.0)  # A
        nt.links.new(tex_ao.outputs["Color"], mix_node.inputs[7])  # B
        nt.links.new(mix_node.outputs[2], bsdf.inputs["Base Color"])  # Result
    elif normal_img is None:
        # Fallback: visualize Material ID / Curvature / Height / ORM directly on Base Color
        for mtype in (
            native.TB_MAP_MATERIAL_ID,
            native.TB_MAP_CURVATURE,
            native.TB_MAP_HEIGHT,
            native.TB_MAP_CHANNEL_PACK,
        ):
            vis_img = images.get(mtype)
            if vis_img is not None:
                vis_img.colorspace_settings.name = (
                    "sRGB" if mtype == native.TB_MAP_MATERIAL_ID else "Non-Color"
                )
                tex_vis = nt.nodes.new("ShaderNodeTexImage")
                tex_vis.location = (-280, 120)
                tex_vis.image = vis_img
                nt.links.new(tex_vis.outputs["Color"], bsdf.inputs["Base Color"])
                break

    assigned = 0
    for obj in low_objects:
        try:
            if obj is None or obj.type != "MESH" or obj.data is None:
                continue
            if len(obj.data.materials) == 0:
                obj.data.materials.append(mat)
            else:
                obj.data.materials[0] = mat
            assigned += 1
        except ReferenceError:
            continue

    return assigned > 0, f"Applied '{PREVIEW_MATERIAL_NAME}' to {assigned} mesh(es)"


def _render_live_preview_now(context: bpy.types.Context, rebuild_scene: bool = False) -> None:
    global _PREVIEW_SCENE
    scene = context.scene
    if scene is None or not hasattr(scene, "turbobake"):
        return
    if _any_target_in_edit_mode(context):
        return
    props = scene.turbobake
    engine, _err = native.get_engine()
    if engine is None:
        return

    if rebuild_scene or _PREVIEW_SCENE is None:
        _destroy_preview_scene()
        low_mesh, high_mesh, _low_objs = _extract_current_meshes(context)
        _PREVIEW_SCENE = engine.create_scene(
            low_mesh.positions,
            low_mesh.normals,
            low_mesh.uvs,
            low_mesh.indices,
            low_material_ids=low_mesh.face_material_ids,
            low_group_ids=low_mesh.face_group_ids,
            low_material_colors=low_mesh.material_colors,
            high_positions=high_mesh.positions if high_mesh else None,
            high_normals=high_mesh.normals if high_mesh else None,
            high_indices=high_mesh.indices if high_mesh else None,
            high_material_ids=high_mesh.face_material_ids if high_mesh else None,
            high_group_ids=high_mesh.face_group_ids if high_mesh else None,
            high_material_colors=high_mesh.material_colors if high_mesh else None,
        )

    res = int(props.preview_resolution)
    if props.bake_mode == "SINGLE":
        map_int = MAP_ENUM_TO_INT[props.map_type]
    else:
        # In Batch mode, preview the first enabled map (preferring Normal, then AO, etc.)
        if props.batch_normal:
            map_int = native.TB_MAP_NORMAL_TANGENT
        elif props.batch_ao:
            map_int = native.TB_MAP_AMBIENT_OCCLUSION
        elif props.batch_curvature:
            map_int = native.TB_MAP_CURVATURE
        elif props.batch_matid:
            map_int = native.TB_MAP_MATERIAL_ID
        elif props.batch_height:
            map_int = native.TB_MAP_HEIGHT
        elif props.batch_pack:
            map_int = native.TB_MAP_CHANNEL_PACK
        else:
            map_int = native.TB_MAP_NORMAL_TANGENT

    normal_space = (
        native.TB_NORMAL_DIRECTX if props.normal_space == "DIRECTX" else native.TB_NORMAL_OPENGL
    )
    skew_mask = mesh_extract.extract_grayscale_image_mask(props.skew_image)
    offset_mask = mesh_extract.extract_grayscale_image_mask(props.offset_image)

    pixels, elapsed_ms = _PREVIEW_SCENE.render_preview(
        map_type=map_int,
        width=res,
        height=res,
        samples_per_texel=min(16, int(props.ao_samples)),
        msaa_samples=1,
        max_distance=float(props.max_distance),
        cage_extrusion=float(props.cage_extrusion),
        padding_pixels=min(4, int(props.padding_pixels)),
        normal_space=normal_space,
        curvature_radius=float(props.curvature_radius),
        curvature_strength=float(props.curvature_strength),
        match_by_group=bool(props.match_by_name),
        channel_r=CHAN_ENUM_TO_INT[props.channel_r],
        channel_g=CHAN_ENUM_TO_INT[props.channel_g],
        channel_b=CHAN_ENUM_TO_INT[props.channel_b],
        channel_a=CHAN_ENUM_TO_INT[props.channel_a],
        channel_invert_mask=_channel_invert_mask(props),
        skew_map=skew_mask,
        offset_map=offset_mask,
    )

    img = bpy.data.images.get(PREVIEW_IMAGE_NAME)
    if img is not None and (img.size[0] != res or img.size[1] != res):
        bpy.data.images.remove(img)
        img = None
    if img is None:
        img = bpy.data.images.new(
            name=PREVIEW_IMAGE_NAME,
            width=res,
            height=res,
            alpha=True,
            float_buffer=True,
        )
    img.colorspace_settings.name = "sRGB" if map_int == native.TB_MAP_MATERIAL_ID else "Non-Color"
    img.pixels.foreach_set(pixels.ravel())
    img.update()

    props.preview_elapsed_ms = elapsed_ms
    _tag_view3d_redraw()


def _live_preview_timer() -> Optional[float]:
    global _PREVIEW_DIRTY
    try:
        scene = bpy.context.scene
    except Exception:
        _destroy_preview_scene()
        return None

    if scene is None or not hasattr(scene, "turbobake") or not scene.turbobake.live_preview:
        _destroy_preview_scene()
        return None

    if _PREVIEW_DIRTY and _ACTIVE_BATCH is None:
        if _any_target_in_edit_mode(bpy.context):
            # Stay alive cleanly while user edits mesh; re-render once back in Object Mode
            return 0.15
        _PREVIEW_DIRTY = False
        try:
            _render_live_preview_now(bpy.context, rebuild_scene=False)
        except ReferenceError:
            _destroy_preview_scene()
            return 0.15
        except Exception as exc:
            scene.turbobake.last_status = f"Preview: {exc}"
            scene.turbobake.last_status_ok = False
            _destroy_preview_scene()
            return None

    return 0.06


def _schedule_preview_update(context: bpy.types.Context, invalidate_scene: bool = False) -> None:
    global _PREVIEW_DIRTY
    if invalidate_scene:
        _destroy_preview_scene()
    scene = getattr(context, "scene", None)
    if scene is not None and hasattr(scene, "turbobake") and scene.turbobake.live_preview:
        _PREVIEW_DIRTY = True
        if not bpy.app.timers.is_registered(_live_preview_timer):
            bpy.app.timers.register(_live_preview_timer, first_interval=0.05)


def _update_cage_preview(context: bpy.types.Context) -> None:
    scene = getattr(context, "scene", None)
    if scene is None or not hasattr(scene, "turbobake"):
        return
    props = scene.turbobake
    if not props.show_cage_preview:
        _remove_cage_preview()
        return

    low_objects = _get_target_low_objects(context)
    if not low_objects:
        _remove_cage_preview()
        return

    depsgraph = context.evaluated_depsgraph_get()
    all_verts = []
    all_faces = []
    vert_offset = 0
    for obj in low_objects:
        try:
            verts, tris = mesh_extract.compute_averaged_cage_vertices(
                obj, float(props.cage_extrusion), depsgraph
            )
        except ReferenceError:
            continue
        if verts.shape[0] == 0:
            continue
        all_verts.extend(verts.tolist())
        all_faces.extend((tris + vert_offset).tolist())
        vert_offset += verts.shape[0]

    if not all_verts:
        _remove_cage_preview()
        return

    cage_obj = bpy.data.objects.get(CAGE_PREVIEW_NAME)
    if cage_obj is None:
        cage_mesh = bpy.data.meshes.new(CAGE_PREVIEW_NAME)
        cage_obj = bpy.data.objects.new(CAGE_PREVIEW_NAME, cage_mesh)
        scene.collection.objects.link(cage_obj)
    else:
        cage_mesh = cage_obj.data
        cage_mesh.clear_geometry()

    cage_mesh.from_pydata(all_verts, [], all_faces)
    cage_mesh.update()

    cage_obj.display_type = "WIRE"
    cage_obj.show_in_front = True
    cage_obj.hide_select = True
    cage_obj.hide_render = True


def _on_mesh_param_changed(_self: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    try:
        _update_cage_preview(context)
        _schedule_preview_update(context, invalidate_scene=True)
    except Exception:
        pass


def _on_cage_param_changed(_self: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    try:
        _update_cage_preview(context)
        _schedule_preview_update(context, invalidate_scene=False)
    except Exception:
        pass


def _on_bake_param_changed(_self: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    _schedule_preview_update(context, invalidate_scene=False)


def _on_live_preview_toggled(_self: bpy.types.PropertyGroup, context: bpy.types.Context) -> None:
    props = context.scene.turbobake
    if props.live_preview:
        _schedule_preview_update(context, invalidate_scene=True)
    else:
        _destroy_preview_scene()


def _start_next_batch_task(batch: _BatchState, props: Optional["TurboBakeProperties"]) -> None:
    task = batch.tasks[batch.current_index]
    batch.current_job = batch.scene.start_bake(
        map_type=task.map_type,
        output_path=task.output_path,
        **task.bake_kwargs,
    )
    if props is not None:
        total = len(batch.tasks)
        if total > 1:
            props.bake_stage = f"Baking {batch.current_index + 1}/{total}: {task.label} (0%)"
        else:
            props.bake_stage = f"Baking {task.label} (0%)"


def _poll_bake_timer() -> Optional[float]:
    batch = _ACTIVE_BATCH
    if batch is None:
        return None

    scene = bpy.context.scene
    props = getattr(scene, "turbobake", None) if scene is not None else None
    job = batch.current_job
    if job is None:
        if props is not None:
            props.is_baking = False
        _cleanup_active_batch()
        _tag_view3d_redraw()
        return None

    try:
        status = job.get_status()
    except Exception as exc:
        if props is not None:
            props.is_baking = False
            props.last_status = f"Error: {exc}"
            props.last_status_ok = False
        _cleanup_active_batch()
        _tag_view3d_redraw()
        return None

    total = len(batch.tasks)
    task = batch.tasks[batch.current_index]

    if status.state in (native.TB_JOB_PENDING, native.TB_JOB_RUNNING):
        if props is not None:
            global_prog = (batch.current_index + status.progress) / float(total)
            props.bake_progress = global_prog * 100.0
            pct = int(status.progress * 100.0)
            if total > 1:
                props.bake_stage = f"Baking {batch.current_index + 1}/{total}: {task.label} ({pct}%)"
            else:
                props.bake_stage = f"{status.stage} ({pct}%)"
        _tag_view3d_redraw()
        return 0.05

    # Current task finished
    if status.state == native.TB_JOB_COMPLETED and not batch.cancelled:
        try:
            colorspace = (
                "sRGB" if task.map_type == native.TB_MAP_MATERIAL_ID else "Non-Color"
            )
            if task.output_path and os.path.isfile(task.output_path):
                img = bpy.data.images.get(task.image_name)
                if img is not None and img.source != "FILE":
                    bpy.data.images.remove(img)
                    img = None
                if img is None:
                    img = bpy.data.images.load(task.output_path, check_existing=False)
                    img.name = task.image_name
                else:
                    img.filepath = task.output_path
                    img.reload()
                img.colorspace_settings.name = colorspace
                img.update()
            else:
                pixels = job.get_pixels()
                img = bpy.data.images.get(task.image_name)
                if img is not None and (
                    img.size[0] != job.width
                    or img.size[1] != job.height
                    or img.source != "GENERATED"
                ):
                    bpy.data.images.remove(img)
                    img = None
                if img is None:
                    img = bpy.data.images.new(
                        name=task.image_name,
                        width=job.width,
                        height=job.height,
                        alpha=True,
                        float_buffer=True,
                    )
                img.colorspace_settings.name = colorspace
                img.pixels.foreach_set(pixels.ravel())
                img.pack()
                img.update()
            batch.baked_images[task.map_type] = img
        except Exception as exc:
            if props is not None:
                props.is_baking = False
                props.last_status = f"Failed: {exc}"
                props.last_status_ok = False
            _cleanup_active_batch()
            _tag_view3d_redraw()
            return None

        job.destroy()
        batch.current_job = None
        batch.current_index += 1

        if batch.current_index < total:
            try:
                _start_next_batch_task(batch, props)
                if props is not None:
                    props.bake_progress = (batch.current_index / float(total)) * 100.0
                _tag_view3d_redraw()
                return 0.05
            except Exception as exc:
                if props is not None:
                    props.is_baking = False
                    props.last_status = f"Failed: {exc}"
                    props.last_status_ok = False
                _cleanup_active_batch()
                _tag_view3d_redraw()
                return None

        # Entire batch completed!
        total_sec = time.perf_counter() - batch.start_time
        res_str = _res_label(batch.resolution)
        if batch.auto_apply:
            low_objs = [
                bpy.data.objects[n]
                for n in batch.low_object_names
                if n in bpy.data.objects
            ]
            apply_preview_material(low_objs, batch.baked_images)

        if props is not None:
            props.is_baking = False
            props.bake_progress = 100.0
            props.bake_stage = "Done"
            props.last_elapsed_ms = total_sec * 1000.0
            props.last_status_ok = True
            if total > 1:
                props.last_status = f"Batch ({total} maps) {res_str} — {total_sec:.2f} s"
            else:
                props.last_status = f"{task.label} {res_str} — {total_sec:.2f} s"
        _cleanup_active_batch()
        _tag_view3d_redraw()
        return None

    # Cancelled or failed
    if props is not None:
        props.is_baking = False
        props.last_status_ok = False
        if batch.cancelled or status.state == native.TB_JOB_CANCELLED:
            props.bake_stage = "Cancelled"
            props.last_status = "Bake cancelled"
        else:
            props.bake_stage = "Failed"
            props.last_status = f"Failed: {status.error_message}"
    _cleanup_active_batch()
    _tag_view3d_redraw()
    return None


class TurboBakePreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    def draw(self, _context: bpy.types.Context) -> None:
        layout = self.layout
        engine, err = native.get_engine()

        box = layout.box()
        box.label(text="TurboBake Vulkan Backend", icon="SHADERFX")
        if engine is None:
            box.label(text=f"Unavailable: {err or 'Unknown error'}", icon="ERROR")
        else:
            ver = engine.get_version()
            info = engine.get_device_info()
            box.label(text=f"Core Version: v{ver[0]}.{ver[1]}.{ver[2]}")
            box.label(text=f"GPU: {info.name} ({info.device_type})")
            box.label(text=f"Vulkan API: {info.api_version}")

        layout.operator("turbobake.reinit_vulkan", text="Re-initialize Vulkan Backend", icon="FILE_REFRESH")


class TurboBakeProperties(bpy.types.PropertyGroup):
    # Mesh selection
    match_by_name: BoolProperty(
        name="Match by Name",
        description="Match <name>_low and <name>_high pairs automatically and isolate projection rays",
        default=False,
        update=_on_mesh_param_changed,
    )
    low_suffix: StringProperty(name="Low Suffix", default="_low", update=_on_mesh_param_changed)
    high_suffix: StringProperty(name="High Suffix", default="_high")

    low_poly_obj: PointerProperty(
        name="Low",
        description="Target low-poly mesh with UVs",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
        update=_on_mesh_param_changed,
    )
    high_poly_obj: PointerProperty(
        name="High",
        description="Optional high-poly source (leave empty for self-bake)",
        type=bpy.types.Object,
        poll=_poll_mesh_object,
        update=_on_mesh_param_changed,
    )

    # Virtual Cage
    cage_extrusion: FloatProperty(
        name="Extrusion",
        description="Virtual cage dilation distance along averaged low-poly normals",
        default=0.05,
        min=0.0,
        soft_max=2.0,
        precision=4,
        update=_on_cage_param_changed,
    )
    show_cage_preview: BoolProperty(
        name="Preview Cage",
        description="Display a live wireframe preview of the dilated virtual cage",
        default=False,
        update=_on_cage_param_changed,
    )

    # Bake mode & map selection
    bake_mode: EnumProperty(
        name="Mode",
        items=[
            ("BATCH", "Batch", "Bake multiple selected maps reusing the GPU BVH"),
            ("SINGLE", "Single", "Bake a single map"),
        ],
        default="BATCH",
        update=_on_bake_param_changed,
    )
    map_type: EnumProperty(
        name="Map",
        items=[
            ("NORMAL_TANGENT", "Normal", "Tangent-space Normal Map (MikkTSpace)"),
            ("AMBIENT_OCCLUSION", "AO", "Ambient Occlusion"),
            ("CURVATURE", "Curvature", "Surface curvature"),
            ("MATERIAL_ID", "Material ID", "Flat material color ID mask"),
            ("HEIGHT", "Height", "Signed displacement height"),
            ("CHANNEL_PACK", "Channel Pack", "Pack AO / Curvature / Height / ID into RGBA"),
        ],
        default="NORMAL_TANGENT",
        update=_on_bake_param_changed,
    )

    # Batch map checkboxes
    batch_normal: BoolProperty(name="Normal", default=True, update=_on_bake_param_changed)
    batch_ao: BoolProperty(name="AO", default=True, update=_on_bake_param_changed)
    batch_curvature: BoolProperty(name="Curvature", default=False, update=_on_bake_param_changed)
    batch_matid: BoolProperty(name="Material ID", default=False, update=_on_bake_param_changed)
    batch_height: BoolProperty(name="Height", default=False, update=_on_bake_param_changed)
    batch_pack: BoolProperty(name="Channel Pack", default=False, update=_on_bake_param_changed)

    # Resolution & quality
    resolution: EnumProperty(
        name="Size",
        items=[
            ("512", "512", "512 x 512"),
            ("1024", "1K", "1024 x 1024"),
            ("2048", "2K", "2048 x 2048"),
            ("4096", "4K", "4096 x 4096"),
        ],
        default="2048",
    )
    msaa_samples: EnumProperty(
        name="MSAA",
        items=[
            ("1", "1x", "No anti-aliasing"),
            ("4", "4x", "4x Rotated Grid MSAA"),
            ("8", "8x", "8x R2 MSAA"),
            ("16", "16x", "16x R2 MSAA"),
        ],
        default="4",
    )

    # Map-specific settings
    ao_samples: EnumProperty(
        name="AO Samples",
        items=[
            ("16", "16", "Fast preview"),
            ("32", "32", "Draft"),
            ("64", "64", "Balanced"),
            ("128", "128", "High quality"),
            ("256", "256", "Production"),
        ],
        default="64",
    )
    max_distance: FloatProperty(
        name="AO Dist",
        description="Max AO ray distance (0 = automatic)",
        default=1.0,
        min=0.0,
        soft_max=50.0,
        update=_on_bake_param_changed,
    )
    curvature_radius: FloatProperty(
        name="Curv Radius",
        description="World-space probe radius (0 = auto)",
        default=0.0,
        min=0.0,
        soft_max=1.0,
        precision=4,
        update=_on_bake_param_changed,
    )
    curvature_strength: FloatProperty(
        name="Curv Strength",
        default=1.5,
        min=0.1,
        soft_max=10.0,
        update=_on_bake_param_changed,
    )

    # Channel Packing
    channel_r: EnumProperty(name="R", items=CHAN_ENUM_ITEMS, default="AO", update=_on_bake_param_changed)
    channel_g: EnumProperty(name="G", items=CHAN_ENUM_ITEMS, default="CURVATURE", update=_on_bake_param_changed)
    channel_b: EnumProperty(name="B", items=CHAN_ENUM_ITEMS, default="HEIGHT", update=_on_bake_param_changed)
    channel_a: EnumProperty(name="A", items=CHAN_ENUM_ITEMS, default="ONE", update=_on_bake_param_changed)
    invert_r: BoolProperty(name="Inv", default=False, update=_on_bake_param_changed)
    invert_g: BoolProperty(name="Inv", default=False, update=_on_bake_param_changed)
    invert_b: BoolProperty(name="Inv", default=False, update=_on_bake_param_changed)
    invert_a: BoolProperty(name="Inv", default=False, update=_on_bake_param_changed)

    # Live Preview
    live_preview: BoolProperty(
        name="Live Preview",
        description="Cache BVH on GPU and re-render TurboBake_Preview interactively",
        default=False,
        update=_on_live_preview_toggled,
    )
    preview_resolution: EnumProperty(
        name="Preview Res",
        items=[
            ("128", "128", "128 x 128"),
            ("256", "256", "256 x 256"),
            ("512", "512", "512 x 512"),
        ],
        default="256",
        update=_on_bake_param_changed,
    )
    preview_elapsed_ms: FloatProperty(name="Preview Time (ms)", default=0.0)

    # Auto-Apply
    auto_apply_material: BoolProperty(
        name="Auto-Apply",
        description="Automatically apply baked maps to a Principled BSDF preview material on Low-Poly",
        default=True,
    )

    # Paint Masks (sub-panel)
    skew_image: PointerProperty(
        name="Skew",
        description="Grayscale UV mask: 0=cage normal, 1=orthogonal low-poly normal",
        type=bpy.types.Image,
        update=_on_bake_param_changed,
    )
    offset_image: PointerProperty(
        name="Offset",
        description="Grayscale UV mask: 0.5=1.0x extrusion, 1.0=2.0x, 0.0=0.0x",
        type=bpy.types.Image,
        update=_on_bake_param_changed,
    )

    # Output & Export (sub-panel)
    padding_pixels: IntProperty(
        name="UV Padding",
        description="UV seam dilation radius in pixels via JFA (0 = off)",
        default=16,
        min=0,
        max=256,
    )
    normal_space: EnumProperty(
        name="Normals",
        items=[
            ("OPENGL", "OpenGL (+Y)", "Blender, Unity, Godot"),
            ("DIRECTX", "DirectX (-Y)", "Unreal Engine, DirectX"),
        ],
        default="OPENGL",
        update=_on_bake_param_changed,
    )
    output_format: EnumProperty(
        name="Format",
        items=[
            ("PNG_16", "PNG 16-bit", "16-bit RGBA PNG"),
            ("PNG_8_DITHERED", "PNG 8-bit", "8-bit RGBA PNG with TPDF dithering"),
            ("EXR_32", "EXR 32-bit", "32-bit float RGBA OpenEXR"),
        ],
        default="PNG_16",
    )
    auto_save: BoolProperty(name="Auto-Save", default=True)
    output_dir: StringProperty(
        name="Output Dir",
        subtype="DIR_PATH",
        default="//textures/",
    )
    file_prefix: StringProperty(
        name="Prefix",
        description="File prefix (leave empty to use Low-Poly mesh name)",
        default="",
    )

    # Runtime status
    is_baking: BoolProperty(name="Is Baking", default=False)
    bake_progress: FloatProperty(
        name="Progress",
        subtype="PERCENTAGE",
        min=0.0,
        max=100.0,
        default=0.0,
    )
    bake_stage: StringProperty(name="Stage", default="")
    last_status: StringProperty(name="Last Status", default="")
    last_status_ok: BoolProperty(name="Last Status OK", default=True)
    last_elapsed_ms: FloatProperty(name="Last Elapsed (ms)", default=0.0)


class TURBOBAKE_OT_pack_preset(bpy.types.Operator):
    bl_idname = "turbobake.pack_preset"
    bl_label = "Apply Channel Pack Preset"
    preset: StringProperty(default="ORM")

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = context.scene.turbobake
        props.invert_r = props.invert_g = props.invert_b = props.invert_a = False
        if self.preset == "ORM":
            props.channel_r, props.channel_g, props.channel_b, props.channel_a = "AO", "CURVATURE", "ZERO", "ONE"
        elif self.preset == "ACH":
            props.channel_r, props.channel_g, props.channel_b, props.channel_a = "AO", "CURVATURE", "HEIGHT", "ONE"
        elif self.preset == "UNITY":
            props.channel_r, props.channel_g, props.channel_b, props.channel_a = "ZERO", "AO", "CURVATURE", "HEIGHT"
        _schedule_preview_update(context, invalidate_scene=False)
        return {"FINISHED"}


class TURBOBAKE_OT_create_mask(bpy.types.Operator):
    bl_idname = "turbobake.create_paint_mask"
    bl_label = "Create Paint Mask"
    bl_description = "Create a 512x512 grayscale mask ready for Texture Paint"
    mask_kind: StringProperty(default="SKEW")

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = context.scene.turbobake
        is_skew = self.mask_kind == "SKEW"
        name = "TurboBake_SkewMask" if is_skew else "TurboBake_OffsetMask"
        fill = 0.0 if is_skew else 0.5

        img = bpy.data.images.get(name)
        if img is None:
            img = bpy.data.images.new(name=name, width=512, height=512, alpha=False, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        img.generated_color = (fill, fill, fill, 1.0)
        pixels = [fill, fill, fill, 1.0] * (img.size[0] * img.size[1])
        img.pixels.foreach_set(pixels)
        img.update()

        if is_skew:
            props.skew_image = img
        else:
            props.offset_image = img
        self.report({"INFO"}, f"Created '{name}' for Texture Paint")
        return {"FINISHED"}


class TURBOBAKE_OT_refresh_preview(bpy.types.Operator):
    bl_idname = "turbobake.refresh_preview"
    bl_label = "Refresh Preview"
    bl_description = "Rebuild cached GPU scene and update TurboBake_Preview"

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            _render_live_preview_now(context, rebuild_scene=True)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class TURBOBAKE_OT_apply_preview_material(bpy.types.Operator):
    bl_idname = "turbobake.apply_preview_material"
    bl_label = "Apply to Low-Poly"
    bl_description = "Wire baked Normal / AO maps onto a Principled BSDF preview material on the Low-Poly mesh"

    def execute(self, context: bpy.types.Context) -> set[str]:
        low_objs = _get_target_low_objects(context)
        ok, msg = apply_preview_material(low_objs)
        if not ok:
            self.report({"WARNING"}, msg)
            return {"CANCELLED"}
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class TURBOBAKE_OT_bake(bpy.types.Operator):
    bl_idname = "turbobake.bake"
    bl_label = "Bake (GPU)"
    bl_description = "Bake selected map(s) asynchronously on Vulkan GPU"

    def execute(self, context: bpy.types.Context) -> set[str]:
        global _ACTIVE_BATCH
        props = context.scene.turbobake

        if _ACTIVE_BATCH is not None:
            self.report({"WARNING"}, "A TurboBake job is already running.")
            return {"CANCELLED"}

        engine, err = native.get_engine()
        if engine is None:
            self.report({"ERROR"}, f"TurboBake unavailable: {err}")
            return {"CANCELLED"}

        # Determine requested map list
        requested_maps: List[int] = []
        if props.bake_mode == "SINGLE":
            requested_maps.append(MAP_ENUM_TO_INT[props.map_type])
        else:
            if props.batch_normal:
                requested_maps.append(native.TB_MAP_NORMAL_TANGENT)
            if props.batch_ao:
                requested_maps.append(native.TB_MAP_AMBIENT_OCCLUSION)
            if props.batch_curvature:
                requested_maps.append(native.TB_MAP_CURVATURE)
            if props.batch_matid:
                requested_maps.append(native.TB_MAP_MATERIAL_ID)
            if props.batch_height:
                requested_maps.append(native.TB_MAP_HEIGHT)
            if props.batch_pack:
                requested_maps.append(native.TB_MAP_CHANNEL_PACK)
            if not requested_maps:
                self.report({"ERROR"}, "Select at least one map to bake.")
                return {"CANCELLED"}

        try:
            low_mesh, high_mesh, low_objs = _extract_current_meshes(context)
        except Exception as exc:
            self.report({"ERROR"}, f"Mesh extraction failed: {exc}")
            return {"CANCELLED"}

        # Build GPU-resident scene ONCE (reused across every map in the batch!)
        try:
            gpu_scene = engine.create_scene(
                low_mesh.positions,
                low_mesh.normals,
                low_mesh.uvs,
                low_mesh.indices,
                low_material_ids=low_mesh.face_material_ids,
                low_group_ids=low_mesh.face_group_ids,
                low_material_colors=low_mesh.material_colors,
                high_positions=high_mesh.positions if high_mesh else None,
                high_normals=high_mesh.normals if high_mesh else None,
                high_indices=high_mesh.indices if high_mesh else None,
                high_material_ids=high_mesh.face_material_ids if high_mesh else None,
                high_group_ids=high_mesh.face_group_ids if high_mesh else None,
                high_material_colors=high_mesh.material_colors if high_mesh else None,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        res = int(props.resolution)
        fmt_map = {
            "PNG_16": native.TB_FORMAT_PNG_16,
            "PNG_8_DITHERED": native.TB_FORMAT_PNG_8_DITHERED,
            "EXR_32": native.TB_FORMAT_EXR_32,
        }
        fmt = fmt_map[props.output_format]
        ext = ".exr" if props.output_format == "EXR_32" else ".png"
        normal_space = (
            native.TB_NORMAL_DIRECTX if props.normal_space == "DIRECTX" else native.TB_NORMAL_OPENGL
        )
        skew_mask = mesh_extract.extract_grayscale_image_mask(props.skew_image)
        offset_mask = mesh_extract.extract_grayscale_image_mask(props.offset_image)

        out_dir = ""
        prefix = ""
        if props.auto_save:
            out_dir, _used_tmp = resolve_output_dir(props.output_dir)
            prefix = _resolve_file_prefix(props, low_objs)

        common_kwargs = dict(
            width=res,
            height=res,
            samples_per_texel=int(props.ao_samples),
            msaa_samples=int(props.msaa_samples),
            max_distance=float(props.max_distance),
            cage_extrusion=float(props.cage_extrusion),
            padding_pixels=int(props.padding_pixels),
            output_format=fmt,
            normal_space=normal_space,
            curvature_radius=float(props.curvature_radius),
            curvature_strength=float(props.curvature_strength),
            match_by_group=bool(props.match_by_name),
            channel_r=CHAN_ENUM_TO_INT[props.channel_r],
            channel_g=CHAN_ENUM_TO_INT[props.channel_g],
            channel_b=CHAN_ENUM_TO_INT[props.channel_b],
            channel_a=CHAN_ENUM_TO_INT[props.channel_a],
            channel_invert_mask=_channel_invert_mask(props),
            skew_map=skew_mask,
            offset_map=offset_mask,
        )

        tasks: List[_BakeTask] = []
        for mtype in requested_maps:
            suffix = MAP_FILE_SUFFIXES.get(mtype, "Map")
            out_path = str(Path(out_dir) / f"{prefix}_{suffix}{ext}") if out_dir else ""
            tasks.append(
                _BakeTask(
                    map_type=mtype,
                    label=MAP_SHORT_LABELS.get(mtype, suffix),
                    image_name=MAP_IMAGE_NAMES.get(mtype, "TurboBake_Result"),
                    output_path=out_path,
                    bake_kwargs=common_kwargs,
                )
            )

        batch = _BatchState(
            scene=gpu_scene,
            tasks=tasks,
            resolution=res,
            low_object_names=[obj.name for obj in low_objs],
            auto_apply=bool(props.auto_apply_material),
        )

        try:
            _start_next_batch_task(batch, props)
        except Exception as exc:
            batch.destroy()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        _ACTIVE_BATCH = batch
        props.is_baking = True
        props.bake_progress = 0.0
        props.last_status = ""

        if not bpy.app.timers.is_registered(_poll_bake_timer):
            bpy.app.timers.register(_poll_bake_timer, first_interval=0.05)

        return {"FINISHED"}


class TURBOBAKE_OT_cancel_bake(bpy.types.Operator):
    bl_idname = "turbobake.cancel_bake"
    bl_label = "Cancel"
    bl_description = "Cancel the active GPU bake"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _ACTIVE_BATCH is not None:
            _ACTIVE_BATCH.cancelled = True
            if _ACTIVE_BATCH.current_job is not None:
                _ACTIVE_BATCH.current_job.cancel()
            context.scene.turbobake.bake_stage = "Cancelling..."
        return {"FINISHED"}


class TURBOBAKE_OT_reinit(bpy.types.Operator):
    bl_idname = "turbobake.reinit_vulkan"
    bl_label = "Re-initialize Vulkan Backend"
    bl_description = "Reload the native Vulkan compute library"

    def execute(self, context: bpy.types.Context) -> set[str]:
        if _ACTIVE_BATCH is not None:
            self.report({"WARNING"}, "Cannot re-initialize while a bake is running.")
            return {"CANCELLED"}
        _destroy_preview_scene()
        engine, err = native.reinit_engine()
        if engine is None:
            self.report({"ERROR"}, f"Vulkan init failed: {err}")
            return {"CANCELLED"}
        info = engine.get_device_info()
        self.report({"INFO"}, f"TurboBake initialized on {info.name}")
        return {"FINISHED"}


class TURBOBAKE_PT_main(bpy.types.Panel):
    bl_label = "TurboBake"
    bl_idname = "TURBOBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboBake"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        props = context.scene.turbobake
        engine, err = native.get_engine()

        if engine is None:
            err_box = layout.box()
            err_box.label(text="Vulkan backend unavailable", icon="ERROR")
            if err:
                err_box.label(text=err[:52])
            err_box.label(text="Check Preferences > Add-ons > TurboBake")
            return

        # 1. Meshes
        mesh_col = layout.column(align=False)
        mesh_col.prop(props, "match_by_name")
        if props.match_by_name:
            row = mesh_col.row(align=True)
            row.use_property_split = False
            row.prop(props, "low_suffix", text="")
            row.prop(props, "high_suffix", text="")
            pairs = mesh_extract.find_name_matched_pairs(
                context.scene, props.low_suffix, props.high_suffix
            )
            if pairs:
                names = ", ".join(base for base, _, _ in pairs[:3])
                if len(pairs) > 3:
                    names += f" (+{len(pairs) - 3})"
                mesh_col.label(text=f"{len(pairs)} pair(s): {names}", icon="CHECKMARK")
            else:
                mesh_col.label(text="No _low / _high pairs found", icon="INFO")
        else:
            mesh_col.prop(props, "low_poly_obj")
            mesh_col.prop(props, "high_poly_obj")

        layout.separator(factor=0.6)

        # 2. Virtual Cage
        cage_col = layout.column(align=True)
        cage_col.prop(props, "cage_extrusion", slider=True)
        cage_col.prop(props, "show_cage_preview")

        layout.separator(factor=0.6)

        # 3. Bake Mode & Maps
        mode_row = layout.row(align=True)
        mode_row.use_property_split = False
        mode_row.prop(props, "bake_mode", expand=True)

        show_ao = False
        show_curv = False
        show_pack = False

        if props.bake_mode == "BATCH":
            grid = layout.grid_flow(columns=2, align=True, even_columns=True)
            grid.use_property_split = False
            grid.prop(props, "batch_normal", toggle=True)
            grid.prop(props, "batch_ao", toggle=True)
            grid.prop(props, "batch_curvature", toggle=True)
            grid.prop(props, "batch_matid", toggle=True)
            grid.prop(props, "batch_height", toggle=True)
            grid.prop(props, "batch_pack", toggle=True)

            show_ao = props.batch_ao or (
                props.batch_pack
                and "AO" in (props.channel_r, props.channel_g, props.channel_b, props.channel_a)
            )
            show_curv = props.batch_curvature or (
                props.batch_pack
                and "CURVATURE"
                in (props.channel_r, props.channel_g, props.channel_b, props.channel_a)
            )
            show_pack = props.batch_pack
        else:
            layout.prop(props, "map_type")
            show_ao = props.map_type == "AMBIENT_OCCLUSION" or (
                props.map_type == "CHANNEL_PACK"
                and "AO" in (props.channel_r, props.channel_g, props.channel_b, props.channel_a)
            )
            show_curv = props.map_type == "CURVATURE" or (
                props.map_type == "CHANNEL_PACK"
                and "CURVATURE"
                in (props.channel_r, props.channel_g, props.channel_b, props.channel_a)
            )
            show_pack = props.map_type == "CHANNEL_PACK"

        # Quality
        qual_col = layout.column(align=True)
        qual_col.prop(props, "resolution")
        qual_col.prop(props, "msaa_samples")

        if show_ao:
            ao_col = layout.column(align=True)
            ao_col.prop(props, "ao_samples")
            ao_col.prop(props, "max_distance")

        if show_curv:
            curv_col = layout.column(align=True)
            curv_col.prop(props, "curvature_radius")
            curv_col.prop(props, "curvature_strength")

        if show_pack:
            pbox = layout.box()
            pbox.use_property_split = False
            prow = pbox.row(align=True)
            for label, code in (("ORM", "ORM"), ("ACH", "ACH"), ("Unity", "UNITY")):
                op = prow.operator("turbobake.pack_preset", text=label)
                op.preset = code
            for ch, inv in (
                ("channel_r", "invert_r"),
                ("channel_g", "invert_g"),
                ("channel_b", "invert_b"),
                ("channel_a", "invert_a"),
            ):
                r = pbox.row(align=True)
                r.prop(props, ch)
                r.prop(props, inv, toggle=True)

        # Live Preview
        prev_row = layout.row(align=True)
        prev_row.use_property_split = False
        prev_row.prop(props, "live_preview", icon="HIDE_OFF", toggle=True)
        if props.live_preview:
            prev_row.operator("turbobake.refresh_preview", text="", icon="FILE_REFRESH")
            layout.prop(props, "preview_resolution")

        layout.separator(factor=0.6)

        # Primary Bake / Progress & Cancel
        if props.is_baking:
            pbox = layout.box()
            pbox.use_property_split = False
            pbox.label(text=props.bake_stage or "Baking...", icon="TIME")
            pbox.prop(props, "bake_progress", slider=True, text="")
            pbox.operator("turbobake.cancel_bake", icon="CANCEL")
        else:
            brow = layout.row()
            brow.scale_y = 1.5
            brow.operator("turbobake.bake", text="Bake (GPU)", icon="RENDER_STILL")

        # Single-line condensed status
        if props.last_status:
            icon = "CHECKMARK" if props.last_status_ok else "ERROR"
            layout.label(text=props.last_status, icon=icon)

        # Apply to Low-Poly + Auto-Apply
        apply_row = layout.row(align=True)
        apply_row.use_property_split = False
        apply_row.operator("turbobake.apply_preview_material", icon="MATERIAL")
        apply_row.prop(props, "auto_apply_material", text="Auto", toggle=True)


class TURBOBAKE_PT_paint_masks(bpy.types.Panel):
    bl_label = "Paint Masks"
    bl_idname = "TURBOBAKE_PT_paint_masks"
    bl_parent_id = "TURBOBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboBake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        props = context.scene.turbobake

        r1 = layout.row(align=True)
        r1.prop(props, "skew_image")
        op1 = r1.operator("turbobake.create_paint_mask", text="", icon="ADD")
        op1.mask_kind = "SKEW"

        r2 = layout.row(align=True)
        r2.prop(props, "offset_image")
        op2 = r2.operator("turbobake.create_paint_mask", text="", icon="ADD")
        op2.mask_kind = "OFFSET"


class TURBOBAKE_PT_output(bpy.types.Panel):
    bl_label = "Output & Export"
    bl_idname = "TURBOBAKE_PT_output"
    bl_parent_id = "TURBOBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboBake"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        props = context.scene.turbobake

        layout.prop(props, "padding_pixels")
        layout.prop(props, "normal_space")
        layout.prop(props, "output_format")
        layout.prop(props, "auto_save")

        if props.auto_save:
            layout.prop(props, "output_dir")
            layout.prop(props, "file_prefix")
            if not bpy.data.is_saved and props.output_dir.strip().startswith("//"):
                layout.label(text="Unsaved .blend: saving to temp folder", icon="INFO")


CLASSES = (
    TurboBakePreferences,
    TurboBakeProperties,
    TURBOBAKE_OT_pack_preset,
    TURBOBAKE_OT_create_mask,
    TURBOBAKE_OT_refresh_preview,
    TURBOBAKE_OT_apply_preview_material,
    TURBOBAKE_OT_bake,
    TURBOBAKE_OT_cancel_bake,
    TURBOBAKE_OT_reinit,
    TURBOBAKE_PT_main,
    TURBOBAKE_PT_paint_masks,
    TURBOBAKE_PT_output,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.turbobake = PointerProperty(type=TurboBakeProperties)


def unregister() -> None:
    if bpy.app.timers.is_registered(_poll_bake_timer):
        bpy.app.timers.unregister(_poll_bake_timer)
    if bpy.app.timers.is_registered(_live_preview_timer):
        bpy.app.timers.unregister(_live_preview_timer)
    _cleanup_active_batch()
    _destroy_preview_scene()
    _remove_cage_preview()
    if hasattr(bpy.types.Scene, "turbobake"):
        del bpy.types.Scene.turbobake
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
