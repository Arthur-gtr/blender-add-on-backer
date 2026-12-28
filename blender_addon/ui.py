"""Blender UI panel and operators for TurboBake (Milestone 0)."""

from __future__ import annotations

import bpy
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty

from . import native

TEST_IMAGE_NAME = "TurboBake_Test"


class TurboBakeProperties(bpy.types.PropertyGroup):
    test_resolution: EnumProperty(
        name="Resolution",
        description="Resolution of the Vulkan compute test image",
        items=[
            ("256", "256 x 256", "256x256 RGBA float32"),
            ("512", "512 x 512", "512x512 RGBA float32"),
            ("1024", "1024 x 1024", "1024x1024 RGBA float32"),
            ("2048", "2048 x 2048", "2048x2048 RGBA float32"),
        ],
        default="512",
    )
    last_status: StringProperty(
        name="Last Status",
        default="",
    )
    last_elapsed_ms: FloatProperty(
        name="Last Elapsed (ms)",
        default=0.0,
    )


class TURBOBAKE_OT_reinit(bpy.types.Operator):
    bl_idname = "turbobake.reinit_vulkan"
    bl_label = "Re-initialize Vulkan"
    bl_description = "Reload the native TurboBake library and re-initialize Vulkan"

    def execute(self, context: bpy.types.Context) -> set[str]:
        engine, err = native.reinit_engine()
        if engine is None:
            self.report({"ERROR"}, f"TurboBake init failed: {err}")
            return {"CANCELLED"}
        info = engine.get_device_info()
        self.report({"INFO"}, f"TurboBake initialized on {info.name}")
        return {"FINISHED"}


class TURBOBAKE_OT_test_compute(bpy.types.Operator):
    bl_idname = "turbobake.test_compute"
    bl_label = "Run Vulkan Compute Test"
    bl_description = "Execute the Vulkan compute shader and load the output into a Blender image"

    def execute(self, context: bpy.types.Context) -> set[str]:
        props = context.scene.turbobake
        engine, err = native.get_engine()
        if engine is None:
            self.report({"ERROR"}, f"TurboBake unavailable: {err}")
            return {"CANCELLED"}

        res = int(props.test_resolution)
        try:
            pixels, elapsed_ms = engine.run_compute_test(res, res)
            info = engine.get_device_info()
        except Exception as exc:
            props.last_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        img = bpy.data.images.get(TEST_IMAGE_NAME)
        if img is not None and (img.size[0] != res or img.size[1] != res):
            bpy.data.images.remove(img)
            img = None

        if img is None:
            img = bpy.data.images.new(
                name=TEST_IMAGE_NAME,
                width=res,
                height=res,
                alpha=True,
                float_buffer=True,
            )

        img.pixels.foreach_set(pixels.ravel())
        img.update()

        props.last_elapsed_ms = elapsed_ms
        props.last_status = f"OK ({res}x{res} in {elapsed_ms:.2f} ms)"

        self.report(
            {"INFO"},
            f"TurboBake Vulkan compute test OK ({res}x{res} in {elapsed_ms:.2f} ms on {info.name})",
        )
        return {"FINISHED"}


class TURBOBAKE_PT_main(bpy.types.Panel):
    bl_label = "TurboBake"
    bl_idname = "TURBOBAKE_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "TurboBake"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        props = context.scene.turbobake
        engine, err = native.get_engine()

        box = layout.box()
        box.label(text="Vulkan Compute Engine", icon="SHADERFX")

        if engine is None:
            box.label(text="Engine unavailable", icon="ERROR")
            if err:
                box.label(text=err[:64])
            box.operator("turbobake.reinit_vulkan", icon="FILE_REFRESH")
            return

        ver = engine.get_version()
        info = engine.get_device_info()
        box.label(text=f"Core v{ver[0]}.{ver[1]}.{ver[2]} | Vulkan {info.api_version}")
        box.label(text=f"GPU: {info.name}")
        box.label(text=f"Type: {info.device_type}")

        col = layout.column(align=True)
        col.prop(props, "test_resolution")
        col.operator("turbobake.test_compute", icon="PLAY")

        if props.last_status:
            status_box = layout.box()
            status_box.label(text=props.last_status, icon="CHECKMARK")
            status_box.label(text=f"Image: '{TEST_IMAGE_NAME}' (Image Editor)")

        layout.operator("turbobake.reinit_vulkan", icon="FILE_REFRESH")


CLASSES = (
    TurboBakeProperties,
    TURBOBAKE_OT_reinit,
    TURBOBAKE_OT_test_compute,
    TURBOBAKE_PT_main,
)


def register() -> None:
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.turbobake = PointerProperty(type=TurboBakeProperties)


def unregister() -> None:
    if hasattr(bpy.types.Scene, "turbobake"):
        del bpy.types.Scene.turbobake
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
