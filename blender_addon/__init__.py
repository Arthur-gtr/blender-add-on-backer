"""TurboBake Blender 4.2+ Extension entry point."""

from __future__ import annotations

from . import native, ui


def register() -> None:
    ui.register()


def unregister() -> None:
    ui.unregister()
    native.shutdown_engine()
