#!/usr/bin/env python3
"""Package the TurboBake Blender 4.2+ extension into an installable .zip archive."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package TurboBake Blender Extension (.zip)")
    parser.add_argument(
        "--addon-dir",
        type=Path,
        default=Path("blender_addon"),
        help="Path to the blender_addon source directory",
    )
    parser.add_argument(
        "--shader-dir",
        type=Path,
        required=True,
        help="Directory containing compiled .spv shaders",
    )
    parser.add_argument(
        "--linux-lib",
        type=Path,
        default=None,
        help="Path to compiled Linux x64 libturbobake.so",
    )
    parser.add_argument(
        "--windows-lib",
        type=Path,
        default=None,
        help="Path to compiled Windows x64 turbobake.dll",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dist/turbobake-0.1.0.zip"),
        help="Output .zip file path",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.addon_dir.is_dir():
        print(f"Error: addon directory not found: {args.addon_dir}", file=sys.stderr)
        return 1

    manifest_path = args.addon_dir / "blender_manifest.toml"
    if not manifest_path.is_file():
        print(f"Error: blender_manifest.toml not found in {args.addon_dir}", file=sys.stderr)
        return 1

    if not args.shader_dir.is_dir():
        print(f"Error: shader directory not found: {args.shader_dir}", file=sys.stderr)
        return 1

    spv_files = sorted(args.shader_dir.glob("*.spv"))
    if not spv_files:
        print(f"Error: no .spv shaders found in {args.shader_dir}", file=sys.stderr)
        return 1

    if args.linux_lib is None and args.windows_lib is None:
        print("Error: at least one of --linux-lib or --windows-lib must be provided", file=sys.stderr)
        return 1

    if args.linux_lib is not None and not args.linux_lib.is_file():
        print(f"Error: Linux library not found: {args.linux_lib}", file=sys.stderr)
        return 1

    if args.windows_lib is not None and not args.windows_lib.is_file():
        print(f"Error: Windows library not found: {args.windows_lib}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    root_folder = Path("turbobake")

    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # 1. Add blender_manifest.toml and Python sources
        zf.write(manifest_path, (root_folder / "blender_manifest.toml").as_posix())
        for py_file in sorted(args.addon_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel = py_file.relative_to(args.addon_dir)
            zf.write(py_file, (root_folder / rel).as_posix())

        # 2. Add compiled SPIR-V shaders
        for spv in spv_files:
            zf.write(spv, (root_folder / "shaders" / spv.name).as_posix())

        # 3. Add native binaries per platform
        if args.linux_lib is not None:
            zf.write(
                args.linux_lib,
                (root_folder / "bin" / "linux_x64" / "libturbobake.so").as_posix(),
            )
        if args.windows_lib is not None:
            zf.write(
                args.windows_lib,
                (root_folder / "bin" / "win_x64" / "turbobake.dll").as_posix(),
            )

    print(f"Packaged Blender extension: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
