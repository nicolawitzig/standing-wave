"""Render an OBJ surface mesh series to an MP4 with a water-like look.

Usage:
    python render_mp4.py <folder with .obj frames> [output.mp4] [fps]

A preview window opens first: position the camera, then close the window
to start rendering.

Install:
    pip install polyscope pyvista numpy
    sudo apt install ffmpeg
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import polyscope as ps
import pyvista as pv


def natural_key(path):
    # frame_2.obj before frame_10.obj
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def show(path):
    mesh = pv.read(path).triangulate()
    faces = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
    # the topology changes every frame, so register the mesh again
    surface = ps.register_surface_mesh(
        "water", np.asarray(mesh.points), faces,
        color=(0.15, 0.45, 0.75),
        material="candy",
        smooth_shade=True,
        edge_width=0.0,
    )
    surface.set_transparency(0.7)


def main():
    if not 2 <= len(sys.argv) <= 4:
        sys.exit("usage: python render_mp4.py <obj folder> [output.mp4] [fps]")

    output = sys.argv[2] if len(sys.argv) > 2 else "water.mp4"
    fps = float(sys.argv[3]) if len(sys.argv) > 3 else 50.0
    if fps <= 0:
        sys.exit("fps must be positive")

    files = sorted(
        glob.glob(os.path.join(sys.argv[1], "**", "*.obj"), recursive=True),
        key=natural_key,
    )
    if not files:
        sys.exit(f"no .obj files found under {sys.argv[1]}")
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found (sudo apt install ffmpeg)")
    print(f"found {len(files)} frames, first: {files[0]}")

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("none")
    ps.set_transparency_mode("pretty")

    # preview: set the camera, then close the window
    show(files[0])
    print("position the camera, then close the window to start rendering")
    ps.show()

    # the temporary folder is removed afterwards, so no old frames get mixed in
    with tempfile.TemporaryDirectory() as tmp:
        for i, path in enumerate(files):
            show(path)
            ps.screenshot(os.path.join(tmp, f"frame_{i:05d}.png"), transparent_bg=False)
            print(f"\rrendered {i + 1}/{len(files)}", end="", flush=True)
        print()

        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-framerate", str(fps),
                "-i", os.path.join(tmp, "frame_%05d.png"),
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                output,
            ],
            check=True,
        )

    print(f"saved {output}")


if __name__ == "__main__":
    main()