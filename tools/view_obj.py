
"""
Play an OBJ mesh animation series in Polyscope.

Usage:
    python view_obj.py <folder containing OBJ frames>

Install:
    pip install polyscope pyvista numpy
"""

import glob
import os
import re
import sys
import time

import numpy as np
import polyscope as ps
import polyscope.imgui as psim
import pyvista as pv


def natural_key(path):
    # frame_2.obj before frame_10.obj
    return [
        int(t) if t.isdigit() else t
        for t in re.split(r"(\d+)", path)
    ]


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python view_obj.py <folder with OBJ frames>")

    files = sorted(
        glob.glob(
            os.path.join(sys.argv[1], "**", "*.obj"),
            recursive=True
        ),
        key=natural_key,
    )

    if not files:
        sys.exit(f"no .obj files found under {sys.argv[1]}")

    print(f"found {len(files)} frames, first: {files[0]}")

    cache = {}

    def load(i):
        if i not in cache:
            mesh = pv.read(files[i])

            if isinstance(mesh, pv.MultiBlock):
                mesh = mesh.combine()

            mesh = mesh.extract_surface(
                algorithm="dataset_surface"
            ).triangulate()

            points = np.asarray(mesh.points).copy()

            faces = mesh.faces.reshape(-1, 4)[:, 1:].copy()

            cache[i] = (points, faces)

        return cache[i]

    # --------------------------------------------------------
    # Initialize Polyscope
    # --------------------------------------------------------

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("none")

    points, faces = load(0)

    surface = ps.register_surface_mesh(
        "mesh",
        points,
        faces
    )
    surface = ps.register_surface_mesh(
    "mesh", points, faces,
    color=(0.15, 0.45, 0.75),
    material="candy",
    smooth_shade=True,
    edge_width=0.0,
    )
    surface.set_transparency(0.7)
    ps.set_transparency_mode("simple")

    state = {
        "frame": 0,
        "playing": False,
        "fps": 25.0,
        "last": time.time(),
        "shown": -1,
        "faces": faces.copy(),
    }

    # --------------------------------------------------------
    # Update mesh
    # --------------------------------------------------------

    def show(i):
        nonlocal surface

        points, faces = load(i)

        # Check whether topology has changed
        same_topology = (
            faces.shape == state["faces"].shape
            and np.array_equal(faces, state["faces"])
        )

        if same_topology:
            # Only update vertex positions
            surface.update_vertex_positions(points)

        else:
            # Re-register mesh if topology changed
            ps.remove_surface_mesh("mesh")

            surface = ps.register_surface_mesh(
                "mesh",
                points,
                faces
            )

            state["faces"] = faces.copy()

        state["shown"] = i

    # --------------------------------------------------------
    # GUI callback
    # --------------------------------------------------------

    def callback():
        _, state["playing"] = psim.Checkbox(
            "Play",
            state["playing"]
        )

        _, state["fps"] = psim.SliderFloat(
            "Frames/sec",
            state["fps"],
            v_min=1.0,
            v_max=100.0
        )

        _, state["frame"] = psim.SliderInt(
            "Frame",
            state["frame"],
            v_min=0,
            v_max=len(files) - 1
        )

        psim.Text(f"Frame: {state['frame'] + 1} / {len(files)}")

        now = time.time()

        if (
            state["playing"]
            and now - state["last"] >= 1.0 / state["fps"]
        ):
            state["frame"] = (
                state["frame"] + 1
            ) % len(files)

            state["last"] = now

        if state["frame"] != state["shown"]:
            show(state["frame"])

    # --------------------------------------------------------
    # Start viewer
    # --------------------------------------------------------

    show(0)

    ps.set_user_callback(callback)
    ps.show()


if __name__ == "__main__":
    main()
