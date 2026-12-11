"""Play a SPlisHSPlasH VTK particle series in Polyscope.

Usage:
    python view_vtk.py <folder containing the .vtk frames>   (searched recursively)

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

PARTICLE_RADIUS = 0.010  # set to the scene's particleRadius


def natural_key(path):
    # frame_2.vtk before frame_10.vtk
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path)]


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python view_vtk.py <folder with .vtk frames>")

    files = sorted(
        glob.glob(os.path.join(sys.argv[1], "**", "*.vtk"), recursive=True),
        key=natural_key,
    )
    if not files:
        sys.exit(f"no .vtk files found under {sys.argv[1]}")
    print(f"found {len(files)} frames, first: {files[0]}")

    cache = {}

    def load(i):
        if i not in cache:
            mesh = pv.read(files[i])
            data = {name: np.asarray(mesh.point_data[name]) for name in mesh.point_data.keys()}
            cache[i] = (np.asarray(mesh.points), data)
        return cache[i]

    ps.init()
    ps.set_up_dir("y_up")
    ps.set_ground_plane_mode("none")

    channel = os.path.join(os.path.dirname(files[0]), "wave_channel.obj")
    if not os.path.isfile(channel):
        channel = os.path.join(os.path.dirname(files[0]), "scene.obj")
    if os.path.isfile(channel):
        bed = pv.read(channel)
        ps.register_surface_mesh("scene geometry", bed.points, bed.regular_faces)

    pts, _ = load(0)
    cloud = ps.register_point_cloud("fluid", pts)
    cloud.set_radius(PARTICLE_RADIUS, relative=False)

    state = {"frame": 0, "playing": False, "fps": 25.0, "last": time.time(), "shown": -1,
             "color": "density"}

    def show(i):
        nonlocal cloud
        pts, data = load(i)
        if cloud.n_points() != len(pts):
            cloud = ps.register_point_cloud("fluid", pts)
            cloud.set_radius(PARTICLE_RADIUS, relative=False)
        else:
            cloud.update_point_positions(pts)
        if state["color"] == "velocity_magnitude":
            values = np.linalg.norm(data["velocity"], axis=1)
        else:
            values = data[state["color"]]
        # always the same name, always enabled, so the choice can't get stuck
        cloud.add_scalar_quantity("color", values, enabled=True)
        state["shown"] = i

    def callback():
        _, state["playing"] = psim.Checkbox("Play", state["playing"])
        _, state["fps"] = psim.SliderFloat("Frames/sec", state["fps"], v_min=1.0, v_max=100.0)
        _, state["frame"] = psim.SliderInt("Frame", state["frame"], v_min=0, v_max=len(files) - 1)

        psim.Text("Color by:")
        for option in ("density", "velocity_magnitude"):
            if psim.RadioButton(option, state["color"] == option):
                state["color"] = option
                state["shown"] = -1  # force a refresh with the new choice

        now = time.time()
        if state["playing"] and now - state["last"] >= 1.0 / state["fps"]:
            state["frame"] = (state["frame"] + 1) % len(files)
            state["last"] = now

        if state["frame"] != state["shown"]:
            show(state["frame"])

    show(0)
    ps.set_user_callback(callback)
    ps.show()


if __name__ == "__main__":
    main()