"""Compare a GPU-enabled sph executable with its CPU reference on short trajectories."""
import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pyvista as pv


def compare(executable, folder, scene, duration, count):
    series = []
    for mode in ("cpu", "gpu"):
        path = folder / f"{scene}-{mode}"
        subprocess.run(
            [executable, str(duration), path, scene, str(count)],
            env=dict(os.environ, SPH_PRESSURE_BACKEND=mode), check=True,
        )
        series.append(sorted(path.glob("ParticleData_Fluid_*.vtk")))
    cpu_frames, gpu_frames = series
    assert [f.name for f in cpu_frames] == [f.name for f in gpu_frames]
    for cpu_file, gpu_file in zip(cpu_frames, gpu_frames):
        cpu, gpu = pv.read(cpu_file), pv.read(gpu_file)
        np.testing.assert_array_equal(cpu["id"], gpu["id"])
        for label, a, b, atol in (
            ("position", cpu.points, gpu.points, 1e-4),
            ("velocity", cpu["velocity"], gpu["velocity"], 5e-3),
            ("density", cpu["density"], gpu["density"], 0.5),
        ):
            np.testing.assert_allclose(a, b, atol=atol, rtol=0, equal_nan=False,
                                       err_msg=f"{scene} {cpu_file.name} {label}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sph", type=Path)
    executable = parser.parse_args().sph.resolve()
    with TemporaryDirectory() as directory:
        # Cube reaches the floor. Wave emits and drains, invalidating cached geometry.
        compare(executable, Path(directory), "cube", 0.25, 64)
        compare(executable, Path(directory), "wave", 0.12, 2880)
    print("CPU and GPU pressure trajectories agree within tolerance.")
