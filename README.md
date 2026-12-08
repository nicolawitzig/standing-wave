# DFSPH fluid simulation

Build with CMake and Eigen 3, then simulate two seconds and view the exported frames.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/sph 2 output/cube cube 512
python tools/view_vtk.py output/cube
./build/src/surface/surface_converter output/cube output/cube_obj 0.5
python tools/view_obj.py output/cube_obj
```

Usage is `sph <seconds> <output-folder> [cube|waterfall|wave] [initial-particle-count]`.
The default scene is a falling cube with 512 particles. The waterfall starts with
128 particles by default and emits more as it runs.

Choose a new or empty output folder. The simulator writes binary
`ParticleData_Fluid_<frame>.vtk` files at time zero, every 0.02 simulated seconds,
and at the requested end time. Each frame contains particle positions, IDs,
density and velocity. The viewer requires `polyscope`, `pyvista` and `numpy`.

## Surface reconstruction

`surface_converter` turns each VTK particle frame into an OBJ triangle mesh using
marching cubes, with optional smoothing.

```sh
surface_converter <input_dir> <output_dir> <threshold> \
    [cubeSizeFactor] [smoothingFactor] [maxFrames] [iterations] [N_HS]
```

| Argument | Default | Meaning |
|---|---|---|
| `threshold` | required | Field value at which the surface is extracted |
| `cubeSizeFactor` | 0.5 | Cube size as a multiple of the particle radius; smaller is finer and slower |
| `smoothingFactor` | 2.0 | Kernel support radius is `2 * smoothingFactor * particleRadius` |
| `maxFrames` | 0 | Number of frames to convert; 0 converts all |
| `iterations` | 0 | Mesh smoothing iterations; 0 disables smoothing |
| `N_HS` | 13 | Neighbor count at which a vertex gets full smoothing |

The input directory must contain the `.vtk` frames, each with a `density` array,
and a `params.txt` holding the particle radius and mass. Frames are processed in
parallel, and existing OBJ files with the same names are overwritten.

Example with smoothing:

```sh
./build/src/surface/surface_converter output/cube output/cube_obj 0.5 0.5 2.0 0 10
```

## Wave example

```sh
./build/sph 7 output/wave-5m wave
python tools/view_vtk.py output/wave-5m
```

The ramp starts dry, so to see a wave you need about 7 simulated seconds. The viewer
loads the bed and outlet weir from `wave_channel.obj` alongside the frames.
The profile, width, inlet and tailwater settings are in `wave_channel.h`.

## Pressure solver device

The simulator selects a GPU at startup and prints its name. macOS builds use
Metal. Windows and Linux builds use OpenCL on a GPU with a compatible 1.2
driver. For OpenCL builds, install the Khronos OpenCL headers before configuring
CMake, or set `SPH_OPENCL_INCLUDE_DIR` to the directory containing `CL/cl.h`.
If GPU support is unavailable, automatic mode runs both solves on the OpenMP CPU
backend. To build a CPU-only executable, configure with `-DSPH_ENABLE_GPU=OFF`.

Existing scene commands use automatic selection. Set `SPH_PRESSURE_BACKEND` to
`cpu` for the double-precision reference or `gpu` to require hardware execution
and report any error. For example, on macOS or Linux:

```sh
SPH_PRESSURE_BACKEND=gpu ./build/sph 7 output/wave-gpu wave 23040
```

In Windows PowerShell, set `$env:SPH_PRESSURE_BACKEND = "gpu"` before running
the executable. GPU pressure calculations use single precision; VTK output
keeps its original format. Neighbour search, integration and output run on the
CPU. To compare short CPU and GPU trajectories using the viewer's Python
environment, run `python tools/check_pressure_backends.py ./build/sph`.
