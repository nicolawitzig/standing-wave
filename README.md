# DFSPH fluid simulation

Build with CMake and Eigen 3, then simulate two seconds and view the exported frames.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/src/standing_wave cube 512 output/cube 101 --write
python tools/view_vtk.py output/cube
./build/src/surface/surface_converter output/cube output/cube_obj 0.5
python tools/view_obj.py output/cube_obj
```

Usage is `standing_wave [cube|waterfall|wintiwelle] [initial-particle-count] [output-dir] [frame-count] [--write]`. The default scene is a falling cube with 2048 fluid particles. The waterfall starts with 128 fluid particles by default and emits more as it runs. Wintiwelle starts with 512 fluid particles by default. The solver samples the scene mesh to create stationary boundary particles.

Without --write, the program opens an interactive Polyscope viewer, where you can run or single-step the simulation. The output folder and frame count are only used with --write, which must be the last argument.

With --write, the output folder defaults to output and the frame count to 250 (about 5 simulated seconds). Choose a new or empty output folder. The simulator writes params.txt (particle radius and mass) and binary ParticleData_Fluid_<frame>.vtk files at time zero and then every 0.02 simulated seconds, so 101 frames cover two seconds. Each frame contains fluid particle positions, IDs, density and velocity. The viewer requires polyscope, pyvista and numpy.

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

## Interactive Wintiwelle scene

Build the merged Polyscope executable, then open the channel:

```sh
cmake -S . -B build/merged -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build/merged --config Release --target standing_wave
./build/merged/src/standing_wave wintiwelle
```

The viewer opens paused. Select **Run** for playback or **Step** for one solver
step. The mesh supplies the stationary boundary particles. The displayed fluid
starts in the lowest pool, and the inlet begins feeding the upper bed on the
first step. The number after the scene name sets the initial fluid count. Increasing it also increases the resolution of boundary sampling.

To export four frames with the same inlet, outlet, and boundary geometry:

```sh
./build/merged/src/standing_wave wintiwelle 512 output/wintiwelle 4 --write
python tools/view_vtk.py output/wintiwelle
```

The output includes `wave_channel.obj` for playback. The runtime mesh comes
from the Wintiwelle STEP assembly, with grate panels represented as solid
envelopes. The scene name `wave` is an alias for `wintiwelle`.

## Pressure solver device

The simulator selects a GPU at startup and prints its name. macOS builds use
Metal. Windows and Linux builds use OpenCL on a GPU with a compatible 1.2
driver. For OpenCL builds, install the Khronos OpenCL headers before configuring
CMake, or set `SPH_OPENCL_INCLUDE_DIR` to the directory containing `CL/cl.h`.
If GPU support is unavailable, automatic mode runs both solves on the OpenMP CPU
backend. To build a CPU-only executable, configure with `-DSPH_ENABLE_GPU=OFF`.

Existing scene commands use automatic selection. Set `SPH_PRESSURE_BACKEND` to
`cpu` for the CPU solver or `gpu` to require hardware execution
and report any error. For example, on macOS or Linux:

```sh
SPH_PRESSURE_BACKEND=gpu ./build/merged/src/standing_wave wintiwelle 512 output/wave-gpu 4 --write
```

In Windows PowerShell, set `$env:SPH_PRESSURE_BACKEND = "gpu"` before running
the executable. GPU pressure calculations use single precision; VTK output
keeps its original format. Neighbour search, integration and output run on the
CPU.
