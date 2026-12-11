# DFSPH fluid simulation

Build with a C++20 compiler and CMake 3.28 or newer. This example simulates two seconds and reconstructs the fluid surface.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
./build/src/standing_wave cube 512 output/cube 101 --write
python tools/view_vtk.py output/cube
./build/src/surface/surface_converter output/cube output/cube_obj 0.5
python tools/view_obj.py output/cube_obj
```

Usage is `standing_wave [cube|waterfall|wintiwelle] [initial-particle-count] [output-dir] [frame-count] [--write]`. The default scene is a falling cube with 2048 fluid particles. The waterfall starts with 128 fluid particles by default and emits more as it runs. Wintiwelle starts with 512 fluid particles by default. The solver samples the scene mesh to create stationary boundary particles.

The interactive Polyscope viewer opens paused. Select a preset, adjust the framerate and substeps, or change the pressure tolerances and iteration limit while running. **Restart with spacing** resamples both the fluid and the boundaries. The CFL limit can subdivide a requested step. The default kernel support radius is twice the particle spacing.

Use `--help` for named options, including `--particle_spacing` as an alternative to the positional initial count, plus `--kernel_radius`, `--density`, and `--viscosity`. For example:

```sh
./build/src/standing_wave --scene wintiwelle --particle_spacing 0.18
```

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

## Wintiwelle and scene construction

```sh
./build/src/standing_wave wintiwelle
./build/src/standing_wave wintiwelle 512 output/wintiwelle 4 --write
python tools/view_vtk.py output/wintiwelle
```

The `wave` alias selects Wintiwelle. Its collider loads `models/wintiwelle/channel_mesh.obj`, tessellated from the STEP assembly in metres with solid envelopes for grate panels. The downstream pool is seeded at time zero. A second box emitter feeds the upper bed at 1.8 m/s, starting on the first solver step. Each new layer is one spacing thick. Both the Wintiwelle and waterfall inlets skip a site if a fluid particle is within 0.8 spacings. Before advection, fluid upstream of the plane 1.5 spacings past the inlet takes the prescribed inlet velocity. Downstream, the solver evolves the velocity freely.

The three presets are defined in `src/scene_preset.cpp`. Each assembles mesh colliders and box emitters. A kill plane removes fluid on the side its normal points into. A kill box removes fluid inside its oriented bounds. Wintiwelle uses a box aligned with the downstream lip and a plane 0.5 m below the bed. The waterfall ledge is a sampled collider. Both front ends call the same simulation and export routines. Wintiwelle exports its collider as `wave_channel.obj` for playback.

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
SPH_PRESSURE_BACKEND=gpu ./build/src/standing_wave wintiwelle 512 output/wave-gpu 4 --write
```

In Windows PowerShell, set `$env:SPH_PRESSURE_BACKEND = "gpu"` before running
the executable. GPU pressure calculations use single precision; VTK output
keeps its original format. Neighbour search, integration and output run on the
CPU.
