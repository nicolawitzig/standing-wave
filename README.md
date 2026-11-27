# DFSPH fluid simulation

Build with CMake and Eigen 3, then simulate two seconds and view the exported frames.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/sph 2 output/cube cube 512
python tools/view_vtk.py output/cube
./build/surface_converter  ./output/cube ./output/cube_obj 0.5
python tools/view_obj.py output/cube_obj
```

Usage is `sph <seconds> <output-folder> [cube|waterfall] [initial-particle-count]`.
The default scene is a falling cube with 512 particles. The waterfall starts with
128 particles by default and emits more as it runs.

Choose a new or empty output folder. The simulator writes binary
`ParticleData_Fluid_<frame>.vtk` files at time zero, every 0.02 simulated seconds,
and at the requested end time. Each frame contains particle positions, IDs,
density and velocity. The viewer requires `polyscope`, `pyvista` and `numpy`.
