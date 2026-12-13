# Wintiwelle fluid simulation

Run these commands from the project root. If you already have a mesh, skip to step 4.

## 1. Build

Use CMake 3.28 or newer and a C++20 compiler with OpenMP support.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
```

## 2. Run the simulation

This example starts with 16,384 fluid particles and writes 500 frames. Use a new or empty output folder for each run.

```sh
./build/src/standing_wave wintiwelle 16384 output/run/particles 500 --write
```

## 3. Convert the particles to a mesh

```sh
./build/src/surface/surface_converter output/run/particles output/run/mesh
```

## 4. View the mesh

```sh
./build/src/surface/surface_viewer output/run/mesh
```

Press **Space** to play or pause. Drag to rotate and scroll to zoom.
