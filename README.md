# WintiWelle Fluid Simulation

At [WintiWelle](https://www.wintiwelle.ch) we are building a standing river wave in Winterthur, Switzerland for surfing and kayaking. It is a one of a kind project that I'm really passionate about :) We have run some tests of the wave channel design with physical models that were very successful. 

https://github.com/user-attachments/assets/2a656214-5c65-4d1b-9f21-ca1f108a8610


Through the course *Physically-based Simulation in Computer Graphics*, we were inspired to try to model this in simulation as well. For this, we followed [this very well-written guide](https://arxiv.org/abs/2009.06944) to Smoothed Particle Hydrodynamics (SPH) simulations and finally ended up with a fluid simulation of around 500,000 particles that gave us these results:

https://github.com/user-attachments/assets/eb5783f1-232c-4728-9c10-ffe61f269489


# Try it yourself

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
