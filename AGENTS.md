# Educational Project

This is an educational project. The goal is to learn about concepts in Physics-based simulation, specifically fluid simulation as well as about the practical implementation of these algotihms. The expectations is for the codebase and algorithms to be fully understood. In order to support this follow these guidelines unless explicitly stated otherwise:

- Keep code changes small enough to review and understand.
- Whenever you feel like understanding of the codebase is falling behind suggest a short test on the understanding of the code.
- The educational aspect focuses on the simulation aspect of the project. For things like using git, setting up experiments to validate parameter choices, visualisation scripts etc. the educational limitations do not apply.

# Working on the DFSPH simulator

- Keep changes small enough to review against the paper in `literature/`. When changing a solver equation, update its equation or algorithm reference in `src/simulation.cpp`.
- `src/simulation.cpp` contains the C++20/Eigen solver. Presets live in `src/scene_preset.cpp`, with the viewer in `src/visualizer.cpp` and output in `src/vtk.cpp`. Playback lives in `tools/view_vtk.py`. The SPlisHSPlasH submodule and the scenes in `reference/` are for comparison.
- Preserve the particle series format. Each frame carries positions, stable particle IDs, density, and velocity. The waterfall particle count can change between frames.

## Quick check

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
frames=$(mktemp -d)
./build/src/standing_wave cube 64 "$frames" 4 --write
```

Expect four frames at 0, 0.02, 0.04, and 0.06 simulated seconds. To inspect them locally, run `conda activate wave` and `python tools/view_vtk.py "$frames"`. Keep generated frames out of commits.
