build and run
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
./build/sph
```

cube and waterfall example:

```sh
./build/sph cube        # original falling cube (also the default)
./build/sph waterfall   # water flows over a raised ledge
./build/sph cube 1000   # exactly 1000 initial particles
./build/sph waterfall 432
```
