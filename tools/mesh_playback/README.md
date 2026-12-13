# Mesh playback

The simulator writes particles. The converter builds the surface once per frame. The viewer only has to read and draw it. The `.swm` files are a custom binary format.

```sh
./build/src/surface/surface_converter output/cube output/cube_mesh
./build/src/surface/surface_viewer output/cube_mesh
```

## Controls

| Action | Control |
|---|---|
| Play or pause at 50 fps | Space |
| Step one frame, jump to first or last | Left / Right, Home / End |
| Orbit, pan, zoom | Left drag, right drag, wheel |
| Reset camera | R |
| Toggle the stationary scene | C |
| See water through walls for inspection | X |
| Close | Esc |
