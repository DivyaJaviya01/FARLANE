# Neon Tide

An open-world harbour-city driving game for the browser. It has photo-scanned materials, a physically based sky with a full **day/night cycle**, cascaded sun shadows, ambient occlusion and screen-space ray-marched reflections. It runs on the GPU with **WebGPU** and falls back to **WebGL 2** on its own.

> Status: **v0.2**. A realistic procedural city, a day/night cycle and drift handling. The car is still a placeholder (see the roadmap).

## Play locally

```bash
npm install
npm run dev        # http://localhost:5173
```

Production build: `npm run build`, which writes static files to `dist/`. Any static host works.

Add `?webgl` to the URL to force the WebGL 2 fallback.

If the textures folder is missing, run `node scripts/fetch-textures.mjs`.

## Controls

| Key | Action |
| --- | --- |
| W / ↑ | Accelerate |
| S / ↓ | Brake, then reverse |
| A D / ← → | Steer |
| Space | Handbrake: start a drift. Hold throttle to keep it going |
| C | Look back |
| [ / ] | Time of day −1 / +1 hour |
| T | Time-lapse on/off |
| P | Change paint |
| G | Underglow on/off |
| R | Reset car to the nearest road |
| H | Hide the HUD |
| M | Mute |
| Esc | Pause menu (time of day, time flow, graphics, paint, sound) |

A gamepad works too: left stick to steer, RT/LT for throttle/brake, A/B for handbrake, Y to look back, Start to pause.

## Graphics

| Feature | How |
| --- | --- |
| Building surfaces | Photo-scanned PBR textures (colour, normal, AO/roughness) from Poly Haven |
| Building variety | 5 building types: glass towers with podiums and setbacks, concrete offices, red brick, light brick, and plaster apartments with balconies |
| Windows | Procedural shader: frames, sills, shopfronts, glass. At night rooms light up at random, with warm and cool interiors |
| Street details | Cornices, parapets, rooftop AC units, water tanks, masts, awnings, shop signs, street lights, working traffic signals |
| Sky | `SkyMesh` atmospheric scattering with clouds, plus stars and a night sky dome |
| Sun and moon | `SunLight` with 2-cascade shadow maps that follow the camera |
| Ambient light | Reflections and ambient light are re-baked from the live sky (PMREM) as time passes |
| Ambient occlusion | GTAO at half resolution (Medium and High) |
| Reflections | SSR, screen-space ray-marched reflections on glass, water and paint (High) |
| Glow | Bloom on emissive surfaces only (lamps, signs, lit windows), ACES tone mapping, FXAA |
| Performance | Each city layer is one merged draw call. Lights and signals are instanced. The game lowers its quality setting automatically if fps stays under 40 |

Quality presets:
- **Low:** no shadows and no post effects.
- **Medium:** shadows and GTAO.
- **High:** shadows, GTAO and SSR at a 1.25× pixel ratio.

On an RTX 3050 Laptop at High, the HUD showed about 55–60 fps in the city in day and night tests.

## Tech

- **Three.js r187**: `WebGPURenderer` and TSL node materials, so the same shaders run on WebGPU and WebGL 2. Post-processing uses `RenderPipeline`.
- **City** ([src/city.ts](src/city.ts)): seeded procedural layout, built from merged geometry with UVs in metres ([src/geo.ts](src/geo.ts)).
- **Materials** ([src/materials.ts](src/materials.ts)): facade, curtain-wall, asphalt, paving and water shaders.
- **Day/night** ([src/daynight.ts](src/daynight.ts)): sun path, light colours, fog, exposure and environment re-baking.
- **Car physics** ([src/car.ts](src/car.ts)): custom arcade model with a bicycle-model yaw, drift grip and a self-aligning term. Fixed 120 Hz substeps. Collision uses circles against boxes.
- **Audio** ([src/audio.ts](src/audio.ts)): synthesised engine, tyre squeal and wind.

## Roadmap

**Next**
- [ ] **Real car model** made in Blender (glTF + Draco): proper body, interior, wheels and light clusters. The current car is a placeholder
- [ ] Trees and planters (glTF models with alpha-card leaves), parked cars, bus stops, benches
- [ ] Rain + wet roads (the `world.wet` uniform already makes asphalt glossy), puddles, windscreen drops
- [ ] Traffic cars that follow the signals

**Events**
- [ ] Timed race with a best-time ghost replay (`localStorage`)
- [ ] Pause-menu city map

**Photo mode**
- [ ] Free camera, depth of field, exposure, save PNG
- [ ] Optional path-traced photo mode (true ray tracing for still images)

**World**
- [ ] More districts (docks, elevated expressway, hillside road), a streamed larger map
- [ ] Mobile touch controls

**Ship it**
- [ ] Deploy to GitHub Pages or Cloudflare Pages, with a GitHub Actions build

## Assets and licences

| Asset | Source | Licence |
| --- | --- | --- |
| asphalt_02, large_grey_tiles, red_brick_03, concrete_wall_008, white_plaster_02, brick_wall_001, concrete_floor_worn_001 | [Poly Haven](https://polyhaven.com) | CC0 |
| Street tree: island_tree_02 (decimated, `island_tree.glb` + `_lod1`) | [Poly Haven](https://polyhaven.com/a/island_tree_02) | CC0 |
| Plaza tree: jacaranda_tree (decimated, `jacaranda_tree.glb` + `_lod1`) | [Poly Haven](https://polyhaven.com/a/jacaranda_tree) | CC0 |
| Fire hydrant: fire_hydrant (`fire_hydrant.glb`) | [Poly Haven](https://polyhaven.com/a/fire_hydrant) | CC0 |
| Litter bin: metal_trash_can (`trash_can.glb`) | [Poly Haven](https://polyhaven.com/a/metal_trash_can) | CC0 |
| Power pole: modular_electricity_poles, preset 01 (`power_pole.glb`) | [Poly Haven](https://polyhaven.com/a/modular_electricity_poles) | CC0 |
| Traffic cars: "Generic passenger car pack" by [Comrade1280](https://sketchfab.com/comrade1280) (6 of 10 cars, re-centred, decimated LOD, `traffic_cars.glb` + `traffic_paintmask_*.png`, via `tools/blender/prep_traffic_pack.py`) | [Sketchfab](https://sketchfab.com/3d-models/generic-passenger-car-pack-20f9af9b8a404d5cb022ac6fe87f21f5) | [CC-BY-4.0](http://creativecommons.org/licenses/by/4.0/) |

Everything else (geometry, sky, sounds) is generated in code.

## Credits

Inspired by the open-road feel of free-roam racing games. The name, city, car, art and UI are original.
