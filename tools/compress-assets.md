# Compressing Neon Tide assets (not run yet)

Goal: smaller downloads and much less GPU memory, so integrated GPUs (shared
RAM) and slow connections cope. Nothing here is installed or wired up yet.
These are the steps to run when we choose to.

## Current state (Dec 2026)

| File | Size | Notes |
|---|---|---|
| `public/assets/models/coupe.glb` | 5.1 MB | uncompressed geometry + embedded PNG/JPG |
| `public/assets/models/kestrel.glb` | 2.0 MB | same |
| `textures/asphalt_02/{diff,nor,arm}.jpg` | 3.0 / 4.8 / 1.3 MB | **2048²**; the rest are 1024² |
| other 18 texture JPGs (1024²) | 0.1 – 0.9 MB each | `red_brick_03/nor.jpg` 0.93 MB is the heaviest |

At runtime each JPG is decoded to RGBA8 plus mips: 1024² ≈ 5.6 MB of VRAM and
2048² ≈ 22 MB. The 21 textures come to about 180 MB of VRAM. KTX2 (Basis)
stays compressed on the GPU (BC7/ASTC/ETC2), which cuts that by 4–8×.

## 1. Tools (one-off, dev machine only)

```sh
npm i -D @gltf-transform/cli          # gltf-transform (meshopt, resize, ktx2)
# KTX-Software (provides `toktx`, needed by `gltf-transform etc1s/uastc` and for loose textures)
#   https://github.com/KhronosGroup/KTX-Software/releases  -> install to D:\Apps\KTX-Software
```

## 2. GLB models: meshopt geometry + KTX2 textures

```sh
# geometry: weld, simplify nothing, quantise + meshopt-compress
gltf-transform optimize public/assets/models/kestrel.glb tmp/kestrel.glb \
  --compress meshopt --texture-compress ktx2 --texture-size 1024

# or step by step, for more control:
gltf-transform resize    in.glb a.glb --width 1024 --height 1024
gltf-transform uastc     a.glb b.glb --slots "{normalTexture,occlusionTexture,metallicRoughnessTexture}" --level 2 --zstd 18
gltf-transform etc1s     b.glb c.glb --slots "{baseColorTexture,emissiveTexture}" --quality 192
gltf-transform meshopt   c.glb out.glb --level medium
```

Rules of thumb: use **UASTC** for normal, ORM and roughness maps (ETC1S blocks
make normals look blotchy) and **ETC1S** for base colour. Keep the car body at
1024² or 2048². Interior and underside can go to 512².

Loader side (main/car owner, when we adopt this):

```ts
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
const ktx2 = new KTX2Loader().setTranscoderPath(import.meta.env.BASE_URL + 'basis/').detectSupport(renderer);
const loader = new GLTFLoader().setKTX2Loader(ktx2).setMeshoptDecoder(MeshoptDecoder);
```

Copy `node_modules/three/examples/jsm/libs/basis/` to `public/basis/` (about 600 kB
WASM, loaded only when the first KTX2 file loads).

## 3. Loose PBR textures (`public/assets/textures`)

```sh
# colour: ETC1S (small), sRGB
toktx --t2 --encode etc1s --clevel 4 --qlevel 192 --genmipmap --assign_oetf srgb \
  public/assets/textures/red_brick_03/diff.ktx2 public/assets/textures/red_brick_03/diff.jpg
# normal / arm: UASTC + zstd, linear
toktx --t2 --encode uastc --uastc_quality 2 --zcmp 18 --genmipmap --assign_oetf linear --normal_mode \
  public/assets/textures/red_brick_03/nor.ktx2 public/assets/textures/red_brick_03/nor.jpg
toktx --t2 --encode uastc --uastc_quality 2 --zcmp 18 --genmipmap --assign_oetf linear \
  public/assets/textures/red_brick_03/arm.ktx2 public/assets/textures/red_brick_03/arm.jpg
```

(`--normal_mode` stores XY only. Check the result with `normalMap()` before
adopting it. If the shading looks wrong, drop the flag.)

Then `materials.ts → texSet()` would use `KTX2Loader` for `.ktx2` and keep the
JPG path as a fallback.

### Textures that should shrink even without KTX2

| Texture | Now | Suggest | Why |
|---|---|---|---|
| `asphalt_02/nor.jpg` | 2048², 4.8 MB | 1024², q85 (~0.9 MB) | tiled every 7 m and seen at grazing angles, so the 2K detail is lost to mips/anisotropy |
| `asphalt_02/diff.jpg` | 2048², 3.0 MB | 1024² (~0.7 MB) | same |
| `asphalt_02/arm.jpg` | 2048², 1.3 MB | 1024² (~0.3 MB) | same |
| `red_brick_03/nor.jpg` | 1024², 0.93 MB | re-save q85 (~0.4 MB) | over-quality JPG |
| `concrete_wall_008/arm.jpg` | 1024², 0.65 MB | re-save q85 | same |
| `concrete_floor_worn_001/{nor,arm}.jpg` | loaded but **never sampled** | don't load | `curtainWallMaterial` only uses `.diff`, but `texSet()` always loads all three |

Together that saves about 8.5 MB of download and about 50 MB of VRAM with no
visible change.

## 4. Suggested npm scripts (not added yet; needs the devDependency above)

```jsonc
// package.json → "scripts"
// "assets:models": "gltf-transform optimize public/assets/models/kestrel.glb public/assets/models/kestrel.glb --compress meshopt --texture-compress ktx2 --texture-size 1024 && gltf-transform optimize public/assets/models/coupe.glb public/assets/models/coupe.glb --compress meshopt --texture-compress ktx2 --texture-size 1024",
// "assets:inspect": "gltf-transform inspect public/assets/models/kestrel.glb"
```

Keep the originals in `tools/blender/` or the `fetch-*` scripts' output so a
re-export never compresses an already-compressed file twice.
