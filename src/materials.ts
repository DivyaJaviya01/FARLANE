import * as THREE from 'three/webgpu';
import {
  Fn, uv, attribute, texture, vec2, vec3, float, floor, fract, smoothstep, mix, hash,
  normalWorld, normalMap, fwidth, step, uniform, max, positionWorld, sin, time,
  normalize, mx_noise_float, min, exp, abs, length, clamp,
  cameraPosition, dot, inverseSqrt, round, select, cameraViewMatrix, vec4, If,
} from 'three/tsl';
import { line, PITCH, ROAD, N } from './city'; // only read inside functions (city imports this module)

/** Global lighting state driven by the day/night cycle. */
export const world = {
  night: uniform(0),   // 0 = day, 1 = full night
  lamps: uniform(0),   // street lights / signs on
  wet: uniform(0),     // surface wetness 0..1 (ramped by Weather)
  rain: uniform(0),    // current rainfall 0..1 (drives puddle ripples)
};

/** Street-lamp grid, shared by City (geometry) and the ground shaders (lighting). */
export const LAMP = {
  first: 10,   // first lamp this far past the road edge
  step: 28,    // spacing along the road
  clear: 7,    // no lamps this close to a crossing road edge
  out: 0.7,    // pole distance outside the carriageway
  arm: 2.2,    // arm reach back over the road
  h: 7.85,     // head height
};

/**
 * World-space normal -> view space. (transformNormalToView would also apply the
 * mesh's own rotation, which is wrong for normals already built in world space
 * on rotated planes like the ground and the sea.)
 */
const worldNormalToView = (n: any) => normalize(cameraViewMatrix.mul(vec4(n, 0)).xyz);

const loader = new THREE.TextureLoader();
const base = import.meta.env.BASE_URL + 'assets/textures/';

export interface TexSet { diff: THREE.Texture; nor: THREE.Texture; arm: THREE.Texture }

const cache = new Map<string, TexSet>();
const loaded: THREE.Texture[] = [];
let anisotropy = 8;

/** Texture filtering quality (PRESETS[q].anisotropy); applies to loaded and future maps. */
export function setTextureAnisotropy(n: number) {
  anisotropy = n;
  for (const t of loaded) t.anisotropy = n; // WebGPU sampler key includes anisotropy
}

/** PBR map set; each map is fetched on first access, so unused maps cost nothing. */
export function texSet(id: string): TexSet {
  let s = cache.get(id);
  if (s) return s;
  const load = (f: string, srgb: boolean) => {
    const t = loader.load(`${base}${id}/${f}.jpg`);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.anisotropy = anisotropy;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    loaded.push(t);
    return t;
  };
  let diff: THREE.Texture | undefined, nor: THREE.Texture | undefined, arm: THREE.Texture | undefined;
  s = {
    get diff() { return (diff ??= load('diff', true)); },
    get nor() { return (nor ??= load('nor', false)); },
    get arm() { return (arm ??= load('arm', false)); },
  };
  cache.set(id, s);
  return s;
}

/** smooth 0..1 mask for lo < x < hi, anti-aliased with screen derivatives */
const band = (x: any, lo: any, hi: any) => {
  const a = fwidth(x).mul(0.75).add(0.0005);
  return smoothstep(float(lo).sub(a), float(lo).add(a), x).mul(float(1).sub(smoothstep(float(hi).sub(a), float(hi).add(a), x)));
};

const GROUND = 4.6; // ground-floor (shop) height in metres

/**
 * Masonry / plaster facade: photo-scanned wall texture with procedural
 * windows, frames, shopfronts and (at night) randomly lit rooms.
 * Per-vertex `fac` = (floor height, bay width, window width 0..1, seed).
 */
export function facadeMaterial(set: TexSet, texScale: number) {
  const m = new THREE.MeshStandardNodeMaterial();
  const w = uv();
  const fac = attribute('fac', 'vec4');
  const tint = attribute('color', 'vec3');
  const tuv = w.div(texScale);
  const diff = texture(set.diff, tuv);
  const arm = texture(set.arm, tuv);

  const wall = step(normalWorld.y.abs(), 0.5);
  const hasWin = step(0.01, fac.z).mul(wall);
  const ground = step(w.y, GROUND);

  // upper floors
  const cell = vec2(w.x.div(fac.y), w.y.sub(GROUND).div(fac.x));
  const id = floor(cell);
  const f = fract(cell);
  const hw = fac.z.mul(0.5);
  const winU = band(f.x, float(0.5).sub(hw), float(0.5).add(hw)).mul(band(f.y, 0.24, 0.86));
  const frameU = band(f.x, float(0.47).sub(hw), float(0.53).add(hw)).mul(band(f.y, 0.2, 0.9));
  const sillU = band(f.x, float(0.45).sub(hw), float(0.55).add(hw)).mul(band(f.y, 0.17, 0.215));

  // ground floor shopfronts
  const sx = fract(w.x.div(fac.y.mul(2)));
  const winG = band(sx, 0.07, 0.93).mul(band(w.y, 0.45, 3.6));
  const frameG = band(sx, 0.05, 0.95).mul(band(w.y, 0.3, 3.75));
  const fascia = band(w.y, 3.75, 4.4);

  const win = hasWin.mul(mix(winU, winG, ground));
  const frame = hasWin.mul(mix(frameU, frameG, ground)).sub(win).max(0);
  const sill = hasWin.mul(sillU).mul(float(1).sub(ground));

  // night interiors
  const sid = id.x.mul(12.9898).add(id.y.mul(78.233)).add(fac.w.mul(437.58));
  const h1 = hash(sid), h2 = hash(sid.add(17.3)), h3 = hash(sid.add(41.1));
  const lit = step(h1, world.night.mul(0.4)).mul(float(1).sub(ground))
    .add(ground.mul(world.lamps).mul(step(0.25, hash(floor(w.x.div(fac.y.mul(2))).add(fac.w.mul(91.0))))));
  const roomCol = mix(vec3(1.0, 0.68, 0.4), vec3(0.78, 0.86, 1.0), step(0.72, h2)).mul(h3.mul(1.6).add(0.5));
  m.emissiveNode = roomCol.mul(lit).mul(win).mul(f.y.mul(0.6).add(0.25)).mul(0.4); // brighter toward the ceiling light

  const wallCol = diff.rgb.mul(tint).mul(mix(float(0.55), float(1), wall)).mul(mix(float(1), float(0.82), world.wet));
  const glass = mix(vec3(0.05, 0.06, 0.07), vec3(0.02, 0.025, 0.03), ground);
  const frameCol = vec3(0.06, 0.065, 0.07);
  let col = mix(wallCol, frameCol, frame);
  col = mix(col, vec3(0.5, 0.5, 0.48), sill);
  col = mix(col, vec3(0.08, 0.085, 0.09), fascia.mul(hasWin).mul(ground));
  m.colorNode = mix(col, glass, win);
  m.roughnessNode = mix(mix(arm.g, float(0.35), frame), float(0.04), win);
  m.metalnessNode = mix(float(0), float(0.6), max(frame, win.mul(0.5)));
  m.aoNode = mix(arm.r, float(1), win);
  m.normalNode = normalMap(texture(set.nor, tuv), vec2(float(1).sub(win).sub(frame).max(0)));
  return m;
}

/** Glass curtain-wall tower: reflective tinted glass, mullions, spandrel bands. */
export function curtainWallMaterial(roof: TexSet) {
  const m = new THREE.MeshStandardNodeMaterial();
  const w = uv();
  const fac = attribute('fac', 'vec4');
  const tint = attribute('color', 'vec3');
  const wall = step(normalWorld.y.abs(), 0.5);
  const fh = fac.x, bay = fac.y;
  const cell = vec2(w.x.div(bay), w.y.div(fh));
  const f = fract(cell);
  const id = floor(cell);
  const mullX = float(1).sub(band(f.x, 0.035, 0.965));
  const spandrel = float(1).sub(band(f.y, 0.0, fac.z)); // fac.z = vision glass fraction
  const metal = max(mullX, spandrel).mul(wall);
  const glass = wall.sub(metal).max(0);

  const sid = floor(id.x.div(3)).mul(12.9898).add(id.y.mul(78.233)).add(fac.w.mul(437.58));
  const lit = step(hash(sid), world.night.mul(0.4));
  const roomCol = mix(vec3(0.85, 0.9, 1.0), vec3(1.0, 0.8, 0.55), step(0.6, hash(sid.add(3.1))));
  m.emissiveNode = roomCol.mul(lit).mul(glass).mul(0.4);

  const roofTex = texture(roof.diff, w.div(6)).rgb.mul(0.6);
  m.colorNode = mix(roofTex, mix(tint, vec3(0.1, 0.105, 0.11), metal), wall);
  m.metalnessNode = mix(float(0), mix(float(0.95), float(0.7), metal), wall);
  m.roughnessNode = mix(float(0.8), mix(float(0.03), float(0.3), metal), wall);
  return m;
}


// ---- street lights, analytic ---------------------------------------------------
// Lamps sit on a regular grid, so instead of hundreds of real lights the ground
// shaders evaluate the 8 nearest lamps (2 bracketing lamps x 2 sides x 2 road
// directions): a diffuse pool plus a GGX highlight. On a wet road the low
// roughness turns that highlight into the long streaky reflection of a real
// rainy night, on every quality level (SSR on High adds windows/signs on top).

/** Lamp positions along a road, relative to a block start: two per block. */
function lampOffsets(): [number, number] {
  const o = line(0), hits: number[] = [];
  for (let s = o + ROAD / 2 + LAMP.first; s < o + PITCH * 2; s += LAMP.step) {
    const k = Math.round((s - o) / PITCH);
    if (Math.abs(s - line(k)) < ROAD / 2 + LAMP.clear) continue;
    const r = (((s - o) % PITCH) + PITCH) % PITCH;
    if (!hits.includes(r)) hits.push(r);
  }
  hits.sort((a, b) => a - b);
  return [hits[0], hits[1]];
}

const LAMP_COL = vec3(1.0, 0.8, 0.58);   // warm LED / high-pressure sodium mix
const LAMP_R2 = 22 * 22;                 // diffuse pool radius squared
const LAMP_SR2 = 90 * 90;                // reflection fade radius squared
const LAMP_DIFF = 450, LAMP_SPEC = 0.05; // diffuse / specular strength
const LAMP_MAX_DIST = 280;               // no street-light shading beyond this

/**
 * The 4 lamps around ground point (x, z): the two bracketing lamps along the
 * nearest road, on both sides. Calls fn(lampPos, exists) for each.
 */
export function nearLamps(x: any, z: any, fn: (pos: any, exists: any) => void) {
  const [a, b] = lampOffsets();
  const o = line(0), hi = line(N);
  const side = ROAD / 2 + LAMP.out - LAMP.arm;
  const dX = fract(x.sub(o).div(PITCH).add(0.5)).sub(0.5).abs();
  const dZ = fract(z.sub(o).div(PITCH).add(0.5)).sub(0.5).abs();
  const alongZ = dX.lessThan(dZ); // nearest road runs along z
  const across = select(alongZ, x, z);
  const along = select(alongZ, z, x);
  const Lc = clamp(round(across.sub(o).div(PITCH)), 0, N).mul(PITCH).add(o);
  const base = floor(along.sub(o).div(PITCH)).mul(PITCH).add(o);
  const t = along.sub(base);
  const s1 = select(t.lessThan(a), float(b - PITCH), select(t.lessThan(b), float(a), float(b)));
  const s2 = select(t.lessThan(a), float(a), select(t.lessThan(b), float(b), float(a + PITCH)));
  for (const s of [s1, s2]) {
    const pos = base.add(s);
    const exists = step(o + ROAD / 2 + LAMP.first - 1, pos).mul(step(pos, hi - ROAD / 2));
    for (const sd of [-1, 1]) {
      const lat = Lc.add(sd * side);
      fn(vec3(select(alongZ, lat, pos), LAMP.h, select(alongZ, pos, lat)), exists);
    }
  }
}

/**
 * Street-light radiance for a ground pixel, used as emissive.
 * Diffuse pool: the lamps nearest the pixel. Reflection: the lamps nearest the
 * pixel's *mirror point* (where a lamp would have to stand to be reflected
 * here, ~5x farther along the view ray), so far lamps still streak toward the
 * camera across a wet road. GGX with the surface roughness makes the streaks.
 */
function streetLights(albedo: any, rough: any, slope: any) {
  return Fn(() => {
    const out = vec3(0, 0, 0).toVar();
    const P = positionWorld;
    const toCam = cameraPosition.sub(P);
    const camDist = length(toCam);
    // skip all of it by day and far away (fog hides it there anyway)
    If(world.lamps.greaterThan(0.01).and(camDist.lessThan(LAMP_MAX_DIST)), () => {
      const V = toCam.div(camDist);
      const n = normalize(vec3(slope.x, 1, slope.y));
      const NdotV = max(dot(n, V), 0.06);
      const r = max(rough, 0.08); // lamp heads are area lights; also limits sparkle
      const a2 = r.mul(r).mul(r).mul(r);

      let diff: any = float(0);
      nearLamps(P.x, P.z, (lp, exists) => {
        const L = lp.sub(P);
        const d2 = dot(L, L);
        const fall = clamp(float(1).sub(d2.div(LAMP_R2)), 0, 1);
        diff = diff.add(max(dot(n, L), 0).mul(inverseSqrt(d2)).mul(fall).mul(fall).mul(exists).div(d2.add(1)));
      });

      // mirror point of the view ray at lamp height
      const h = max(toCam.y, 0.3);
      const Q = P.xz.sub(toCam.xz.mul(float(LAMP.h).sub(P.y).div(h)));
      let spec: any = float(0);
      nearLamps(Q.x, Q.y, (lp, exists) => {
        const L = lp.sub(P);
        const d2 = dot(L, L);
        const l = L.mul(inverseSqrt(d2));
        const H = normalize(l.add(V));
        const NdotH = max(dot(n, H), 0);
        const dd = NdotH.mul(NdotH).mul(a2.sub(1)).add(1);
        const D = a2.div(dd.mul(dd).mul(Math.PI));
        const f1 = clamp(float(1).sub(dot(V, H)), 0, 1);
        const f2 = f1.mul(f1);
        const F = f2.mul(f2).mul(f1).mul(0.96).add(0.04);
        const fall = clamp(float(1).sub(d2.div(LAMP_SR2)), 0, 1);
        spec = spec.add(D.mul(F).mul(fall).mul(exists).div(d2.mul(0.004).add(1)));
      });

      const lit = albedo.mul(diff).mul(LAMP_DIFF).add(min(spec.mul(LAMP_SPEC).div(NdotV.mul(4)), 12));
      out.assign(LAMP_COL.mul(lit).mul(world.lamps).mul(float(1).sub(smoothstep(LAMP_MAX_DIST * 0.8, LAMP_MAX_DIST, camDist))));
    });
    return out;
  })();
}

/** Faint sky/city glow so night ground never goes fully black. */
const nightFloor = (albedo: any) => albedo.mul(vec3(0.16, 0.17, 0.2)).mul(world.night);

/**
 * Rain ripples: two offset grids of cells, each with one expanding ring at a
 * random spot/phase. Returns the xz slope (world space) to tilt the normal.
 * Cells only fire with probability `world.rain`, so drizzle = sparse rings.
 */
function rippleSlope(p: any) {
  let g: any = vec2(0, 0);
  for (let layer = 0; layer < 2; layer++) {
    const q = p.mul(2.3).add(layer * 0.5);
    const id: any = floor(q).add(4000), f: any = fract(q);
    // nested hash keeps every cell index exact in float precision
    const h1 = hash(id.x.add(hash(id.y.add(layer * 9000)).mul(1e6)));
    const h2 = fract(h1.mul(37.13)), h3 = fract(h1.mul(91.71)), h4 = fract(h1.mul(17.37));
    const v = f.sub(vec2(h1, h2).mul(0.4).add(0.3));
    const d = length(v).add(1e-4);
    const t = fract(time.mul(1.3).add(h3));
    const x = clamp(d.sub(t.mul(0.32)).mul(48), -3.14, 3.14);
    const ring = sin(x).mul(float(1).sub(smoothstep(2.0, 3.14, abs(x))));
    const amp = float(1).sub(t).pow(2).mul(step(h4, world.rain));
    g = g.add(v.div(d).mul(ring).mul(amp));
  }
  return g;
}

/**
 * Road asphalt with photo texture. Wetness darkens it and drops roughness;
 * puddles (world-space noise, biased to gutters and wheel ruts) become
 * near-mirror water with animated rain-ripple normals.
 */
export function asphaltMaterial() {
  const s = texSet('asphalt_02');
  const m = new THREE.MeshStandardNodeMaterial();
  const p = positionWorld.xz;
  const tuv = p.div(7);
  const diff = texture(s.diff, tuv).rgb;
  const arm = texture(s.arm, tuv);
  const wet = world.wet;

  // distance to the nearest road centre line (roads every PITCH metres)
  const o = line(0);
  const dx = fract(p.x.sub(o).div(PITCH).add(0.5)).sub(0.5).abs().mul(PITCH);
  const dz = fract(p.y.sub(o).div(PITCH).add(0.5)).sub(0.5).abs().mul(PITCH);
  const d = min(dx, dz);
  const hw = ROAD / 2;
  const gutter = smoothstep(hw - 1.8, hw - 0.5, d).mul(float(1).sub(smoothstep(hw - 0.1, hw + 0.2, d)));
  const rut = (c: number) => { const k = d.sub(c).div(0.55); return exp(k.mul(k).negate()); };
  const crown = float(1).sub(smoothstep(0.6, 2.2, d)); // cambered centre drains
  const bias = gutter.mul(0.32).add(rut(2.6).add(rut(4.6)).mul(0.1)).sub(crown.mul(0.2));

  // puddle height field; the threshold falls as the road soaks so puddles grow
  const n = mx_noise_float(p.mul(0.08)).mul(0.65).add(mx_noise_float(p.mul(0.33)).mul(0.35));
  const h = n.mul(0.5).add(0.5).add(bias);
  const thr = mix(float(1.3), float(0.7), wet);
  const puddle = smoothstep(thr, thr.add(0.05), h).mul(smoothstep(0.15, 0.5, wet));
  const damp = wet.mul(mix(float(0.75), float(1), smoothstep(thr.sub(0.15), thr, h))); // darker rim

  const albedo = diff.mul(0.55).mul(mix(float(1), float(0.5), damp)).mul(mix(float(1), float(0.7), puddle));
  const rough = mix(mix(arm.g, arm.g.mul(0.22).add(0.07), damp), float(0.04), puddle);
  m.colorNode = albedo;
  m.roughnessNode = rough;
  m.aoNode = arm.r;

  // normals: texture detail softens when wet; puddles are flat water + ripples
  const baseN = normalMap(texture(s.nor, tuv), vec2(mix(float(1), float(0.5), wet)));
  const lod = float(1).sub(smoothstep(0.01, 0.04, fwidth(p.x))); // fade ripples before they alias
  const g = rippleSlope(p).mul(lod).mul(0.35);
  const waterN = worldNormalToView(normalize(vec3(g.x, 1, g.y)));
  m.normalNode = normalize(mix(baseN, waterN, puddle));
  m.emissiveNode = streetLights(albedo, rough, g.mul(puddle)).add(nightFloor(albedo));
  return m;
}

/**
 * Generic tiled PBR surface with UVs in metres (sidewalks, plazas, roofs).
 * Wet: darker and glossier on top faces, water lingering in cavities (low AO).
 */
export function surfaceMaterial(id: string, scale: number, darken = 1) {
  const s = texSet(id);
  const m = new THREE.MeshStandardNodeMaterial();
  const tuv = uv().div(scale);
  const arm = texture(s.arm, tuv);
  const w = world.wet.mul(mix(float(0.55), float(1), smoothstep(0.5, 0.9, normalWorld.y)));
  const albedo = texture(s.diff, tuv).rgb.mul(attribute('color', 'vec3')).mul(darken).mul(mix(float(1), float(0.6), w));
  const rough = mix(arm.g, mix(float(0.06), float(0.22), arm.r), w);
  m.colorNode = albedo;
  m.roughnessNode = rough;
  m.emissiveNode = streetLights(albedo, rough, vec2(0, 0)).add(nightFloor(albedo));
  m.aoNode = arm.r;
  m.normalNode = normalMap(texture(s.nor, tuv), vec2(mix(float(1), float(0.65), w)));
  return m;
}

/** Sea water: dark dielectric with rolling normals so it reflects the sky. */
export function waterMaterial() {
  const m = new THREE.MeshStandardNodeMaterial();
  const p = positionWorld.xz;
  const t = time;
  const Fx = Fn(() => {
    const a = sin(p.x.mul(0.11).add(p.y.mul(0.05)).add(t.mul(1.1)));
    const b = sin(p.x.mul(-0.07).add(p.y.mul(0.13)).add(t.mul(0.8)));
    const c = sin(p.x.mul(0.31).sub(p.y.mul(0.27)).add(t.mul(1.9)));
    return vec3(a.mul(0.06).add(c.mul(0.025)), 1, b.mul(0.06).add(c.mul(0.025)));
  });
  m.normalNode = worldNormalToView(normalize(Fx()));
  m.colorNode = vec3(0.01, 0.03, 0.04);
  m.roughnessNode = float(0.04);
  m.metalnessNode = float(0);
  return m;
}
