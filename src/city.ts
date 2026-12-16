import * as THREE from 'three/webgpu';
import { attribute, mix, vec3 } from 'three/tsl';
import { GeoBuilder, type RGB, type Fac, type BoxOpts } from './geo';
import { rng } from './textures';
import {
  world, texSet, facadeMaterial, curtainWallMaterial, asphaltMaterial, surfaceMaterial, waterMaterial, LAMP,
} from './materials';
import type { DistanceCuller } from './perf';

export interface AABB { x0: number; z0: number; x1: number; z1: number }

// ---- layout ---------------------------------------------------------------
export const PITCH = 84;   // distance between road centre lines
export const ROAD = 16;    // carriageway width
const WALK = 5;            // sidewalk width
export const N = 9;        // blocks per side in the drivable grid
const OFF = -(N * PITCH) / 2;
export const line = (i: number) => OFF + i * PITCH;
export const EXTENT = (N * PITCH) / 2;
const CURB = 0.15;
const PROM = 8;
export const SEAWALL_Z = line(N) + ROAD / 2 + PROM;

type Family = 'brick' | 'concrete' | 'plaster' | 'lightbrick' | 'glass';
type Masonry = Exclude<Family, 'glass'>;
const FAMILY_TEX: Record<Masonry, [string, number]> = {
  brick: ['red_brick_03', 2.2],
  concrete: ['concrete_wall_008', 3.5],
  plaster: ['white_plaster_02', 3],
  lightbrick: ['brick_wall_001', 2.4],
};
const WALL_TINTS: Record<Masonry, RGB[]> = {
  brick: [[1, 1, 1], [0.85, 0.8, 0.78], [1.05, 0.95, 0.9]],
  concrete: [[1, 1, 1], [0.9, 0.92, 0.95], [1.05, 1.0, 0.92]],
  plaster: [[1, 0.97, 0.9], [0.95, 0.88, 0.78], [0.85, 0.9, 0.95], [1, 0.92, 0.85], [0.9, 0.95, 0.88]],
  lightbrick: [[1, 1, 1], [0.95, 0.9, 0.85]],
};
const GLASS_TINTS: RGB[] = [
  [0.16, 0.24, 0.3], [0.12, 0.2, 0.22], [0.22, 0.2, 0.17], [0.2, 0.22, 0.25], [0.1, 0.16, 0.26],
];
const AWNINGS: RGB[] = [[0.35, 0.05, 0.05], [0.05, 0.18, 0.12], [0.08, 0.1, 0.2], [0.2, 0.2, 0.2], [0.45, 0.28, 0.05]];
const SIGN_COLS: RGB[] = [[1, 0.92, 0.8], [0.8, 0.9, 1], [1, 0.4, 0.3], [0.4, 1, 0.8], [1, 0.8, 0.3]];
const RAIL: RGB = [0.15, 0.15, 0.16];

/** 15 s signal cycle: 0 axis-0 green, 2 axis-0 amber, 1 axis-1 green, 3 axis-1 amber. */
export const signalPhase = (t: number) => { const c = t % 15; return c < 6 ? 0 : c < 7.5 ? 2 : c < 13.5 ? 1 : 3; };
/** Light for traffic travelling along `axis` (0: along z, 1: along x): 0 red, 1 amber, 2 green. */
export const signalLight = (axis: number, t: number) => { const p = signalPhase(t); return p % 2 !== axis ? 0 : p >= 2 ? 1 : 2; };

// signal lamp colours (hoisted: no per-phase allocation)
const SIG_RED = new THREE.Color(4, 0.15, 0.1), SIG_GREEN = new THREE.Color(0.2, 4, 1.4);
const SIG_AMBER = new THREE.Color(4, 1.6, 0.1), SIG_OFF = new THREE.Color(0.04, 0.04, 0.04);

// ---- spatial tiling ---------------------------------------------------------
/** Tile edge in blocks. Tiles start at line(-1), so tile edges sit on road centre lines. */
const TILE_BLOCKS = 3;
const TILE = TILE_BLOCKS * PITCH;
const TILE0 = line(-1);

/**
 * Same box()/flat() API as GeoBuilder, but routes each primitive (by its centre)
 * into a per-tile GeoBuilder, so each material becomes one mesh per tile with a
 * tight bounding sphere: frustum culling (camera + shadow cascades) works.
 */
class TiledBuilder {
  private tiles = new Map<number, GeoBuilder>();
  private at(x: number, z: number) {
    const i = Math.floor((x - TILE0) / TILE), j = Math.floor((z - TILE0) / TILE);
    const key = (i + 512) * 1024 + (j + 512);
    let g = this.tiles.get(key);
    if (!g) { g = new GeoBuilder(); this.tiles.set(key, g); }
    return g;
  }
  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, o?: BoxOpts) {
    this.at((x0 + x1) / 2, (z0 + z1) / 2).box(x0, y0, z0, x1, y1, z1, o);
  }
  flat(x0: number, z0: number, x1: number, z1: number, y: number, c?: RGB) {
    this.at((x0 + x1) / 2, (z0 + z1) / 2).flat(x0, z0, x1, z1, y, c);
  }
  builders() { return [...this.tiles.values()].filter((g) => !g.empty); }
}

/** Split [a, b] at tile edges (tile width is a multiple of the 3 m / 3.5 m texture repeats, so no seams). */
const tileSpans = (a: number, b: number) => {
  const out: [number, number][] = [];
  for (let s = a; s < b - 1e-6;) {
    const e = Math.min(b, TILE0 + (Math.floor((s - TILE0) / TILE + 1e-9) + 1) * TILE);
    out.push([s, e]);
    s = e;
  }
  return out;
};

export class City {
  group = new THREE.Group();
  boxes: AABB[] = [];
  private slabs: AABB[] = [];
  readonly spawn = { x: line(2), z: line(N) + 3.5, yaw: Math.PI / 2 };
  private signals: { mesh: THREE.InstancedMesh; axis: number[] } | null = null;
  private signalPhase = -1;
  private waterMat = waterMaterial();
  /** small-detail tile meshes, distance-culled via registerCulling() */
  private detail: { meshes: THREE.Mesh[]; dist: number; shadow?: number }[] = [];

  constructor() {
    const r = rng(2024);
    const pick = <T,>(a: T[]) => a[(r() * a.length) | 0];
    const seed = () => r() * 100;

    const fam: Record<Family, TiledBuilder> = {
      brick: new TiledBuilder(), concrete: new TiledBuilder(), plaster: new TiledBuilder(),
      lightbrick: new TiledBuilder(), glass: new TiledBuilder(),
    };
    const trim = new TiledBuilder();     // cornices, parapets, overruns (concrete, no windows)
    const metal = new TiledBuilder();    // rooftop plant, railings, masts
    const awning = new TiledBuilder();   // coloured fabric
    const signs = new TiledBuilder();    // shop signs (lit at night)
    const walk = new TiledBuilder();     // sidewalks / plazas
    const paint = new TiledBuilder();    // road markings
    const skyGlass = new GeoBuilder();   // distant skyline across the bay (no shadows)
    const skyConcrete = new GeoBuilder();
    const tanks: THREE.Matrix4[] = [];

    // ---------------------------------------------------------------------
    // building parts
    // ---------------------------------------------------------------------
    const rooftop = (x0: number, z0: number, x1: number, z1: number, h: number) => {
      const t = 0.3, ph = 1.1;
      trim.box(x0, h, z0, x1, h + ph, z0 + t);
      trim.box(x0, h, z1 - t, x1, h + ph, z1);
      trim.box(x0, h, z0 + t, x0 + t, h + ph, z1 - t);
      trim.box(x1 - t, h, z0 + t, x1, h + ph, z1 - t);
      const w = x1 - x0, d = z1 - z0;
      const units = 1 + ((r() * 4) | 0);
      for (let i = 0; i < units; i++) {
        const uw = 1.5 + r() * 2.5, ud = 1.2 + r() * 2, uh = 1 + r() * 1.4;
        const ux = x0 + 1 + r() * Math.max(0.1, w - uw - 2), uz = z0 + 1 + r() * Math.max(0.1, d - ud - 2);
        metal.box(ux, h, uz, ux + uw, h + uh, uz + ud, { side: [0.55, 0.57, 0.6] });
      }
      if (r() < 0.4 && w > 9 && d > 9) {
        const tx = x0 + 3 + r() * (w - 6), tz = z0 + 3 + r() * (d - 6);
        tanks.push(new THREE.Matrix4().makeTranslation(tx, h + 4.2, tz));
        for (const [a, b] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
          metal.box(tx + a * 1.3 - 0.08, h, tz + b * 1.3 - 0.08, tx + a * 1.3 + 0.08, h + 2.4, tz + b * 1.3 + 0.08, { side: [0.25, 0.22, 0.2] });
        }
      }
      if (w > 12 && d > 12 && r() < 0.6) {
        const sx = x0 + w * (0.2 + r() * 0.4), sz = z0 + d * (0.2 + r() * 0.4);
        trim.box(sx, h, sz, sx + 4, h + 3.2, sz + 5);
      }
    };

    const cornice = (x0: number, z0: number, x1: number, z1: number, y: number, depth: number, hgt: number) => {
      trim.box(x0 - depth, y, z0 - depth, x1 + depth, y + hgt, z1 + depth);
    };

    /** awnings + signs along the faces that look onto a street (0:+z 1:-z 2:+x 3:-x) */
    const shopfront = (x0: number, z0: number, x1: number, z1: number, facing: number[]) => {
      for (const fi of facing) {
        if (r() < 0.3) continue;
        const c = pick(AWNINGS);
        const len = fi < 2 ? x1 - x0 : z1 - z0;
        const n = Math.max(1, Math.floor(len / 9));
        const along = (t: number) => (fi < 2 ? x0 + (x1 - x0) * t : z0 + (z1 - z0) * t);
        const slab = (a: number, b: number, y0: number, y1: number, d0: number, d1: number, g: TiledBuilder, col: RGB) => {
          if (fi === 0) g.box(a, y0, z1 + d0, b, y1, z1 + d1, { side: col });
          if (fi === 1) g.box(a, y0, z0 - d1, b, y1, z0 - d0, { side: col });
          if (fi === 2) g.box(x1 + d0, y0, a, x1 + d1, y1, b, { side: col });
          if (fi === 3) g.box(x0 - d1, y0, a, x0 - d0, y1, b, { side: col });
        };
        for (let k = 0; k < n; k++) {
          if (r() < 0.35) continue;
          const a = along((k + 0.12) / n), b = along((k + 0.88) / n);
          if (r() < 0.7) slab(a, b, 3.7, 3.82, 0, 1.4, awning, c);
          const sa = along((k + 0.2) / n), sb = along((k + 0.8) / n);
          slab(sa, sb, 3.95, 4.45, 0, 0.07, signs, pick(SIGN_COLS));
        }
      }
    };

    const masonry = (x0: number, z0: number, x1: number, z1: number, h: number, kind: Masonry, facing: number[]) => {
      const g = fam[kind];
      const tint = pick(WALL_TINTS[kind]);
      const floorH = kind === 'concrete' ? 3.6 : 3.2 + r() * 0.3;
      const bay = kind === 'concrete' ? 3.0 + r() * 1.2 : 2.4 + r() * 1.2;
      const winW = kind === 'concrete' ? 0.62 + r() * 0.3 : 0.4 + r() * 0.2;
      const fac: Fac = [floorH, bay, winW, seed()];
      h = 4.6 + Math.max(1, Math.round((h - 4.6) / floorH)) * floorH; // whole floors
      g.box(x0, 0, z0, x1, h, z1, { side: tint, top: [0.6, 0.6, 0.6], fac });
      cornice(x0, z0, x1, z1, 4.45, 0.12, 0.22);
      if (kind !== 'concrete' || r() < 0.4) cornice(x0, z0, x1, z1, h - 0.6, 0.45, 0.6);
      if (kind === 'plaster' && r() < 0.75) {
        // balconies on apartment fronts
        const fi = facing[0] ?? 0;
        const s0 = fi < 2 ? x0 : z0, s1 = fi < 2 ? x1 : z1;
        for (let y = 4.6 + floorH; y < h - 2; y += floorH) {
          for (let s = s0 + bay * 0.5; s < s1 - bay; s += bay * 2) {
            const e = s + bay * 0.9;
            if (fi === 0) { trim.box(s, y - 0.12, z1, e, y, z1 + 1.2); metal.box(s, y, z1 + 1.15, e, y + 1, z1 + 1.2, { side: RAIL }); }
            if (fi === 1) { trim.box(s, y - 0.12, z0 - 1.2, e, y, z0); metal.box(s, y, z0 - 1.2, e, y + 1, z0 - 1.15, { side: RAIL }); }
            if (fi === 2) { trim.box(x1, y - 0.12, s, x1 + 1.2, y, e); metal.box(x1 + 1.15, y, s, x1 + 1.2, y + 1, e, { side: RAIL }); }
            if (fi === 3) { trim.box(x0 - 1.2, y - 0.12, s, x0, y, e); metal.box(x0 - 1.2, y, s, x0 - 1.15, y + 1, e, { side: RAIL }); }
          }
        }
      }
      shopfront(x0, z0, x1, z1, facing);
      rooftop(x0, z0, x1, z1, h);
    };

    const tower = (x0: number, z0: number, x1: number, z1: number, h: number) => {
      const tint = pick(GLASS_TINTS);
      const fac: Fac = [3.9, 1.5, 0.72 + r() * 0.15, seed()];
      const podH = 4.6 + 3.6 * (1 + ((r() * 2) | 0));
      fam.concrete.box(x0, 0, z0, x1, podH, z1, { side: [0.95, 0.95, 0.97], top: [0.6, 0.6, 0.6], fac: [3.6, 4, 0.8, seed()] });
      cornice(x0, z0, x1, z1, podH - 0.1, 0.3, 0.4);
      shopfront(x0, z0, x1, z1, [0, 1, 2, 3]);
      const ix = Math.min(4, (x1 - x0) * 0.12), iz = Math.min(4, (z1 - z0) * 0.12);
      let a = [x0 + ix, z0 + iz, x1 - ix, z1 - iz];
      if (r() < 0.5 && h > 70) {
        const mid = podH + (h - podH) * (0.55 + r() * 0.15);
        fam.glass.box(a[0], podH, a[1], a[2], mid, a[3], { side: tint, fac });
        trim.box(a[0] - 0.2, mid, a[1] - 0.2, a[2] + 0.2, mid + 0.6, a[3] + 0.2);
        const s = Math.min(5, (a[2] - a[0]) * 0.15);
        a = [a[0] + s, a[1] + s, a[2] - s, a[3] - s];
        fam.glass.box(a[0], mid + 0.6, a[1], a[2], h, a[3], { side: tint, fac });
      } else {
        fam.glass.box(a[0], podH, a[1], a[2], h, a[3], { side: tint, fac });
      }
      metal.box(a[0] + 1, h, a[1] + 1, a[2] - 1, h + 4, a[3] - 1, { side: [0.18, 0.19, 0.2] });
      if (r() < 0.5) {
        const cx = (a[0] + a[2]) / 2, cz = (a[1] + a[3]) / 2;
        metal.box(cx - 0.25, h + 4, cz - 0.25, cx + 0.25, h + 12 + r() * 14, cz + 0.25, { side: [0.5, 0.5, 0.52] });
      }
    };

    // ---------------------------------------------------------------------
    // blocks (inner grid + a ring of filler blocks outside)
    // ---------------------------------------------------------------------
    for (let bi = -1; bi <= N; bi++) {
      for (let bj = -1; bj < N; bj++) {
        const outer = bi < 0 || bi >= N || bj < 0;
        const bx0 = line(bi) + ROAD / 2, bx1 = line(bi + 1) - ROAD / 2;
        const bz0 = line(bj) + ROAD / 2, bz1 = line(bj + 1) - ROAD / 2;
        walk.box(bx0, 0, bz0, bx1, CURB, bz1, { side: [0.85, 0.85, 0.85] });
        this.slabs.push({ x0: bx0, z0: bz0, x1: bx1, z1: bz1 });

        const cx = (bx0 + bx1) / 2, cz = (bz0 + bz1) / 2;
        const dist = Math.min(1, Math.hypot(cx, cz * 1.2) / EXTENT);
        const coastal = bj === N - 1;

        if ((bi === 4 && bj === 4) || (!outer && r() < 0.06)) { this.plaza(bx0, bz0, bx1, bz1, metal, trim); continue; }

        const ax0 = bx0 + WALK, ax1 = bx1 - WALK, az0 = bz0 + WALK, az1 = bz1 - WALK;
        const towerChance = outer ? 0 : Math.max(0, 0.75 - dist * 1.1);
        if (r() < towerChance && !coastal) {
          tower(ax0, az0, ax1, az1, 60 + (1 - dist) * 110 * (0.6 + r() * 0.4));
          this.boxes.push({ x0: ax0, z0: az0, x1: ax1, z1: az1 });
          continue;
        }
        // perimeter block: a row of attached buildings, each different
        const split = (a0: number, a1: number) => {
          const cuts = [a0];
          let p = a0;
          while (a1 - p > 26) { p += 12 + r() * 14; cuts.push(p); }
          cuts.push(a1);
          return cuts;
        };
        const depth = 16 + r() * 6;
        const lots: [number, number, number, number, number[]][] = [];
        const xs = split(ax0, ax1);
        for (let i = 0; i < xs.length - 1; i++) {
          lots.push([xs[i], az0, xs[i + 1], az0 + depth, [1]]);
          lots.push([xs[i], az1 - depth, xs[i + 1], az1, [0]]);
        }
        const zs = split(az0 + depth, az1 - depth);
        for (let i = 0; i < zs.length - 1; i++) {
          lots.push([ax0, zs[i], ax0 + depth, zs[i + 1], [3]]);
          lots.push([ax1 - depth, zs[i], ax1, zs[i + 1], [2]]);
        }
        const families: Masonry[] = dist < 0.5
          ? ['concrete', 'concrete', 'lightbrick', 'brick']
          : ['brick', 'plaster', 'plaster', 'lightbrick', 'concrete'];
        const hBase = outer ? 22 : THREE.MathUtils.lerp(48, 16, dist);
        for (const [x0, z0, x1, z1, facing] of lots) {
          let h = hBase * (0.55 + r() * 0.75);
          if (coastal) h = Math.min(h, 20);
          masonry(x0, z0, x1, z1, h, pick(families), facing);
          this.boxes.push({ x0, z0, x1, z1 });
        }
        walk.flat(ax0 + depth, az0 + depth, ax1 - depth, az1 - depth, CURB + 0.01, [0.7, 0.7, 0.7]);
      }
    }

    // ---- harbour promenade + seawall ---------------------------------------
    const pz0 = line(N) + ROAD / 2;
    const wx0 = line(-1), wx1 = line(N + 1);
    this.slabs.push({ x0: wx0, z0: pz0, x1: wx1, z1: SEAWALL_Z });
    for (const [a, b] of tileSpans(wx0, wx1)) {
      walk.box(a, 0, pz0, b, CURB, SEAWALL_Z, { side: [0.9, 0.9, 0.9] });
      trim.box(a, -4, SEAWALL_Z, b, 0.5, SEAWALL_Z + 0.8);
    }
    for (let x = wx0; x < wx1; x += 2.5) metal.box(x, 0.5, SEAWALL_Z + 0.35, x + 0.06, 1.5, SEAWALL_Z + 0.45, { side: [0.2, 0.21, 0.22] });
    for (const [a, b] of tileSpans(wx0, wx1)) metal.box(a, 1.45, SEAWALL_Z + 0.3, b, 1.52, SEAWALL_Z + 0.5, { side: [0.3, 0.31, 0.32] });

    // ---- distant skyline across the bay -------------------------------------
    for (let i = 0; i < 80; i++) {
      const x = -1300 + r() * 2600, z = 700 + r() * 350;
      const w = 20 + r() * 30, d = 20 + r() * 30, h = 20 + Math.pow(r(), 2) * 180;
      if (h > 70) skyGlass.box(x, 0, z, x + w, h, z + d, { side: pick(GLASS_TINTS), fac: [3.9, 1.5, 0.75, seed()] });
      else skyConcrete.box(x, 0, z, x + w, h, z + d, { side: [0.9, 0.9, 0.9], top: [0.6, 0.6, 0.6], fac: [3.5, 3, 0.6, seed()] });
    }

    // ---- road markings ------------------------------------------------------
    const my = 0.02;
    for (let i = 0; i <= N; i++) {
      const L = line(i);
      for (let k = 0; k < N; k++) {
        const a = line(k) + ROAD / 2 + 5, b = line(k + 1) - ROAD / 2 - 5;
        for (let s = a; s < b - 3; s += 9) {
          paint.flat(L - 0.08, s, L + 0.08, s + 3.5, my);
          paint.flat(s, L - 0.08, s + 3.5, L + 0.08, my);
        }
        for (const e of [-1, 1]) {
          const o = L + e * (ROAD / 2 - 0.5);
          paint.flat(o - 0.07, a - 5, o + 0.07, b + 5, my);
          paint.flat(a - 5, o - 0.07, b + 5, o + 0.07, my);
        }
      }
      for (let j = 0; j <= N; j++) {
        const X = line(i), Z = line(j);
        const stripes = (alongX: boolean, c0: number) => {
          for (let s = -ROAD / 2 + 1.0; s < ROAD / 2 - 0.8; s += 1.2) {
            if (alongX) paint.flat(X + s, c0, X + s + 0.6, c0 + 3, my);
            else paint.flat(c0, Z + s, c0 + 3, Z + s + 0.6, my);
          }
        };
        if (j > 0) stripes(true, Z - ROAD / 2 - 3.8);
        if (j < N) stripes(true, Z + ROAD / 2 + 0.8);
        if (i > 0) stripes(false, X - ROAD / 2 - 3.8);
        if (i < N) stripes(false, X + ROAD / 2 + 0.8);
      }
    }

    // ---- materials & meshes -------------------------------------------------
    const famMat = {} as Record<Masonry, THREE.Material>;
    for (const k of ['brick', 'concrete', 'plaster', 'lightbrick'] as const) {
      const [id, sc] = FAMILY_TEX[k];
      famMat[k] = facadeMaterial(texSet(id), sc);
      this.add(fam[k], famMat[k]);
    }
    const glassMat = curtainWallMaterial(texSet('concrete_floor_worn_001'));
    this.add(fam.glass, glassMat);
    this.addSkyline(skyGlass, glassMat);
    this.addSkyline(skyConcrete, famMat.concrete);
    this.add(trim, facadeMaterial(texSet('concrete_wall_008'), 3.5));
    this.detail.push({ meshes: this.add(metal, new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.45, metalness: 0.7 })), dist: 900, shadow: 300 });
    this.detail.push({ meshes: this.add(awning, new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.85, metalness: 0 })), dist: 450, shadow: 200 });
    const signMat = new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.4, metalness: 0 });
    signMat.emissiveNode = attribute('color', 'vec3').mul(world.lamps).mul(1.1);
    this.detail.push({ meshes: this.add(signs, signMat, false), dist: 500 });
    this.add(walk, surfaceMaterial('large_grey_tiles', 3));

    const paintMat = new THREE.MeshStandardNodeMaterial({ roughness: 0.55 });
    paintMat.colorNode = mix(vec3(0.75, 0.75, 0.7), vec3(0.45, 0.45, 0.42), world.wet);
    paintMat.polygonOffset = true;
    paintMat.polygonOffsetFactor = -2;
    paintMat.polygonOffsetUnits = -2;
    this.detail.push({ meshes: this.add(paint, paintMat, false), dist: 320 });

    if (tanks.length) {
      const tm = new THREE.InstancedMesh(
        new THREE.CylinderGeometry(1.7, 1.7, 3.6, 16),
        new THREE.MeshStandardNodeMaterial({ color: 0x5a4636, roughness: 0.9 }), tanks.length,
      );
      tanks.forEach((m, i) => tm.setMatrixAt(i, m));
      tm.castShadow = tm.receiveShadow = true;
      this.group.add(tm);
    }

    const gZ0 = -1400;
    const ground = new THREE.Mesh(new THREE.PlaneGeometry(2800, SEAWALL_Z - gZ0), asphaltMaterial());
    ground.rotation.x = -Math.PI / 2;
    ground.position.set(0, 0, (SEAWALL_Z + gZ0) / 2);
    ground.receiveShadow = true;
    this.group.add(ground);

    const water = new THREE.Mesh(new THREE.PlaneGeometry(5000, 2400), this.waterMat);
    water.rotation.x = -Math.PI / 2;
    water.position.set(0, -1.4, SEAWALL_Z + 1200);
    this.group.add(water);

    this.streetFurniture();

    const lo = line(0) - ROAD / 2, hi = line(N) + ROAD / 2;
    this.boxes.push(
      { x0: lo - 200, z0: lo - 200, x1: lo, z1: SEAWALL_Z + 200 },
      { x0: hi, z0: lo - 200, x1: hi + 200, z1: SEAWALL_Z + 200 },
      { x0: lo - 200, z0: lo - 200, x1: hi + 200, z1: lo },
      { x0: lo - 200, z0: SEAWALL_Z, x1: hi + 200, z1: SEAWALL_Z + 200 },
    );
  }

  /** One mesh per tile, all sharing `m`. */
  private add(b: TiledBuilder, m: THREE.Material, shadows = true) {
    const out: THREE.Mesh[] = [];
    for (const g of b.builders()) {
      const mesh = new THREE.Mesh(g.build(), m);
      mesh.matrixAutoUpdate = false;
      mesh.castShadow = shadows;
      mesh.receiveShadow = true;
      this.group.add(mesh);
      out.push(mesh);
    }
    return out;
  }

  /** Far skyline: beyond the shadow cascades, so it neither casts nor receives. */
  private addSkyline(b: GeoBuilder, m: THREE.Material) {
    if (b.empty) return;
    const mesh = new THREE.Mesh(b.build(), m);
    mesh.matrixAutoUpdate = false;
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    this.group.add(mesh);
  }

  /**
   * Distance-cull small detail tiles (road paint, awnings, signs, rooftop plant)
   * and drop their shadows beyond the near range. Distances scale with the preset's cullScale.
   */
  registerCulling(culler: DistanceCuller) {
    this.group.updateMatrixWorld(true);
    for (const d of this.detail) {
      for (const m of d.meshes) culler.register(m, d.dist, { shadowDistance: d.shadow });
    }
  }

  /** Open plaza: fountain basin, column and benches. */
  private plaza(x0: number, z0: number, x1: number, z1: number, metal: TiledBuilder, trim: TiledBuilder) {
    const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
    trim.box(cx - 9, CURB, cz - 9, cx + 9, CURB + 0.6, cz + 9);
    const water = new THREE.Mesh(new THREE.PlaneGeometry(17, 17), this.waterMat);
    water.rotation.x = -Math.PI / 2;
    water.position.set(cx, CURB + 0.62, cz);
    this.group.add(water);
    trim.box(cx - 1, CURB, cz - 1, cx + 1, CURB + 3.5, cz + 1);
    for (const [dx, dz] of [[-14, 0], [14, 0], [0, -14], [0, 14]]) {
      metal.box(cx + dx - 2, CURB, cz + dz - 0.3, cx + dx + 2, CURB + 0.45, cz + dz + 0.3, { side: [0.3, 0.22, 0.15] });
    }
    this.boxes.push({ x0: cx - 9, z0: cz - 9, x1: cx + 9, z1: cz + 9 });
  }

  /** Street lights along every road and traffic signals at intersections. */
  private streetFurniture() {
    type L = { px: number; pz: number; hx: number; hz: number; ox: number; oz: number };
    const lights: L[] = [];
    const lo = line(0), hi = line(N);
    for (let i = 0; i <= N; i++) {
      const Lc = line(i);
      for (let s = lo + ROAD / 2 + LAMP.first; s < hi - ROAD / 2; s += LAMP.step) {
        const k = Math.round((s - OFF) / PITCH);
        if (Math.abs(s - line(k)) < ROAD / 2 + LAMP.clear) continue;
        for (const side of [-1, 1]) {
          const off = Lc + side * (ROAD / 2 + LAMP.out);
          lights.push({ px: off, pz: s, hx: off - side * LAMP.arm, hz: s, ox: -side, oz: 0 });
          lights.push({ px: s, pz: off, hx: s, hz: off - side * LAMP.arm, ox: 0, oz: -side });
        }
      }
    }
    const n = lights.length;
    const poleMat = new THREE.MeshStandardNodeMaterial({ color: 0x3a3d42, roughness: 0.4, metalness: 0.8 });
    const poleM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.08, 0.13, 8, 8), poleMat, n);
    const armM = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 0.1, 0.1), poleMat, n);
    const headMat = new THREE.MeshStandardNodeMaterial({ color: 0x8a8d92, roughness: 0.3, metalness: 0.5 });
    headMat.emissiveNode = vec3(2.8, 2.3, 1.7).mul(world.lamps).mul(1.6);
    const headM = new THREE.InstancedMesh(new THREE.BoxGeometry(0.9, 0.12, 0.38), headMat, n);
    // light pools on the ground are computed per pixel in asphalt/surface materials (materials.ts streetLights)
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), sc = new THREE.Vector3(), p = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);
    lights.forEach((l, i) => {
      m.makeTranslation(l.px, 4, l.pz);
      poleM.setMatrixAt(i, m);
      q.setFromAxisAngle(up, l.ox !== 0 ? 0 : Math.PI / 2);
      m.compose(p.set((l.px + l.hx) / 2, 7.9, (l.pz + l.hz) / 2), q, sc.set(2.3, 1, 1));
      armM.setMatrixAt(i, m);
      m.compose(p.set(l.hx, LAMP.h, l.hz), q, sc.set(1, 1, 1));
      headM.setMatrixAt(i, m);
    });
    poleM.castShadow = true;
    armM.castShadow = headM.castShadow = false;
    this.group.add(poleM, armM, headM);

    // traffic signals: one per approach, on the near-right corner
    const sig: { x: number; z: number; rot: number; axis: number }[] = [];
    for (let i = 0; i <= N; i++) {
      for (let j = 0; j <= N; j++) {
        const X = line(i), Z = line(j), o = ROAD / 2 + 1.2;
        if (j < N) sig.push({ x: X - o, z: Z + o, rot: 0, axis: 0 });
        if (j > 0) sig.push({ x: X + o, z: Z - o, rot: Math.PI, axis: 0 });
        if (i < N) sig.push({ x: X + o, z: Z + o, rot: Math.PI / 2, axis: 1 });
        if (i > 0) sig.push({ x: X - o, z: Z - o, rot: -Math.PI / 2, axis: 1 });
      }
    }
    const sn = sig.length;
    const sPole = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.1, 0.12, 5.2, 8), poleMat, sn);
    const sBox = new THREE.InstancedMesh(new THREE.BoxGeometry(0.42, 1.25, 0.35), new THREE.MeshStandardNodeMaterial({ color: 0x15171a, roughness: 0.6 }), sn);
    const sLamp = new THREE.InstancedMesh(new THREE.BoxGeometry(0.26, 0.26, 0.05), new THREE.MeshBasicNodeMaterial(), sn * 2);
    sig.forEach((s, i) => {
      q.setFromAxisAngle(up, s.rot);
      m.compose(p.set(s.x, 2.6, s.z), q, sc.set(1, 1, 1));
      sPole.setMatrixAt(i, m);
      m.compose(p.set(s.x, 4.6, s.z), q, sc.set(1, 1, 1));
      sBox.setMatrixAt(i, m);
      const f = new THREE.Vector3(0, 0, 0.19).applyQuaternion(q);
      m.compose(p.set(s.x + f.x, 5.0, s.z + f.z), q, sc.set(1, 1, 1));
      sLamp.setMatrixAt(i * 2, m);
      m.compose(p.set(s.x + f.x, 4.25, s.z + f.z), q, sc.set(1, 1, 1));
      sLamp.setMatrixAt(i * 2 + 1, m);
    });
    sPole.castShadow = sBox.castShadow = true;
    this.group.add(sPole, sBox, sLamp);
    this.signals = { mesh: sLamp, axis: sig.map((s) => s.axis) };
    this.setSignals(0);
  }

  private setSignals(phase: number) {
    if (!this.signals || phase === this.signalPhase) return;
    this.signalPhase = phase;
    const s = this.signals;
    for (let i = 0; i < s.axis.length; i++) {
      const go = phase % 2 === s.axis[i];
      const isAmber = phase >= 2 && go;
      s.mesh.setColorAt(i * 2, go ? (isAmber ? SIG_AMBER : SIG_OFF) : SIG_RED);
      s.mesh.setColorAt(i * 2 + 1, go && !isAmber ? SIG_GREEN : SIG_OFF);
    }
    s.mesh.instanceColor!.needsUpdate = true;
  }

  groundHeight(x: number, z: number) {
    for (const s of this.slabs) {
      if (x > s.x0 && x < s.x1 && z > s.z0 && z < s.z1) return CURB;
    }
    return 0;
  }

  nearestRoad(x: number, z: number) {
    const ix = Math.round((x - OFF) / PITCH), iz = Math.round((z - OFF) / PITCH);
    const cx = line(Math.max(0, Math.min(N, ix))), cz = line(Math.max(0, Math.min(N, iz)));
    const clampN = (v: number) => Math.max(line(0), Math.min(line(N), v));
    if (Math.abs(x - cx) < Math.abs(z - cz)) return { x: cx, z: clampN(z), yaw: 0 };
    return { x: clampN(x), z: cz, yaw: Math.PI / 2 };
  }

  update(t: number) {
    this.setSignals(signalPhase(t));
  }
}
