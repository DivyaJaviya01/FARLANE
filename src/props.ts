import * as THREE from 'three/webgpu';
import { positionLocal, time, sin, vec3, max, min } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { line, N, ROAD, PITCH, SEAWALL_Z, type City } from './city';
import { rng } from './textures';

/**
 * Photo-scanned street trees and props (Poly Haven, CC0), shrunk by
 * tools/blender/optimize_model.py into public/assets/models.
 *
 * Every model is drawn as one InstancedMesh per material per LOD, so all the
 * trees in the city cost a handful of draw calls. update() re-sorts instances
 * into LOD0 / LOD1 / hidden by distance to the camera (only after the camera
 * has moved a couple of metres).
 */

export type PropQuality = 'low' | 'medium' | 'high';
export interface Collider { x: number; z: number; r: number }

type KindId = 'island_tree' | 'jacaranda_tree' | 'fire_hydrant' | 'trash_can' | 'power_pole';

interface KindDef {
  lod1: boolean;    // has <name>_lod1.glb
  tree: boolean;    // wind sway + foliage handling
  /** draw distances [lod0, lod1] per quality; props without LOD1 use lod0 only */
  range: Record<PropQuality, [number, number]>;
}

const KINDS: Record<KindId, KindDef> = {
  island_tree: { lod1: true, tree: true, range: { low: [26, 150], medium: [45, 240], high: [65, 340] } },
  jacaranda_tree: { lod1: true, tree: true, range: { low: [30, 170], medium: [50, 260], high: [70, 360] } },
  fire_hydrant: { lod1: false, tree: false, range: { low: [45, 0], medium: [70, 0], high: [100, 0] } },
  trash_can: { lod1: false, tree: false, range: { low: [45, 0], medium: [70, 0], high: [100, 0] } },
  power_pole: { lod1: false, tree: false, range: { low: [220, 0], medium: [320, 0], high: [420, 0] } },
};


interface Spot { x: number; z: number; rot: number; s: number }

class Kind {
  spots: Spot[] = [];
  matrices = new Float32Array(0);
  lod0: THREE.InstancedMesh[] = [];
  lod1: THREE.InstancedMesh[] = [];
  attr0: THREE.InstancedBufferAttribute | null = null;
  attr1: THREE.InstancedBufferAttribute | null = null;
  height = 0;
  constructor(public id: KindId, public def: KindDef) {}
}

export class Props {
  readonly group = new THREE.Group();
  /** trunk / hydrant / bin / pole circles for car collision (metres, world XZ) */
  readonly colliders: Collider[] = [];
  private kinds = new Map<KindId, Kind>();
  private grid = new Map<number, Collider[]>();
  private q: PropQuality = 'high';
  private last = new THREE.Vector3(1e9, 0, 1e9);
  private dirty = true;
  private wires: THREE.LineSegments | null = null;
  private poleRuns: Spot[][] = [];

  constructor(scene: THREE.Scene, private city: City) {
    this.group.name = 'props';
    for (const id of Object.keys(KINDS) as KindId[]) this.kinds.set(id, new Kind(id, KINDS[id]));
    this.place();
    for (const c of this.colliders) {
      const key = this.cell(c.x, c.z);
      let list = this.grid.get(key);
      if (!list) this.grid.set(key, (list = []));
      list.push(c);
    }
    scene.add(this.group);
  }

  /** Loads all models from `base` (e.g. BASE_URL + 'assets/models/'). Missing files are skipped. */
  async load(base: string) {
    const loader = new GLTFLoader();
    const get = (f: string) => loader.loadAsync(base + f).then((g) => g.scene).catch((e) => {
      console.warn('props: could not load', f, e);
      return null;
    });
    await Promise.all([...this.kinds.values()].map(async (k) => {
      if (!k.spots.length) return;
      const [s0, s1] = await Promise.all([get(`${k.id}.glb`), k.def.lod1 ? get(`${k.id}_lod1.glb`) : null]);
      if (!s0) return;
      this.build(k, s0, s1);
    }));
    if (this.poleRuns.length && this.kinds.get('power_pole')!.height > 0) this.buildWires();
    this.dirty = true;
  }

  set quality(q: PropQuality) {
    this.q = q;
    const shadows = q !== 'low';
    for (const k of this.kinds.values()) for (const m of k.lod0) m.castShadow = shadows;
    this.dirty = true;
  }
  get quality() { return this.q; }

  /** Call once per frame with the camera position. Cheap: only re-buckets after ~2.5 m of movement. */
  update(cam: THREE.Vector3) {
    if (!this.dirty && (cam.x - this.last.x) ** 2 + (cam.z - this.last.z) ** 2 < 6.25) return;
    this.dirty = false;
    this.last.copy(cam);
    for (const k of this.kinds.values()) {
      if (!k.attr0) continue;
      const [r0, r1] = k.def.range[this.q];
      const r0s = r0 * r0, r1s = k.attr1 ? r1 * r1 : 0;
      const a0 = k.attr0.array as Float32Array, a1 = k.attr1?.array as Float32Array | undefined;
      let c0 = 0, c1 = 0;
      for (let i = 0; i < k.spots.length; i++) {
        const s = k.spots[i];
        const d = (s.x - cam.x) ** 2 + (s.z - cam.z) ** 2;
        if (d < r0s) a0.set(k.matrices.subarray(i * 16, i * 16 + 16), 16 * c0++);
        else if (a1 && d < r1s) a1.set(k.matrices.subarray(i * 16, i * 16 + 16), 16 * c1++);
      }
      const flush = (attr: THREE.InstancedBufferAttribute, meshes: THREE.InstancedMesh[], c: number) => {
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, Math.max(16, c * 16));
        attr.needsUpdate = true;
        for (const m of meshes) { m.count = c; m.visible = c > 0; }
      };
      flush(k.attr0, k.lod0, c0);
      if (k.attr1) flush(k.attr1, k.lod1, c1);
    }
  }

  /** Colliders whose circle may touch (x, z, r). */
  near(x: number, z: number, r: number): Collider[] {
    const out: Collider[] = [];
    const cx = Math.floor(x / 16), cz = Math.floor(z / 16);
    for (let i = cx - 1; i <= cx + 1; i++) {
      for (let j = cz - 1; j <= cz + 1; j++) {
        for (const c of this.grid.get(this.key(i, j)) ?? []) {
          if ((c.x - x) ** 2 + (c.z - z) ** 2 < (c.r + r) ** 2) out.push(c);
        }
      }
    }
    return out;
  }

  /**
   * Pushes a circle (e.g. the car) out of every prop collider it overlaps.
   * Mutates `p`; returns the summed push normal (x, z) or null if nothing was hit.
   */
  resolve(p: { x: number; z: number }, r: number): { nx: number; nz: number } | null {
    let nx = 0, nz = 0, hit = false;
    for (const c of this.near(p.x, p.z, r)) {
      let dx = p.x - c.x, dz = p.z - c.z;
      let d = Math.hypot(dx, dz);
      const pen = c.r + r - d;
      if (pen <= 0) continue;
      if (d < 1e-4) { dx = 1; dz = 0; d = 1; }
      dx /= d; dz /= d;
      p.x += dx * pen; p.z += dz * pen;
      nx += dx; nz += dz; hit = true;
    }
    if (!hit) return null;
    const l = Math.hypot(nx, nz) || 1;
    return { nx: nx / l, nz: nz / l };
  }

  /**
   * Car vs. props, matching Car.collide (three 1.05 m circles along the body).
   * Pushes the car out, reflects part of the velocity and raises `impact`.
   * Call after each physics substep.
   */
  collideCar(car: { pos: { x: number; z: number }; yaw: number; vx: number; vz: number; impact: number }) {
    const fx = Math.sin(car.yaw), fz = Math.cos(car.yaw);
    for (const o of [1.3, -1.3, 0]) {
      const c = { x: car.pos.x + fx * o, z: car.pos.z + fz * o };
      const hit = this.resolve(c, 1.05);
      if (!hit) continue;
      car.pos.x = c.x - fx * o;
      car.pos.z = c.z - fz * o;
      const vn = car.vx * hit.nx + car.vz * hit.nz;
      if (vn < 0) {
        car.vx -= vn * hit.nx * 1.3;
        car.vz -= vn * hit.nz * 1.3;
        car.impact = Math.max(car.impact, -vn);
      }
    }
  }

  // -------------------------------------------------------------------------
  // placement
  // -------------------------------------------------------------------------
  private key(i: number, j: number) { return (i + 4096) * 8192 + (j + 4096); }
  private cell(x: number, z: number) { return this.key(Math.floor(x / 16), Math.floor(z / 16)); }

  private add(id: KindId, x: number, z: number, rot: number, s: number, r: number) {
    this.kinds.get(id)!.spots.push({ x, z, rot, s });
    if (r > 0) this.colliders.push({ x, z, r: r * s });
  }

  private place() {
    const r = rng(7781);
    const jit = (a: number) => (r() * 2 - 1) * a;
    const lo = line(0), hi = line(N);
    const edge = ROAD / 2; // kerb line offset from a road centre line

    // street-light positions (same formula as City.streetFurniture): s along each road
    const lights: number[] = [];
    for (let s = lo + ROAD / 2 + 10; s < hi - ROAD / 2; s += 28) {
      const k = Math.round((s - lo) / PITCH);
      if (Math.abs(s - line(k)) < ROAD / 2 + 7) continue;
      lights.push(s);
    }
    const nearLight = (s: number, d: number) => lights.some((l) => Math.abs(l - s) < d);

    // plazas: blocks whose only box is the 18 x 18 fountain basin at the centre
    const plazas: [number, number][] = [];
    for (let bi = 0; bi < N; bi++) {
      for (let bj = 0; bj < N; bj++) {
        const cx = (line(bi) + line(bi + 1)) / 2, cz = (line(bj) + line(bj + 1)) / 2;
        const inside = this.city.boxes.filter((b) => b.x0 > cx - PITCH / 2 && b.x1 < cx + PITCH / 2 && b.z0 > cz - PITCH / 2 && b.z1 < cz + PITCH / 2);
        if (inside.length === 1 && Math.abs(inside[0].x1 - inside[0].x0 - 18) < 0.01 && Math.abs((inside[0].x0 + inside[0].x1) / 2 - cx) < 0.01) plazas.push([cx, cz]);
      }
    }

    // which roads are tree-lined (both directions, roads 0..N)
    const linedV = Array.from({ length: N + 1 }, () => r() < 0.5);
    const linedH = Array.from({ length: N + 1 }, () => r() < 0.5);
    linedH[N] = true; // waterfront avenue
    linedV[Math.floor(N / 2)] = linedH[Math.floor(N / 2)] = true; // central boulevards

    /** place along one kerb: road at `c` (x for vertical roads), side ±1, span k */
    const kerb = (vertical: boolean, c: number, side: number, k: number, trees: boolean) => {
      const a = line(k) + edge, b = line(k + 1) - edge;
      const at = (s: number, off: number): [number, number] => {
        const o = c + side * (edge + off);
        return vertical ? [o, s] : [s, o];
      };
      const used: number[] = [];
      if (trees) {
        for (let s = a + 7 + jit(1.5); s < b - 7; s += 14 + r() * 3) {
          if (nearLight(s, 5.5)) continue;
          const [x, z] = at(s, 1.5);
          this.add('island_tree', x, z, r() * Math.PI * 2, 1.55 + r() * 0.4, 0.22);
          used.push(s);
        }
      }
      const free = (s: number, d: number) => !used.some((u) => Math.abs(u - s) < d) && !nearLight(s, 1.4);
      if (r() < 0.35) {
        const s = r() < 0.5 ? a + 5.5 : b - 5.5;
        if (free(s, 2)) {
          const [x, z] = at(s, 0.6);
          this.add('fire_hydrant', x, z, vertical ? (side > 0 ? -Math.PI / 2 : Math.PI / 2) : (side > 0 ? Math.PI : 0), 1, 0.25);
          used.push(s);
        }
      }
      if (r() < 0.45) {
        const ls = lights.filter((l) => l > a && l < b);
        if (ls.length) {
          const s = ls[(r() * ls.length) | 0] + (r() < 0.5 ? -1.6 : 1.6);
          if (free(s, 2.2)) {
            const [x, z] = at(s, 0.75);
            this.add('trash_can', x, z, r() * Math.PI * 2, 1, 0.33);
          }
        }
      }
    };

    for (let i = 0; i <= N; i++) {
      for (let k = 0; k < N; k++) {
        for (const side of [-1, 1]) {
          // outer side of the boundary roads carries power poles instead of trees
          const outerV = (i === 0 && side < 0) || (i === N && side > 0);
          kerb(true, line(i), side, k, linedV[i] && !outerV);
          // south side of the waterfront road is the promenade (handled below)
          if (!(i === N && side === 1)) kerb(false, line(i), side, k, linedH[i] && !(i === 0 && side < 0));
        }
      }
    }

    // harbour promenade: a row of trees between road and seawall
    const pz = line(N) + edge + 4.4;
    let n = 0;
    for (let x = lo - 10 + jit(2); x < hi + 10; x += 13 + r() * 3) {
      if (nearLight(x, 4.5) || Math.abs(x - this.city.spawn.x) < 6) continue;
      if (n++ % 5 === 4) this.add('jacaranda_tree', x, pz + jit(0.3), r() * Math.PI * 2, 0.36 + r() * 0.06, 0.6);
      else this.add('island_tree', x, pz + jit(0.3), r() * Math.PI * 2, 1.8 + r() * 0.4, 0.22);
      if (r() < 0.3) this.add('trash_can', x + 3.5, SEAWALL_Z - 1.2, r() * 6, 1, 0.33);
    }

    // plazas: big jacarandas on the diagonals, a ring of smaller trees, bins by the benches
    for (const [cx, cz] of plazas) {
      for (const [dx, dz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
        this.add('jacaranda_tree', cx + dx * 19 + jit(1.5), cz + dz * 19 + jit(1.5), r() * 6.28, 0.42 + r() * 0.08, 0.7);
      }
      for (const [dx, dz] of [[-25, -9], [-25, 9], [25, -9], [25, 9], [-9, -25], [9, -25], [-9, 25], [9, 25]]) {
        if (r() < 0.8) this.add('island_tree', cx + dx + jit(1), cz + dz + jit(1), r() * 6.28, 1.4 + r() * 0.5, 0.22);
      }
      this.add('trash_can', cx + 16.6, cz + 0.2, r() * 6, 1, 0.33);
      this.add('trash_can', cx - 16.6, cz - 0.2, r() * 6, 1, 0.33);
    }

    // power poles on the outer side of the boundary roads (between street lights)
    const run = (vertical: boolean, c: number, side: number) => {
      const spots: Spot[] = [];
      for (let k = 0; k < N; k++) {
        for (const d of [32, 62]) { // between the street lights, clear of the corners
          const s = line(k) + d;
          const o = c + side * (edge + 0.55);
          const [x, z] = vertical ? [o, s] : [s, o];
          const rot = vertical ? 0 : Math.PI / 2;
          this.add('power_pole', x, z, rot, 1, 0.2);
          spots.push({ x, z, rot, s: 1 });
        }
      }
      this.poleRuns.push(spots);
    };
    run(true, line(0), -1);
    run(true, line(N), 1);
    run(false, line(0), -1);
  }

  // -------------------------------------------------------------------------
  // meshes
  // -------------------------------------------------------------------------
  private build(k: Kind, s0: THREE.Object3D, s1: THREE.Object3D | null) {
    const n = k.spots.length;
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), p = new THREE.Vector3(), sc = new THREE.Vector3();
    const up = new THREE.Vector3(0, 1, 0);
    k.matrices = new Float32Array(n * 16);
    k.spots.forEach((s, i) => {
      q.setFromAxisAngle(up, s.rot);
      m.compose(p.set(s.x, this.city.groundHeight(s.x, s.z) - 0.02, s.z), q, sc.setScalar(s.s));
      m.toArray(k.matrices, i * 16);
    });

    const mats = new Map<string, THREE.Material>();
    const parts = (root: THREE.Object3D, lod0: boolean) => {
      root.updateMatrixWorld(true);
      const out: { geo: THREE.BufferGeometry; mat: THREE.Material }[] = [];
      root.traverse((o) => {
        const mesh = o as THREE.Mesh;
        if (!mesh.isMesh) return;
        const geo = mesh.geometry.clone().applyMatrix4(mesh.matrixWorld);
        const src = mesh.material as THREE.MeshStandardMaterial;
        let mat = mats.get(src.name);
        if (!mat) {
          if (!lod0) return; // LOD1 files carry no textures: only re-use LOD0 materials
          mat = this.material(src, k.def.tree);
          mats.set(src.name, mat);
        }
        out.push({ geo, mat });
      });
      return out;
    };

    const box = new THREE.Box3().setFromObject(s0);
    k.height = box.max.y;

    const make = (list: { geo: THREE.BufferGeometry; mat: THREE.Material }[], near: boolean) => {
      const attr = new THREE.InstancedBufferAttribute(new Float32Array(n * 16), 16);
      attr.setUsage(THREE.DynamicDrawUsage);
      const meshes = list.map(({ geo, mat }) => {
        const im = new THREE.InstancedMesh(geo, mat, n);
        im.instanceMatrix = attr;
        im.count = 0;
        im.visible = false;
        im.frustumCulled = false; // instances change every rebucket; they are all near the camera anyway
        im.castShadow = near && this.q !== 'low';
        im.receiveShadow = true;
        im.matrixAutoUpdate = false;
        im.name = `${k.id}_${near ? 'lod0' : 'lod1'}`;
        this.group.add(im);
        return im;
      });
      return { attr, meshes };
    };

    const l0 = make(parts(s0, true), true);
    k.attr0 = l0.attr; k.lod0 = l0.meshes;
    if (s1) {
      const l1 = make(parts(s1, false), false);
      if (l1.meshes.length) { k.attr1 = l1.attr; k.lod1 = l1.meshes; }
    }
  }

  /** glTF material -> node material (alpha-cut double-sided foliage + wind sway for trees). */
  private material(src: THREE.MeshStandardMaterial, tree: boolean) {
    const leaf = /leaves|leaf|foliage/i.test(src.name);
    const mat = new THREE.MeshStandardNodeMaterial({
      name: src.name,
      color: src.color,
      map: src.map,
      normalMap: src.normalMap,
      normalScale: src.normalScale,
      roughnessMap: src.roughnessMap,
      metalnessMap: src.metalnessMap,
      roughness: src.roughness,
      metalness: src.metalness,
    });
    if (tree) {
      mat.side = THREE.DoubleSide;
      if (leaf) {
        mat.alphaTest = 0.45;
        mat.transparent = false;
        mat.roughness = 0.75;
      }
      // after instancing positionLocal is in world space (the meshes sit at the origin)
      const pos = positionLocal;
      const h = max(pos.y.sub(1.0), 0);
      const ph = pos.x.mul(0.11).add(pos.z.mul(0.07));
      const gust = sin(time.mul(0.9).add(ph)).mul(0.6).add(sin(time.mul(2.1).add(ph.mul(1.9))).mul(0.25));
      let off = vec3(gust, 0, gust.mul(0.6)).mul(h.mul(h).mul(0.0025));
      if (leaf) {
        const fl = sin(time.mul(7.0).add(pos.x.mul(4.1)).add(pos.y.mul(3.3)).add(pos.z.mul(3.7))).mul(0.022).mul(min(h, 1));
        off = off.add(vec3(fl, fl.mul(0.5), fl.mul(-0.8)));
      }
      mat.positionNode = pos.add(off);
    }
    return mat;
  }

  /** Sagging cables between consecutive power poles (one LineSegments draw). */
  private buildWires() {
    const H = this.kinds.get('power_pole')!.height;
    const pts: number[] = [];
    const attach: [number, number][] = [[-0.5, H * 0.93], [0.5, H * 0.93], [0.3, H * 0.76]];
    for (const run of this.poleRuns) {
      for (let i = 0; i < run.length - 1; i++) {
        const a = run[i], b = run[i + 1];
        const ya = this.city.groundHeight(a.x, a.z), yb = this.city.groundHeight(b.x, b.z);
        for (const [lat, y] of attach) {
          // arm runs along the pole's local x (rotated by rot)
          const ax = a.x + Math.cos(a.rot) * lat, az = a.z - Math.sin(a.rot) * lat;
          const bx = b.x + Math.cos(b.rot) * lat, bz = b.z - Math.sin(b.rot) * lat;
          const span = Math.hypot(bx - ax, bz - az);
          const sag = span * 0.025;
          const seg = 10;
          for (let t = 0; t < seg; t++) {
            for (const u of [t / seg, (t + 1) / seg]) {
              pts.push(ax + (bx - ax) * u, y + ya + (yb - ya) * u - sag * 4 * u * (1 - u), az + (bz - az) * u);
            }
          }
        }
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    this.wires = new THREE.LineSegments(g, new THREE.LineBasicNodeMaterial({ color: 0x141414 }));
    this.wires.matrixAutoUpdate = false;
    this.group.add(this.wires);
  }

  /** Counts for the HUD / debugging. */
  stats() {
    const o: Record<string, number> = {};
    for (const k of this.kinds.values()) o[k.id] = k.spots.length;
    return o;
  }

  dispose() {
    this.group.traverse((o) => {
      const m = o as THREE.Mesh;
      if (m.isMesh || (o as THREE.LineSegments).isLineSegments) m.geometry.dispose();
    });
    this.group.removeFromParent();
  }
}

