import * as THREE from 'three/webgpu';
import {
  attribute, mix, vec3, float, texture, uniform, uv, step, positionGeometry, dot, Fn, sin, cos,
  positionLocal, normalLocal, normalGeometry,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { line, N, PITCH, ROAD, signalLight, type City } from './city';
import type { Car } from './car';
import { radialTexture, rng } from './textures';

/*
 * NPC traffic + parked cars.
 *
 * Models: "Generic passenger car pack" by Comrade1280 (CC-BY-4.0), prepared by
 * tools/blender/prep_traffic_pack.py into public/assets/models/traffic_cars.glb (6 types x 2 LODs)
 * plus traffic_paintmask_{0,1}.png (paint mask per type, one RGB channel each).
 *
 * Rendering: per car type and LOD ONE InstancedMesh whose merged geometry carries body, glass,
 * optics and wheels (vertex attribute `part` picks the surface; body/optics/wheel atlases are
 * sampled in one material). Paint is replaced per instance (`paint` attribute) where the mask
 * says paint, keeping the baked AO/shading as brightness relative to the baked paint colour.
 * Every frame the visible cars are packed into the instance buffers (distance LOD, optional
 * camera frustum culling), so hidden cars cost nothing on the GPU.
 * => at most 12 car draw calls + 1 additive call for night-time headlight pools.
 *
 * Driving: cars run on the road grid (right-hand traffic, 2 lanes per direction), follow
 * straight segments between intersections and quadratic-Bezier turn arcs inside them,
 * obey the signals (city.signalLight) and use IDM car-following against NPCs and the player.
 */

type Quality = 'low' | 'medium' | 'high';

// ---- tuning -------------------------------------------------------------------
const LANE_OFF = [2.0, 5.5];      // lane centre offset from the road centre line (right side)
const PARK_OFF = 6.6;             // parked car centre offset (side streets only)
const SIDE = new Set([1, 4, 7]);  // grid lines that are side streets: one moving lane + curb parking
const E = 11;                     // turn arcs start/end this far from the intersection centre
const STOP = ROAD / 2 + 4.2;      // stop line (front bumper) distance from intersection centre
const V_LIMIT = 14;               // m/s
const IDM_B = 3;                  // comfortable deceleration
const IDM_S0 = 2.2;               // standstill gap
const LOOK = 50;                  // how far ahead cars look for leaders
const MAX_MOVING = 57;
const LOD_NEAR = 45;              // full-detail model closer than this (m)
const DRAW_FAR = 330;             // not drawn beyond this (fog)
const INST_CAP = 400;             // instance capacity per (type, LOD) mesh
const COUNTS: Record<Quality, { moving: number; park: number; radius: number }> = {
  low: { moving: 16, park: 0.12, radius: 170 },
  medium: { moving: 32, park: 0.22, radius: 220 },
  high: { moving: 56, park: 0.32, radius: 270 },
};

// car types in the GLB and how common they are
const TYPES = ['sedan', 'hatch', 'compact', 'wagon', 'suv', 'minivan'];
const TYPE_W = [3, 2.4, 1.4, 1.2, 2.2, 1];
const DIMS = TYPES.map(() => ({ hl: 2.25, hw: 0.95, r: 0.33, wb: 2.6 })); // replaced by the real boxes on load

// realistic paints (sRGB) with rough real-world popularity weights
const PAINT_HEX: [number, number][] = [
  [0xe9e9e6, 3], [0xa9acb1, 3], [0x121315, 3], [0x5b5f64, 2.2], [0x1c2b4c, 1.4],
  [0x8f1515, 1], [0xc7b799, 0.8], [0x23392c, 0.4], [0x6e1c22, 0.4],
];
const PAINTS: THREE.Color[] = [];
const PAINT_W: number[] = [];

const pickW = (w: number[], r: number) => {
  let total = 0;
  for (const x of w) total += x;
  let x = r * total, i = 0;
  while (i < w.length - 1 && (x -= w[i]) > 0) i++;
  return i;
};

// ---- render types ----------------------------------------------------------------------
interface RenderType {
  lods: THREE.InstancedMesh[];
  paint: THREE.InstancedBufferAttribute[];
  brake: THREE.InstancedBufferAttribute[];
  wheel: THREE.InstancedBufferAttribute[]; // (spin angle, steer angle, sin yaw, cos yaw)
  n: number[]; // instances written this frame per LOD
}

const PART = { body: 0, glass: 1, optics: 2, wheels: 3 } as const;

/** merge one car (an object with <type>_body/_glass/_optics/_wheels mesh children) into one geometry */
function mergeCar(root: THREE.Object3D) {
  const parts: THREE.BufferGeometry[] = [];
  const maps: Partial<Record<keyof typeof PART, THREE.Texture | null>> = {};
  const inv = new THREE.Matrix4().copy(root.matrixWorld).invert();
  const m = new THREE.Matrix4();
  root.traverse((o) => {
    const mesh = o as THREE.Mesh;
    if (!mesh.isMesh) return;
    const key = (Object.keys(PART) as (keyof typeof PART)[]).find((k) => mesh.name.endsWith('_' + k));
    if (!key) return;
    const g = mesh.geometry.clone().applyMatrix4(m.multiplyMatrices(inv, mesh.matrixWorld));
    for (const a of Object.keys(g.attributes)) if (a !== 'position' && a !== 'normal' && a !== 'uv') g.deleteAttribute(a);
    const n = g.attributes.position.count;
    if (!g.attributes.uv) g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(n * 2), 2));
    if (!g.attributes.normal) g.computeVertexNormals();
    g.setAttribute('part', new THREE.BufferAttribute(new Float32Array(n).fill(PART[key]), 1));
    if (!g.index) g.setIndex([...Array(n).keys()]);
    g.clearGroups();
    parts.push(g);
    maps[key] = (mesh.material as THREE.MeshStandardMaterial).map ?? null;
  });
  const geo = parts.length ? mergeGeometries(parts, false) : null;
  for (const p of parts) p.dispose();
  const wheel = geo ? tagWheels(geo) : { r: 0.33, wb: 2.6 };
  return { geo, maps, ...wheel };
}

/**
 * Wheel vertices get `whl` = (axle centre x, y, z, front 0/1) so the vertex shader can spin
 * (and steer) them; everything else gets zeros. The 4 wheels are split by quadrant.
 * Returns the mean wheel radius and the wheelbase.
 */
function tagWheels(geo: THREE.BufferGeometry) {
  const pos = geo.attributes.position, part = geo.attributes.part, n = pos.count;
  const whl = new Float32Array(n * 4);
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
  for (let i = 0; i < n; i++) {
    if (part.getX(i) !== PART.wheels) continue;
    const x = pos.getX(i), z = pos.getZ(i);
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  if (x0 > x1) { geo.setAttribute('whl', new THREE.BufferAttribute(whl, 4)); return { r: 0.33, wb: 2.6 }; }
  const mx = (x0 + x1) / 2, mz = (z0 + z1) / 2;
  const q = (i: number) => (pos.getX(i) > mx ? 1 : 0) + (pos.getZ(i) > mz ? 2 : 0);
  const box = [0, 1, 2, 3].map(() => new THREE.Box3());
  const v = new THREE.Vector3();
  for (let i = 0; i < n; i++) if (part.getX(i) === PART.wheels) box[q(i)].expandByPoint(v.fromBufferAttribute(pos, i));
  const c = box.map((b) => b.isEmpty() ? new THREE.Vector3() : b.getCenter(new THREE.Vector3()));
  for (let i = 0; i < n; i++) {
    if (part.getX(i) !== PART.wheels) continue;
    const k = q(i);
    whl.set([c[k].x, c[k].y, c[k].z, k >= 2 ? 1 : 0], i * 4); // +z is the front
  }
  geo.setAttribute('whl', new THREE.BufferAttribute(whl, 4));
  let r = 0, nb = 0;
  for (const b of box) if (!b.isEmpty()) { r += (b.max.y - b.min.y) / 2; nb++; }
  return { r: nb ? r / nb : 0.33, wb: Math.max(1.5, (c[2].z + c[3].z - c[0].z - c[1].z) / 2) };
}

// ---- NPC state ---------------------------------------------------------------------
class NPC {
  active = false;
  type = 0;
  hl = 2.25; hw = 0.95;
  pr = 1; pg = 1; pb = 1; // paint (linear)
  // lane graph state
  ai = 0; aj = 0;    // node the current segment starts at
  di = 0; dj = 1;    // direction (grid units)
  s = 0;             // distance from node A along the segment
  off = 2; offT = 2; // lateral offset (current / target)
  side = false;      // current road is a side street
  move = 0;          // planned manoeuvre at the next node: -1 left, 0 straight, 1 right
  exitOff = 2;
  turning = false;
  p0x = 0; p0z = 0; qx = 0; qz = 0; p1x = 0; p1z = 0; len = 1; u = 0;
  runAmber = false;
  // dynamics
  v = 0; vmax = V_LIMIT; acc = 1.8; headway = 1.3; react = 0.6; wait = 0;
  stuck = 0; ghost = 0; stun = 0; leaderDot = 1;
  brake = 0;
  spin = 0; steer = 0; // wheel roll angle, front-wheel steer angle
  // pose
  x = 0; z = 0; yaw = 0; fx = 0; fz = 1;
  kx = 0; kz = 0; kvx = 0; kvz = 0; kyaw = 0; kyv = 0; // collision knock (springs back)
}

interface Parked { x: number; z: number; yaw: number; type: number; pr: number; pg: number; pb: number }

const clamp = (v: number, a: number, b: number) => (v < a ? a : v > b ? b : v);
const inGrid = (i: number, j: number) => i >= 0 && i <= N && j >= 0 && j <= N;
const isSide = (ai: number, aj: number, di: number) => SIDE.has(di !== 0 ? aj : ai);

export class Traffic {
  readonly group = new THREE.Group();
  /** optional: set to the render camera to skip cars outside the view */
  camera: THREE.Camera | null = null;
  private types: RenderType[] = [];
  private beams: THREE.InstancedMesh;
  private night = uniform(0);
  private cars: NPC[] = [];
  private parked: Parked[] = [];
  private nMoving = 0;
  private radius = 220;
  private q: Quality | null = null;
  private needsFill = true;
  private rand = rng(7331);
  private frustum = new THREE.Frustum();
  private projView = new THREE.Matrix4();
  private sphere = new THREE.Sphere(new THREE.Vector3(), 3);

  constructor(scene: THREE.Scene, _city: City) {
    if (!PAINTS.length) {
      for (const [hex, w] of PAINT_HEX) { PAINTS.push(new THREE.Color().setHex(hex)); PAINT_W.push(w); }
    }
    // night-time headlight pools on the road ahead (additive, one draw call);
    // radialTexture is white with the falloff in alpha
    const beamMat = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending });
    beamMat.colorNode = vec3(0.42, 0.36, 0.27).mul(texture(radialTexture()).a).mul(this.night);
    beamMat.fog = true;
    this.beams = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), beamMat, MAX_MOVING);
    this.beams.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.beams.frustumCulled = false;
    this.beams.renderOrder = 2;
    this.beams.visible = false;
    this.beams.count = 0;
    this.group.add(this.beams);

    for (let k = 0; k < MAX_MOVING; k++) this.cars.push(new NPC());
    scene.add(this.group);
    this.quality = 'medium';
  }

  // ---- settings -------------------------------------------------------------------
  get quality(): Quality { return this.q ?? 'medium'; }
  set quality(q: Quality) {
    if (q === this.q) return;
    this.q = q;
    const cfg = COUNTS[q];
    this.nMoving = cfg.moving;
    this.radius = cfg.radius;
    for (let k = this.nMoving; k < MAX_MOVING; k++) this.cars[k].active = false;
    this.buildParked(cfg.park);
    this.needsFill = true;
  }

  /** day: 0 night .. 1 full day (DayNight.day) */
  setNight(day: number) {
    const n = clamp((0.5 - day) / 0.4, 0, 1);
    this.night.value = n;
    this.beams.visible = n > 0.02;
  }

  /** Number of NPC cars currently driving. */
  get activeCount() { let n = 0; for (let k = 0; k < this.nMoving; k++) if (this.cars[k].active) n++; return n; }

  /** Load the car models: `await traffic.load(import.meta.env.BASE_URL)`. Cars are invisible until then. */
  async load(base = '/') {
    const dir = base + 'assets/models/';
    const texLoader = new THREE.TextureLoader();
    const [gltf, ...masks] = await Promise.all([
      new GLTFLoader().loadAsync(dir + 'traffic_cars.glb'),
      texLoader.loadAsync(dir + 'traffic_paintmask_0.png'),
      texLoader.loadAsync(dir + 'traffic_paintmask_1.png'),
    ]);
    for (const m of masks) { m.flipY = false; m.colorSpace = THREE.NoColorSpace; m.needsUpdate = true; }
    gltf.scene.updateMatrixWorld(true);
    const types: RenderType[] = [];
    TYPES.forEach((name, t) => {
      const lod0 = gltf.scene.getObjectByName(name), lod1 = gltf.scene.getObjectByName(name + '_lod1');
      if (!lod0) throw new Error(`traffic_cars.glb: missing ${name}`);
      const ex = lod0.userData as { halfLength?: number; halfWidth?: number; paintLum?: number; maskImage?: number; maskChannel?: number };
      const a = mergeCar(lod0), b = lod1 ? mergeCar(lod1) : a;
      DIMS[t] = { hl: ex.halfLength ?? 2.25, hw: ex.halfWidth ?? 0.95, r: a.r, wb: a.wb };
      if (!a.geo || !b.geo) throw new Error(`traffic_cars.glb: ${name} has no meshes`);
      const ch = ex.maskChannel ?? 0;
      const mat = this.carMaterial(a.maps, masks[ex.maskImage ?? 0], new THREE.Vector3(ch === 0 ? 1 : 0, ch === 1 ? 1 : 0, ch === 2 ? 1 : 0), ex.paintLum ?? 0.25);
      const rt: RenderType = { lods: [], paint: [], brake: [], wheel: [], n: [0, 0] };
      for (const geo of [a.geo, b.geo]) {
        const paint = new THREE.InstancedBufferAttribute(new Float32Array(INST_CAP * 3), 3);
        const brake = new THREE.InstancedBufferAttribute(new Float32Array(INST_CAP), 1);
        const wheel = new THREE.InstancedBufferAttribute(new Float32Array(INST_CAP * 4), 4);
        paint.setUsage(THREE.DynamicDrawUsage);
        brake.setUsage(THREE.DynamicDrawUsage);
        wheel.setUsage(THREE.DynamicDrawUsage);
        geo.setAttribute('paint', paint);
        geo.setAttribute('brake', brake);
        geo.setAttribute('wheel', wheel);
        const mesh = new THREE.InstancedMesh(geo, mat, INST_CAP);
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        mesh.frustumCulled = false; // culled per instance on the CPU instead
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.count = 0;
        rt.lods.push(mesh);
        rt.paint.push(paint);
        rt.brake.push(brake);
        rt.wheel.push(wheel);
        this.group.add(mesh);
      }
      types.push(rt);
    });
    this.types = types;
    for (const c of this.cars) { c.hl = DIMS[c.type].hl; c.hw = DIMS[c.type].hw; }
  }

  private carMaterial(maps: Partial<Record<keyof typeof PART, THREE.Texture | null>>, mask: THREE.Texture, sel: THREE.Vector3, refLum: number) {
    const white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    white.needsUpdate = true;
    const mat = new THREE.MeshStandardNodeMaterial();
    const p = attribute('part', 'float');
    const wB = float(1).sub(step(0.5, p)), wG = step(0.5, p).sub(step(1.5, p));
    const wO = step(1.5, p).sub(step(2.5, p)), wW = step(2.5, p);
    const tuv = uv();
    const tb = texture(maps.body ?? white, tuv).rgb;
    const to = texture(maps.optics ?? white, tuv).rgb;
    const tw = texture(maps.wheels ?? white, tuv).rgb;
    const mk = dot(texture(mask, tuv).rgb, vec3(sel.x, sel.y, sel.z));
    const lumW = vec3(0.2126, 0.7152, 0.0722);
    // repaint: instance colour x baked brightness relative to the baked paint colour
    // (near-black baked paints, e.g. the SUV, carry mostly JPEG noise and baked reflections in
    // that ratio, so it is compressed to a soft AO term there)
    const ratio = dot(tb, lumW).div(refLum);
    const shade = refLum < 0.05 ? ratio.clamp(0.02, 1.6).pow(0.35) : ratio.clamp(0, 1.6);
    const body = mix(tb, attribute('paint', 'vec3').mul(shade), mk);
    mat.colorNode = body.mul(wB).add(vec3(0.012, 0.015, 0.018).mul(wG)).add(to.mul(wO)).add(tw.mul(wW));
    mat.roughnessNode = mix(float(0.55), float(0.22), mk).mul(wB).add(wG.mul(0.05)).add(wO.mul(0.15)).add(wW.mul(0.6));
    mat.metalnessNode = mk.mul(0.45).mul(wB).add(wG.mul(0.2)).add(wW.mul(0.35));
    // lights: optics texels in front of the car centre are headlights, behind are tail lights
    const front = step(0, positionGeometry.z);
    const n = this.night, brake = attribute('brake', 'float');
    const head = to.mul(front).mul(n.mul(5));
    const tail = to.mul(vec3(1, 0.25, 0.2)).mul(float(1).sub(front)).mul(n.mul(1.6).add(brake.mul(5)).add(0.02));
    mat.emissiveNode = head.add(tail).mul(wO);

    // wheels: spin about the axle (x) and steer the front pair about their centre (y), in model
    // space; the instance transform has already been applied, so the offset is rotated by the
    // instance yaw (passed alongside) before adding it. Non-wheel vertices get a zero offset.
    const whl = attribute('whl', 'vec4'), wa = attribute('wheel', 'vec4');
    const ca = cos(wa.x), sa = sin(wa.x);
    const st = wa.y.mul(whl.w), cs = cos(st), ss = sin(st);
    const sy = wa.z, cy = wa.w;
    const xf = (v: any) => {
      const a = vec3(v.x, v.y.mul(ca).sub(v.z.mul(sa)), v.y.mul(sa).add(v.z.mul(ca)));
      return vec3(a.x.mul(cs).add(a.z.mul(ss)), a.y, a.z.mul(cs).sub(a.x.mul(ss)));
    };
    const toInst = (v: any) => vec3(v.x.mul(cy).add(v.z.mul(sy)), v.y, v.z.mul(cy).sub(v.x.mul(sy)));
    mat.positionNode = Fn(() => {
      const d = positionGeometry.sub(whl.xyz);
      normalLocal.assign(mix(normalLocal, toInst(xf(normalGeometry)), wW));
      return positionLocal.add(toInst(xf(d).sub(d)).mul(wW));
    })();
    return mat;
  }

  // ---- parked cars --------------------------------------------------------------------
  private buildParked(p: number) {
    const r = rng(99);
    this.parked.length = 0;
    for (const i of SIDE) {
      const L = line(i);
      for (let k = 0; k < N; k++) {
        for (const side of [-1, 1]) {
          for (let a = line(k) + 21; a < line(k + 1) - 21; a += 6.4) {
            // ax 0: road along z (x = L); ax 1: road along x (z = L)
            for (let ax = 0; ax < 2; ax++) {
              if (r() >= p) continue;
              const type = pickW(TYPE_W, r());
              const along = a + (r() - 0.5) * 0.8, o = L + side * (PARK_OFF + (r() - 0.5) * 0.24);
              const yaw = (ax === 0 ? (side > 0 ? Math.PI : 0) : (side > 0 ? Math.PI / 2 : -Math.PI / 2)) + (r() - 0.5) * 0.06;
              const pk: Parked = ax === 0 ? { x: o, z: along, yaw, type, pr: 1, pg: 1, pb: 1 } : { x: along, z: o, yaw, type, pr: 1, pg: 1, pb: 1 };
              this.setPaint(pk, r);
              this.parked.push(pk);
            }
          }
        }
      }
    }
  }

  private setPaint(o: { pr: number; pg: number; pb: number }, r: () => number) {
    const c = PAINTS[pickW(PAINT_W, r())];
    const v = 0.9 + r() * 0.15; // slight variation (dirt, fading)
    o.pr = c.r * v; o.pg = c.g * v; o.pb = c.b * v;
  }

  private writeMatrix(a: Float32Array, i: number, x: number, y: number, z: number, yaw: number, sx = 1, sz = 1) {
    const s = Math.sin(yaw), c = Math.cos(yaw), o = i * 16;
    a[o] = c * sx; a[o + 1] = 0; a[o + 2] = -s * sx; a[o + 3] = 0;
    a[o + 4] = 0; a[o + 5] = 1; a[o + 6] = 0; a[o + 7] = 0;
    a[o + 8] = s * sz; a[o + 9] = 0; a[o + 10] = c * sz; a[o + 11] = 0;
    a[o + 12] = x; a[o + 13] = y; a[o + 14] = z; a[o + 15] = 1;
  }

  /** pack one visible car into its (type, LOD) instance buffers */
  private draw(type: number, x: number, z: number, yaw: number, d2: number, pr: number, pg: number, pb: number, brake: number, spin = 0, steer = 0) {
    const rt = this.types[type];
    const lod = d2 < LOD_NEAR * LOD_NEAR ? 0 : 1;
    const i = rt.n[lod];
    if (i >= INST_CAP) return;
    rt.n[lod] = i + 1;
    this.writeMatrix(rt.lods[lod].instanceMatrix.array as Float32Array, i, x, 0, z, yaw);
    const pa = rt.paint[lod].array as Float32Array;
    pa[i * 3] = pr; pa[i * 3 + 1] = pg; pa[i * 3 + 2] = pb;
    (rt.brake[lod].array as Float32Array)[i] = brake;
    const wa = rt.wheel[lod].array as Float32Array;
    wa[i * 4] = spin; wa[i * 4 + 1] = steer; wa[i * 4 + 2] = Math.sin(yaw); wa[i * 4 + 3] = Math.cos(yaw);
  }

  private visible(x: number, z: number, px: number, pz: number) {
    const dx = x - px, dz = z - pz, d2 = dx * dx + dz * dz;
    if (d2 > DRAW_FAR * DRAW_FAR) return -1;
    if (this.camera) {
      this.sphere.center.set(x, 0.8, z);
      if (!this.frustum.intersectsSphere(this.sphere)) return -1;
    }
    return d2;
  }

  private render(px: number, pz: number) {
    if (!this.types.length) return;
    if (this.camera) {
      this.camera.updateMatrixWorld();
      this.projView.multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse);
      this.frustum.setFromProjectionMatrix(this.projView);
    }
    for (const rt of this.types) rt.n[0] = rt.n[1] = 0;
    const beamArr = this.beams.instanceMatrix.array as Float32Array;
    let nb = 0;
    for (let k = 0; k < this.nMoving; k++) {
      const c = this.cars[k];
      if (!c.active) continue;
      const x = c.x + c.kx, z = c.z + c.kz, yaw = c.yaw + c.kyaw;
      const d2 = this.visible(x, z, px, pz);
      if (d2 < 0) continue;
      this.draw(c.type, x, z, yaw, d2, c.pr, c.pg, c.pb, c.brake, c.spin, c.steer);
      this.writeMatrix(beamArr, nb++, x + c.fx * (c.hl + 5), 0.05, z + c.fz * (c.hl + 5), yaw, 3.6, 10);
    }
    for (const pk of this.parked) {
      const d2 = this.visible(pk.x, pk.z, px, pz);
      if (d2 >= 0) this.draw(pk.type, pk.x, pk.z, pk.yaw, d2, pk.pr, pk.pg, pk.pb, 0);
    }
    for (const rt of this.types) {
      for (let l = 0; l < 2; l++) {
        const n = rt.n[l], mesh = rt.lods[l];
        mesh.count = n;
        if (!n) continue;
        const im = mesh.instanceMatrix;
        im.clearUpdateRanges(); im.addUpdateRange(0, n * 16); im.needsUpdate = true;
        rt.paint[l].clearUpdateRanges(); rt.paint[l].addUpdateRange(0, n * 3); rt.paint[l].needsUpdate = true;
        rt.brake[l].clearUpdateRanges(); rt.brake[l].addUpdateRange(0, n); rt.brake[l].needsUpdate = true;
        rt.wheel[l].clearUpdateRanges(); rt.wheel[l].addUpdateRange(0, n * 4); rt.wheel[l].needsUpdate = true;
      }
    }
    this.beams.count = nb;
    if (nb) {
      const im = this.beams.instanceMatrix;
      im.clearUpdateRanges(); im.addUpdateRange(0, nb * 16); im.needsUpdate = true;
    }
  }

  // ---- lane graph ------------------------------------------------------------------------
  /** decide what to do at the node this segment ends in */
  private plan(c: NPC) {
    const bi = c.ai + c.di, bj = c.aj + c.dj;
    const ok = (m: number) => {
      const ndi = m === 0 ? c.di : m === 1 ? -c.dj : c.dj;
      const ndj = m === 0 ? c.dj : m === 1 ? c.di : -c.di;
      return inGrid(bi + ndi, bj + ndj);
    };
    const lane1 = c.offT > 3.5;
    let opts = 0; // bitmask of allowed moves: 1 left, 2 straight, 4 right
    if (ok(-1) && !lane1) opts |= 1;
    if (ok(0)) opts |= 2;
    if (ok(1) && (lane1 || c.side)) opts |= 4;
    if (!opts) opts = (ok(-1) ? 1 : 0) | (ok(0) ? 2 : 0) | (ok(1) ? 4 : 0);
    let m = 0;
    for (;;) {
      const x = this.rand();
      m = x < 0.25 ? -1 : x < 0.75 ? 0 : 1;
      if (opts & (m === -1 ? 1 : m === 0 ? 2 : 4)) break;
    }
    c.move = m;
    if (m === 0) { c.exitOff = c.offT; return; }
    const ndi = m === 1 ? -c.dj : c.dj;
    const side = isSide(bi, bj, ndi);
    const prefer = m === 1 ? 1 : 0;
    c.exitOff = side ? LANE_OFF[0] : LANE_OFF[this.rand() < 0.8 ? prefer : 1 - prefer];
  }

  private startTurn(c: NPC) {
    const Cx = line(c.ai + c.di), Cz = line(c.aj + c.dj);
    const dx = c.di, dz = c.dj, rx = -dz, rz = dx;
    const o = c.off, o2 = c.exitOff;
    const ndx = c.move === 1 ? rx : -rx, ndz = c.move === 1 ? rz : -rz;
    const nrx = -ndz, nrz = ndx;
    c.p0x = Cx - dx * E + rx * o; c.p0z = Cz - dz * E + rz * o;
    c.p1x = Cx + ndx * E + nrx * o2; c.p1z = Cz + ndz * E + nrz * o2;
    const t = c.move === 1 ? -o2 : o2;
    c.qx = Cx + rx * o + dx * t; c.qz = Cz + rz * o + dz * t;
    const chord = Math.hypot(c.p1x - c.p0x, c.p1z - c.p0z);
    const net = Math.hypot(c.qx - c.p0x, c.qz - c.p0z) + Math.hypot(c.p1x - c.qx, c.p1z - c.qz);
    c.len = (2 * chord + net) / 3;
    c.turning = true;
  }

  private endTurn(c: NPC, extra: number) {
    const ndi = c.move === 1 ? -c.dj : c.dj, ndj = c.move === 1 ? c.di : -c.di;
    c.ai += c.di; c.aj += c.dj;
    c.di = ndi; c.dj = ndj;
    c.s = E + extra;
    c.off = c.offT = c.exitOff;
    c.side = isSide(c.ai, c.aj, c.di);
    c.turning = false;
    c.runAmber = false;
    this.plan(c);
  }

  private pose(c: NPC, slope: number) {
    if (c.turning) {
      const t = clamp(c.u / c.len, 0, 1), it = 1 - t;
      c.x = it * it * c.p0x + 2 * it * t * c.qx + t * t * c.p1x;
      c.z = it * it * c.p0z + 2 * it * t * c.qz + t * t * c.p1z;
      const tx = it * (c.qx - c.p0x) + t * (c.p1x - c.qx), tz = it * (c.qz - c.p0z) + t * (c.p1z - c.qz);
      c.yaw = Math.atan2(tx, tz);
    } else {
      const rx = -c.dj, rz = c.di;
      c.x = line(c.ai) + c.di * c.s + rx * c.off;
      c.z = line(c.aj) + c.dj * c.s + rz * c.off;
      c.yaw = Math.atan2(c.di + rx * slope, c.dj + rz * slope);
    }
    c.fx = Math.sin(c.yaw); c.fz = Math.cos(c.yaw);
  }

  // ---- spawning --------------------------------------------------------------------------
  private spawn(c: NPC, px: number, pz: number, pfx: number, pfz: number, relaxed: boolean) {
    const R = this.radius, span = Math.ceil(R / PITCH) + 1;
    const gi = Math.round((px - line(0)) / PITCH), gj = Math.round((pz - line(0)) / PITCH);
    for (let attempt = 0; attempt < 14; attempt++) {
      const ai = clamp(gi + Math.round((this.rand() * 2 - 1) * span), 0, N);
      const aj = clamp(gj + Math.round((this.rand() * 2 - 1) * span), 0, N);
      const d = (this.rand() * 4) | 0;
      const di = d === 0 ? 1 : d === 1 ? -1 : 0, dj = d === 2 ? 1 : d === 3 ? -1 : 0;
      if (!inGrid(ai + di, aj + dj)) continue;
      const side = isSide(ai, aj, di);
      const off = side ? LANE_OFF[0] : LANE_OFF[this.rand() < 0.5 ? 0 : 1];
      const s = E + 4 + this.rand() * (PITCH - E - STOP - 14);
      const x = line(ai) + di * s - dj * off, z = line(aj) + dj * s + di * off;
      const rx = x - px, rz = z - pz, dist = Math.hypot(rx, rz);
      if (dist > R) continue;
      if (relaxed) { if (dist < 22) continue; }
      else {
        // out of sight: behind the player, or far away
        const ahead = rx * pfx + rz * pfz > -0.2 * dist;
        if (dist < (ahead ? R * 0.7 : 45)) continue;
      }
      let free = true;
      for (let k = 0; k < this.nMoving; k++) {
        const o = this.cars[k];
        if (o === c || !o.active) continue;
        if (Math.abs(o.x - x) + Math.abs(o.z - z) < 16) { free = false; break; }
      }
      if (!free) continue;

      c.ai = ai; c.aj = aj; c.di = di; c.dj = dj; c.s = s;
      c.off = c.offT = off; c.side = side;
      c.turning = false; c.runAmber = false;
      c.vmax = V_LIMIT * (0.82 + this.rand() * 0.32);
      c.acc = 1.4 + this.rand() * 1.0;
      c.headway = 1.0 + this.rand() * 0.7;
      c.react = 0.3 + this.rand() * 0.9;
      c.v = c.vmax * (side ? 0.5 : 0.7);
      c.wait = c.stuck = c.ghost = c.stun = 0;
      c.kx = c.kz = c.kvx = c.kvz = c.kyaw = c.kyv = 0;
      c.active = true;
      c.spin = c.steer = 0;
      c.type = pickW(TYPE_W, this.rand());
      c.hl = DIMS[c.type].hl; c.hw = DIMS[c.type].hw;
      this.plan(c);
      this.pose(c, 0);
      this.setPaint(c, this.rand);
      return true;
    }
    return false;
  }

  // ---- simulation ------------------------------------------------------------------------
  private oncoming(c: NPC) {
    const bi = c.ai + c.di, bj = c.aj + c.dj;
    for (let k = 0; k < this.nMoving; k++) {
      const o = this.cars[k];
      if (!o.active || o === c || o.turning || o.move === -1) continue;
      if (o.di !== -c.di || o.dj !== -c.dj || o.ai + o.di !== bi || o.aj + o.dj !== bj) continue;
      const rem = PITCH - o.s;
      if (rem < 45 && rem > -2 && (o.v > 1 || rem < STOP + 4) && rem / Math.max(o.v, 1) < 4.5) return true;
    }
    return false;
  }

  private accel(c: NPC, light: number, player: Car, pfx: number, pfz: number) {
    let v0 = c.vmax * (c.side ? 0.7 : 1);
    if (c.turning) v0 = Math.min(v0, c.move === 1 ? 5 : 7);
    else if (c.move !== 0) {
      const vt = c.move === 1 ? 5 : 7, d = Math.max(0, PITCH - E - c.s);
      v0 = Math.min(v0, Math.sqrt(vt * vt + 2 * 2 * d));
    }
    let gap = Infinity, lv = 0, byCar = false;
    c.leaderDot = 1;

    // signals (and left-turn yield)
    if (!c.turning && !c.runAmber) {
      const d = PITCH - STOP - (c.s + c.hl);
      if (d > -0.5) {
        const v2 = c.v * c.v;
        let stop = false;
        if (light === 0) stop = v2 / (2 * 8) < d + 1;               // red: stop unless physically impossible
        else if (light === 1) {
          stop = v2 / (2 * 3.5) < d + 0.5;                            // amber: stop if comfortable
          if (!stop) c.runAmber = true;
        }
        if (!stop && c.move === -1 && light === 2 && d < 25 && this.oncoming(c)) stop = true;
        if (stop) { gap = d + IDM_S0 - 0.6; lv = 0; }
      }
    }

    // other NPCs in our path
    if (c.ghost <= 0) {
      const widen = c.turning ? 0.9 : 0.45;
      for (let k = 0; k < this.nMoving; k++) {
        const o = this.cars[k];
        if (o === c || !o.active) continue;
        const rx = o.x - c.x, rz = o.z - c.z;
        if (rx > LOOK || rx < -LOOK || rz > LOOK || rz < -LOOK) continue;
        const f = rx * c.fx + rz * c.fz;
        if (f <= 0 || f > LOOK) continue;
        const l = rz * c.fx - rx * c.fz;
        if (Math.abs(l) > c.hw + o.hw + widen) continue;
        const g = f - c.hl - o.hl;
        if (g < gap) {
          gap = g;
          c.leaderDot = o.fx * c.fx + o.fz * c.fz;
          lv = o.v * c.leaderDot;
          byCar = true;
        }
      }
    }

    // the player
    {
      const rx = player.pos.x - c.x, rz = player.pos.z - c.z;
      const f = rx * c.fx + rz * c.fz;
      if (f > 0 && f < LOOK) {
        const l = rz * c.fx - rx * c.fz;
        if (Math.abs(l) < c.hw + 1.3) {
          const g = f - c.hl - 2.3 * (0.4 + 0.6 * Math.abs(pfx * c.fx + pfz * c.fz));
          if (g < gap) { gap = g; lv = player.vx * c.fx + player.vz * c.fz; byCar = false; }
        }
      }
    }

    // IDM
    const v = c.v, A = c.acc;
    let a = A * (1 - Math.pow(v / v0, 4));
    if (gap < Infinity) {
      const sStar = IDM_S0 + Math.max(0, v * c.headway + (v * (v - lv)) / (2 * Math.sqrt(A * IDM_B)));
      const g = Math.max(gap, 0.1);
      a -= A * (sStar / g) * (sStar / g);
    }
    a = clamp(a, -9, A);
    if (c.stun > 0) a = Math.min(a, -5);

    // reaction delay when pulling away
    if (v < 0.2) {
      if (a > 0) { c.wait += this.dt; if (c.wait < c.react) a = 0; }
      else c.wait = 0;
      // deadlock breaker: stuck behind a car that is not in our queue (crossing / head-on)
      if (byCar && a <= 0) {
        c.stuck += this.dt;
        if (c.stuck > 4 && c.leaderDot < 0.7) { c.ghost = 2.5; c.stuck = 0; }
      } else c.stuck = 0;
    } else { c.wait = 0; c.stuck = 0; }
    return a;
  }

  private dt = 0;

  update(dt: number, t: number, player: Car) {
    if (dt <= 0) return;
    this.dt = dt;
    const px = player.pos.x, pz = player.pos.z;
    const pfx = Math.sin(player.yaw), pfz = Math.cos(player.yaw);

    if (this.needsFill) {
      this.needsFill = false;
      for (let k = 0; k < this.nMoving; k++) {
        const c = this.cars[k];
        c.active = false;
      }
      for (let k = 0; k < this.nMoving; k++) this.spawn(this.cars[k], px, pz, pfx, pfz, true);
    }

    const L0 = signalLight(0, t), L1 = signalLight(1, t);

    // 1) accelerations from the current state of everyone
    for (let k = 0; k < this.nMoving; k++) {
      const c = this.cars[k];
      if (!c.active) continue;
      const light = c.di !== 0 ? L1 : L0;
      const a = this.accel(c, light, player, pfx, pfz);
      c.brake = a < -1.2 || c.v < 0.3 ? 1 : 0;
      c.v = Math.max(0, c.v + a * dt);
    }

    // 2) advance along the lane graph
    let budget = 3;
    for (let k = 0; k < this.nMoving; k++) {
      const c = this.cars[k];
      if (c.ghost > 0) c.ghost -= dt;
      if (c.stun > 0) c.stun -= dt;
      if (!c.active) {
        if (budget > 0) { budget--; this.spawn(c, px, pz, pfx, pfz, false); }
        continue;
      }
      const ds = c.v * dt;
      let slope = 0;
      if (c.turning) {
        c.u += ds;
        if (c.u >= c.len) this.endTurn(c, c.u - c.len);
      } else {
        c.s += ds;
        if (c.off !== c.offT) {
          const step = 0.11 * ds, dOff = c.offT - c.off;
          slope = Math.sign(dOff) * 0.11;
          c.off = Math.abs(dOff) <= step ? c.offT : c.off + Math.sign(dOff) * step;
        }
        if (c.move !== 0 && c.s >= PITCH - E) {
          c.off = c.offT;
          this.startTurn(c);
          c.u = c.s - (PITCH - E);
        } else if (c.move === 0 && c.s >= PITCH) {
          c.s -= PITCH;
          c.ai += c.di; c.aj += c.dj;
          c.runAmber = false;
          this.plan(c);
        }
      }
      // knock spring (visual + collision offset after the player hits us)
      if (c.kx !== 0 || c.kz !== 0 || c.kvx !== 0 || c.kvz !== 0 || c.kyaw !== 0 || c.kyv !== 0) {
        c.kvx += (-40 * c.kx - 9 * c.kvx) * dt; c.kvz += (-40 * c.kz - 9 * c.kvz) * dt;
        c.kx = clamp(c.kx + c.kvx * dt, -1.2, 1.2); c.kz = clamp(c.kz + c.kvz * dt, -1.2, 1.2);
        c.kyv += (-40 * c.kyaw - 8 * c.kyv) * dt;
        c.kyaw = clamp(c.kyaw + c.kyv * dt, -0.5, 0.5);
        if (Math.abs(c.kx) + Math.abs(c.kz) + Math.abs(c.kvx) + Math.abs(c.kvz) + Math.abs(c.kyaw) + Math.abs(c.kyv) < 1e-3) {
          c.kx = c.kz = c.kvx = c.kvz = c.kyaw = c.kyv = 0;
        }
      }
      if (ds > 0) {
        const yaw0 = c.yaw;
        this.pose(c, slope);
        // wheels: roll with distance, front wheels steer to the path curvature (bicycle model)
        const D = DIMS[c.type];
        c.spin = (c.spin + ds / D.r) % (Math.PI * 2);
        let dy = c.yaw - yaw0;
        if (dy > Math.PI) dy -= Math.PI * 2; else if (dy < -Math.PI) dy += Math.PI * 2;
        const target = ds > 1e-4 ? clamp(Math.atan(D.wb * dy / ds), -0.6, 0.6) : c.steer;
        c.steer += (target - c.steer) * (1 - Math.exp(-dt * 8));
      }

      // recycle cars that drifted out of range (or got hopelessly stuck) to spots near the player
      const dx = c.x - px, dz = c.z - pz, d2 = dx * dx + dz * dz, far = this.radius + 40;
      if (budget > 0 && (d2 > far * far || (c.stuck > 30 && d2 > 80 * 80))) {
        budget--;
        if (!this.spawn(c, px, pz, pfx, pfz, false) && d2 > far * far) c.active = false;
      }
    }

    // 3) pack visible cars into the instance buffers
    this.render(px, pz);
  }

  // ---- player collisions ----------------------------------------------------------------
  /**
   * Push the player car out of NPC and parked cars (3 circles vs oriented boxes, like car.ts).
   * Returns the impact speed (m/s) of the hardest contact this call and raises `car.impact`.
   */
  collide(p: Car): number {
    const fx = Math.sin(p.yaw), fz = Math.cos(p.yaw);
    let impact = 0;
    for (let k = 0; k < this.nMoving; k++) {
      const c = this.cars[k];
      if (!c.active) continue;
      const i = this.hit(p, fx, fz, c.x + c.kx, c.z + c.kz, c.yaw + c.kyaw, c.hl, c.hw, c.v * c.fx, c.v * c.fz, c);
      if (i > impact) impact = i;
    }
    for (const pk of this.parked) {
      const s = DIMS[pk.type];
      const i = this.hit(p, fx, fz, pk.x, pk.z, pk.yaw, s.hl, s.hw, 0, 0, null);
      if (i > impact) impact = i;
    }
    if (impact > p.impact) p.impact = impact;
    return impact;
  }

  private hit(p: Car, fx: number, fz: number, x: number, z: number, yaw: number, hl: number, hw: number,
    nvx: number, nvz: number, c: NPC | null) {
    const ex = p.pos.x - x, ez = p.pos.z - z;
    if (ex > 7 || ex < -7 || ez > 7 || ez < -7) return 0;
    const sf = Math.sin(yaw), cf = Math.cos(yaw); // forward (sf, cf), side (cf, -sf)
    const R = 1.05;
    let imp = 0;
    for (let o = -1; o <= 1; o++) {
      const rx = p.pos.x + fx * o * 1.3 - x, rz = p.pos.z + fz * o * 1.3 - z;
      const lf = rx * sf + rz * cf, ls = rx * cf - rz * sf;
      const qf = clamp(lf, -hl, hl), qs = clamp(ls, -hw, hw);
      let nf = lf - qf, ns = ls - qs, pen: number;
      const d = Math.hypot(nf, ns);
      if (d < 1e-5) {
        const ef = hl - Math.abs(lf), es = hw - Math.abs(ls);
        if (ef < es) { nf = lf < 0 ? -1 : 1; ns = 0; pen = ef + R; }
        else { ns = ls < 0 ? -1 : 1; nf = 0; pen = es + R; }
      } else {
        if (d >= R) continue;
        nf /= d; ns /= d;
        pen = R - d;
      }
      const nx = sf * nf + cf * ns, nz = cf * nf - sf * ns;
      p.pos.x += nx * pen;
      p.pos.z += nz * pen;
      const vn = (p.vx - nvx) * nx + (p.vz - nvz) * nz;
      if (vn < 0) {
        p.vx -= nx * vn * 1.3;
        p.vz -= nz * vn * 1.3;
        if (-vn > imp) imp = -vn;
        if (-vn > 3) p.yawRate *= 0.7;
        if (c) {
          c.kvx += nx * vn * 0.35;
          c.kvz += nz * vn * 0.35;
          c.kyv += -vn * 0.05 * (qf / hl) * (ns > 0 ? 1 : ns < 0 ? -1 : 0);
          c.v *= 0.5;
          c.stun = Math.max(c.stun, 1.5);
        }
      }
    }
    return imp;
  }
}
