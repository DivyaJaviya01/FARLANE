import * as THREE from 'three/webgpu';
import { texture, smoothstep, max, mix, uniform } from 'three/tsl';
import type { Input } from './input';
import type { City } from './city';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { radialTexture } from './textures';

export const PAINTS = [
  { name: 'Glacier White', color: 0xe6e9ec },
  { name: 'Racing Red', color: 0x8e0d13 },
  { name: 'Arctic Silver', color: 0xaeb3b8 },
  { name: 'Graphite', color: 0x2a2d31 },
  { name: 'Midnight Blue', color: 0x121d38 },
  { name: 'British Green', color: 0x0f2a1d },
  { name: 'Obsidian', color: 0x060708 },
]

// ---- tuning -----------------------------------------------------------------
const MAX_SPEED = 74;          // m/s  (~266 km/h)
const ENGINE = 11.5;           // m/s² at standstill
const BRAKE = 30;
const REVERSE_MAX = 14;
const WHEELBASE = 2.65;
const GRIP = 14;               // lateral grip (1/s)
const DRIFT_GRIP = 1.5;
const GEAR_TOP = [0, 14, 25, 37, 49, 61, 76];
const WHEEL_R = 0.378;          // from coupe.glb (prep_coupe.py prints these)
const TRACK = 0.861;           // wheel centre, lateral
const AXLE = 1.471;            // wheel centre, fore/aft

const smooth = (cur: number, target: number, k: number, dt: number) =>
  cur + (target - cur) * (1 - Math.exp(-k * dt));

export class Car {
  root = new THREE.Group();
  private body = new THREE.Group();
  private wheels: { steer: THREE.Group; spin: THREE.Group; front: boolean; left: boolean }[] = [];
  private placeholder = new THREE.Group();
  private paintColor = uniform(new THREE.Color(PAINTS[0].color));
  private headMat = new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.1, emissive: 0xfff4e6, emissiveIntensity: 0.3 });
  private paintMat: THREE.MeshPhysicalNodeMaterial;
  private tailMat: THREE.MeshStandardNodeMaterial;
  private glow: THREE.Mesh;
  private spot: THREE.SpotLight;
  paintIndex = 0;

  // state
  pos = new THREE.Vector3();
  yaw = 0;
  vx = 0;
  vz = 0;
  yawRate = 0;
  steer = 0;
  drift = 0;
  vLong = 0;
  vLat = 0;
  gear = 1;
  rpm = 0.1; // 0..1
  throttle = 0;
  braking = false;
  impact = 0;        // impact strength this frame (m/s)
  private pitch = 0;
  private roll = 0;
  private spin = 0;
  private lastVLong = 0;
  private y = 0;

  get speed() {
    return Math.hypot(this.vx, this.vz);
  }
  get slip() {
    return Math.atan2(Math.abs(this.vLat), Math.max(1, Math.abs(this.vLong)));
  }

  constructor() {
    this.paintMat = new THREE.MeshPhysicalNodeMaterial({
      color: PAINTS[this.paintIndex].color, metalness: 0.5, roughness: 0.3,
      clearcoat: 1, clearcoatRoughness: 0.04,
    });
    this.tailMat = new THREE.MeshStandardNodeMaterial({ color: 0x1a0000, roughness: 0.25, emissive: 0xff1010, emissiveIntensity: 1.6 });
    const trim = new THREE.MeshStandardNodeMaterial({ color: 0x0a0b0d, roughness: 0.5, metalness: 0.3 });
    const glass = new THREE.MeshPhysicalNodeMaterial({ color: 0x05070b, metalness: 0.9, roughness: 0.05, clearcoat: 1 });
    const head = new THREE.MeshBasicNodeMaterial({ color: new THREE.Color(3, 3.3, 3.8) });

    // placeholder body, shown until the Blender model has loaded
    const box = (w: number, h: number, d: number, m: THREE.Material, x: number, y: number, z: number) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m);
      mesh.position.set(x, y, z);
      this.placeholder.add(mesh);
    };
    box(1.9, 0.6, 4.5, this.paintMat, 0, 0.6, 0);
    box(1.4, 0.4, 2.0, glass, 0, 1.1, -0.3);
    box(1.7, 0.05, 0.05, head, 0, 0.7, 2.26);
    box(1.8, 0.07, 0.05, this.tailMat, 0, 0.86, -2.26);
    void trim;
    this.body.add(this.placeholder);

    const tireGeo = new THREE.CylinderGeometry(WHEEL_R, WHEEL_R, 0.26, 24).rotateZ(Math.PI / 2);
    const tire = new THREE.MeshStandardNodeMaterial({ color: 0x0b0b0c, roughness: 0.85 });
    for (const [x, z, front] of [[TRACK, AXLE, true], [-TRACK, AXLE, true], [TRACK, -AXLE, false], [-TRACK, -AXLE, false]] as const) {
      const steer = new THREE.Group();
      steer.position.set(x, WHEEL_R, z);
      const spin = new THREE.Group();
      spin.add(new THREE.Mesh(tireGeo, tire));
      steer.add(spin);
      this.root.add(steer);
      this.wheels.push({ steer, spin, front, left: x > 0 });
    }

    // underglow
    this.glow = new THREE.Mesh(
      new THREE.PlaneGeometry(3.2, 6).rotateX(-Math.PI / 2),
      new THREE.MeshBasicNodeMaterial({
        map: radialTexture(), color: new THREE.Color(0.1, 0.6, 0.8),
        transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      }),
    );
    this.glow.position.y = 0.04;
    this.glow.visible = false; // realistic look: no underglow by default (toggle still works)
    this.root.add(this.glow);

    // headlight beam
    const spot = (this.spot = new THREE.SpotLight(0xdfe9ff, 260, 110, 0.5, 0.55, 1.4));
    spot.position.set(0, 0.62, 2.2);
    spot.target.position.set(0, 0, 24);
    this.body.add(spot, spot.target);

    this.root.add(this.body);
    this.root.traverse((o) => { if ((o as THREE.Mesh).isMesh && o !== this.glow) o.castShadow = o.receiveShadow = true; });
  }

  /**
   * Swap in the realistic car (public/assets/models/coupe.glb, prepared by
   * tools/blender/prep_coupe.py). The original textured materials are kept; paint,
   * glass and lights are replaced by tuned node materials matched by name.
   */
  async loadModel(url: string) {
    const gltf = await new GLTFLoader().loadAsync(url);
    const glass = (opacity: number) => new THREE.MeshPhysicalNodeMaterial({
      color: 0x050607, metalness: 0, roughness: 0.02, clearcoat: 1, clearcoatRoughness: 0.02,
      transparent: true, opacity,
    });
    const tinted = glass(0.9), clear = glass(0.45), lens = glass(0.25);
    let paint: THREE.Material | null = null;
    const swap = (m: THREE.Material): THREE.Material => {
      const n = m.name;
      if (n === 'car-body') return (paint ??= this.makePaint(m as THREE.MeshStandardMaterial));
      if (/^Glass_-_Red/.test(n)) return this.tailMat;
      if (n === 'Glass_-_Clear_-_Bumps') return this.headMat;
      if (n === 'Glass_ext-tinted') return tinted;
      if (n === 'Glass_ext') return clear;
      if (/^Glass_-_Clear/.test(n)) return lens;
      const s = m as THREE.MeshStandardMaterial;
      if (n === 'mirror') { s.metalness = 1; s.roughness = 0.04; s.color.setScalar(0.9); }
      return m;
    };
    const fix = (o: THREE.Object3D) => o.traverse((c) => {
      const m = c as THREE.Mesh;
      if (!m.isMesh) return;
      m.material = Array.isArray(m.material) ? m.material.map(swap) : swap(m.material);
      m.castShadow = m.receiveShadow = true;
    });
    const body = gltf.scene.getObjectByName('Body');
    const wheel = gltf.scene.getObjectByName('Wheel');
    const caliper = gltf.scene.getObjectByName('Caliper');
    if (!body || !wheel || !caliper) throw new Error('car model is missing Body/Wheel/Caliper');
    for (const o of [body, wheel, caliper]) { fix(o); o.position.set(0, 0, 0); o.rotation.set(0, 0, 0); }

    this.body.remove(this.placeholder);
    this.body.add(body);
    for (const w of this.wheels) {
      w.spin.clear();
      const wm = wheel.clone();
      const cm = caliper.clone();
      // the model's outer face points +x (car's left); turn it round for the right side
      if (!w.left) { wm.rotation.y = Math.PI; cm.rotation.y = Math.PI; }
      w.spin.add(wm);
      w.steer.add(cm);
    }
  }

  /**
   * Body paint: the model's texture atlas has red paint regions next to black trim,
   * grille and badges. Red-dominant texels are masked and recoloured with the chosen
   * paint; everything else keeps the original texture. Clearcoat on top.
   */
  private makePaint(src: THREE.MeshStandardMaterial) {
    const m = new THREE.MeshPhysicalNodeMaterial({
      // the atlas normal map is JPEG-compressed and speckles under clearcoat: keep it faint
      normalMap: src.normalMap, normalScale: new THREE.Vector2(0.15, 0.15),
      metalness: 0.35, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.03,
    });
    if (src.map) {
      const t = texture(src.map).rgb;
      const mask = smoothstep(0.06, 0.16, t.r.sub(max(t.g, t.b)));
      m.colorNode = mix(t, this.paintColor, mask);
    } else {
      m.colorNode = this.paintColor;
    }
    return m;
  }

  setPaint(i: number) {
    this.paintIndex = (i + PAINTS.length) % PAINTS.length;
    this.paintMat.color.setHex(PAINTS[this.paintIndex].color);
    this.paintColor.value.setHex(PAINTS[this.paintIndex].color);
    return PAINTS[this.paintIndex].name;
  }

  /** Headlights and underglow fade in as daylight goes. */
  setNight(day: number) {
    this.spot.intensity = 140 * (1 - day);
    this.headMat.emissiveIntensity = 0.3 + 3.2 * (1 - day);
    // keep the light in the scene: toggling .visible changes the light set and recompiles every lit shader
    if (day >= 0.95) this.spot.intensity = 0;
    (this.glow.material as THREE.MeshBasicNodeMaterial).opacity = 1 - day * 0.85;
  }

  toggleGlow() {
    this.glow.visible = !this.glow.visible;
  }

  place(x: number, z: number, yaw: number) {
    this.pos.set(x, 0, z);
    this.yaw = yaw;
    this.vx = this.vz = this.yawRate = this.steer = this.drift = 0;
  }

  update(dt: number, inp: Input, city: City) {
    const fx = Math.sin(this.yaw), fz = Math.cos(this.yaw);
    const rx = -Math.cos(this.yaw), rz = Math.sin(this.yaw);
    let vLong = this.vx * fx + this.vz * fz;
    let vLat = this.vx * rx + this.vz * rz;
    const speed = Math.abs(vLong);

    // --- drive / brake ---
    this.throttle = inp.throttle;
    this.braking = false;
    if (inp.throttle > 0) {
      if (vLong < -0.5) { vLong += BRAKE * inp.throttle * dt; this.braking = true; }
      else vLong += ENGINE * inp.throttle * Math.pow(Math.max(0, 1 - vLong / MAX_SPEED), 0.7) * dt;
    }
    if (inp.brake > 0) {
      if (vLong > 0.5) { vLong -= BRAKE * inp.brake * dt; this.braking = true; }
      else if (vLong > -REVERSE_MAX) vLong -= 7 * inp.brake * dt;
    }
    // rolling resistance + aero drag + engine braking
    const drag = 0.5 + 0.00095 * vLong * vLong + (inp.throttle === 0 ? 1.2 : 0);
    vLong -= Math.sign(vLong) * Math.min(Math.abs(vLong), drag * dt);

    // --- drift state ---
    if (inp.handbrake && speed > 8) {
      if (this.drift < 0.05 && inp.steer !== 0) this.yawRate += -inp.steer * 0.45; // flick
      this.drift = smooth(this.drift, 1, 8, dt);
      vLong *= Math.exp(-0.25 * dt);
    } else {
      const keep = this.slip > 0.22 && inp.throttle > 0.3 && speed > 8 ? 0.65 : 0;
      this.drift = smooth(this.drift, keep, keep > 0 ? 2 : 3.5, dt);
    }
    if (this.drift > 0.3 && inp.throttle > 0) vLong += 2.5 * this.drift * dt; // power through the slide

    // --- steering ---
    const sf = THREE.MathUtils.smoothstep(speed, 0, 55);
    const maxSteer = THREE.MathUtils.lerp(0.58, 0.13, sf) + this.drift * 0.2;
    const target = inp.steer * maxSteer;
    this.steer = smooth(this.steer, target, inp.steer === 0 ? 10 : 6, dt);

    let yawTarget = (-vLong * Math.tan(this.steer)) / WHEELBASE;
    yawTarget *= 1 + this.drift * 0.3;
    // while sliding, the front tyres pull the nose back toward the direction
    // of travel; this keeps drifts at a controllable angle instead of spinning
    if (speed > 3) {
      const beta = Math.atan2(-vLat, Math.abs(vLong)); // signed slip, + = nose needs to turn left
      const over = Math.max(0, Math.abs(beta) - 0.35);
      yawTarget += Math.sign(beta) * (Math.abs(beta) * 1.6 + over * 5) * this.drift;
    }
    this.yawRate = smooth(this.yawRate, yawTarget, THREE.MathUtils.lerp(10, 4, this.drift), dt);
    this.yawRate = THREE.MathUtils.clamp(this.yawRate, -2.4, 2.4);

    // --- lateral grip ---
    const grip = THREE.MathUtils.lerp(GRIP, DRIFT_GRIP, this.drift);
    const before = Math.abs(vLat);
    vLat *= Math.exp(-grip * dt);
    const lost = before - Math.abs(vLat);
    // in a drift most of the sideways momentum carries the car forward;
    // in normal grip a little of it is scrubbed off as tyre friction
    vLong += Math.sign(vLong) * lost * (this.drift * 0.45 - (1 - this.drift) * 0.08);

    // velocity stays in the old frame; the body rotates under it -> slip
    this.vx = fx * vLong + rx * vLat;
    this.vz = fz * vLong + rz * vLat;
    this.yaw += this.yawRate * dt;
    this.pos.x += this.vx * dt;
    this.pos.z += this.vz * dt;
    this.vLong = vLong;
    this.vLat = vLat;

    this.collide(city);

    // --- gearbox (cosmetic) ---
    const v = Math.abs(vLong);
    let g = 1;
    while (g < GEAR_TOP.length - 1 && v > GEAR_TOP[g]) g++;
    this.gear = vLong < -0.5 ? 0 : g;
    const lo = GEAR_TOP[g - 1] * 0.75, hi = GEAR_TOP[g];
    const rpmTarget = Math.min(1, 0.12 + Math.max(0, (v - lo) / (hi - lo)) * 0.88 + this.drift * 0.15 * inp.throttle);
    this.rpm = smooth(this.rpm, inp.throttle > 0 && v < 1 ? 0.35 : rpmTarget, 12, dt);

    // --- visuals ---
    const accel = (vLong - this.lastVLong) / Math.max(dt, 1e-4);
    this.lastVLong = vLong;
    this.pitch = smooth(this.pitch, THREE.MathUtils.clamp(-accel * 0.0035, -0.05, 0.06), 6, dt);
    this.roll = smooth(this.roll, THREE.MathUtils.clamp(vLong * this.yawRate * 0.006, -0.07, 0.07), 6, dt);
    this.spin += (vLong / WHEEL_R) * dt * (inp.handbrake ? 0.3 : 1);
    this.y = smooth(this.y, city.groundHeight(this.pos.x, this.pos.z), 18, dt);
  }

  private collide(city: City) {
    const fx = Math.sin(this.yaw), fz = Math.cos(this.yaw);
    const R = 1.05;
    for (const o of [1.3, -1.3, 0]) {
      const cx = this.pos.x + fx * o, cz = this.pos.z + fz * o;
      for (const b of city.boxes) {
        if (cx < b.x0 - R || cx > b.x1 + R || cz < b.z0 - R || cz > b.z1 + R) continue;
        const px = Math.max(b.x0, Math.min(cx, b.x1));
        const pz = Math.max(b.z0, Math.min(cz, b.z1));
        let nx = cx - px, nz = cz - pz;
        let d = Math.hypot(nx, nz);
        let pen: number;
        if (d < 1e-5) {
          // centre inside box: push out along the shallowest axis
          const l = cx - b.x0, rr = b.x1 - cx, t = cz - b.z0, bt = b.z1 - cz;
          const m = Math.min(l, rr, t, bt);
          nx = m === l ? -1 : m === rr ? 1 : 0;
          nz = m === t ? -1 : m === bt ? 1 : 0;
          if (nx && nz) nz = 0;
          d = 1;
          pen = m + R;
        } else {
          if (d >= R) continue;
          nx /= d; nz /= d;
          pen = R - d;
        }
        this.pos.x += nx * pen;
        this.pos.z += nz * pen;
        const vn = this.vx * nx + this.vz * nz;
        if (vn < 0) {
          this.vx -= nx * vn * 1.25;
          this.vz -= nz * vn * 1.25;
          this.vx *= 0.9;
          this.vz *= 0.9;
          this.impact = Math.max(this.impact, -vn);
          this.yawRate *= 0.5;
        }
      }
    }
  }

  /** Copy physics state to the visible model. */
  sync(brakeLight: boolean) {
    this.root.position.set(this.pos.x, this.y, this.pos.z);
    this.root.rotation.y = this.yaw;
    this.body.position.y = 0.005;
    this.body.rotation.x = this.pitch;
    this.body.rotation.z = this.roll;
    for (const w of this.wheels) {
      w.spin.rotation.x = this.spin;
      w.steer.rotation.y = w.front ? -this.steer : 0;
    }
    this.tailMat.emissiveIntensity = brakeLight ? 5 : 1.4;
  }
}
