import * as THREE from 'three/webgpu';
import {
  attribute, uniform, vec3, float, mod, normalize, cross, length, smoothstep, mix, max, abs,
  hash, fract, floor, cameraPosition, varying, dot, positionLocal, pow, clamp, min,
} from 'three/tsl';
import { world, nearLamps } from './materials';

export type RainPreset = 'clear' | 'light' | 'heavy';
export type WeatherQuality = 'low' | 'medium' | 'high';

// particle budgets per quality: [rain streaks, ground splashes]
const COUNTS: Record<WeatherQuality, [number, number]> = { low: [1000, 120], medium: [3000, 300], high: [6000, 600] };
const MAX_DROPS = COUNTS.high[0];
const MAX_SPLASH = COUNTS.high[1];
const PRESETS: Record<RainPreset, { rain: number; wind: [number, number] }> = {
  clear: { rain: 0, wind: [0.6, 0.2] },
  light: { rain: 0.35, wind: [0.8, 0.3] },
  heavy: { rain: 1, wind: [2.4, 1.0] },
};

const BOX = new THREE.Vector3(36, 22, 36); // rain volume that travels with the camera
const SPLASH_R = 15;                        // splash field half-size around the camera
const TIME_WRAP = 1200;                     // keep shader time small for float precision

/** N camera-facing quads as one indexed geometry: corner (x -0.5..0.5, y 0..1) + per-quad seed. */
function quads(n: number, seedFn: (i: number, out: number[]) => void) {
  const corner = new Float32Array(n * 8), seed = new Float32Array(n * 16), pos = new Float32Array(n * 12);
  const idx = new Uint32Array(n * 6), s = [0, 0, 0, 0];
  const cx = [-0.5, 0.5, 0.5, -0.5], cy = [0, 0, 1, 1];
  for (let i = 0; i < n; i++) {
    seedFn(i, s);
    for (let k = 0; k < 4; k++) {
      corner.set([cx[k], cy[k]], (i * 4 + k) * 2);
      seed.set(s, (i * 4 + k) * 4);
    }
    idx.set([0, 1, 2, 0, 2, 3].map((v) => v + i * 4), i * 6);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); // unused, real positions come from the shader
  g.setAttribute('corner', new THREE.BufferAttribute(corner, 2));
  g.setAttribute('seed', new THREE.BufferAttribute(seed, 4));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  return g;
}

/**
 * Rain: GPU-animated streaks + ground splashes (one draw call each), an
 * overcast dome, and the wetness ramp that drives the road/sidewalk materials.
 * The CPU only updates a handful of uniforms per frame.
 */
export class Weather {
  /** Fog density multiplier for the current rain (read-only, also applied by applyAtmosphere). */
  fogMul = 1;
  /** 0..1 how much the sky/sun are dimmed by overcast. */
  skyDim = 0;
  /** Shared lighting uniforms (wet/rain/night/lamps), exposed for debugging. */
  readonly world = world;

  private target = 0;       // requested rain
  private level = 0;        // smoothed rain actually falling
  private overcast = 0;     // slower-moving cloud cover
  private countDrops = COUNTS.high[0];
  private countSplash = COUNTS.high[1];
  private q: WeatherQuality = 'high';
  private t = 0;
  private windTarget = new THREE.Vector2(0.6, 0.2);
  private lastCam = new THREE.Vector3();
  private hasLast = false;
  private fwd = new THREE.Vector3();
  private tmpV = new THREE.Vector3();

  // shader inputs
  private uTime = uniform(0);
  private uWind = uniform(new THREE.Vector3(0.6, 0, 0.2));
  private uCamVel = uniform(new THREE.Vector3());
  private uBoxOrigin = uniform(new THREE.Vector3());
  private uSplashOrigin = uniform(new THREE.Vector3());
  private uLight = uniform(new THREE.Color(0.7, 0.74, 0.8)); // ambient brightness of the drops
  private uOpacity = uniform(0);
  private uAlpha = uniform(0.22);
  private uWidth = uniform(1);    // streak width scale (wider by day: defocused, sky-lit drops) // base streak opacity (higher by day so light rain still reads)
  private uHeadPos = uniform(new THREE.Vector3(0, -1000, 0));
  private uHeadDir = uniform(new THREE.Vector3(0, 0, 1));
  private uHead = uniform(0);
  private uDomeCol = uniform(new THREE.Color());
  private uDome = uniform(0);

  private streaks: THREE.Mesh;
  private splashes: THREE.Mesh;
  private dome: THREE.Mesh;

  // atmosphere bookkeeping so applyAtmosphere is idempotent
  private fogBase = { density: -1, out: -1, col: new THREE.Color(), outCol: new THREE.Color() };
  private sunBase = { v: -1, out: -1 };
  private envBase = { v: -1, out: -1 };

  constructor(scene: THREE.Scene, private camera: THREE.Camera) {
    this.streaks = this.buildStreaks();
    this.splashes = this.buildSplashes();
    this.dome = this.buildDome();
    scene.add(this.dome, this.streaks, this.splashes);
    this.quality = 'high';
    this.setVisible();
  }

  /** Requested rain amount 0..1 (transitions smoothly). */
  get rain() { return this.target; }
  set rain(v: number) { this.target = THREE.MathUtils.clamp(v, 0, 1); }

  setPreset(p: RainPreset) {
    const c = PRESETS[p];
    this.rain = c.rain;
    this.windTarget.set(c.wind[0], c.wind[1]);
  }

  get quality() { return this.q; }
  set quality(q: WeatherQuality) {
    this.q = q;
    [this.countDrops, this.countSplash] = COUNTS[q];
  }

  /**
   * Optional: car headlight so drops in the beam light up at night.
   * pos = car ground position, yaw = car heading (forward = sin/cos yaw), intensity 0..1.
   */
  setHeadlight(pos: THREE.Vector3, yaw: number, intensity: number) {
    const fx = Math.sin(yaw), fz = Math.cos(yaw);
    this.uHeadPos.value.set(pos.x + fx * 2.2, pos.y + 0.65, pos.z + fz * 2.2);
    this.uHeadDir.value.set(fx, -0.06, fz).normalize();
    this.uHead.value = intensity;
  }

  update(dt: number, camPos: THREE.Vector3) {
    if (dt <= 0) return;
    this.t = (this.t + dt) % TIME_WRAP;
    this.uTime.value = this.t;

    // rain eases in/out over a few seconds, clouds a bit slower
    this.level += THREE.MathUtils.clamp(this.target - this.level, -dt / 4, dt / 4);
    const ovTarget = Math.min(1, this.target * 1.4);
    this.overcast += THREE.MathUtils.clamp(ovTarget - this.overcast, -dt / 10, dt / 8);
    world.rain.value = this.level;

    // wetness soaks in over ~20 s, dries over a couple of minutes
    const wetTarget = this.level > 0.02 ? 0.6 + 0.4 * this.level : 0;
    const w = world.wet.value;
    world.wet.value = w < wetTarget ? Math.min(wetTarget, w + dt / 20) : Math.max(wetTarget, w - dt / 150);

    this.fogMul = 1 + 1.4 * this.overcast;
    this.skyDim = 0.85 * this.overcast;

    // wind drifts toward the preset
    const wv = this.uWind.value;
    const k = 1 - Math.exp(-dt * 0.5);
    wv.x += (this.windTarget.x - wv.x) * k;
    wv.z += (this.windTarget.y - wv.z) * k;

    // camera velocity (streaks stretch along the relative velocity)
    const cv = this.uCamVel.value;
    if (this.hasLast) {
      this.tmpV.subVectors(camPos, this.lastCam).divideScalar(dt);
      if (this.tmpV.lengthSq() > 90 * 90) this.tmpV.set(0, 0, 0); // teleport
      cv.lerp(this.tmpV, 1 - Math.exp(-dt * 10));
    }
    this.lastCam.copy(camPos);
    this.hasLast = true;

    // volumes sit slightly ahead of the camera, where drops are actually seen
    this.camera.getWorldDirection(this.fwd);
    this.fwd.y = 0;
    this.fwd.normalize();
    this.uBoxOrigin.value.set(camPos.x + this.fwd.x * 8, camPos.y + 4, camPos.z + this.fwd.z * 8);
    this.uSplashOrigin.value.set(camPos.x + this.fwd.x * 6, 0, camPos.z + this.fwd.z * 6);
    this.dome.position.copy(camPos);

    // drops are lit by the ambient level, not self-lit
    const night = world.night.value, lamps = world.lamps.value;
    // by day drops refract the bright sky, so they read as light streaks against darker
    // facades; light rain gets a bit more per-drop presence so it stays visible
    const sparse = 1 - this.level;
    const lum = THREE.MathUtils.lerp(1.25 + 0.35 * sparse, 0.06, night) * (1 - 0.35 * this.overcast) + lamps * 0.05;
    this.uAlpha.value = THREE.MathUtils.lerp(0.4 + 0.45 * sparse, 0.24, night);
    this.uWidth.value = 1 + 0.8 * (1 - night) * (0.4 + 0.6 * sparse);
    this.uLight.value.setRGB(lum * 0.92, lum * 0.96, lum);
    this.uOpacity.value = Math.min(1, this.level * 3);

    this.streaks.geometry.setDrawRange(0, Math.round(this.countDrops * Math.min(1, this.level * 1.15 + Math.min(this.level * 4, 0.45))) * 6);
    this.splashes.geometry.setDrawRange(0, Math.round(this.countSplash * this.level) * 6);
    this.setVisible();
  }

  /**
   * Call right after DayNight.update(): greys and thickens the fog, dims the sun
   * and env light and draws the overcast dome. Safe to call every frame.
   */
  applyAtmosphere(scene: THREE.Scene, sun?: THREE.Light) {
    const ov = this.overcast;
    const fog = scene.fog as THREE.FogExp2 | null;
    if (fog) {
      const f = this.fogBase;
      if (fog.density !== f.out || !fog.color.equals(f.outCol)) { f.density = fog.density; f.col.copy(fog.color); }
      fog.density = f.density * this.fogMul;
      const l = f.col.r * 0.3 + f.col.g * 0.59 + f.col.b * 0.11;
      fog.color.copy(f.col).lerp(this.tmpColor.setRGB(l, l * 1.02, l * 1.06).multiplyScalar(0.85), ov * 0.75);
      f.out = fog.density;
      f.outCol.copy(fog.color);
      // overcast dome uses the fog colour so the horizon blends; lamps add city glow under the clouds
      this.uDomeCol.value.copy(fog.color).multiplyScalar(1.1);
      this.uDomeCol.value.r += world.lamps.value * 0.03;
      this.uDomeCol.value.g += world.lamps.value * 0.024;
      this.uDomeCol.value.b += world.lamps.value * 0.018;
    }
    this.uDome.value = this.skyDim;
    if (sun) sun.intensity = this.scaled(this.sunBase, sun.intensity, 1 - 0.8 * ov);
    scene.environmentIntensity = this.scaled(this.envBase, scene.environmentIntensity, 1 - 0.35 * ov);
  }
  private tmpColor = new THREE.Color();

  /** base * mul, re-reading the base whenever someone else rewrote the value */
  private scaled(b: { v: number; out: number }, cur: number, mul: number) {
    if (cur !== b.out) b.v = cur;
    b.out = b.v * mul;
    return b.out;
  }

  private setVisible() {
    const on = this.level > 0.002;
    this.streaks.visible = on;
    this.splashes.visible = on && world.wet.value > 0.1;
    this.dome.visible = this.overcast > 0.002;
  }

  // ---- rain streaks -----------------------------------------------------------
  private buildStreaks() {
    const g = quads(MAX_DROPS, (_i, s) => { s[0] = Math.random(); s[1] = Math.random(); s[2] = Math.random(); s[3] = Math.random(); });
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const seed = attribute('seed', 'vec4') as any;
    const corner = attribute('corner', 'vec2') as any;
    const B = vec3(BOX.x, BOX.y, BOX.z);

    // world-anchored drop position, wrapped into the box around the camera
    const speed = mix(float(7.5), float(10), seed.w);
    const vel = vec3(this.uWind.x, speed.negate(), this.uWind.z);
    const p = seed.xyz.mul(B).add(vel.mul(this.uTime));
    const local = mod(p.sub(this.uBoxOrigin).add(B.mul(0.5)), B).sub(B.mul(0.5));
    const center = this.uBoxOrigin.add(local);

    // streak along the drop velocity relative to the camera (motion blur), billboarded around that axis
    const rel = vel.sub(this.uCamVel);
    const dir = normalize(rel);
    const len = clamp(length(rel).mul(0.032), 0.22, 1.4);
    const toCam = cameraPosition.sub(center);
    const dist = length(toCam);
    const side = normalize(cross(dir, toCam));
    const width = dist.mul(0.0011).add(0.006); // grow with distance so far drops don't shimmer
    m.positionNode = center.add(dir.mul(len).mul(corner.y.sub(0.5))).add(side.mul(width.mul(this.uWidth)).mul(corner.x));

    // fades: near camera, box walls (hides wrap popping), thinner = fainter
    const edge = max(abs(local.x).div(BOX.x / 2), abs(local.z).div(BOX.z / 2));
    const fade = smoothstep(0.5, 2.2, dist)
      .mul(float(1).sub(smoothstep(0.7, 1.0, edge)))
      .mul(float(1).sub(smoothstep(0.75, 1.0, abs(local.y).div(BOX.y / 2))))
      .mul(float(0.006).div(width).mul(0.6).add(0.4));
    // headlight beam: drops inside the cone catch the light
    const hv = center.sub(this.uHeadPos);
    const hd = length(hv);
    const cone = smoothstep(0.86, 0.97, dot(hv.div(hd), this.uHeadDir));
    const head = cone.mul(this.uHead).div(hd.mul(hd).mul(0.012).add(1)).mul(smoothstep(0.5, 2, hd));
    // street lamps: drops near a lamp head catch its light (soft inverse square), and drops
    // seen against a lamp glow brighter (rain scatters mostly forward, so backlit drops shine)
    const viewDir = toCam.div(dist).negate();
    let lampI: any = float(0), back: any = float(0);
    nearLamps(center.x, center.z, (lp: any, exists: any) => {
      const L = lp.sub(center);
      const d2 = dot(L, L);
      const below = smoothstep(-0.6, 1.2, lp.y.sub(center.y)); // the lamp hood shades drops above it
      const fall = exists.mul(below).mul(float(40).div(d2.add(40)));
      lampI = lampI.add(fall);
      back = back.add(fall.mul(pow(max(dot(viewDir, L.mul(d2.inverseSqrt())), 0), 8)));
    });
    const lamp = lampI.mul(1.1).add(back.mul(4)).mul(world.lamps);
    const vFade = varying(fade, 'vRainFade');
    const vHead = varying(head, 'vRainHead');
    const vLamp = varying(lamp, 'vRainLamp') as any;

    const across = float(1).sub(abs(corner.x.mul(2)));
    const along = smoothstep(0.0, 0.35, corner.y).mul(float(1).sub(smoothstep(0.6, 1.0, corner.y)));
    m.colorNode = vec3(this.uLight as any)
      .add(vec3(1.0, 0.8, 0.58).mul(vLamp).mul(1.8))
      .add(vec3(1.0, 0.96, 0.88).mul(vHead).mul(1.6));
    m.opacityNode = across.mul(along).mul(vFade).mul(this.uOpacity)
      .mul(min(vHead.mul(0.5).add(vLamp.mul(0.6)).add(this.uAlpha), 0.9));

    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 2;
    return mesh;
  }

  // ---- ground splashes / ripples ------------------------------------------------
  private buildSplashes() {
    const g = quads(MAX_SPLASH, (i, s) => { s[0] = i; s[1] = Math.random(); s[2] = Math.random(); s[3] = Math.random(); });
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const seed = attribute('seed', 'vec4') as any;
    const corner = attribute('corner', 'vec2') as any;

    // each splash lives one cycle, then respawns at a new hashed spot (world-anchored, wrapped)
    const period = mix(float(0.45), float(0.75), seed.w);
    const ph = this.uTime.div(period).add(seed.z);
    const cycle = floor(ph);
    const age = fract(ph);
    const key = seed.x.add(cycle.mul(MAX_SPLASH));
    const rx = hash(key), rz = hash(key.add(5e6));
    const S = SPLASH_R * 2;
    const raw = vec3(rx.mul(S), 0, rz.mul(S));
    const local = mod(raw.sub(this.uSplashOrigin).add(SPLASH_R), S).sub(SPLASH_R);
    const center = vec3(this.uSplashOrigin.x.add(local.x), 0.03, this.uSplashOrigin.z.add(local.z));
    const size = mix(float(0.22), float(0.42), seed.y);
    const cy = corner.y.sub(0.5);
    m.positionNode = center.add(vec3(corner.x.mul(size), 0, cy.mul(size)));

    const dist = length(cameraPosition.sub(center));
    const vFade = varying(
      float(1).sub(smoothstep(SPLASH_R * 0.6, SPLASH_R, max(abs(local.x), abs(local.z))))
        .mul(float(1).sub(smoothstep(10, 22, dist))),
      'vSplashFade',
    );
    const vAge = varying(age, 'vSplashAge');

    // expanding thin ring + brief impact dot
    const r = length(vec3(corner.x, 0, cy)).mul(2); // 0 centre .. 1 edge
    const ringR = vAge.mul(0.9);
    const ring = float(1).sub(smoothstep(0.0, 0.09, abs(r.sub(ringR)))).mul(pow(float(1).sub(vAge), 2));
    const dot0 = float(1).sub(smoothstep(0.0, 0.18, r)).mul(float(1).sub(smoothstep(0.0, 0.18, vAge)));
    m.colorNode = vec3(this.uLight as any).mul(1.3);
    m.opacityNode = ring.mul(0.5).add(dot0.mul(0.7)).mul(vFade).mul(this.uOpacity)
      .mul(smoothstep(0.1, 0.5, world.wet));
    m.polygonOffset = true;
    m.polygonOffsetFactor = -4;
    m.polygonOffsetUnits = -4;

    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;
    return mesh;
  }

  // ---- overcast dome ----------------------------------------------------------------
  private buildDome() {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, transparent: true, depthWrite: false });
    const h = normalize(positionLocal).y;
    // slightly lighter toward the horizon, like a low uniform cloud deck
    m.colorNode = vec3(this.uDomeCol as any).mul(mix(float(1.05), float(0.8), smoothstep(0.0, 0.6, h)));
    m.opacityNode = this.uDome.mul(mix(float(1), float(0.92), smoothstep(0.0, 0.8, h)));
    m.fog = false;
    const mesh = new THREE.Mesh(new THREE.SphereGeometry(2200, 24, 12), m);
    mesh.frustumCulled = false;
    return mesh;
  }
}

