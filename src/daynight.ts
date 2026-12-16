import * as THREE from 'three/webgpu';
import { SkyMesh } from 'three/addons/objects/SkyMesh.js';
import { SunLight } from 'three/addons/lights/SunLight.js';
import { SunLightNode } from 'three/addons/lights/SunLightNode.js';
import {
  uniform, mix, vec3, vec4, float, positionLocal, normalize, smoothstep, Fn, output, positionWorld, cameraPosition,
  reference, exp, max, pow, clamp,
} from 'three/tsl';
import { world } from './materials';

SunLight.registerNode(SunLightNode);

const C = (r: number, g: number, b: number) => new THREE.Color(r, g, b);
const ss = THREE.MathUtils.smoothstep;
/** out = lerp(a, b, clamp(t)) without allocating */
const lerpTo = (out: THREE.Color, a: THREE.Color, b: THREE.Color, t: number) => out.lerpColors(a, b, THREE.MathUtils.clamp(t, 0, 1));

// palette (allocated once; apply() runs every frame)
const SUN_DAY = C(1, 0.93, 0.84), SUN_GOLD = C(1, 0.5, 0.22);
const HEMI_NIGHT = C(0.25, 0.32, 0.55), HEMI_DAY = C(0.75, 0.83, 1), HEMI_GOLD = C(1, 0.75, 0.6);
const GROUND_NIGHT = C(0.03, 0.03, 0.04), GROUND_DAY = C(0.25, 0.22, 0.2);
const FOG_DAY = C(0.66, 0.74, 0.86), FOG_GOLD = C(0.95, 0.66, 0.46), FOG_NIGHT = C(0.025, 0.03, 0.055);
const SUN_OVC = C(0.9, 0.92, 0.96), HEMI_OVC = C(0.8, 0.88, 0.96), GROUND_OVC = C(0.3, 0.29, 0.28);
const _tmp = new THREE.Color();
const _tmp2 = new THREE.Color();

/**
 * Physically based sky + sun/moon light + ambient + stars, driven by a 24h
 * clock. Also re-bakes the environment map from the sky so reflections and
 * ambient light always match the time of day.
 */
export class DayNight {
  hour = 17.4;
  speed = 1 / 60; // game hours per real second (1 day = 24 min)
  sky = new SkyMesh();
  private envSky = new SkyMesh();
  private envScene = new THREE.Scene();
  sun = new SunLight(0xffffff, 3);
  hemi = new THREE.HemisphereLight(0xbfd4ff, 0x2a2622, 0.6);
  private stars: THREE.Points;
  private starOpacity = uniform(0);
  private nightSky = uniform(0);
  private pmrem: THREE.PMREMGenerator;
  private envRT: THREE.CubeRenderTarget | null = null;
  private envHour = -99;
  private envNight = -1;
  private envCloud = 0;
  private envRTSize = 0;
  private envAge = 1e9; // real seconds since the last bake
  /** env re-bake policy (set from PRESETS[q].envBake): game hours between bakes, min real seconds, cube size */
  envBakeHours = 0.2;
  envBakeMinSeconds = 2;
  envBakeSize = 256;
  private skies: SkyMesh[];
  sunDir = new THREE.Vector3();
  private dome!: THREE.Mesh;
  /** 0..1 daylight amount, handy for other systems */
  day = 1;
  /** 0..1 low-sun warmth and 0..1 darkness (for the grade) */
  golden = 0;
  night = 0;
  /** user sky option: 0 clear .. 1 fully overcast */
  overcast = 0;
  /** cloud cover pushed by the weather (light/heavy rain); max'd with `overcast` */
  weatherOvercast = 0;
  /** smoothed effective cloud cover actually applied */
  cloud = 0;
  /** suggested tone-mapping exposure for the current light */
  exposure = 1;
  // aerial perspective / height fog
  private uSunDir = uniform(new THREE.Vector3(0, 1, 0));
  private uScatter = uniform(new THREE.Color(0, 0, 0));
  private uHaze = uniform(new THREE.Color(0.6, 0.68, 0.8));
  private uNightHaze = uniform(0); // cancels the 0.78 base dim at night (no sun to scatter)

  constructor(private renderer: THREE.WebGPURenderer, private scene: THREE.Scene) {
    this.skies = [this.sky, this.envSky];
    for (const s of [this.sky, this.envSky]) {
      s.scale.setScalar(4500);
      s.turbidity.value = 2.6;
      s.rayleigh.value = 1.4;
      s.mieCoefficient.value = 0.004;
      s.mieDirectionalG.value = 0.82;
      s.cloudCoverage.value = 0.35;
      s.cloudDensity.value = 0.35;
      (s.material as THREE.MeshBasicNodeMaterial).fog = false;
    }
    scene.add(this.sky);
    this.envScene.add(this.envSky);

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.camera.far = 320;
    this.sun.shadow.bias = -0.0004;
    this.sun.shadow.normalBias = 0.6;
    scene.add(this.sun, this.hemi);

    // night dome: deep blue gradient over the (black) physical sky after dark
    const dome = new THREE.Mesh(
      new THREE.SphereGeometry(2400, 32, 16),
      new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, transparent: true, depthWrite: false }),
    );
    const dm = dome.material as THREE.MeshBasicNodeMaterial;
    const h = normalize(positionLocal).y;
    dm.colorNode = mix(vec3(0.045, 0.055, 0.09), vec3(0.004, 0.007, 0.02), smoothstep(0.0, 0.5, h));
    dm.opacityNode = this.nightSky;
    dm.fog = false;
    dome.frustumCulled = false;
    this.dome = dome;
    scene.add(dome);

    // stars
    const n = 2500, pos = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const u = Math.random() * Math.PI * 2, v = Math.acos(1 - Math.random() * 0.95);
      pos.set([Math.sin(v) * Math.cos(u) * 2000, Math.cos(v) * 2000, Math.sin(v) * Math.sin(u) * 2000], i * 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const sm = new THREE.PointsNodeMaterial({ color: 0xdfe8ff, size: 1.6, sizeAttenuation: false, transparent: true, depthWrite: false });
    sm.opacityNode = this.starOpacity;
    sm.fog = false;
    this.stars = new THREE.Points(g, sm);
    this.stars.frustumCulled = false;
    scene.add(this.stars);

    this.pmrem = new THREE.PMREMGenerator(renderer);
    scene.fog = new THREE.FogExp2(0x9fb0c8, 0.0012);
    scene.fogNode = this.buildFog(scene.fog as THREE.FogExp2);
    this.apply(true);
  }

  /**
   * Aerial perspective: exp2 distance haze (density/colour still come from
   * scene.fog, so weather + quality presets keep driving it) thinned with
   * height so tall towers stay readable, a low ground mist, a sky-blue shift
   * of distant objects and a sun-direction in-scattering glow. One fog node,
   * evaluated per fragment in every lit material: no extra pass.
   */
  private buildFog(f: THREE.FogExp2) {
    const fogCol = reference('color', 'color', f) as any;
    const density = reference('density', 'float', f);
    return Fn(() => {
      const v = positionWorld.sub(cameraPosition);
      const d = v.length();
      const dir = v.div(max(d, 0.001));
      // average height along the ray: haze is thickest near the ground/water
      const h = max(positionWorld.y.add(cameraPosition.y).mul(0.5), 0.0);
      const hAtt = mix(float(0.38), float(1.0), exp(h.mul(-1 / 55)));
      const dd = density.mul(hAtt).mul(d);
      const distF = float(1).sub(exp(dd.mul(dd).negate()));
      // thin ground mist: only rays that stay low pick it up
      const mist = float(1).sub(exp(density.mul(0.35).mul(d).mul(exp(h.mul(-1 / 6))).negate()));
      const fogF = clamp(float(1).sub(float(1).sub(distF).mul(float(1).sub(mist))), 0.0, 1.0);
      // colour: blend fog towards the sky haze with distance, then add sun in-scatter
      // sun-facing rays brighten and warm the haze (shaft^4 tint idea adapted from Strada, MIT, github.com/Leonxlnx/Strada)
      const sunAmt = pow(max(dir.dot(this.uSunDir), 0.0), 4.0);
      const col = mix(vec3(fogCol), vec3(this.uHaze as any), distF.mul(0.35)).mul(sunAmt.mul(0.22).add(0.78).add(this.uNightHaze))
        .add(vec3(this.uScatter as any).mul(sunAmt));
      return vec4(mix(output.rgb, col, fogF), output.a);
    })();
  }

  set shadowsEnabled(on: boolean) {
    this.sun.castShadow = on;
  }

  update(dt: number, camPos: THREE.Vector3) {
    this.hour = (this.hour + dt * this.speed + 24) % 24;
    this.envAge += dt;
    this.sky.position.copy(camPos);
    this.stars.position.copy(camPos);
    this.dome.position.copy(camPos);
    this.apply(false);
  }

  setHour(h: number) {
    this.hour = (h + 24) % 24;
    this.apply(true);
  }

  private apply(forceEnv: boolean) {
    // sun rises in the east (+x), sets in the west (-x), arcs over the bay (+z)
    const th = ((this.hour - 6) / 24) * Math.PI * 2;
    this.sunDir.set(Math.cos(th), Math.sin(th) * 0.9, 0.45).normalize();
    const y = this.sunDir.y;
    for (let i = 0; i < this.skies.length; i++) this.skies[i].sunPosition.value.copy(this.sunDir);

    const day = ss(y, -0.08, 0.12);
    const golden = 1 - ss(y, 0.04, 0.35);
    const night = 1 - ss(y, -0.14, 0.02);
    this.day = day;
    this.golden = golden;
    this.night = night;
    // cloud cover eases toward the target (applied every frame, so setHour stays consistent)
    const cloudT = Math.max(this.overcast, this.weatherOvercast);
    this.cloud += (cloudT - this.cloud) * (forceEnv ? 1 : 0.03);
    const ov = this.cloud;
    for (let i = 0; i < this.skies.length; i++) {
      const s = this.skies[i];
      s.turbidity.value = 2.6 + 5 * ov;
      s.rayleigh.value = 1.4 - 0.8 * ov;
      s.mieCoefficient.value = 0.004 + 0.006 * ov;
      s.cloudCoverage.value = 0.35 + 0.55 * ov;
      s.cloudDensity.value = 0.35 + 0.5 * ov;
    }
    world.night.value = night;
    world.lamps.value = ss(night, 0.15, 0.5);
    this.starOpacity.value = ss(night, 0.6, 1) * 0.9;
    this.nightSky.value = ss(night, 0.3, 0.95);

    // key light: sun by day, cool moon by night (same light, same shadows)
    if (y > -0.04) {
      this.sun.position.copy(this.sunDir).multiplyScalar(100);
      // overcast: sun mostly diffused into the sky, hemi takes over below
      this.sun.intensity = 5.5 * ss(y, -0.04, 0.12) * (1 - 0.55 * ov);
      lerpTo(this.sun.color, lerpTo(_tmp2, SUN_DAY, SUN_GOLD, golden), SUN_OVC, ov * 0.8);
    } else {
      this.sun.position.set(-this.sunDir.x, Math.max(0.35, -y), -this.sunDir.z).multiplyScalar(100);
      this.sun.intensity = 0.07 * ss(-y, 0.0, 0.2);
      this.sun.color.setRGB(0.6, 0.7, 1.0);
    }

    this.hemi.intensity = 0.05 + (0.2 + 0.45 * ov) * day;
    lerpTo(_tmp, HEMI_DAY, HEMI_GOLD, golden * 0.7);
    lerpTo(this.hemi.color, HEMI_NIGHT, _tmp.lerp(HEMI_OVC, ov), day);
    lerpTo(this.hemi.groundColor, GROUND_NIGHT, lerpTo(_tmp, GROUND_DAY, GROUND_OVC, ov), day);
    this.scene.environmentIntensity = 0.06 + (0.42 + 0.12 * ov) * day;

    // fog / haze colour tracks the horizon
    const fog = this.scene.fog as THREE.FogExp2;
    lerpTo(fog.color, lerpTo(_tmp, FOG_DAY, FOG_GOLD, golden * (1 - 0.7 * ov)), FOG_NIGHT, night);
    fog.density = THREE.MathUtils.lerp(0.0011, 0.0019, night) * (1 + 0.5 * ov);
    // aerial perspective: distant things go sky-blue by day, slate under cloud
    this.uHaze.value.setRGB(0.55, 0.66, 0.84).lerp(_tmp.setRGB(0.57, 0.63, 0.68), ov).lerp(FOG_NIGHT, night);
    this.uSunDir.value.copy(this.sunDir);
    this.uNightHaze.value = 0.22 * Math.max(night, ov);
    // sun in-scatter: warm glow around the sun, strongest when low, gone under cloud/at night
    const sc = day * (1 - 0.85 * ov) * (0.25 + 0.55 * golden);
    this.uScatter.value.copy(this.sun.color).multiplyScalar(sc);

    // physically-motivated exposure: brighter scene -> close down
    const lum = this.sun.intensity * Math.max(y, 0.05) + 2.2 * this.hemi.intensity + this.scene.environmentIntensity;
    this.exposure = THREE.MathUtils.clamp(0.95 / Math.pow(lum + 0.12, 0.42), 0.48, 1.3);

    if (forceEnv) this.bakeEnv(night);
    else if (this.envAge >= this.envBakeMinSeconds) {
      const d = Math.abs(this.hour - this.envHour);
      const dh = Math.min(d, 24 - d); // wraps at midnight
      // deep night barely changes the sky: one bake covers it
      const stillNight = night > 0.99 && this.envNight > 0.99;
      if ((dh > this.envBakeHours && !stillNight) || Math.abs(this.cloud - this.envCloud) > 0.12) this.bakeEnv(night);
    }
  }

  /**
   * Renders the env sky into a cube + PMREM blur. Reuses one render target
   * (no GPU alloc per bake, and scene.environment keeps the same texture).
   */
  private bakeEnv(night: number) {
    this.envHour = this.hour;
    this.envNight = night;
    this.envCloud = this.cloud;
    this.envAge = 0;
    if (this.envRT && this.envRTSize !== this.envBakeSize) {
      // size changed (quality switch): reallocate below
      this.envRT.dispose();
      this.envRT = null;
    }
    const rt = this.pmrem.fromScene(this.envScene as any, 0, 1, 6000, { size: this.envBakeSize, renderTarget: this.envRT });
    if (rt !== this.envRT) {
      this.envRT?.dispose();
      this.envRT = rt;
      this.envRTSize = this.envBakeSize;
    }
    if (this.scene.environment !== rt.texture) this.scene.environment = rt.texture;
  }

  get clock() {
    const h = Math.floor(this.hour), m = Math.floor((this.hour - h) * 60);
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}`;
  }
}
