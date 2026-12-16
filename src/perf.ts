/**
 * Neon Tide performance toolkit.
 *
 *  - detectTier()        pick a starting quality preset from the GPU / device
 *  - PRESETS             what each preset turns on, and how big
 *  - applyPresetBasics() pixel ratio, sun shadows, draw distance for a preset
 *  - DynamicResolution   frame-time driven render scale (no oscillation)
 *  - FrameStats          fps / 1% low / draw calls / triangles + F3 overlay
 *  - DistanceCuller      staggered distance-based .visible / .castShadow
 *  - PageLifecycle       pause on hidden tab, WebGPU device-loss handling
 *
 * Self-contained: no game-module imports, no per-frame allocations.
 */
import * as THREE from 'three/webgpu';

// ---------------------------------------------------------------------------
// presets
// ---------------------------------------------------------------------------

export type Preset = 'low' | 'medium' | 'high' | 'ultra';
export const PRESET_ORDER: readonly Preset[] = ['low', 'medium', 'high', 'ultra'];

export interface PresetSpec {
  /** upper bound for renderer pixel ratio (min'd with devicePixelRatio) */
  pixelRatio: number;
  /** DynamicResolution range, as a fraction of `pixelRatio` */
  renderScale: readonly [min: number, max: number];
  /** frame rate DynamicResolution aims for */
  targetFps: number;
  shadows: {
    enabled: boolean;
    /** per cascade; SunLight atlas is 2 x mapSize wide */
    mapSize: number;
    /** sun.shadow.camera.far = how far (m) the 2 cascades reach */
    distance: number;
  };
  post: {
    /** MRT scene pass (needed by ao / ssr / selective bloom) */
    mrt: boolean;
    ao: boolean;
    aoScale: number;
    /** GTAO samples (GTAONode default 16) */
    aoSamples: number;
    ssr: boolean;
    ssrScale: number;
    bloom: boolean;
    /** BloomNode.setResolutionScale (default 0.5) */
    bloomScale: number;
    fxaa: boolean;
  };
  /**
   * camera.far in metres. Floor is ~2500: DayNight's night dome (r=2400) and
   * stars (r=2000) are real geometry and would be clipped below that.
   */
  drawDistance: number;
  /** multiplier for every DistanceCuller max distance (props, traffic, city chunks) */
  cullScale: number;
  /** fog density floor so the far-plane cut is hidden (0 = leave DayNight fog alone) */
  fogMinDensity: number;
  /** multipliers for spawners (1 = authored density) */
  density: { traffic: number; props: number; rain: number };
  /** env (PMREM) re-bake: in-game hours between bakes, min real seconds between bakes, cube size */
  envBake: { hours: number; minSeconds: number; size: number };
  /** texture anisotropy */
  anisotropy: number;
}

export const PRESETS: Readonly<Record<Preset, PresetSpec>> = {
  // Intel UHD / Iris Xe, AMD Vega APUs, phones: aim for a steady 30-45
  low: {
    pixelRatio: 0.75,
    renderScale: [0.6, 1],
    targetFps: 40,
    shadows: { enabled: false, mapSize: 1024, distance: 120 },
    post: { mrt: false, ao: false, aoScale: 0.5, aoSamples: 8, ssr: false, ssrScale: 0.5, bloom: false, bloomScale: 0.25, fxaa: true },
    drawDistance: 2500,
    cullScale: 0.5,
    fogMinDensity: 0.0016, // thicker haze: hides culling pop-in and the far skyline
    density: { traffic: 0.35, props: 0.4, rain: 0.3 },
    envBake: { hours: 1.0, minSeconds: 10, size: 256 },
    anisotropy: 2,
  },
  // GTX 1050-class, Radeon 680M/780M, Apple M1
  medium: {
    pixelRatio: 1,
    renderScale: [0.7, 1],
    targetFps: 60,
    shadows: { enabled: true, mapSize: 1024, distance: 160 },
    post: { mrt: true, ao: true, aoScale: 0.5, aoSamples: 8, ssr: false, ssrScale: 0.5, bloom: true, bloomScale: 0.5, fxaa: true },
    drawDistance: 2800,
    cullScale: 0.75,
    fogMinDensity: 0,
    density: { traffic: 0.6, props: 0.7, rain: 0.6 },
    envBake: { hours: 0.5, minSeconds: 4, size: 256 },
    anisotropy: 4,
  },
  // RTX 3050 laptop and up: the reference look
  high: {
    pixelRatio: 1.25,
    renderScale: [0.75, 1],
    targetFps: 60,
    shadows: { enabled: true, mapSize: 2048, distance: 320 },
    post: { mrt: true, ao: true, aoScale: 0.5, aoSamples: 16, ssr: true, ssrScale: 0.5, bloom: true, bloomScale: 0.5, fxaa: true },
    drawDistance: 3000,
    cullScale: 1,
    fogMinDensity: 0,
    density: { traffic: 1, props: 1, rain: 1 },
    envBake: { hours: 0.2, minSeconds: 2, size: 256 },
    anisotropy: 8,
  },
  // RTX 3070+ / RX 6800+ desktop
  ultra: {
    pixelRatio: 2,
    renderScale: [0.8, 1],
    targetFps: 60,
    shadows: { enabled: true, mapSize: 2048, distance: 450 },
    post: { mrt: true, ao: true, aoScale: 1, aoSamples: 16, ssr: true, ssrScale: 0.75, bloom: true, bloomScale: 0.5, fxaa: true },
    drawDistance: 3000,
    cullScale: 1.25,
    fogMinDensity: 0,
    density: { traffic: 1.25, props: 1, rain: 1 },
    envBake: { hours: 0.1, minSeconds: 1, size: 512 },
    anisotropy: 16,
  },
};

export const lowerPreset = (p: Preset): Preset | null => PRESET_ORDER[PRESET_ORDER.indexOf(p) - 1] ?? null;
export const higherPreset = (p: Preset): Preset | null => PRESET_ORDER[PRESET_ORDER.indexOf(p) + 1] ?? null;
export const isPreset = (v: unknown): v is Preset => typeof v === 'string' && (PRESET_ORDER as readonly string[]).includes(v);

/** Pixel ratio the preset starts at on this display. */
export const presetPixelRatio = (p: Preset) => Math.min(window.devicePixelRatio || 1, PRESETS[p].pixelRatio);

// ---------------------------------------------------------------------------
// tier detection
// ---------------------------------------------------------------------------

export interface TierInfo {
  preset: Preset;
  /** best GPU description we could get (may be '' when the browser hides it) */
  gpu: string;
  backend: 'WebGPU' | 'WebGL 2';
  /** short human-readable explanation, for logs / the F3 overlay */
  reason: string;
}

type GpuAdapterInfoLike = { vendor?: string; architecture?: string; device?: string; description?: string };

function webglRendererString(gl?: WebGL2RenderingContext | null): string {
  let own = false;
  try {
    if (!gl) {
      gl = document.createElement('canvas').getContext('webgl2', { powerPreference: 'high-performance' });
      own = true;
    }
    if (!gl) return '';
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const s = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
    if (own) gl.getExtension('WEBGL_lose_context')?.loseContext();
    return s;
  } catch {
    return '';
  }
}

/** Classify a GPU string. Returns null when unknown. */
function classifyGpu(s: string): { preset: Preset; why: string } | null {
  const g = s.toLowerCase();
  if (!g) return null;
  if (/swiftshader|llvmpipe|softpipe|software|basic render|microsoft basic/.test(g)) return { preset: 'low', why: 'software renderer' };
  if (/mali|adreno|powervr|videocore/.test(g)) return { preset: 'low', why: 'mobile GPU' };

  if (/nvidia|geforce|rtx|gtx|quadro|tesla/.test(g)) {
    if (/\bmx\s?\d/.test(g)) return { preset: 'low', why: 'GeForce MX (entry laptop)' };
    const rtx = /rtx\s?(?:a)?(\d{4})/.exec(g);
    if (rtx) {
      const n = +rtx[1];
      const series = Math.floor(n / 1000), model = n % 100; // 3050 -> 3, 50
      if (series >= 3 && model >= 70 && !/laptop|mobile|max-q/.test(g)) return { preset: 'ultra', why: `RTX ${n} desktop` };
      return { preset: 'high', why: `RTX ${n}` };
    }
    const gtx = /gtx\s?(\d{3,4})/.exec(g);
    if (gtx) {
      const n = +gtx[1];
      return n >= 1650 || (n >= 1070 && n < 1100) ? { preset: 'high', why: `GTX ${n}` } : { preset: 'medium', why: `GTX ${n}` };
    }
    return { preset: 'medium', why: 'NVIDIA (unknown model)' };
  }

  if (/radeon|amd|ati\b/.test(g)) {
    const rx = /rx\s?(\d{3,4})/.exec(g);
    if (rx) {
      const n = +rx[1];
      if (n >= 6800) return { preset: 'ultra', why: `Radeon RX ${n}` };
      if (n >= 5500) return { preset: 'high', why: `Radeon RX ${n}` };
      return { preset: 'medium', why: `Radeon RX ${n}` };
    }
    if (/radeon pro \d{3,4}/.test(g)) return { preset: 'medium', why: 'Radeon Pro (Mac)' };
    if (/\b(680m|760m|780m|880m|890m|8060s|8050s)\b/.test(g)) return { preset: 'medium', why: 'strong AMD APU' };
    // "AMD Radeon(TM) Graphics", "Radeon Vega 8" etc. are APUs
    return { preset: 'low', why: 'AMD integrated (APU)' };
  }

  if (/intel/.test(g)) {
    if (/arc.*\b(a|b)\s?([3-9])\d{2}/.test(g)) {
      const m = /\b(?:a|b)\s?(\d)\d{2}/.exec(g);
      return m && +m[1] >= 5 ? { preset: 'high', why: 'Intel Arc discrete' } : { preset: 'medium', why: 'Intel Arc entry' };
    }
    if (/arc/.test(g)) return { preset: 'medium', why: 'Intel Arc integrated (Meteor/Lunar Lake)' };
    return { preset: 'low', why: 'Intel integrated' };
  }

  if (/apple/.test(g)) {
    if (/m[1-9]\s?(pro|max|ultra)|m[3-9]/.test(g)) return { preset: 'high', why: 'Apple Silicon (Pro/Max or M3+)' };
    return { preset: 'medium', why: 'Apple GPU' };
  }
  return null;
}

/** WebGPU adapters often hide the model; vendor + architecture still help. */
function classifyAdapter(info: GpuAdapterInfoLike): { preset: Preset; why: string } | null {
  const fromText = classifyGpu(`${info.vendor ?? ''} ${info.description ?? ''} ${info.device ?? ''}`.trim());
  if (fromText && (info.description || info.device)) return fromText;
  const v = (info.vendor ?? '').toLowerCase(), a = (info.architecture ?? '').toLowerCase();
  if (v === 'intel') return /xe-hpg|alchemist|battlemage/.test(a) ? { preset: 'high', why: `Intel ${a}` } : { preset: 'low', why: `Intel ${a || 'integrated'}` };
  if (v === 'nvidia') return /maxwell|kepler|pascal/.test(a) ? { preset: 'medium', why: `NVIDIA ${a}` } : { preset: 'high', why: `NVIDIA ${a || 'GPU'}` };
  if (v === 'apple') return { preset: 'medium', why: 'Apple GPU' };
  if (v === 'amd') return null; // APU and discrete share architecture names: need the WebGL string
  return null;
}

/**
 * Pick a starting preset. Call after `await renderer.init()`.
 * Order: GPU string (WebGL unmasked renderer, then WebGPU adapter info) ->
 * clamp by RAM / CPU cores / mobile -> step down on 4K-class screens.
 * Honour `?quality=low|medium|high|ultra` as an override.
 */
export function detectTier(renderer: THREE.WebGPURenderer): TierInfo {
  const backendObj = renderer.backend as unknown as {
    isWebGPUBackend?: boolean;
    device?: { adapterInfo?: GpuAdapterInfoLike } | null;
    gl?: WebGL2RenderingContext | null;
  };
  const backend: TierInfo['backend'] = backendObj.isWebGPUBackend ? 'WebGPU' : 'WebGL 2';

  const forced = new URLSearchParams(location.search).get('quality');
  const glString = webglRendererString(backendObj.isWebGPUBackend ? null : backendObj.gl);
  const adapter = backendObj.device?.adapterInfo ?? {};
  const adapterString = [adapter.vendor, adapter.architecture, adapter.description || adapter.device].filter(Boolean).join(' ');
  const gpu = glString || adapterString;

  if (isPreset(forced)) return { preset: forced, gpu, backend, reason: '?quality override' };

  // Optimus / switchable laptops: the WebGL probe may land on the iGPU while
  // WebGPU (high-performance) runs on the dGPU. Trust the adapter vendor then.
  const vendor = (adapter.vendor ?? '').toLowerCase();
  const glMatchesAdapter = !vendor || glString.toLowerCase().includes(vendor);
  const hit = (glMatchesAdapter ? classifyGpu(glString) : null) ?? classifyAdapter(adapter) ?? classifyGpu(glString);
  const notes: string[] = [];
  let preset: Preset = hit?.preset ?? 'medium';
  notes.push(hit?.why ?? 'unknown GPU');

  const nav = navigator as Navigator & { deviceMemory?: number; userAgentData?: { mobile?: boolean } };
  const mobile = nav.userAgentData?.mobile ?? /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent);
  const clampTo = (max: Preset, why: string) => {
    if (PRESET_ORDER.indexOf(preset) > PRESET_ORDER.indexOf(max)) { preset = max; notes.push(why); }
  };
  if (mobile) clampTo('low', 'mobile device');
  if (nav.deviceMemory !== undefined) {
    // deviceMemory is capped at 8 by browsers, so it can only lower the tier
    if (nav.deviceMemory < 4) clampTo('low', `${nav.deviceMemory} GB RAM`);
    else if (nav.deviceMemory <= 4) clampTo('medium', `${nav.deviceMemory} GB RAM`);
  }
  const cores = navigator.hardwareConcurrency || 4;
  if (cores <= 2) clampTo('low', `${cores} CPU threads`);
  else if (cores <= 4) clampTo('medium', `${cores} CPU threads`);

  // 4K-class physical resolution: fill rate dominates (post + facade shader)
  const physPx = screen.width * screen.height * (window.devicePixelRatio || 1) ** 2;
  if (physPx > 7.5e6 && preset !== 'ultra' && preset !== 'low') {
    preset = lowerPreset(preset)!;
    notes.push('very high resolution screen');
  }
  return { preset, gpu, backend, reason: notes.join(', ') };
}

// ---------------------------------------------------------------------------
// applying a preset (the bits that don't need the post graph)
// ---------------------------------------------------------------------------

export interface PresetTargets {
  renderer: THREE.WebGPURenderer;
  camera: THREE.PerspectiveCamera;
  /** optional: its distanceScale is set to the preset's cullScale */
  culler?: DistanceCuller;
  /** DayNight.sun (SunLight) or any shadow-casting light */
  sun?: THREE.Light & { shadow?: THREE.LightShadow };
}

/**
 * Pixel ratio, sun shadow on/off + map size + cascade reach, camera.far,
 * culler distance scale.
 * Only touches `castShadow` when it actually changes (toggling it rebuilds
 * every lit shader). Post-processing (ao/ssr/bloom + their scales) stays in
 * main.ts applyQuality(): read `PRESETS[p].post` there.
 */
export function applyPresetBasics(p: Preset, t: PresetTargets) {
  const s = PRESETS[p];
  t.renderer.setPixelRatio(presetPixelRatio(p));
  if (t.sun) {
    if (t.sun.castShadow !== s.shadows.enabled) t.sun.castShadow = s.shadows.enabled;
    if (t.sun.shadow) {
      t.sun.shadow.mapSize.set(s.shadows.mapSize, s.shadows.mapSize); // SunShadowNode resizes its atlas every frame from this
      (t.sun.shadow.camera as THREE.OrthographicCamera).far = s.shadows.distance;
    }
  }
  if (t.culler) t.culler.distanceScale = s.cullScale;
  if (t.camera.far !== s.drawDistance) {
    t.camera.far = s.drawDistance;
    t.camera.updateProjectionMatrix();
  }
}

/**
 * Call each frame after anything that writes scene.fog (sky.update,
 * weather.applyAtmosphere): raises fog density to the preset floor so culled
 * props and the far skyline fade instead of popping.
 * Idempotent (no compounding) so it's safe while paused.
 */
export function enforceFog(scene: THREE.Scene, p: Preset) {
  const min = PRESETS[p].fogMinDensity;
  const fog = scene.fog as THREE.FogExp2 | null;
  if (min > 0 && fog && (fog as THREE.FogExp2).isFogExp2 && fog.density < min) fog.density = min;
}

// ---------------------------------------------------------------------------
// dynamic resolution
// ---------------------------------------------------------------------------

export interface DynamicResolutionOptions {
  /** called whenever the pixel ratio changes; default renderer.setPixelRatio */
  apply?: (pixelRatio: number, scale: number) => void;
  /** fired once (then 20 s cooldown) when even the minimum scale can't hold the target */
  onSuggestDowngrade?: (avgFps: number) => void;
}

/**
 * Frame-time based render scale.
 *
 * - EMA-smoothed frame time; decisions at most every 0.5 s.
 * - Scale steps are quantised to 0.05 so render targets are reallocated rarely.
 * - Down: when frame time > 115% of target for 1 s, step down proportionally.
 * - Up: when at/under target for 3 s, step up by 0.05. Because vsync hides
 *   headroom, an up-step that causes a drop within 3.5 s is reverted and that
 *   scale becomes a ceiling for a back-off period (8 s, doubling to 64 s).
 *   That ceiling is what stops oscillation.
 * - Downgrade suggestion: at min scale and < 80% of target fps for 5 s.
 */
export class DynamicResolution {
  scale = 1;
  enabled = true;
  private base = 1;
  private min = 0.6;
  private max = 1;
  private targetMs = 1000 / 60;
  private ema = 1000 / 60;
  private decideT = 0;
  private settle = 1;
  private slowT = 0;
  private fastT = 0;
  private starvedT = 0;
  private suggestCooldown = 0;
  private probeFrom = -1;   // scale before the last up-step
  private probeT = 0;       // time since last up-step
  private ceiling = Infinity;
  private ceilingT = 0;
  private backoff = 8;

  constructor(private renderer: THREE.WebGPURenderer, preset: Preset, private opts: DynamicResolutionOptions = {}) {
    this.setPreset(preset);
  }

  get pixelRatio() { return this.base * this.scale; }

  /** Call after every preset change (resets scale to the preset maximum). */
  setPreset(p: Preset) {
    const s = PRESETS[p];
    this.base = presetPixelRatio(p);
    // never go below 0.5 px ratio in absolute terms (unreadable), never above preset cap
    this.min = Math.min(s.renderScale[1], Math.max(s.renderScale[0], 0.5 / this.base));
    this.max = s.renderScale[1];
    this.targetMs = 1000 / s.targetFps;
    this.ema = this.targetMs;
    this.ceiling = Infinity;
    this.backoff = 8;
    this.probeFrom = -1;
    this.slowT = this.fastT = this.starvedT = 0;
    this.scale = this.max;
    this.settle = 1.5; // shader compiles after a preset switch: ignore that hitch
    this.push();
  }

  /** Call once per rendered frame with the raw (uncapped) frame delta in seconds. */
  update(dt: number) {
    if (!this.enabled) return;
    // tab switches / long hitches: not representative of steady GPU cost
    if (dt <= 0 || dt > 0.25) return;
    if (this.settle > 0) { this.settle -= dt; return; }
    const ms = dt * 1000;
    this.ema += (ms - this.ema) * 0.08;

    if (this.suggestCooldown > 0) this.suggestCooldown -= dt;
    if (this.ceilingT > 0 && (this.ceilingT -= dt) <= 0) this.ceiling = Infinity;
    if (this.probeFrom >= 0) this.probeT += dt;

    this.decideT += dt;
    if (this.decideT < 0.5) return;
    const step = this.decideT;
    this.decideT = 0;

    const slow = this.ema > this.targetMs * 1.15;
    const ok = this.ema <= this.targetMs * 1.04;
    this.slowT = slow ? this.slowT + step : 0;
    this.fastT = ok ? this.fastT + step : 0;

    if (this.probeFrom >= 0 && this.probeT >= 3.5 && !slow) {
      this.probeFrom = -1; // up-step held: accept it
      this.backoff = 8;
    }

    if (this.slowT >= 1) {
      this.slowT = 0;
      if (this.probeFrom >= 0 && this.probeT < 3.5) {
        // the last up-step caused this: revert and remember the ceiling
        this.ceiling = this.scale;
        this.ceilingT = this.backoff;
        this.backoff = Math.min(64, this.backoff * 2);
        this.set(this.probeFrom);
      } else if (this.scale > this.min) {
        // pixel cost ~ scale^2, frame cost ~ pixels (when GPU bound)
        const k = THREE.MathUtils.clamp(Math.sqrt(this.targetMs / this.ema), 0.8, 0.95);
        this.set(this.scale * k);
      }
      this.probeFrom = -1;
    } else if (this.fastT >= 3 && this.scale < this.max && this.probeFrom < 0) {
      this.fastT = 0;
      const next = Math.min(this.max, this.scale + 0.05);
      if (next < this.ceiling - 1e-3) {
        this.probeFrom = this.scale;
        this.probeT = 0;
        this.set(next);
      }
    }

    // sustained trouble at the floor -> suggest a lower preset
    const starving = this.scale <= this.min + 1e-3 && this.ema > this.targetMs * 1.25;
    this.starvedT = starving ? this.starvedT + step : 0;
    if (this.starvedT >= 5 && this.suggestCooldown <= 0) {
      this.starvedT = 0;
      this.suggestCooldown = 20;
      this.opts.onSuggestDowngrade?.(1000 / this.ema);
    }
  }

  private set(s: number) {
    const q = THREE.MathUtils.clamp(Math.round(s * 20) / 20, this.min, this.max);
    if (Math.abs(q - this.scale) < 1e-3) return;
    this.scale = q;
    this.settle = 0.35; // render target realloc hitch
    this.ema = this.targetMs;
    this.push();
  }

  private push() {
    const pr = this.pixelRatio;
    if (this.opts.apply) this.opts.apply(pr, this.scale);
    else if (Math.abs(this.renderer.getPixelRatio() - pr) > 1e-3) this.renderer.setPixelRatio(pr);
  }
}

// ---------------------------------------------------------------------------
// frame statistics + F3 overlay
// ---------------------------------------------------------------------------

const RING = 240; // ~4 s at 60 fps

export class FrameStats {
  fps = 0;
  frameMs = 0;
  /** fps of the slowest 1% of frames in the window */
  low1 = 0;
  drawCalls = 0;
  triangles = 0;
  /** free text appended to the overlay (preset, render scale, ...) */
  note = '';
  private ring = new Float32Array(RING);
  private scratch = new Float32Array(RING);
  private n = 0;
  private head = 0;
  private acc = 0;
  private frames = 0;
  private el: HTMLElement | null = null;
  private keyHandler: ((e: KeyboardEvent) => void) | null = null;

  constructor(private renderer: THREE.WebGPURenderer) {}

  get overlayVisible() { return !!this.el && this.el.style.display !== 'none'; }

  /**
   * Call once per frame AFTER pipeline.render(): renderer.info is reset at the
   * start of each animation frame, so it holds this frame's totals here
   * (scene + shadow cascades + post passes).
   */
  update(dt: number) {
    if (dt <= 0) return;
    const ms = dt * 1000;
    this.ring[this.head] = ms;
    this.head = (this.head + 1) % RING;
    if (this.n < RING) this.n++;
    this.acc += dt;
    this.frames++;
    const info = this.renderer.info.render;
    this.drawCalls = info.drawCalls;
    this.triangles = info.triangles;
    if (this.acc < 0.5) return;

    this.fps = this.frames / this.acc;
    this.frameMs = (this.acc * 1000) / this.frames;
    this.acc = 0;
    this.frames = 0;
    // 1% low: 99th percentile frame time over the ring
    const s = this.scratch.subarray(0, this.n);
    s.set(this.ring.subarray(0, this.n));
    s.sort();
    const p99 = s[Math.min(this.n - 1, Math.floor(this.n * 0.99))];
    this.low1 = p99 > 0 ? 1000 / p99 : 0;
    if (this.overlayVisible) this.render();
  }

  /** Tiny fixed overlay (hidden by default). Toggle with F3 via bindHotkey(). */
  createOverlay(parent: HTMLElement = document.body): HTMLElement {
    if (this.el) return this.el;
    const el = document.createElement('pre');
    el.className = 'nt-perf';
    el.style.cssText =
      'position:fixed;top:8px;left:8px;z-index:50;margin:0;padding:6px 8px;display:none;' +
      'font:11px/1.35 ui-monospace,Consolas,monospace;color:#cfe3ff;background:rgba(6,10,16,.72);' +
      'border:1px solid rgba(160,200,255,.18);border-radius:4px;pointer-events:none;white-space:pre';
    parent.appendChild(el);
    this.el = el;
    return el;
  }

  toggleOverlay(on = !this.overlayVisible) {
    const el = this.createOverlay();
    el.style.display = on ? 'block' : 'none';
    if (on) this.render();
  }

  bindHotkey(code = 'F3') {
    if (this.keyHandler) return;
    this.keyHandler = (e) => {
      if (e.code !== code || e.repeat) return;
      e.preventDefault(); // F3 = find-in-page otherwise
      this.toggleOverlay();
    };
    addEventListener('keydown', this.keyHandler);
  }

  dispose() {
    if (this.keyHandler) removeEventListener('keydown', this.keyHandler);
    this.keyHandler = null;
    this.el?.remove();
    this.el = null;
  }

  private render() {
    if (!this.el) return;
    const tri = this.triangles >= 1e6 ? `${(this.triangles / 1e6).toFixed(2)}M` : `${(this.triangles / 1e3).toFixed(1)}k`;
    this.el.textContent =
      `${this.fps.toFixed(0)} fps  ${this.frameMs.toFixed(1)} ms  1%low ${this.low1.toFixed(0)}\n` +
      `draws ${this.drawCalls}  tris ${tri}` +
      (this.note ? `\n${this.note}` : '');
  }
}

// ---------------------------------------------------------------------------
// distance culling
// ---------------------------------------------------------------------------

/** Objects on this layer (only) are drawn by the camera but skipped by SunLight cascades. */
export const NO_SUN_SHADOW_LAYER = 3;

/**
 * Make `obj` (and children) invisible to SunLight shadow cascades but still
 * visible to `camera`. SunShadowNode renders with its own cascade cameras that
 * only see layer 0, so moving an object off layer 0 drops it from shadows
 * without touching castShadow (which can't be done per-cascade).
 * Use for small props (bollards, bins, debris) where shadows are noise.
 */
export function skipSunShadows(obj: THREE.Object3D, camera: THREE.Camera) {
  camera.layers.enable(NO_SUN_SHADOW_LAYER);
  obj.traverse((o) => o.layers.set(NO_SUN_SHADOW_LAYER));
}

interface CullEntry {
  obj: THREE.Object3D;
  max2Hide: number;
  max2Show: number;
  shadow2: number;      // castShadow cut-off (squared), Infinity = untouched
  isStatic: boolean;
  cx: number; cy: number; cz: number;
  radius: number;
  shown: boolean;
  shadowOn: boolean;
  castsShadow: boolean; // castShadow at registration
}

export interface CullOptions {
  /** cached world-space centre (default true). false = read matrixWorld every check */
  static?: boolean;
  /** stop casting shadows beyond this distance (m). Cheap: no shader rebuild. */
  shadowDistance?: number;
  /** +-fraction band around maxDistance to avoid popping back and forth (default 0.06) */
  hysteresis?: number;
}

/**
 * Per-object max draw distance, checked in slices so the per-frame cost is
 * bounded (`perFrame` checks, default 96). Only registered objects are
 * touched, and only when their state flips, so other code may still hide them
 * (an object hidden elsewhere is left alone until its culled state changes).
 *
 * Works best with many separate objects (props, traffic, InstancedMesh chunks).
 * The current city is a handful of whole-city merged meshes whose bounds cover
 * everything - see the audit: chunk them first.
 */
export class DistanceCuller {
  /** global multiplier for every max distance: set to PRESETS[p].cullScale */
  distanceScale = 1;
  perFrame = 96;
  private items: CullEntry[] = [];
  private cursor = 0;
  private sphere = new THREE.Sphere();
  private box = new THREE.Box3();

  register(obj: THREE.Object3D, maxDistance: number, opts: CullOptions = {}) {
    const h = opts.hysteresis ?? 0.06;
    obj.updateWorldMatrix(true, false);
    const e: CullEntry = {
      obj,
      max2Hide: (maxDistance * (1 + h)) ** 2,
      max2Show: (maxDistance * (1 - h)) ** 2,
      shadow2: opts.shadowDistance !== undefined ? opts.shadowDistance ** 2 : Infinity,
      isStatic: opts.static ?? true,
      cx: 0, cy: 0, cz: 0, radius: 0,
      shown: obj.visible,
      shadowOn: obj.castShadow,
      castsShadow: obj.castShadow,
    };
    this.measure(e);
    this.items.push(e);
    return obj;
  }

  unregister(obj: THREE.Object3D) {
    const i = this.items.findIndex((e) => e.obj === obj);
    if (i < 0) return;
    const e = this.items[i];
    if (!e.shown) e.obj.visible = true;
    if (e.castsShadow) e.obj.castShadow = true;
    this.items[i] = this.items[this.items.length - 1];
    this.items.pop();
  }

  /** Re-measure a static object after you moved it. */
  refresh(obj: THREE.Object3D) {
    const e = this.items.find((x) => x.obj === obj);
    if (e) { obj.updateWorldMatrix(true, false); this.measure(e); }
  }

  get count() { return this.items.length; }

  update(cameraPos: THREE.Vector3) {
    const n = this.items.length;
    if (!n) return;
    const k = Math.min(n, this.perFrame);
    const s2 = this.distanceScale * this.distanceScale;
    for (let i = 0; i < k; i++) {
      if (this.cursor >= n) this.cursor = 0;
      const e = this.items[this.cursor++];
      let x = e.cx, y = e.cy, z = e.cz;
      if (!e.isStatic) {
        const m = e.obj.matrixWorld.elements;
        x = m[12]; y = m[13]; z = m[14];
      }
      const dx = x - cameraPos.x, dy = y - cameraPos.y, dz = z - cameraPos.z;
      // distance to the bounding sphere surface, not the centre
      const d = Math.max(0, Math.sqrt(dx * dx + dy * dy + dz * dz) - e.radius);
      const d2 = d * d;
      if (e.shown && d2 > e.max2Hide * s2) { e.shown = false; e.obj.visible = false; }
      else if (!e.shown && d2 < e.max2Show * s2) { e.shown = true; e.obj.visible = true; }
      if (e.castsShadow && e.shadow2 !== Infinity) {
        const on = d2 < e.shadow2 * s2;
        if (on !== e.shadowOn) { e.shadowOn = on; e.obj.castShadow = on; }
      }
    }
  }

  private measure(e: CullEntry) {
    const o = e.obj as THREE.Mesh;
    if (o.geometry && !(o as unknown as THREE.InstancedMesh).isInstancedMesh) {
      if (!o.geometry.boundingSphere) o.geometry.computeBoundingSphere();
      this.sphere.copy(o.geometry.boundingSphere!).applyMatrix4(o.matrixWorld);
    } else {
      this.box.setFromObject(o);
      if (this.box.isEmpty()) this.sphere.set(o.getWorldPosition(this.sphere.center), 0);
      else this.box.getBoundingSphere(this.sphere);
    }
    e.cx = this.sphere.center.x; e.cy = this.sphere.center.y; e.cz = this.sphere.center.z;
    e.radius = e.isStatic ? this.sphere.radius : 0;
  }
}

// ---------------------------------------------------------------------------
// page lifecycle + device loss
// ---------------------------------------------------------------------------

/** Clamp a frame delta: avoids physics explosions after hitches / tab returns. */
export const capDt = (dt: number, max = 1 / 20) => (dt > 0 ? Math.min(dt, max) : 0);

export interface LifecycleOptions {
  /** tab hidden: pause audio, open the pause menu, ... */
  onHide?: () => void;
  /** tab visible again (loop already restarted). Reset your THREE.Timer here. */
  onShow?: () => void;
  /** after the default device-lost UI is shown */
  onDeviceLost?: (info: { api: string; message: string; reason: string | null }) => void;
}

/**
 * - Stops the render loop while the tab is hidden (no GPU/CPU burn, no
 *   giant dt on return) and restarts it on return.
 * - Hooks renderer.onDeviceLost (WebGPU device loss and WebGL context loss):
 *   logs, stops the loop and shows a small panel offering Reload and, on
 *   WebGPU, "Reload in WebGL mode" (?webgl).
 */
export class PageLifecycle {
  hidden = document.hidden;
  deviceLost = false;
  private loop: ((t: number) => void) | null = null;
  private onVis = () => this.visibility();

  constructor(private renderer: THREE.WebGPURenderer, private opts: LifecycleOptions = {}) {
    document.addEventListener('visibilitychange', this.onVis);
    const r = renderer as unknown as { onDeviceLost: (info: { api: string; message: string; reason: string | null }) => void };
    const original = r.onDeviceLost.bind(renderer);
    r.onDeviceLost = (info) => {
      original(info); // keeps three's own logging + _isDeviceLost flag
      this.deviceLost = true;
      this.renderer.setAnimationLoop(null);
      showDeviceLost(info.api);
      this.opts.onDeviceLost?.(info);
    };
  }

  /** Use instead of renderer.setAnimationLoop(fn) so the loop can be paused/resumed. */
  setLoop(fn: (t: number) => void) {
    this.loop = fn;
    if (!this.hidden && !this.deviceLost) this.renderer.setAnimationLoop(fn);
  }

  dispose() {
    document.removeEventListener('visibilitychange', this.onVis);
  }

  private visibility() {
    this.hidden = document.hidden;
    if (this.deviceLost) return;
    if (this.hidden) {
      this.renderer.setAnimationLoop(null);
      this.opts.onHide?.();
    } else {
      if (this.loop) this.renderer.setAnimationLoop(this.loop);
      this.opts.onShow?.();
    }
  }
}

function showDeviceLost(api: string) {
  if (document.querySelector('.nt-lost')) return;
  const el = document.createElement('div');
  el.className = 'nt-lost';
  el.style.cssText =
    'position:fixed;inset:auto 0 24px 0;margin:auto;width:max-content;max-width:90vw;z-index:100;' +
    'padding:12px 16px;font:13px/1.4 system-ui,sans-serif;color:#e6eefc;background:rgba(8,12,20,.92);' +
    'border:1px solid rgba(160,200,255,.25);border-radius:6px;text-align:center';
  const webgpu = api === 'WebGPU' && !new URLSearchParams(location.search).has('webgl');
  el.innerHTML =
    `The graphics device was lost (driver reset or GPU out of memory).<br>` +
    `<button data-a="reload">Reload</button>` +
    (webgpu ? ` <button data-a="webgl">Reload in WebGL mode</button>` : '');
  for (const b of el.querySelectorAll('button')) {
    (b as HTMLElement).style.cssText = 'margin:8px 4px 0;padding:4px 10px;font:inherit;cursor:pointer';
  }
  el.addEventListener('click', (e) => {
    const a = (e.target as HTMLElement).closest('button')?.dataset.a;
    if (a === 'reload') location.reload();
    if (a === 'webgl') {
      const u = new URL(location.href);
      u.searchParams.set('webgl', '');
      location.href = u.toString();
    }
  });
  document.body.appendChild(el);
}
