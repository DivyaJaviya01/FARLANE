import './style.css';
import * as THREE from 'three/webgpu';
import { pass, mrt, output, emissive, normalView, metalness, roughness, vec2, vec4, renderOutput, directionToColor, colorToDirection, sample } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { ao } from 'three/addons/tsl/display/GTAONode.js';
import { ssr } from 'three/addons/tsl/display/SSRNode.js';
import { fxaa } from 'three/addons/tsl/display/FXAANode.js';
import { Input } from './input';
import { City } from './city';
import { Car, PAINTS } from './car';
import { ChaseCam } from './chaseCam';
import { Hud } from './hud';
import { CarAudio } from './audio';
import { DayNight } from './daynight';
import { Grade } from './grade';
import { Traffic } from './traffic';
import { Props } from './props';
import { Weather, type RainPreset } from './weather';
import { setTextureAnisotropy } from './materials';
import {
  detectTier, PRESETS, PRESET_ORDER, isPreset, applyPresetBasics, enforceFog, lowerPreset, capDt,
  DynamicResolution, FrameStats, DistanceCuller, PageLifecycle, type Preset,
} from './perf';
const TIMES: [string, number][] = [['Sunrise', 6.6], ['Noon', 12.5], ['Golden hour', 17.4], ['Dusk', 18.6], ['Night', 22]];

const app = document.getElementById('app')!;

// ---- title screen ----------------------------------------------------------
const title = document.createElement('div');
title.className = 'overlay';
title.innerHTML = `
  <h1 class="title">NEON TIDE</h1>
  <div class="tag">Open-world harbour city</div>
  <div class="go wait">Loading city…</div>
  <div class="meta">v0.2</div>`;
document.body.appendChild(title);
const goEl = title.querySelector('.go') as HTMLElement;

async function boot() {
  // ---- renderer: WebGPU with automatic WebGL 2 fallback --------------------
  const renderer = new THREE.WebGPURenderer({
    antialias: false,
    powerPreference: 'high-performance',
    forceWebGL: new URLSearchParams(location.search).has('webgl'), // ?webgl to test the fallback
  });
  await renderer.init();
  const backend = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'WebGPU' : 'WebGL 2';
  renderer.toneMapping = THREE.AgXToneMapping; // softer highlight roll-off and hue-stable sunsets vs ACES
  renderer.shadowMap.enabled = true;
  renderer.setSize(innerWidth, innerHeight);
  app.appendChild(renderer.domElement);
  const tier = detectTier(renderer);
  console.info('[perf]', tier);

  // ---- scene ---------------------------------------------------------------
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(62, innerWidth / innerHeight, 0.3, 3000);
  const sky = new DayNight(renderer, scene);
  sky.overcast = localStorage.getItem('nt.sky') === '1' ? 1 : 0;
  const weather = new Weather(scene, camera);
  const WEATHERS: RainPreset[] = ['clear', 'light', 'heavy'];
  let weatherIdx = 0;

  const city = new City();
  scene.add(city.group);
  const traffic = new Traffic(scene, city);
  const props = new Props(scene, city);

  const car = new Car();
  car.place(city.spawn.x, city.spawn.z, city.spawn.yaw);
  scene.add(car.root);
  await car.loadModel(import.meta.env.BASE_URL + 'assets/models/coupe.glb').catch((e) => console.warn('car model failed, using placeholder', e));
  await props.load(import.meta.env.BASE_URL + 'assets/models/').catch((e) => console.warn('props failed', e));
  await traffic.load(import.meta.env.BASE_URL).catch((e) => console.warn('traffic models failed', e));
  traffic.camera = camera;

  const chase = new ChaseCam(camera);
  chase.snap(car);

  const input = new Input();
  const hud = new Hud(document.body);
  hud.root.classList.add('hidden');
  let audio: CarAudio | null = null;

  // ---- post-processing / quality -------------------------------------------
  const pipeline = new THREE.RenderPipeline(renderer);
  pipeline.outputColorTransform = false; // done by renderOutput() before FXAA
  let scenePass: ReturnType<typeof pass> | null = null;
  const grade = new Grade();
  let postNodes: { dispose(): void }[] = []; // ao / ssr / bloom: own render targets, dispose on switch
  const saved = localStorage.getItem('nt.quality3');
  let quality: Preset = isPreset(saved) ? saved : tier.preset;
  const culler = new DistanceCuller();
  city.registerCulling(culler);
  const stats = new FrameStats(renderer);
  stats.createOverlay();
  stats.bindHotkey('F3');
  let dynres: DynamicResolution | null = null;

  function applyQuality(q: Preset) {
    quality = q;
    weather.quality = q === 'ultra' ? 'high' : q;
    traffic.quality = q === 'ultra' ? 'high' : q;
    props.quality = q === 'ultra' ? 'high' : q;
    localStorage.setItem('nt.quality3', q);
    applyPresetBasics(q, { renderer, camera, sun: sky.sun, culler });
    dynres?.setPreset(q);
    const E = PRESETS[q].envBake;
    sky.envBakeHours = E.hours; sky.envBakeMinSeconds = E.minSeconds; sky.envBakeSize = E.size;
    setTextureAnisotropy(PRESETS[q].anisotropy);
    const P = PRESETS[q].post;

    scenePass?.dispose();
    for (const n of postNodes) n.dispose();
    postNodes = [];
    scenePass = pass(scene, camera, { samples: 0 });
    let col: any;
    let glowSrc = null as any;
    if (!P.mrt) {
      col = scenePass.getTextureNode('output');
    } else {
      // only write the G-buffer targets the enabled effects read (bandwidth on iGPUs)
      scenePass.setMRT(P.ssr
        ? mrt({ output, emissive, normal: directionToColor(normalView), mr: vec2(metalness, roughness) })
        : mrt({ output, emissive }));
      const color = scenePass.getTextureNode('output');
      glowSrc = P.bloom ? scenePass.getTextureNode('emissive') : null;
      const depth = scenePass.getTextureNode('depth');
      let normal: any = null; // null: GTAO reconstructs normals from depth
      if (P.ssr) {
        const normalTex = scenePass.getTextureNode('normal');
        normal = sample((uv) => colorToDirection(normalTex.sample(uv)));
      }
      col = color;
      if (P.ao) {
        // ground-truth ambient occlusion: contact shadows in corners and under the car
        const aoPass = ao(depth, normal, camera);
        aoPass.resolutionScale = P.aoScale;
        aoPass.samples.value = P.aoSamples;
        aoPass.radius.value = 1.2;
        postNodes.push(aoPass);
        col = vec4(color.rgb.mul(aoPass.getTextureNode().r), color.a);
      }
      if (P.ssr) {
        // screen-space ray-marched reflections on glass, water and paint
        const mr = scenePass.getTextureNode('mr');
        const ssrPass = ssr(color as any, depth, normal, { metalnessNode: mr.r, roughnessNode: mr.g, camera });
        ssrPass.resolutionScale = P.ssrScale;
        ssrPass.maxDistance.value = 120;
        ssrPass.thickness.value = 0.6;
        postNodes.push(ssrPass);
        col = vec4(col.rgb.add(ssrPass.rgb.mul(0.8)), col.a); // SSR alpha holds hit distance, so add rgb
      }
    }
    // selective bloom: only emissive surfaces (lamps, signs, lit windows) glow,
    // so the bright daytime sky doesn't wash out the image
    let out = col;
    if (glowSrc) {
      const bl = bloom(glowSrc, 0.4, 0.3, 0.5);
      bl.setResolutionScale(P.bloomScale);
      postNodes.push(bl);
      out = col.add(bl);
    }
    // tone map + sRGB, then the colour grade, fused into the same output pass;
    // vignette + grain after FXAA so the grain isn't smeared (no grain on low)
    const graded = grade.grade(renderOutput(out));
    pipeline.outputNode = grade.finish(P.fxaa ? fxaa(graded) : graded, q !== 'low');
    pipeline.needsUpdate = true;
  }
  applyQuality(quality);
  dynres = new DynamicResolution(renderer, quality, {
    onSuggestDowngrade: (f) => {
      const lo = lowerPreset(quality);
      if (!lo || !started) return;
      applyQuality(lo);
      hud.toast(`graphics → ${lo} (auto, ${Math.round(f)} fps)`);
    },
  });

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  });

  // ---- pause menu -----------------------------------------------------------
  const pause = document.createElement('div');
  pause.className = 'overlay pause gone';
  pause.innerHTML = `
    <h2>PAUSED</h2>
    <div class="menu">
      <button data-a="resume">Resume <span>Esc</span></button>
      <button data-a="time">Time of day <span class="t"></span></button>
      <button data-a="speed">Time flow <span class="f"></span></button>
      <button data-a="weather">Weather <span class="w"></span></button>
      <button data-a="sky">Sky <span class="k"></span></button>
      <button data-a="quality">Graphics <span class="q"></span></button>
      <button data-a="paint">Paint <span class="p"></span></button>
      <button data-a="sound">Sound <span class="s"></span></button>
      <button data-a="reset">Reset car <span>R</span></button>
    </div>
    <div class="keys">
      <span>W / ↑</span><span>Accelerate</span>
      <span>S / ↓</span><span>Brake / reverse</span>
      <span>A D / ← →</span><span>Steer</span>
      <span>Space</span><span>Handbrake drift</span>
      <span>C</span><span>Look back</span>
      <span>[ ]</span><span>Time −/+ 1 hour</span>
      <span>T</span><span>Fast time-lapse</span>
      <span>H</span><span>Hide HUD</span>
      <span>M</span><span>Mute</span>
    </div>`;
  document.body.appendChild(pause);
  let paused = false;
  let timeIdx = 2;
  const flows: [string, number][] = [['Real-ish', 1 / 60], ['Time-lapse', 0.5], ['Frozen', 0]];
  let flowIdx = 0;
  const refreshPause = () => {
    (pause.querySelector('.t') as HTMLElement).textContent = sky.clock;
    (pause.querySelector('.f') as HTMLElement).textContent = flows[flowIdx][0];
    (pause.querySelector('.q') as HTMLElement).textContent = quality;
    (pause.querySelector('.w') as HTMLElement).textContent = WEATHERS[weatherIdx];
    (pause.querySelector('.k') as HTMLElement).textContent = sky.overcast > 0 ? 'overcast' : 'clear';
    (pause.querySelector('.p') as HTMLElement).textContent = PAINTS[car.paintIndex].name;
    (pause.querySelector('.s') as HTMLElement).textContent = audio?.muted ? 'off' : 'on';
  };
  const setPaused = (p: boolean) => {
    paused = p;
    pause.classList.toggle('gone', !p);
    audio?.setPaused(p);
    refreshPause();
  };
  const setFlow = (i: number) => {
    flowIdx = i;
    sky.speed = flows[i][1];
  };
  const resetCar = () => {
    const r = city.nearestRoad(car.pos.x, car.pos.z);
    const yaw = r.yaw === 0
      ? (Math.cos(car.yaw) >= 0 ? 0 : Math.PI)
      : (Math.sin(car.yaw) >= 0 ? Math.PI / 2 : -Math.PI / 2);
    car.place(r.x, r.z, yaw);
    chase.snap(car);
  };
  pause.addEventListener('click', (e) => {
    const a = (e.target as HTMLElement).closest('button')?.dataset.a;
    if (a === 'resume') setPaused(false);
    if (a === 'time') { timeIdx = (timeIdx + 1) % TIMES.length; sky.setHour(TIMES[timeIdx][1]); }
    if (a === 'speed') setFlow((flowIdx + 1) % flows.length);
    if (a === 'quality') applyQuality(PRESET_ORDER[(PRESET_ORDER.indexOf(quality) + 1) % PRESET_ORDER.length]);
    if (a === 'weather') { weatherIdx = (weatherIdx + 1) % 3; weather.setPreset(WEATHERS[weatherIdx]); }
    if (a === 'sky') { sky.overcast = sky.overcast > 0 ? 0 : 1; localStorage.setItem('nt.sky', String(sky.overcast)); }
    if (a === 'paint') car.setPaint(car.paintIndex + 1);
    if (a === 'sound') audio?.toggleMute();
    if (a === 'reset') { resetCar(); setPaused(false); }
    refreshPause();
  });

  // ---- start ---------------------------------------------------------------
  await renderer.compileAsync(scene, camera).catch(() => {});
  // warm-up: compile the MRT / post pipelines behind the title, not on the first driven frame
  pipeline.render();
  goEl.textContent = 'Press Enter or click to drive';
  goEl.classList.remove('wait');
  (title.querySelector('.meta') as HTMLElement).textContent = `v0.2  ·  ${backend}`;
  let started = false;
  const start = () => {
    if (started) return;
    started = true;
    title.classList.add('gone');
    hud.root.classList.remove('hidden');
    audio = new CarAudio();
    audio.resume();
    hud.toast(`${backend} · ${quality}`);
  };
  title.addEventListener('click', start);
  addEventListener('keydown', (e) => { if (e.code === 'Enter') start(); });

  let driftScore = 0, driftIdle = 0, driftTotal = 0;

  const clock = new THREE.Timer();
  const life = new PageLifecycle(renderer, {
    onHide: () => { if (started && !paused) setPaused(true); },
    onShow: () => clock.reset(),
  });
  life.setLoop(() => {
    clock.update();
    const rawDt = clock.getDelta();
    const dt = capDt(rawDt);
    const t = clock.getElapsed();

    input.update();
    if (started) {
      if (input.hit('Escape')) setPaused(!paused);
      if (input.hit('KeyM')) hud.toast(audio?.toggleMute() ? 'sound off' : 'sound on');
      if (input.hit('KeyP')) hud.toast(car.setPaint(car.paintIndex + 1));
      if (input.hit('KeyG')) car.toggleGlow();
      if (input.hit('KeyH')) hud.toggle();
      if (input.hit('KeyR')) resetCar();
      if (input.hit('BracketLeft')) { sky.setHour(sky.hour - 1); hud.toast(sky.clock); }
      if (input.hit('BracketRight')) { sky.setHour(sky.hour + 1); hud.toast(sky.clock); }
      if (input.hit('KeyT')) { setFlow(flowIdx === 1 ? 0 : 1); hud.toast(flows[flowIdx][0]); }
    }

    if (started && !paused) {
      const steps = Math.ceil(dt / (1 / 120));
      car.impact = 0;
      for (let i = 0; i < steps; i++) { car.update(dt / steps, input, city); traffic.collide(car); props.collideCar(car); }
    }
    car.setNight(sky.day);
    car.sync(car.braking || (input.brake > 0 && car.vLong > 0.5));
    city.update(t);
    if (!paused) traffic.update(dt, t, car);
    traffic.setNight(sky.day);
    if (!paused) {
      sky.update(dt, camera.position);
      weather.setHeadlight(car.pos, car.yaw, 1 - sky.day);
      weather.update(dt, camera.position);
      weather.applyAtmosphere(scene, sky.sun);
    }
    enforceFog(scene, quality);
    culler.update(camera.position);
    // exposure + grade follow the light (DayNight derives exposure from sun/sky/ambient levels)
    sky.weatherOvercast = weather.skyDim / 0.85;
    renderer.toneMappingExposure = sky.exposure;
    grade.update(sky.day, sky.golden, sky.night, sky.cloud);

    if (started) {
      chase.update(dt, car, input.lookBack);
    } else {
      const a = t * 0.1 + 2.2;
      const p = car.root.position;
      camera.position.set(p.x + Math.sin(a) * 9, 2.2, p.z + Math.cos(a) * 9);
      camera.lookAt(p.x, 0.9, p.z);
    }
    props.update(camera.position);

    if (started && !paused) {
      const driftOn = car.drift > 0.3 && car.slip > 0.22 && car.speed > 10;
      if (driftOn) {
        driftScore += car.speed * car.slip * dt * 12;
        driftIdle = 0;
      } else if (driftScore > 0 && (driftIdle += dt) > 1.6) {
        driftTotal += driftScore;
        if (driftScore > 50) hud.toast(`+${Math.round(driftScore).toLocaleString()} drift`);
        driftScore = 0;
      }
      if (car.impact > 6 && driftScore > 0) { hud.toast('drift lost'); driftScore = 0; }
      audio?.update(car.rpm, input.throttle, car.drift > 0.1 ? car.slip : car.slip * 0.4, car.speed);

      hud.update(dt, {
        kmh: car.speed * 3.6, gear: car.gear, rpm: car.rpm, drift: driftScore, driftOn,
        stats: `${sky.clock}  ·  ${Math.round(stats.fps)} FPS  ·  ${backend.toUpperCase()}  ·  ${quality.toUpperCase()}`,
      });
    }

    input.endFrame();
    pipeline.render();
    stats.update(rawDt);
    if (started && !paused) dynres!.update(rawDt);
    if (stats.overlayVisible) stats.note = `${quality} · scale ${dynres!.scale.toFixed(2)} · ${backend}\n${tier.gpu.slice(0, 60)}`;
  });

  Object.assign(window, { __nt: { props, traffic, weather, renderer, stats, culler, tier, scene, car, city, camera, sky, applyQuality, grade } });
}

boot().catch((err) => {
  console.error(err);
  goEl.textContent = 'Could not start the renderer';
  goEl.classList.add('wait');
  const e = document.createElement('div');
  e.className = 'err';
  e.textContent = `${err?.message ?? err}. Try an up-to-date Chrome or Edge with hardware acceleration enabled.`;
  title.appendChild(e);
});
