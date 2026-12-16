import * as THREE from 'three/webgpu';
import {
  Fn, uniform, vec3, vec4, float, luminance, mix, pow, max, clamp, smoothstep, screenUV, screenCoordinate, hash, time, fract,
} from 'three/tsl';

const GAIN_GOLD = new THREE.Color(1.03, 0.99, 0.93), GAIN_COOL = new THREE.Color(0.985, 1.0, 1.02);

/**
 * Filmic colour grade, applied in display space (after tone mapping + sRGB).
 * Everything here is inlined into the existing output pass, so it costs no
 * extra render target: grade() goes before FXAA, finish() (vignette + grain)
 * after it, so the grain stays crisp.
 *
 * Contrast pivot, highlight shoulder and vignette shape adapted from the
 * display 'develop' pass in Strada (MIT, github.com/Leonxlnx/Strada); tuning is ours.
 */
export class Grade {
  // lift / gamma / gain (per channel) and saturation
  readonly lift = uniform(new THREE.Vector3());
  readonly gamma = uniform(new THREE.Vector3(1, 1, 1));
  readonly gain = uniform(new THREE.Vector3(1, 1, 1));
  readonly saturation = uniform(0.9);
  /** linear contrast around a low pivot: AgX alone is quite flat */
  readonly contrast = uniform(1.08);
  // split toning: tints added to shadows / highlights, balance shifts the pivot
  readonly shadowTint = uniform(new THREE.Vector3());
  readonly highTint = uniform(new THREE.Vector3());
  readonly vignette = uniform(0.13);
  readonly grain = uniform(0.018);

  private c = new THREE.Color();

  /** Lift/gamma/gain, saturation and split toning on a display-space colour. */
  grade(input: any) {
    return Fn(() => {
      const c = vec3(input.rgb).toVar();
      // lift raises blacks, gain scales whites, gamma bends the mids
      c.assign(c.mul(this.gain.sub(this.lift)).add(this.lift));
      c.assign(pow(max(c, 0.0), vec3(1).div(this.gamma)));
      c.assign(c.sub(0.345).mul(this.contrast).add(0.35));
      const l = luminance(c);
      c.assign(mix(vec3(l), c, this.saturation));
      // split toning: cool shadows, warm highlights, faded towards the extremes
      const sh = smoothstep(0.55, 0.0, l).mul(smoothstep(0.0, 0.08, l));
      const hi = smoothstep(0.35, 0.95, l);
      c.addAssign(this.shadowTint.mul(sh).add(this.highTint.mul(hi)));
      // soft shoulder: compress luminance above ~0.75 without shifting hue
      const b = luminance(c);
      const ex = max(b.sub(0.75), 0.0);
      const comp = ex.mul(0.32).div(ex.mul(0.78).add(0.32));
      c.mulAssign(float(1).sub(ex.sub(comp).mul(0.85).div(max(b, 0.001))));
      return vec4(clamp(c, 0.0, 1.0), input.a);
    })();
  }

  /** Vignette + film grain (grain off when `grain` is false: low preset). */
  finish(input: any, grain: boolean) {
    return Fn(() => {
      const c = vec3(input.rgb).toVar();
      const d = screenUV.sub(0.5).mul(vec3(1.25, 1.0, 0).xy);
      // centre lifted a hair, corners fall off quadratically
      c.mulAssign(float(1.02).sub(d.dot(d).mul(this.vignette).mul(2.0)).max(0.0));
      if (grain) {
        // luma-weighted, strongest in the mids, re-seeded every frame
        const n = hash(screenCoordinate.x.add(screenCoordinate.y.mul(4096.0)).add(fract(time.mul(7.13)).mul(1e5))).sub(0.5);
        const l = luminance(c);
        c.addAssign(n.mul(this.grain).mul(float(1).sub(l.sub(0.45).abs().mul(1.4)).max(0.25)));
      }
      return vec4(c, input.a);
    })();
  }

  /**
   * Time-of-day look. day/golden/night/overcast are 0..1 from DayNight.
   * Original tuning: soft cool shadows, gently warm highlights, a touch of fade.
   */
  update(day: number, golden: number, night: number, overcast: number) {
    const L = THREE.MathUtils.lerp;
    const g = golden * day; // golden only while the sun is up
    // saturation: slightly muted by day, more muted under cloud, richer at golden hour/night neon
    this.saturation.value = L(L(0.9, 1.0, g), 1.02, night) - 0.14 * overcast * day;
    // lift: faint blue-ish fade in the blacks
    this.lift.value.set(0.012, 0.016, 0.026).multiplyScalar(1 - 0.4 * night);
    // gain: warm whites at golden hour, neutral-cool under cloud and at night
    this.c.setRGB(1, 0.995, 0.985)
      .lerp(GAIN_GOLD, g)
      .lerp(GAIN_COOL, Math.max(overcast * day, night * 0.6));
    this.gain.value.set(this.c.r, this.c.g, this.c.b);
    this.gamma.value.set(1.0, 1.0, 1.01).multiplyScalar(L(1.02, 1.06, night));
    // split toning
    const sh = 0.018 + 0.01 * night + 0.006 * overcast;
    this.shadowTint.value.set(-0.6 * sh, 0.05 * sh, sh);
    const hi = 0.014 * (1 - night) * (1 - 0.6 * overcast) + 0.02 * g;
    this.highTint.value.set(hi, hi * 0.45, -hi * 0.55);
    this.contrast.value = L(1.09, 1.05, night) - 0.03 * overcast * day;
    this.vignette.value = L(0.13, 0.19, night);
    this.grain.value = L(0.014, 0.024, night);
  }
}
