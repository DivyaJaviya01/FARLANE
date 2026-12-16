// Tiny synthesized soundscape: engine (two detuned oscillators through a
// low-pass), tyre squeal (band-passed noise) and wind. No audio files needed.

export class CarAudio {
  private ctx: AudioContext;
  private master: GainNode;
  private o1: OscillatorNode;
  private o2: OscillatorNode;
  private lp: BiquadFilterNode;
  private engGain: GainNode;
  private squeal: GainNode;
  private wind: GainNode;
  muted = false;

  constructor() {
    const c = (this.ctx = new AudioContext());
    this.master = c.createGain();
    this.master.gain.value = 0.55;
    this.master.connect(c.destination);

    this.lp = c.createBiquadFilter();
    this.lp.type = 'lowpass';
    this.lp.Q.value = 4;
    this.engGain = c.createGain();
    this.engGain.gain.value = 0.0;
    this.o1 = c.createOscillator();
    this.o1.type = 'sawtooth';
    this.o2 = c.createOscillator();
    this.o2.type = 'square';
    const g2 = c.createGain();
    g2.gain.value = 0.35;
    this.o1.connect(this.lp);
    this.o2.connect(g2).connect(this.lp);
    this.lp.connect(this.engGain).connect(this.master);
    this.o1.start();
    this.o2.start();

    const noise = c.createBuffer(1, c.sampleRate * 2, c.sampleRate);
    const d = noise.getChannelData(0);
    for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1;
    const mk = (type: BiquadFilterType, f: number, q: number) => {
      const src = c.createBufferSource();
      src.buffer = noise;
      src.loop = true;
      const bp = c.createBiquadFilter();
      bp.type = type;
      bp.frequency.value = f;
      bp.Q.value = q;
      const g = c.createGain();
      g.gain.value = 0;
      src.connect(bp).connect(g).connect(this.master);
      src.start();
      return g;
    };
    this.squeal = mk('bandpass', 1500, 6);
    this.wind = mk('lowpass', 500, 0.5);
  }

  resume() {
    if (this.ctx.state !== 'running') this.ctx.resume();
  }

  toggleMute() {
    this.muted = !this.muted;
    this.master.gain.setTargetAtTime(this.muted ? 0 : 0.55, this.ctx.currentTime, 0.05);
    return this.muted;
  }

  setPaused(p: boolean) {
    if (p) this.ctx.suspend();
    else this.ctx.resume();
  }

  update(rpm: number, throttle: number, slip: number, speed: number) {
    const t = this.ctx.currentTime;
    const f = 38 + rpm * 190;
    this.o1.frequency.setTargetAtTime(f, t, 0.03);
    this.o2.frequency.setTargetAtTime(f * 0.5 * 1.01, t, 0.03);
    this.lp.frequency.setTargetAtTime(300 + rpm * 1400 + throttle * 600, t, 0.05);
    this.engGain.gain.setTargetAtTime(0.06 + throttle * 0.07, t, 0.08);
    const sq = speed > 6 ? Math.min(1, Math.max(0, (slip - 0.15) * 2.5)) : 0;
    this.squeal.gain.setTargetAtTime(sq * 0.12, t, 0.06);
    this.wind.gain.setTargetAtTime(Math.min(1, speed / 70) * 0.25, t, 0.2);
  }
}
