// Minimal DOM HUD. Updated at ~20 Hz, not every frame.

const html = String.raw;

export class Hud {
  root: HTMLElement;
  private speed: HTMLElement;
  private gear: HTMLElement;
  private rpm: HTMLElement;
  private drift: HTMLElement;
  private driftVal: HTMLElement;
  private stats: HTMLElement;
  private toastEl: HTMLElement;
  private toastT = 0;
  private acc = 0;

  constructor(parent: HTMLElement) {
    this.root = document.createElement('div');
    this.root.className = 'hud';
    this.root.innerHTML = html`
      <div class="hud-brand"><span>NEON TIDE</span><small>HARBOUR DISTRICT</small></div>
      <div class="hud-stats"></div>
      <div class="hud-drift"><small>DRIFT</small><b>0</b></div>
      <div class="hud-toast"></div>
      <div class="hud-keys">
        <span><kbd>W A S D</kbd> drive</span><span><kbd>Space</kbd> drift</span>
        <span><kbd>C</kbd> look back</span><span><kbd>P</kbd> paint</span>
        <span><kbd>R</kbd> reset</span><span><kbd>Esc</kbd> pause</span>
      </div>
      <div class="hud-speedo">
        <div class="rpm"><i></i></div>
        <div class="row"><b class="spd">0</b><div class="side"><span class="gear">N</span><small>KM/H</small></div></div>
      </div>`;
    parent.appendChild(this.root);
    const q = (s: string) => this.root.querySelector(s) as HTMLElement;
    this.speed = q('.spd');
    this.gear = q('.gear');
    this.rpm = q('.rpm i');
    this.drift = q('.hud-drift');
    this.driftVal = q('.hud-drift b');
    this.stats = q('.hud-stats');
    this.toastEl = q('.hud-toast');
    setTimeout(() => q('.hud-keys').classList.add('fade'), 12000);
  }

  toast(text: string) {
    this.toastEl.textContent = text;
    this.toastEl.classList.add('on');
    this.toastT = 1.8;
  }

  toggle() {
    this.root.classList.toggle('hidden');
  }

  update(dt: number, s: { kmh: number; gear: number; rpm: number; drift: number; driftOn: boolean; stats: string }) {
    if (this.toastT > 0 && (this.toastT -= dt) <= 0) this.toastEl.classList.remove('on');
    this.acc += dt;
    if (this.acc < 0.05) return;
    this.acc = 0;
    this.speed.textContent = String(Math.round(s.kmh));
    this.gear.textContent = s.gear === 0 ? 'R' : s.kmh < 1 ? 'N' : String(s.gear);
    this.rpm.style.transform = `scaleX(${s.rpm.toFixed(3)})`;
    this.rpm.classList.toggle('red', s.rpm > 0.9);
    this.drift.classList.toggle('on', s.drift > 0);
    this.drift.classList.toggle('live', s.driftOn);
    this.driftVal.textContent = Math.round(s.drift).toLocaleString();
    this.stats.textContent = s.stats;
  }
}
