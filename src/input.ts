// Keyboard + gamepad input. Continuous axes are read every frame; one-shot
// presses are consumed with `hit()`.

const BLOCK = new Set(['Space', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Tab']);

export class Input {
  private keys = new Set<string>();
  private pressed = new Set<string>();
  private padPrev: boolean[] = [];

  throttle = 0;
  brake = 0;
  steer = 0; // -1 left .. +1 right
  handbrake = false;
  lookBack = false;

  constructor() {
    addEventListener('keydown', (e) => {
      if (!this.keys.has(e.code)) this.pressed.add(e.code);
      this.keys.add(e.code);
      if (BLOCK.has(e.code)) e.preventDefault();
    });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());
  }

  private down(...codes: string[]) {
    return codes.some((c) => this.keys.has(c));
  }

  /** True once per key press. */
  hit(code: string) {
    const h = this.pressed.has(code);
    this.pressed.delete(code);
    return h;
  }

  update() {
    let thr = this.down('KeyW', 'ArrowUp') ? 1 : 0;
    let brk = this.down('KeyS', 'ArrowDown') ? 1 : 0;
    let str = (this.down('KeyD', 'ArrowRight') ? 1 : 0) - (this.down('KeyA', 'ArrowLeft') ? 1 : 0);
    let hb = this.down('Space');
    let lb = this.down('KeyC');

    const pad = navigator.getGamepads?.()[0];
    if (pad) {
      const ax = pad.axes[0] ?? 0;
      if (Math.abs(ax) > 0.12) str = Math.sign(ax) * ((Math.abs(ax) - 0.12) / 0.88);
      thr = Math.max(thr, pad.buttons[7]?.value ?? 0);
      brk = Math.max(brk, pad.buttons[6]?.value ?? 0);
      hb = hb || !!pad.buttons[0]?.pressed || !!pad.buttons[1]?.pressed;
      lb = lb || !!pad.buttons[3]?.pressed;
      // map a few pad buttons to key presses
      const map: [number, string][] = [[9, 'Escape'], [2, 'KeyR'], [12, 'KeyP']];
      for (const [b, code] of map) {
        const p = !!pad.buttons[b]?.pressed;
        if (p && !this.padPrev[b]) this.pressed.add(code);
        this.padPrev[b] = p;
      }
    }

    this.throttle = thr;
    this.brake = brk;
    this.steer = str;
    this.handbrake = hb;
    this.lookBack = lb;
  }

  endFrame() {
    this.pressed.clear();
  }
}
