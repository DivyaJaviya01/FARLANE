import * as THREE from 'three/webgpu';
import type { Car } from './car';

const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

/** Spring-ish chase camera. Lags the car's heading so drifts show the car's side. */
export class ChaseCam {
  private yaw = 0;
  private h = 2.2;
  private shake = 0;
  private look = new THREE.Vector3();

  constructor(public cam: THREE.PerspectiveCamera) {}

  snap(car: Car) {
    this.yaw = car.yaw;
  }

  update(dt: number, car: Car, lookBack: boolean) {
    const speed = car.speed;
    // follow the direction of travel a little when sliding
    const travel = speed > 3 ? Math.atan2(car.vx, car.vz) : car.yaw;
    const fwdMoving = car.vLong > -1;
    const target = fwdMoving ? car.yaw + wrap(travel - car.yaw) * 0.35 : car.yaw;
    this.yaw += wrap(target - this.yaw) * (1 - Math.exp(-4.5 * dt));

    const dist = 6.4 + Math.min(speed, 70) * 0.03;
    this.h += (2.05 + speed * 0.005 - this.h) * (1 - Math.exp(-3 * dt));
    let dx = Math.sin(this.yaw), dz = Math.cos(this.yaw);
    if (lookBack) { dx = -Math.sin(car.yaw); dz = -Math.cos(car.yaw); }

    const p = car.root.position;
    this.cam.position.set(p.x - dx * dist, p.y + this.h, p.z - dz * dist);
    this.look.set(p.x + dx * 3, p.y + 1.05, p.z + dz * 3);

    // impact + high-speed shake
    this.shake = Math.max(this.shake * Math.exp(-6 * dt), Math.min(1, car.impact / 20));
    const s = this.shake * 0.25 + Math.max(0, speed - 45) * 0.0012;
    if (s > 0) {
      const t = performance.now() * 0.03;
      this.cam.position.x += Math.sin(t * 1.7) * s;
      this.cam.position.y += Math.sin(t * 2.3) * s * 0.6;
    }
    this.cam.lookAt(this.look);

    const fov = 62 + Math.min(1, speed / 70) * 16;
    if (Math.abs(fov - this.cam.fov) > 0.05) {
      this.cam.fov += (fov - this.cam.fov) * (1 - Math.exp(-3 * dt));
      this.cam.updateProjectionMatrix();
    }
  }
}
