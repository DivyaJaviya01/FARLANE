import * as THREE from 'three/webgpu';

export type RGB = [number, number, number];
/** Facade parameters, stored per vertex: floor height (m), bay width (m), window width 0..1, seed */
export type Fac = [number, number, number, number];

export interface BoxOpts {
  side?: RGB;
  top?: RGB;
  fac?: Fac;
  bottom?: boolean;
  noTop?: boolean;
}

const NO_FAC: Fac = [3.5, 3, 0, 0];

/**
 * Accumulates boxes into one BufferGeometry so a whole city layer is a single
 * draw call. UVs are in metres (u runs around the building, v = height), so
 * shaders can place windows and tile textures at real-world scale.
 */
export class GeoBuilder {
  private pos: number[] = [];
  private nor: number[] = [];
  private uv: number[] = [];
  private col: number[] = [];
  private fac: number[] = [];
  private idx: number[] = [];

  quad(v: number[][], n: number[], uvs: number[][], c: RGB, f: Fac = NO_FAC) {
    const base = this.pos.length / 3;
    for (let i = 0; i < 4; i++) {
      this.pos.push(v[i][0], v[i][1], v[i][2]);
      this.nor.push(n[0], n[1], n[2]);
      this.uv.push(uvs[i][0], uvs[i][1]);
      this.col.push(c[0], c[1], c[2]);
      this.fac.push(f[0], f[1], f[2], f[3]);
    }
    this.idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }

  box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, o: BoxOpts = {}) {
    const side = o.side ?? [1, 1, 1];
    const top = o.top ?? side;
    const f = o.fac ?? NO_FAC;
    const wall = (p: number[], ax: number[], L: number, n: number[], u: number) => {
      const p1 = [p[0] + ax[0] * L, y0, p[2] + ax[2] * L];
      this.quad(
        [[p[0], y0, p[2]], p1, [p1[0], y1, p1[2]], [p[0], y1, p[2]]], n,
        [[u, y0], [u + L, y0], [u + L, y1], [u, y1]], side, f,
      );
    };
    const w = x1 - x0, d = z1 - z0;
    wall([x0, y0, z1], [1, 0, 0], w, [0, 0, 1], 0);
    wall([x1, y0, z1], [0, 0, -1], d, [1, 0, 0], w);
    wall([x1, y0, z0], [-1, 0, 0], w, [0, 0, -1], w + d);
    wall([x0, y0, z0], [0, 0, 1], d, [-1, 0, 0], 2 * w + d);
    if (!o.noTop) {
      this.quad(
        [[x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0]], [0, 1, 0],
        [[x0, z1], [x1, z1], [x1, z0], [x0, z0]], top, f,
      );
    }
    if (o.bottom) {
      this.quad(
        [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]], [0, -1, 0],
        [[x0, z0], [x1, z0], [x1, z1], [x0, z1]], top, f,
      );
    }
  }

  /** Flat rectangle facing up, UVs in world metres. */
  flat(x0: number, z0: number, x1: number, z1: number, y: number, c: RGB = [1, 1, 1]) {
    this.quad(
      [[x0, y, z1], [x1, y, z1], [x1, y, z0], [x0, y, z0]], [0, 1, 0],
      [[x0, z1], [x1, z1], [x1, z0], [x0, z0]], c,
    );
  }

  get empty() {
    return this.idx.length === 0;
  }

  build() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.nor, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(this.uv, 2));
    g.setAttribute('color', new THREE.Float32BufferAttribute(this.col, 3));
    g.setAttribute('fac', new THREE.Float32BufferAttribute(this.fac, 4));
    g.setIndex(this.idx);
    g.computeBoundingSphere();
    g.computeBoundingBox();
    return g;
  }
}
