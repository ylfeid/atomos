import { cross, invert, lookAt, multiply, norm, perspective, sub, transformPoint, type Vec3 } from './math.ts';

export interface Pose {
  target: Vec3;
  yaw: number;
  pitch: number;
  distance: number;
}

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);

export class OrbitCamera {
  pose: Pose = { target: [0, 0, 0], yaw: 0.6, pitch: 0.35, distance: 12 };
  fov = (30 * Math.PI) / 180;
  aspect = 16 / 9;
  private from: Pose | null = null;
  private to: Pose | null = null;
  private t0 = 0;
  private dur = 0;

  eye(): Vec3 {
    const { target, yaw, pitch, distance } = this.pose;
    return [target[0] + distance * Math.cos(pitch) * Math.sin(yaw), target[1] + distance * Math.sin(pitch), target[2] + distance * Math.cos(pitch) * Math.cos(yaw)];
  }

  update(now: number) {
    if (!this.from || !this.to) return false;
    const t = Math.min(1, (now - this.t0) / this.dur);
    const k = ease(t);
    const lerp = (a: number, b: number) => a + (b - a) * k;
    let dy = this.to.yaw - this.from.yaw;
    dy -= Math.PI * 2 * Math.round(dy / (Math.PI * 2));
    this.pose = {
      target: [lerp(this.from.target[0], this.to.target[0]), lerp(this.from.target[1], this.to.target[1]), lerp(this.from.target[2], this.to.target[2])],
      yaw: this.from.yaw + dy * k,
      pitch: lerp(this.from.pitch, this.to.pitch),
      distance: Math.exp(lerp(Math.log(this.from.distance), Math.log(this.to.distance))),
    };
    if (t >= 1) this.from = this.to = null;
    return true;
  }

  animateTo(p: Pose, ms = 700) {
    if (ms <= 0) {
      this.pose = { ...p, target: [...p.target] as Vec3 };
      this.from = this.to = null;
      return;
    }
    this.from = { ...this.pose, target: [...this.pose.target] as Vec3 };
    this.to = { ...p, target: [...p.target] as Vec3 };
    this.t0 = performance.now();
    this.dur = ms;
  }

  get animating() {
    return this.from !== null;
  }

  orbit(dx: number, dy: number) {
    this.from = this.to = null;
    this.pose.yaw -= dx * 0.008;
    this.pose.pitch = Math.max(-1.5, Math.min(1.5, this.pose.pitch + dy * 0.008));
  }

  pan(dx: number, dy: number, h: number) {
    this.from = this.to = null;
    const { right, up } = this.basis();
    const s = (2 * this.pose.distance * Math.tan(this.fov / 2)) / h;
    for (let i = 0; i < 3; i++) this.pose.target[i] += (-right[i] * dx + up[i] * dy) * s;
  }

  zoom(factor: number) {
    this.from = this.to = null;
    this.pose.distance = Math.max(2, Math.min(200, this.pose.distance * factor));
  }

  basis() {
    const e = this.eye();
    const forward = norm(sub(this.pose.target, e));
    const right = norm(cross(forward, [0, 1, 0]));
    const up = cross(right, forward);
    return { forward, right, up };
  }

  matrices() {
    const view = lookAt(this.eye(), this.pose.target, [0, 1, 0]);
    const near = Math.max(0.05, this.pose.distance * 0.02);
    const proj = perspective(this.fov, this.aspect, near, this.pose.distance * 20 + 100);
    return { view, proj, viewProj: multiply(proj, view) };
  }

  ray(x: number, y: number, w: number, h: number): { origin: Vec3; dir: Vec3 } {
    const inv = invert(this.matrices().viewProj);
    const nx = (x / w) * 2 - 1;
    const ny = 1 - (y / h) * 2;
    const a = transformPoint(inv, [nx, ny, 0]);
    const b = transformPoint(inv, [nx, ny, 1]);
    return { origin: a, dir: norm(sub(b, a)) };
  }

  project(p: Vec3, w: number, h: number): [number, number, number] {
    const q = transformPoint(this.matrices().viewProj, p);
    return [((q[0] + 1) / 2) * w, ((1 - q[1]) / 2) * h, q[2]];
  }
}
