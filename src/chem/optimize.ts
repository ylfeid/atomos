import type { Atom } from './basis.ts';
import { COVALENT_RADIUS, BOHR } from './elements.ts';
import { eigh } from './linalg.ts';

export interface OptStep {
  atoms: Atom[];
  energy: number;
  gmax: number;
  grms: number;
}

export interface OptOptions {
  gmax?: number;
  grms?: number;
  maxSteps?: number;
  trust?: number;
  onStep?: (s: OptStep) => void | Promise<void>;
  shouldStop?: () => boolean;
}

type Evaluate = (atoms: Atom[]) => Promise<{ energy: number; gradient: Float64Array }>;

const clone = (atoms: Atom[]): Atom[] => atoms.map((a) => ({ z: a.z, xyz: [...a.xyz] as [number, number, number] }));

export const bonded = (atoms: Atom[], i: number, j: number) => {
  const a = atoms[i].xyz, b = atoms[j].xyz;
  const r = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) * BOHR;
  return r < 1.3 * (COVALENT_RADIUS[atoms[i].z] + COVALENT_RADIUS[atoms[j].z]);
};

export const modelHessian = (atoms: Atom[]): Float64Array => {
  const n = atoms.length;
  const N = 3 * n;
  const H = new Float64Array(N * N);
  const add = (b: Map<number, number>, k: number) => {
    for (const [i, bi] of b) for (const [j, bj] of b) H[i * N + j] += k * bi * bj;
  };
  const vec = (i: number, j: number) => {
    const a = atoms[i].xyz, b = atoms[j].xyz;
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const r = Math.hypot(d[0], d[1], d[2]);
    return { u: d.map((x) => x / r), r };
  };
  const bonds: [number, number][] = [];
  for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) if (bonded(atoms, i, j)) bonds.push([i, j]);
  if (bonds.length === 0 && n === 2) bonds.push([1, 0]);
  for (const [i, j] of bonds) {
    const { u } = vec(i, j);
    const b = new Map<number, number>();
    for (let c = 0; c < 3; c++) {
      b.set(3 * j + c, u[c]);
      b.set(3 * i + c, -u[c]);
    }
    add(b, 0.45);
  }
  for (let v = 0; v < n; v++) {
    const nb = bonds.filter(([i, j]) => i === v || j === v).map(([i, j]) => (i === v ? j : i));
    for (let x = 0; x < nb.length; x++)
      for (let y = 0; y < x; y++) {
        const { u: u1, r: r1 } = vec(v, nb[x]);
        const { u: u2, r: r2 } = vec(v, nb[y]);
        const cos = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
        const sin = Math.sqrt(Math.max(1e-8, 1 - cos * cos));
        if (sin < 1e-3) continue;
        const b = new Map<number, number>();
        for (let c = 0; c < 3; c++) {
          const ba = (cos * u1[c] - u2[c]) / (r1 * sin);
          const bc = (cos * u2[c] - u1[c]) / (r2 * sin);
          b.set(3 * nb[x] + c, ba);
          b.set(3 * nb[y] + c, bc);
          b.set(3 * v + c, -ba - bc);
        }
        add(b, 0.16);
      }
  }
  for (let k = 0; k < N; k++) H[k * N + k] += 0.02;
  return H;
};

export const optimize = async (atoms0: Atom[], evaluate: Evaluate, opts: OptOptions = {}) => {
  const gTol = opts.gmax ?? 4.5e-4;
  const rTol = opts.grms ?? 3e-4;
  const maxSteps = opts.maxSteps ?? 100;
  let trust = opts.trust ?? 0.3;
  const n = atoms0.length;
  const N = 3 * n;
  let atoms = clone(atoms0);
  let { energy, gradient } = await evaluate(atoms);
  let B = modelHessian(atoms);
  const steps: OptStep[] = [];
  const stats = (g: Float64Array) => {
    let m = 0, s = 0;
    for (const v of g) {
      m = Math.max(m, Math.abs(v));
      s += v * v;
    }
    return { gmax: m, grms: Math.sqrt(s / g.length) };
  };
  let st = stats(gradient);
  steps.push({ atoms: clone(atoms), energy, ...st });
  await opts.onStep?.(steps[0]);
  let converged = st.gmax < gTol && st.grms < rTol;
  for (let it = 0; it < maxSteps && !converged; it++) {
    if (opts.shouldStop?.()) break;
    const { w, v } = eigh(B, N);
    const dx = new Float64Array(N);
    for (let k = 0; k < N; k++) {
      let gk = 0;
      for (let i = 0; i < N; i++) gk += v[i * N + k] * gradient[i];
      const lam = Math.max(Math.abs(w[k]), 0.01);
      for (let i = 0; i < N; i++) dx[i] -= (v[i * N + k] * gk) / lam;
    }
    let len = Math.hypot(...dx);
    if (len > trust) {
      for (let i = 0; i < N; i++) dx[i] *= trust / len;
      len = trust;
    }
    const trial = clone(atoms);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) trial[i].xyz[c] += dx[3 * i + c];
    const next = await evaluate(trial);
    let pred = 0;
    for (let i = 0; i < N; i++) {
      pred += gradient[i] * dx[i];
      let bd = 0;
      for (let j = 0; j < N; j++) bd += B[i * N + j] * dx[j];
      pred += 0.5 * dx[i] * bd;
    }
    const actual = next.energy - energy;
    const ratio = pred !== 0 ? actual / pred : 1;
    if (actual > 1e-8 && len > 1e-4) {
      if (len < 0.05) B = modelHessian(atoms);
      trust = len * 0.4;
      continue;
    }
    if (ratio > 0.75 && len > 0.8 * trust) trust = Math.min(0.5, trust * 1.5);
    else if (ratio < 0.25) trust = Math.max(0.02, trust * 0.5);
    const y = next.gradient.map((g, i) => g - gradient[i]);
    let sy = 0;
    for (let i = 0; i < N; i++) sy += dx[i] * y[i];
    const Bs = new Float64Array(N);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) Bs[i] += B[i * N + j] * dx[j];
    let sBs = 0;
    for (let i = 0; i < N; i++) sBs += dx[i] * Bs[i];
    if (sy > 1e-10 && sBs > 1e-10)
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) B[i * N + j] += (y[i] * y[j]) / sy - (Bs[i] * Bs[j]) / sBs;
    atoms = trial;
    energy = next.energy;
    gradient = next.gradient;
    st = stats(gradient);
    const step = { atoms: clone(atoms), energy, ...st };
    steps.push(step);
    await opts.onStep?.(step);
    converged = st.gmax < gTol && st.grms < rTol;
  }
  return { atoms, energy, gradient, converged, steps };
};
