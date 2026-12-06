import type { Atom } from './basis.ts';
import { ISOTOPE_MASS, IR_KM_MOL } from './elements.ts';
import { eigh } from './linalg.ts';

type Evaluate = (atoms: Atom[]) => Promise<{ gradient: Float64Array; dipole: [number, number, number] }>;

const EH = 4.3597447222071e-18;
const A0 = 5.29177210903e-11;
const AMU = 1.6605390666e-27;
const C_CM = 2.99792458e10;
export const FREQ_CM = Math.sqrt(EH / (A0 * A0 * AMU)) / (2 * Math.PI * C_CM);

export interface Mode {
  frequency: number;
  intensity: number;
  displacement: Float64Array;
  reducedMass: number;
}

export interface Vibrations {
  hessian: Float64Array;
  dipoleDerivative: Float64Array;
  modes: Mode[];
  linear: boolean;
}

const clone = (atoms: Atom[]): Atom[] => atoms.map((a) => ({ z: a.z, xyz: [...a.xyz] as [number, number, number] }));

export const isLinear = (atoms: Atom[]) => {
  if (atoms.length < 3) return true;
  const a = atoms[0].xyz, b = atoms[1].xyz;
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const lu = Math.hypot(...u);
  for (const at of atoms.slice(2)) {
    const w = [at.xyz[0] - a[0], at.xyz[1] - a[1], at.xyz[2] - a[2]];
    const cx = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    if (Math.hypot(...cx) / lu > 1e-4) return false;
  }
  return true;
};

export const hessianFD = async (atoms: Atom[], evaluate: Evaluate, h = 2.5e-3, onProgress?: (k: number, n: number) => void) => {
  const N = 3 * atoms.length;
  const H = new Float64Array(N * N);
  const dmu = new Float64Array(N * 3);
  for (let i = 0; i < N; i++) {
    const p = clone(atoms), m = clone(atoms);
    p[Math.floor(i / 3)].xyz[i % 3] += h;
    m[Math.floor(i / 3)].xyz[i % 3] -= h;
    const gp = await evaluate(p);
    const gm = await evaluate(m);
    for (let j = 0; j < N; j++) H[i * N + j] = (gp.gradient[j] - gm.gradient[j]) / (2 * h);
    for (let c = 0; c < 3; c++) dmu[i * 3 + c] = (gp.dipole[c] - gm.dipole[c]) / (2 * h);
    onProgress?.(i + 1, N);
  }
  for (let i = 0; i < N; i++)
    for (let j = 0; j < i; j++) {
      const v = 0.5 * (H[i * N + j] + H[j * N + i]);
      H[i * N + j] = H[j * N + i] = v;
    }
  return { H, dmu };
};

export const normalModes = (atoms: Atom[], H: Float64Array, dmu: Float64Array, masses = atoms.map((a) => ISOTOPE_MASS[a.z])): Vibrations => {
  const n = atoms.length;
  const N = 3 * n;
  const sm = new Float64Array(N);
  for (let i = 0; i < N; i++) sm[i] = Math.sqrt(masses[Math.floor(i / 3)]);
  const Hm = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) Hm[i * N + j] = H[i * N + j] / (sm[i] * sm[j]);

  const M = masses.reduce((s, m) => s + m, 0);
  const com = [0, 1, 2].map((c) => atoms.reduce((s, a, k) => s + masses[k] * a.xyz[c], 0) / M);
  const vecs: Float64Array[] = [];
  for (let c = 0; c < 3; c++) {
    const v = new Float64Array(N);
    for (let k = 0; k < n; k++) v[3 * k + c] = sm[3 * k];
    vecs.push(v);
  }
  for (let c = 0; c < 3; c++) {
    const v = new Float64Array(N);
    for (let k = 0; k < n; k++) {
      const r = atoms[k].xyz.map((x, d) => x - com[d]);
      const e = [0, 0, 0];
      e[c] = 1;
      const x = [e[1] * r[2] - e[2] * r[1], e[2] * r[0] - e[0] * r[2], e[0] * r[1] - e[1] * r[0]];
      for (let d = 0; d < 3; d++) v[3 * k + d] = x[d] * sm[3 * k];
    }
    vecs.push(v);
  }
  const basis: Float64Array[] = [];
  for (const v of vecs) {
    const u = Float64Array.from(v);
    for (const b of basis) {
      let d = 0;
      for (let i = 0; i < N; i++) d += u[i] * b[i];
      for (let i = 0; i < N; i++) u[i] -= d * b[i];
    }
    const l = Math.hypot(...u);
    if (l > 1e-6) basis.push(u.map((x) => x / l));
  }
  const P = new Float64Array(N * N);
  for (let i = 0; i < N; i++) P[i * N + i] = 1;
  for (const b of basis) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) P[i * N + j] -= b[i] * b[j];
  const PH = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let k = 0; k < N; k++) {
    const p = P[i * N + k];
    if (p === 0) continue;
    for (let j = 0; j < N; j++) PH[i * N + j] += p * Hm[k * N + j];
  }
  const Hp = new Float64Array(N * N);
  for (let i = 0; i < N; i++) for (let k = 0; k < N; k++) {
    const v = PH[i * N + k];
    if (v === 0) continue;
    for (let j = 0; j < N; j++) Hp[i * N + j] += v * P[k * N + j];
  }
  for (const b of basis) for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) Hp[i * N + j] += 1e6 * b[i] * b[j];
  const { w, v } = eigh(Hp, N);
  const nvib = N - basis.length;
  const modes: Mode[] = [];
  for (let k = 0; k < nvib; k++) {
    const lam = w[k];
    const freq = Math.sign(lam) * Math.sqrt(Math.abs(lam)) * FREQ_CM;
    const L = new Float64Array(N);
    for (let i = 0; i < N; i++) L[i] = v[i * N + k];
    const x = L.map((l, i) => l / sm[i]);
    const nx = Math.hypot(...x);
    const reduced = 1 / (nx * nx);
    const dQ = [0, 0, 0];
    for (let i = 0; i < N; i++) for (let c = 0; c < 3; c++) dQ[c] += dmu[i * 3 + c] * x[i];
    const intensity = IR_KM_MOL * (dQ[0] ** 2 + dQ[1] ** 2 + dQ[2] ** 2);
    modes.push({ frequency: freq, intensity, displacement: x.map((q) => q / nx), reducedMass: reduced });
  }
  modes.sort((a, b) => a.frequency - b.frequency);
  return { hessian: H, dipoleDerivative: dmu, modes, linear: basis.length === 5 };
};

export const vibrate = async (atoms: Atom[], evaluate: Evaluate, h?: number, onProgress?: (k: number, n: number) => void) => {
  const { H, dmu } = await hessianFD(atoms, evaluate, h, onProgress);
  return normalModes(atoms, H, dmu);
};
