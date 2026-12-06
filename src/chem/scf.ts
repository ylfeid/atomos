import { buildBasis, type Atom, type Basis, type BasisData, type BasisName } from './basis.ts';
import { buildPairs, EriStore, finishJK, quartetList, partition, type PairData, type QuartetList } from './eri.ts';
import { congruence, eigh, mul, solve, zeros, type Mat } from './linalg.ts';
import { nuclearRepulsion, oneElectron } from './oneints.ts';

export type Method = 'rhf' | 'uhf';

export interface JK {
  J: Mat;
  K: Mat[];
}

export interface JKBuilder {
  jk(Ds: Mat[]): JK | Promise<JK>;
  gradient2e?(Ds: Mat[]): Promise<Float64Array>;
  stats?: { quartets: number; screened: number; integrals: number };
}

export class LocalJK implements JKBuilder {
  stores: EriStore[];
  pairs: PairData[];
  list: QuartetList;
  stats: { quartets: number; screened: number; integrals: number };
  readonly basis: Basis;
  constructor(basis: Basis, subset?: Int32Array) {
    this.basis = basis;
    const { pairs, Q } = buildPairs(basis);
    this.pairs = pairs;
    this.list = quartetList(basis, Q);
    const ns = basis.shells.length;
    const npair = (ns * (ns + 1)) / 2;
    this.stores = [new EriStore(basis, pairs, this.list, subset)];
    this.stats = {
      quartets: this.list.cost.length,
      screened: (npair * (npair + 1)) / 2 - this.list.cost.length,
      integrals: this.stores[0].values.length,
    };
  }
  jk(Ds: Mat[]): JK {
    const n = this.basis.nbf;
    const Dsum = Ds.length === 1 ? Ds[0] : Ds.reduce((a, b) => a.map((v, k) => v + b[k]));
    const Jl = zeros(n);
    const Kl = Ds.map(() => zeros(n));
    for (const s of this.stores) s.accumulate(Dsum, Ds, Jl, Kl);
    return finishJK(Jl, Kl, n);
  }
}

export { partition };

export interface ScfOptions {
  method?: Method;
  charge?: number;
  multiplicity?: number;
  guess?: 'core' | 'sad' | Mat[];
  maxIter?: number;
  eTol?: number;
  dTol?: number;
  breakSymmetry?: boolean;
  jk?: JKBuilder;
  basisName?: BasisName;
  onIteration?: (it: number, e: number, err: number) => void;
}

export interface ScfResult {
  method: Method;
  energy: number;
  eNuc: number;
  converged: boolean;
  iterations: number;
  strategy: string;
  nalpha: number;
  nbeta: number;
  C: Mat[];
  eps: Float64Array[];
  D: Mat[];
  F: Mat[];
  S: Mat;
  H: Mat;
  nbf: number;
  nmo: number;
  basis: Basis;
  history: number[];
}

const rms = (a: Mat) => {
  let s = 0;
  for (const v of a) s += v * v;
  return Math.sqrt(s / a.length);
};

export const orthogonalizer = (S: Mat, n: number) => {
  const { w, v } = eigh(S, n);
  const keep: number[] = [];
  for (let k = 0; k < n; k++) if (w[k] > 1e-8) keep.push(k);
  if (keep.length === n && w[0] > 1e-6) {
    const X = zeros(n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        let s = 0;
        for (let k = 0; k < n; k++) s += (v[i * n + k] * v[j * n + k]) / Math.sqrt(w[k]);
        X[i * n + j] = s;
      }
    return { X, m: n };
  }
  const m = keep.length;
  const X = zeros(n, m);
  keep.forEach((k, c) => {
    for (let i = 0; i < n; i++) X[i * m + c] = v[i * n + k] / Math.sqrt(w[k]);
  });
  return { X, m };
};

const densityFrom = (C: Mat, n: number, m: number, nocc: number, occ?: Float64Array) => {
  const D = zeros(n);
  for (let k = 0; k < nocc; k++) {
    const f = occ ? occ[k] : 1;
    for (let i = 0; i < n; i++) {
      const ci = C[i * m + k] * f;
      if (ci === 0) continue;
      for (let j = 0; j < n; j++) D[i * n + j] += ci * C[j * m + k];
    }
  }
  return D;
};

const diagonalize = (F: Mat, X: Mat, n: number, m: number) => {
  const Fp = congruence(X, F, n, m);
  const { w, v } = eigh(Fp, m);
  return { C: mul(X, v, n, m, m), eps: w };
};

class Diis {
  private fs: Mat[][] = [];
  private es: Mat[] = [];
  private size: number;
  constructor(size = 8) {
    this.size = size;
  }
  push(F: Mat[], err: Mat) {
    this.fs.push(F.map((f) => Float64Array.from(f)));
    this.es.push(Float64Array.from(err));
    if (this.fs.length > this.size) {
      this.fs.shift();
      this.es.shift();
    }
  }
  reset() {
    this.fs = [];
    this.es = [];
  }
  extrapolate(): Mat[] | null {
    const k = this.es.length;
    if (k < 2) return null;
    const B: number[][] = [];
    for (let i = 0; i <= k; i++) B.push(new Array(k + 1).fill(0));
    let scale = 0;
    for (let i = 0; i < k; i++)
      for (let j = 0; j <= i; j++) {
        let s = 0;
        const a = this.es[i], b = this.es[j];
        for (let t = 0; t < a.length; t++) s += a[t] * b[t];
        B[i][j] = B[j][i] = s;
        scale = Math.max(scale, Math.abs(s));
      }
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < k; j++) B[i][j] /= scale || 1;
      B[i][k] = B[k][i] = -1;
    }
    const rhs = new Array(k + 1).fill(0);
    rhs[k] = -1;
    let c: number[];
    try {
      c = solve(B, rhs);
    } catch {
      this.fs.shift();
      this.es.shift();
      return null;
    }
    if (c.some((x) => !Number.isFinite(x))) return null;
    return this.fs[0].map((_, s) => {
      const out = zeros(Math.sqrt(this.fs[0][s].length));
      for (let i = 0; i < k; i++) {
        const f = this.fs[i][s];
        for (let t = 0; t < out.length; t++) out[t] += c[i] * f[t];
      }
      return out;
    });
  }
}

const sadCache = new Map<string, Mat>();
export const atomicDensity = (z: number, basis: BasisName | BasisData): Mat => {
  const key = `${typeof basis === 'string' ? basis : basis.name}:${z}`;
  const hit = sadCache.get(key);
  if (hit) return hit;
  const b = buildBasis([{ z, xyz: [0, 0, 0] }], basis);
  const n = b.nbf;
  const { S, H } = oneElectron(b);
  const { X, m } = orthogonalizer(S, n);
  const jk = new LocalJK(b);
  let P = zeros(n);
  let { C, eps } = diagonalize(H, X, n, m);
  const occupy = (eps: Float64Array) => {
    const occ = new Float64Array(m);
    let left = z;
    let k = 0;
    while (left > 1e-12 && k < m) {
      let g = k;
      while (g + 1 < m && Math.abs(eps[g + 1] - eps[k]) < 1e-3) g++;
      const cap = 2 * (g - k + 1);
      const put = Math.min(cap, left);
      for (let t = k; t <= g; t++) occ[t] = put / (g - k + 1);
      left -= put;
      k = g + 1;
    }
    return occ;
  };
  for (let it = 0; it < 60; it++) {
    const occ = occupy(eps);
    const Pn = densityFrom(C, n, m, m, occ);
    const Pm = it === 0 ? Pn : Pn.map((v, k) => 0.5 * v + 0.5 * P[k]);
    const diff = rms(Pm.map((v, k) => v - P[k]));
    P = Pm;
    if (diff < 1e-7 && it > 2) break;
    const half = P.map((v) => 0.5 * v);
    const { J, K } = jk.jk([half]);
    const F = H.map((h, k) => h + 2 * J[k] - K[0][k]);
    ({ C, eps } = diagonalize(F, X, n, m));
  }
  sadCache.set(key, P);
  return P;
};

export const sadGuess = (basis: Basis, basisName: BasisName | BasisData): Mat => {
  const n = basis.nbf;
  const P = zeros(n);
  let off = 0;
  for (const atom of basis.atoms) {
    const Pa = atomicDensity(atom.z, basisName);
    const na = Math.round(Math.sqrt(Pa.length));
    for (let i = 0; i < na; i++) for (let j = 0; j < na; j++) P[(off + i) * n + off + j] = Pa[i * na + j];
    off += na;
  }
  return P;
};

export const electronCount = (atoms: Atom[], charge = 0, multiplicity = 1) => {
  const ne = atoms.reduce((s, a) => s + a.z, 0) - charge;
  const nalpha = (ne + multiplicity - 1) / 2;
  const nbeta = ne - nalpha;
  if (!Number.isInteger(nalpha) || nbeta < 0) throw new Error(`multiplicity ${multiplicity} impossible with ${ne} electrons`);
  return { ne, nalpha, nbeta };
};

interface Attempt {
  name: string;
  diis: boolean;
  diisStart: number;
  shift: number;
  damp: number;
  rampOff: number;
}

const ATTEMPTS: Attempt[] = [
  { name: 'DIIS', diis: true, diisStart: 1, shift: 0, damp: 0, rampOff: 0 },
  { name: 'level shift + damping, then DIIS', diis: true, diisStart: 12, shift: 0.5, damp: 0.5, rampOff: 12 },
  { name: 'strong level shift + damping', diis: true, diisStart: 40, shift: 1.5, damp: 0.7, rampOff: 40 },
];

export const scf = async (basis: Basis, opts: ScfOptions = {}): Promise<ScfResult> => {
  const method = opts.method ?? 'rhf';
  const atoms = basis.atoms;
  const n = basis.nbf;
  const { nalpha, nbeta } = electronCount(atoms, opts.charge ?? 0, opts.multiplicity ?? 1);
  if (method === 'rhf' && nalpha !== nbeta) throw new Error('RHF needs a closed shell; use UHF');
  const eNuc = nuclearRepulsion(atoms);
  const { S, H } = oneElectron(basis);
  const { X, m } = orthogonalizer(S, n);
  const jk = opts.jk ?? new LocalJK(basis);
  const maxIter = opts.maxIter ?? 100;
  const eTol = opts.eTol ?? 1e-10;
  const dTol = opts.dTol ?? 1e-8;
  const nspin = method === 'rhf' ? 1 : 2;
  const nocc = method === 'rhf' ? [nalpha] : [nalpha, nbeta];

  let D0: Mat[];
  const g = opts.guess ?? 'core';
  if (Array.isArray(g) && g.length > 0) {
    D0 = nspin === g.length ? g.map((d) => Float64Array.from(d)) : nspin === 1 ? [g[0].map((v, k) => 0.5 * (v + g[1][k]))] : [Float64Array.from(g[0]), Float64Array.from(g[0])];
  } else if (g === 'sad') {
    const P = sadGuess(basis, opts.basisName ?? (basis.name.toLowerCase() as BasisName));
    const ne = nalpha + nbeta;
    const tr = P.reduce((s, v, k) => s + v * S[k], 0);
    const scale = tr > 0 ? ne / tr : 1;
    D0 = nocc.map((no) => P.map((v) => (v * scale * no) / ne));
  } else {
    const { C } = diagonalize(H, X, n, m);
    D0 = nocc.map((no) => densityFrom(C, n, m, no));
  }
  if (opts.breakSymmetry && method === 'uhf') {
    const F0 = H.map((h) => h);
    const { C } = diagonalize(F0, X, n, m);
    const h = nalpha - 1;
    if (h >= 0 && h + 1 < m) {
      const rot = (sgn: number) => {
        const Cr = Float64Array.from(C);
        const c = Math.cos(Math.PI / 4), s = Math.sin(Math.PI / 4) * sgn;
        for (let i = 0; i < n; i++) {
          const a = C[i * m + h], b = C[i * m + h + 1];
          Cr[i * m + h] = c * a + s * b;
          Cr[i * m + h + 1] = -s * a + c * b;
        }
        return Cr;
      };
      D0 = [densityFrom(rot(1), n, m, nalpha), densityFrom(rot(-1), n, m, nbeta)];
    }
  }

  const history: number[] = [];
  let best: { e: number; D: Mat[] } | null = null;
  let totalIt = 0;

  for (const attempt of ATTEMPTS) {
    const diis = new Diis(8);
    let D: Mat[] = (attempt === ATTEMPTS[0] || !best ? D0 : best.D).map((d: Mat) => Float64Array.from(d));
    let eOld = 0;
    let C: Mat[] = [];
    let eps: Float64Array[] = [];
    let F: Mat[] = [];
    let energy = 0;
    let lastErr = Infinity;
    let rising = 0;
    for (let it = 1; it <= maxIter; it++) {
      totalIt++;
      const { J, K } = await jk.jk(D);
      if (nspin === 1) F = [H.map((h, k) => h + 2 * J[k] - K[0][k])];
      else F = [0, 1].map((s) => H.map((h, k) => h + J[k] - K[s][k]));
      if (nspin === 1) {
        let e = 0;
        for (let k = 0; k < n * n; k++) e += D[0][k] * (H[k] + F[0][k]);
        energy = e + eNuc;
      } else {
        let e = 0;
        for (let k = 0; k < n * n; k++) e += (D[0][k] + D[1][k]) * H[k] + D[0][k] * F[0][k] + D[1][k] * F[1][k];
        energy = 0.5 * e + eNuc;
      }
      history.push(energy);
      if (!Number.isFinite(energy)) break;
      const errs = F.map((f, s) => {
        const FDS = mul(mul(f, D[s], n, n, n), S, n, n, n);
        const c = FDS.map((v, k) => v - FDS[(k % n) * n + Math.floor(k / n)]);
        return congruence(X, c, n, m);
      });
      const err = new Float64Array(errs.reduce((a, e) => a + e.length, 0));
      let off = 0;
      for (const e of errs) {
        err.set(e, off);
        off += e.length;
      }
      const errRms = rms(err);
      opts.onIteration?.(totalIt, energy, errRms);
      const dE = Math.abs(energy - eOld);
      if (it > 1 && dE < eTol && errRms < dTol) {
        return finish(true);
      }
      if (!best || energy < best.e) best = { e: energy, D: D.map((d) => Float64Array.from(d)) };
      rising = errRms > lastErr * 1.5 && it > 15 ? rising + 1 : 0;
      if (rising > 6) break;
      lastErr = errRms;
      eOld = energy;
      const ramp = attempt.rampOff > 0 && it <= attempt.rampOff;
      let Fx = F;
      if (attempt.diis && it >= attempt.diisStart) {
        diis.push(F, err);
        Fx = diis.extrapolate() ?? F;
      }
      const shift = ramp ? attempt.shift : 0;
      if (shift > 0) {
        Fx = Fx.map((f, s) => {
          const SDS = mul(mul(S, D[s], n, n, n), S, n, n, n);
          return f.map((v, k) => v + shift * (S[k] - SDS[k]));
        });
      }
      const res = Fx.map((f) => diagonalize(f, X, n, m));
      C = res.map((r) => r.C);
      eps = res.map((r) => r.eps);
      const Dn = C.map((c, s) => densityFrom(c, n, m, nocc[s]));
      const damp = ramp ? attempt.damp : 0;
      D = damp > 0 ? Dn.map((d, s) => d.map((v, k) => (1 - damp) * v + damp * D[s][k])) : Dn;
    }

    function finish(converged: boolean): ScfResult {
      const res = F.map((f) => diagonalize(f, X, n, m));
      return {
        method,
        energy,
        eNuc,
        converged,
        iterations: totalIt,
        strategy: attempt.name,
        nalpha,
        nbeta,
        C: res.map((r) => r.C),
        eps: res.map((r) => r.eps),
        D,
        F,
        S,
        H,
        nbf: n,
        nmo: m,
        basis,
        history,
      };
    }
    void C;
    void eps;
    if (attempt === ATTEMPTS[ATTEMPTS.length - 1]) return finish(false);
  }
  throw new Error('unreachable');
};
