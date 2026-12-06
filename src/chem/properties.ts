import type { Atom } from './basis.ts';
import { eriGradient } from './eri.ts';
import { zeros, type Mat } from './linalg.ts';
import { dipoleInts, nuclearRepulsionGradient, oneElectronGradient } from './oneints.ts';
import type { ScfResult } from './scf.ts';

export const totalDensity = (r: ScfResult): Mat => {
  const n = r.nbf;
  const P = zeros(n);
  if (r.D.length === 1) for (let k = 0; k < n * n; k++) P[k] = 2 * r.D[0][k];
  else for (let k = 0; k < n * n; k++) P[k] = r.D[0][k] + r.D[1][k];
  return P;
};

export const spinDensity = (r: ScfResult): Mat | null => {
  if (r.D.length === 1) return null;
  return r.D[0].map((v, k) => v - r.D[1][k]);
};

export const mulliken = (r: ScfResult): Float64Array => {
  const n = r.nbf;
  const P = totalDensity(r);
  const q = Float64Array.from(r.basis.atoms.map((a) => a.z));
  for (let i = 0; i < n; i++) {
    let pop = 0;
    for (let j = 0; j < n; j++) pop += P[i * n + j] * r.S[j * n + i];
    q[r.basis.bfAtom[i]] -= pop;
  }
  return q;
};

export const dipole = (r: ScfResult, atoms: Atom[] = r.basis.atoms): [number, number, number] => {
  const n = r.nbf;
  const P = totalDensity(r);
  const M = dipoleInts(r.basis);
  const mu: [number, number, number] = [0, 0, 0];
  for (let d = 0; d < 3; d++) {
    let s = 0;
    for (let k = 0; k < n * n; k++) s += P[k] * M[d][k];
    mu[d] = -s;
    for (const a of atoms) mu[d] += a.z * a.xyz[d];
  }
  return mu;
};

export const energyWeightedDensity = (r: ScfResult): Mat => {
  const n = r.nbf;
  const m = r.nmo;
  const W = zeros(n);
  const occ = r.D.length === 1 ? [r.nalpha] : [r.nalpha, r.nbeta];
  const f = r.D.length === 1 ? 2 : 1;
  r.C.forEach((C, s) => {
    for (let k = 0; k < occ[s]; k++) {
      const e = r.eps[s][k] * f;
      for (let i = 0; i < n; i++) {
        const ci = C[i * m + k] * e;
        for (let j = 0; j < n; j++) W[i * n + j] += ci * C[j * m + k];
      }
    }
  });
  return W;
};

export const gradient = (r: ScfResult, twoElectron?: Float64Array): Float64Array => {
  const atoms = r.basis.atoms;
  const P = totalDensity(r);
  const W = energyWeightedDensity(r);
  const g1 = oneElectronGradient(r.basis, P, W);
  const g2 = twoElectron ?? eriGradient(r.basis, r.D);
  const gn = nuclearRepulsionGradient(atoms);
  return g1.map((v, k) => v + g2[k] + gn[k]);
};
