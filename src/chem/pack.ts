import type { Basis } from './basis.ts';
import { buildPair } from './eri.ts';
import { hermiteList, hermiteR } from './hermite.ts';
import type { Mat } from './linalg.ts';

export const packBasis = (basis: Basis) => {
  const shells = new Float32Array(8 * basis.shells.length);
  let np = 0;
  for (const s of basis.shells) np += s.exps.length;
  const prims = new Float32Array(2 * np);
  let off = 0;
  basis.shells.forEach((s, i) => {
    shells.set([s.center[0], s.center[1], s.center[2], s.l, s.exps.length, off, s.offset, 0], 8 * i);
    for (let k = 0; k < s.exps.length; k++) {
      prims[2 * (off + k)] = s.exps[k];
      prims[2 * (off + k) + 1] = s.coefs[k];
    }
    off += s.exps.length;
  });
  return { shells, prims, nbf: basis.nbf, nshell: basis.shells.length };
};

export const packDensityHermite = (basis: Basis, P: Mat, thresh = 1e-9) => {
  const n = basis.nbf;
  const sh = basis.shells;
  const out: number[] = [];
  let count = 0;
  for (let I = 0; I < sh.length; I++)
    for (let J = 0; J <= I; J++) {
      const pd = buildPair(sh, I, J, false);
      const A = sh[I], B = sh[J];
      const fac = I === J ? 1 : 2;
      for (let k = 0; k < pd.nprim; k++) {
        const p = pd.p[k];
        const coef = new Float64Array(pd.nh);
        let big = 0;
        for (let a = 0; a < A.size; a++)
          for (let b = 0; b < B.size; b++) {
            const w = fac * P[(A.offset + a) * n + B.offset + b];
            if (w === 0) continue;
            const row = (k * pd.nab + a * B.size + b) * pd.nh;
            for (let h = 0; h < pd.nh; h++) coef[h] += w * pd.E[row + h];
          }
        const f = (-2 * Math.PI) / p;
        for (let h = 0; h < pd.nh; h++) {
          coef[h] *= f;
          big = Math.max(big, Math.abs(coef[h]));
        }
        if (big < thresh) continue;
        const rec = [pd.P[3 * k], pd.P[3 * k + 1], pd.P[3 * k + 2], p, pd.L, pd.nh, 0, 0, ...coef];
        while (rec.length % 8) rec.push(0);
        out.push(...rec);
        count++;
      }
    }
  return { data: Float32Array.from(out), count };
};

export const espFromHermite = (data: Float32Array | Float64Array, atoms: { z: number; xyz: number[] }[], r: [number, number, number]) => {
  let v = 0;
  for (const a of atoms) v += a.z / Math.hypot(r[0] - a.xyz[0], r[1] - a.xyz[1], r[2] - a.xyz[2]);
  const R = new Float64Array(125);
  for (let o = 0; o < data.length; ) {
    const L = data[o + 4], nh = data[o + 5];
    hermiteR(L, data[o + 3], data[o] - r[0], data[o + 1] - r[1], data[o + 2] - r[2], R);
    const tuv = hermiteList(L);
    const S = L + 1;
    for (let h = 0; h < nh; h++) v += data[o + 8 + h] * R[tuv[3 * h] * S * S + tuv[3 * h + 1] * S + tuv[3 * h + 2]];
    o += 8 + nh + ((8 - ((8 + nh) % 8)) % 8);
  }
  return v;
};

export const spinSquared = (Da: Mat, Db: Mat, S: Mat, na: number, nb: number) => {
  const n = Math.round(Math.sqrt(S.length));
  const sz = (na - nb) / 2;
  const A = new Float64Array(n * n);
  const B = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
    const a = Da[i * n + k], b = Db[i * n + k];
    for (let j = 0; j < n; j++) {
      A[i * n + j] += a * S[k * n + j];
      B[i * n + j] += b * S[k * n + j];
    }
  }
  let tr = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) tr += A[i * n + j] * B[j * n + i];
  return sz * (sz + 1) + nb - tr;
};
