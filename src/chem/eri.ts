import { CART, COMPONENT_NORM, type Basis, type Shell } from './basis.ts';
import { hermite1D, hermiteList, hermiteR, nherm } from './hermite.ts';
import type { Mat } from './linalg.ts';

const PI52 = 2 * Math.PI ** 2.5;

export interface PairData {
  I: number;
  J: number;
  na: number;
  nb: number;
  nab: number;
  L: number;
  nh: number;
  nprim: number;
  p: Float64Array;
  P: Float64Array;
  E: Float64Array;
  Es: Float64Array;
  emax: Float64Array;
  dA?: Float64Array;
  dB?: Float64Array;
}

const h1 = [new Float64Array(512), new Float64Array(512), new Float64Array(512)];

export const buildPair = (shells: Shell[], I: number, J: number, deriv = false): PairData => {
  const A = shells[I];
  const B = shells[J];
  const la = A.l, lb = B.l, na = A.size, nb = B.size, nab = na * nb;
  const L = la + lb + (deriv ? 1 : 0);
  const nh = nherm(L);
  const tuv = hermiteList(L);
  const im = la + (deriv ? 1 : 0);
  const jm = lb + (deriv ? 1 : 0);
  const Jd = jm + 1;
  const T = im + jm + 1;
  const ps: number[] = [];
  const Ps: number[] = [];
  const Es: Float64Array[] = [];
  const dAs: Float64Array[] = [];
  const dBs: Float64Array[] = [];
  const ca = CART[la], cb = CART[lb];
  const E = (d: number, i: number, j: number, t: number) => (i < 0 || j < 0 || t > i + j ? 0 : h1[d][(i * Jd + j) * T + t]);
  for (let pa = 0; pa < A.exps.length; pa++)
    for (let pb = 0; pb < B.exps.length; pb++) {
      const a = A.exps[pa], b = B.exps[pb], p = a + b, mu = (a * b) / p;
      const P = [0, 1, 2].map((d) => (a * A.center[d] + b * B.center[d]) / p);
      let k00 = 1;
      for (let d = 0; d < 3; d++) {
        const e00 = Math.exp(-mu * (A.center[d] - B.center[d]) ** 2);
        k00 *= e00;
        hermite1D(im, jm, p, P[d] - A.center[d], P[d] - B.center[d], e00, h1[d]);
      }
      const cc = A.coefs[pa] * B.coefs[pb];
      if (Math.abs(cc * k00) < 1e-18 && !deriv) continue;
      const e = new Float64Array(nab * nh);
      const dA = deriv ? new Float64Array(3 * nab * nh) : undefined;
      const dB = deriv ? new Float64Array(3 * nab * nh) : undefined;
      for (let ia = 0; ia < na; ia++)
        for (let ib = 0; ib < nb; ib++) {
          const ea = ca[ia], eb = cb[ib];
          const c = cc * COMPONENT_NORM[la][ia] * COMPONENT_NORM[lb][ib];
          const row = (ia * nb + ib) * nh;
          for (let h = 0; h < nh; h++) {
            const t = [tuv[3 * h], tuv[3 * h + 1], tuv[3 * h + 2]];
            e[row + h] = c * E(0, ea[0], eb[0], t[0]) * E(1, ea[1], eb[1], t[1]) * E(2, ea[2], eb[2], t[2]);
            if (deriv) {
              for (let d = 0; d < 3; d++) {
                let pa_ = c, pb_ = c;
                for (let k = 0; k < 3; k++) {
                  if (k === d) {
                    pa_ *= 2 * a * E(k, ea[k] + 1, eb[k], t[k]) - ea[k] * E(k, ea[k] - 1, eb[k], t[k]);
                    pb_ *= 2 * b * E(k, ea[k], eb[k] + 1, t[k]) - eb[k] * E(k, ea[k], eb[k] - 1, t[k]);
                  } else {
                    const v = E(k, ea[k], eb[k], t[k]);
                    pa_ *= v;
                    pb_ *= v;
                  }
                }
                dA![(d * nab) * nh + row + h] = pa_;
                dB![(d * nab) * nh + row + h] = pb_;
              }
            }
          }
        }
      ps.push(p);
      Ps.push(...P);
      Es.push(e);
      if (deriv) {
        dAs.push(dA!);
        dBs.push(dB!);
      }
    }
  const nprim = ps.length;
  const Eall = new Float64Array(nprim * nab * nh);
  const Esg = new Float64Array(nprim * nab * nh);
  const emax = new Float64Array(nprim);
  const sign = new Float64Array(nh);
  for (let h = 0; h < nh; h++) sign[h] = (tuv[3 * h] + tuv[3 * h + 1] + tuv[3 * h + 2]) % 2 ? -1 : 1;
  for (let k = 0; k < nprim; k++) {
    Eall.set(Es[k], k * nab * nh);
    let m = 0;
    for (let r = 0; r < nab * nh; r++) {
      Esg[k * nab * nh + r] = Es[k][r] * sign[r % nh];
      m = Math.max(m, Math.abs(Es[k][r]));
    }
    emax[k] = m;
  }
  const pd: PairData = { I, J, na, nb, nab, L, nh, nprim, p: Float64Array.from(ps), P: Float64Array.from(Ps), E: Eall, Es: Esg, emax };
  if (deriv) {
    pd.dA = new Float64Array(nprim * 3 * nab * nh);
    pd.dB = new Float64Array(nprim * 3 * nab * nh);
    for (let k = 0; k < nprim; k++) {
      pd.dA.set(dAs[k], k * 3 * nab * nh);
      pd.dB.set(dBs[k], k * 3 * nab * nh);
    }
  }
  return pd;
};

const idxCache = new Map<number, Int32Array>();
const idxTable = (L1: number, L2: number) => {
  const key = L1 * 64 + L2;
  let t = idxCache.get(key);
  if (t) return t;
  const a = hermiteList(L1), b = hermiteList(L2);
  const n1 = nherm(L1), n2 = nherm(L2);
  const S = L1 + L2 + 1;
  t = new Int32Array(n1 * n2);
  for (let i = 0; i < n1; i++)
    for (let j = 0; j < n2; j++) t[i * n2 + j] = (a[3 * i] + b[3 * j]) * S * S + (a[3 * i + 1] + b[3 * j + 1]) * S + a[3 * i + 2] + b[3 * j + 2];
  idxCache.set(key, t);
  return t;
};

let R = new Float64Array(4096);
let Tm = new Float64Array(4096);
let M = new Float64Array(4096);

export const eriQuartet = (bra: PairData, ket: PairData, out: Float64Array, cut = 1e-17) => {
  const nab = bra.nab, ncd = ket.nab, nh1 = bra.nh, nh2 = ket.nh;
  const Ltot = bra.L + ket.L;
  const S = Ltot + 1;
  if (R.length < S * S * S) R = new Float64Array(S * S * S);
  if (Tm.length < ncd * nh1) Tm = new Float64Array(ncd * nh1);
  if (M.length < nh1 * nh2) M = new Float64Array(nh1 * nh2);
  const idx = idxTable(bra.L, ket.L);
  out.fill(0, 0, nab * ncd);
  for (let i = 0; i < bra.nprim; i++) {
    const p = bra.p[i];
    const Px = bra.P[3 * i], Py = bra.P[3 * i + 1], Pz = bra.P[3 * i + 2];
    const eb = bra.E;
    const bo = i * nab * nh1;
    let any = false;
    for (let k = 0; k < ket.nprim; k++) {
      const q = ket.p[k];
      const pq = p + q;
      const pref = PI52 / (p * q * Math.sqrt(pq));
      if (pref * bra.emax[i] * ket.emax[k] < cut) continue;
      if (!any) {
        Tm.fill(0, 0, ncd * nh1);
        any = true;
      }
      const alpha = (p * q) / pq;
      hermiteR(Ltot, alpha, Px - ket.P[3 * k], Py - ket.P[3 * k + 1], Pz - ket.P[3 * k + 2], R);
      const ek = ket.Es;
      const ko = k * ncd * nh2;
      if (nh2 === 1) {
        for (let a = 0; a < nh1; a++) M[a] = R[idx[a]] * pref;
        for (let cd = 0; cd < ncd; cd++) {
          const e = ek[ko + cd];
          const to = cd * nh1;
          for (let a = 0; a < nh1; a++) Tm[to + a] += e * M[a];
        }
        continue;
      }
      for (let h = 0; h < nh1 * nh2; h++) M[h] = R[idx[h]];
      for (let cd = 0; cd < ncd; cd++) {
        const eo = ko + cd * nh2;
        const to = cd * nh1;
        for (let a = 0; a < nh1; a++) {
          let s = 0;
          const mo = a * nh2;
          for (let b = 0; b < nh2; b++) s += ek[eo + b] * M[mo + b];
          Tm[to + a] += s * pref;
        }
      }
    }
    if (!any) continue;
    if (nh1 === 1) {
      for (let ab = 0; ab < nab; ab++) {
        const e = eb[bo + ab];
        const oo = ab * ncd;
        for (let cd = 0; cd < ncd; cd++) out[oo + cd] += e * Tm[cd];
      }
      continue;
    }
    for (let ab = 0; ab < nab; ab++) {
      const eo = bo + ab * nh1;
      const oo = ab * ncd;
      for (let cd = 0; cd < ncd; cd++) {
        let s = 0;
        const to = cd * nh1;
        for (let a = 0; a < nh1; a++) s += eb[eo + a] * Tm[to + a];
        out[oo + cd] += s;
      }
    }
  }
  return out;
};

export interface QuartetList {
  quartets: Int32Array;
  cost: Float64Array;
}

const pairIndex = (I: number, J: number) => (I * (I + 1)) / 2 + J;

export const buildPairs = (basis: Basis, deriv = false) => {
  const sh = basis.shells;
  const pairs: PairData[] = [];
  const Q = new Float64Array((sh.length * (sh.length + 1)) / 2);
  const buf = new Float64Array(36 * 36);
  for (let I = 0; I < sh.length; I++)
    for (let J = 0; J <= I; J++) {
      const pd = buildPair(sh, I, J, deriv);
      pairs[pairIndex(I, J)] = pd;
      const plain = deriv ? buildPair(sh, I, J, false) : pd;
      eriQuartet(plain, plain, buf, 0);
      let m = 0;
      for (let k = 0; k < pd.nab; k++) m = Math.max(m, Math.abs(buf[k * pd.nab + k]));
      Q[pairIndex(I, J)] = Math.sqrt(m);
    }
  return { pairs, Q };
};

export const SCHWARZ = 1e-12;

export const quartetList = (basis: Basis, Q: Float64Array, thresh = SCHWARZ): QuartetList => {
  const sh = basis.shells;
  const q: number[] = [];
  const cost: number[] = [];
  const pi: [number, number][] = [];
  for (let I = 0; I < sh.length; I++) for (let J = 0; J <= I; J++) pi.push([I, J]);
  for (let a = 0; a < pi.length; a++) {
    const [I, J] = pi[a];
    const qa = Q[a];
    for (let b = 0; b <= a; b++) {
      if (qa * Q[b] < thresh) continue;
      const [K, L] = pi[b];
      q.push(I, J, K, L);
      cost.push(sh[I].exps.length * sh[J].exps.length * sh[K].exps.length * sh[L].exps.length * (1 + sh[I].size * sh[J].size * sh[K].size * sh[L].size));
    }
  }
  return { quartets: Int32Array.from(q), cost: Float64Array.from(cost) };
};

export const refreshPairs = (basis: Basis, pairs: PairData[], moved: Uint8Array) => {
  const sh = basis.shells;
  for (let I = 0; I < sh.length; I++)
    for (let J = 0; J <= I; J++) if (moved[sh[I].atom] || moved[sh[J].atom]) pairs[pairIndex(I, J)] = buildPair(sh, I, J, false);
};

export const partition = (list: QuartetList, nparts: number): Int32Array[] => {
  const n = list.cost.length;
  return Array.from({ length: nparts }, (_, k) => {
    const out = new Int32Array(Math.ceil((n - k) / nparts));
    for (let i = k, o = 0; i < n; i += nparts, o++) out[o] = i;
    return out;
  });
};

export class EriStore {
  quartets: Int32Array;
  offsets: Int32Array;
  values: Float64Array;
  private basis: Basis;

  constructor(basis: Basis, pairs: PairData[], list: QuartetList, subset?: Int32Array) {
    this.basis = basis;
    const sh = basis.shells;
    const ids = subset ?? Int32Array.from({ length: list.cost.length }, (_, i) => i);
    this.quartets = new Int32Array(4 * ids.length);
    this.offsets = new Int32Array(ids.length + 1);
    let total = 0;
    ids.forEach((id, k) => {
      for (let c = 0; c < 4; c++) this.quartets[4 * k + c] = list.quartets[4 * id + c];
      this.offsets[k] = total;
      const [I, J, K, L] = [list.quartets[4 * id], list.quartets[4 * id + 1], list.quartets[4 * id + 2], list.quartets[4 * id + 3]];
      total += sh[I].size * sh[J].size * sh[K].size * sh[L].size;
    });
    this.offsets[ids.length] = total;
    this.values = new Float64Array(total);
    for (let k = 0; k < ids.length; k++) {
      const I = this.quartets[4 * k], J = this.quartets[4 * k + 1], K = this.quartets[4 * k + 2], L = this.quartets[4 * k + 3];
      eriQuartet(pairs[pairIndex(I, J)], pairs[pairIndex(K, L)], this.values.subarray(this.offsets[k], this.offsets[k + 1]));
    }
  }

  refresh(pairs: PairData[], moved: Uint8Array) {
    const sh = this.basis.shells;
    const q = this.quartets;
    let n = 0;
    for (let k = 0; k < this.offsets.length - 1; k++) {
      const I = q[4 * k], J = q[4 * k + 1], K = q[4 * k + 2], L = q[4 * k + 3];
      if (!(moved[sh[I].atom] || moved[sh[J].atom] || moved[sh[K].atom] || moved[sh[L].atom])) continue;
      eriQuartet(pairs[pairIndex(I, J)], pairs[pairIndex(K, L)], this.values.subarray(this.offsets[k], this.offsets[k + 1]));
      n++;
    }
    return n;
  }

  accumulate(Dsum: Mat | null, Ds: Mat[], Jl: Mat | null, Kl: Mat[]) {
    const n = this.basis.nbf;
    const sh = this.basis.shells;
    const q = this.quartets;
    const vals = this.values;
    const ns = Ds.length;
    for (let k = 0; k < this.offsets.length - 1; k++) {
      const I = q[4 * k], J = q[4 * k + 1], K = q[4 * k + 2], L = q[4 * k + 3];
      const A = sh[I], B = sh[J], C = sh[K], D = sh[L];
      const sameIJ = I === J, sameKL = K === L, samePair = I === K && J === L;
      let o = this.offsets[k];
      for (let a = 0; a < A.size; a++) {
        const i = A.offset + a;
        for (let b = 0; b < B.size; b++) {
          const j = B.offset + b;
          if (sameIJ && j > i) {
            o += C.size * D.size;
            continue;
          }
          const ij = i * (i + 1) / 2 + j;
          for (let c = 0; c < C.size; c++) {
            const kk = C.offset + c;
            for (let d = 0; d < D.size; d++, o++) {
              const l = D.offset + d;
              if (sameKL && l > kk) continue;
              if (samePair && kk * (kk + 1) / 2 + l > ij) continue;
              let v = vals[o];
              if (v === 0) continue;
              if (i === j) v *= 0.5;
              if (kk === l) v *= 0.5;
              if (samePair && i === kk && j === l) v *= 0.5;
              v *= 8;
              if (Jl && Dsum) {
                Jl[i * n + j] += Dsum[kk * n + l] * v;
                Jl[kk * n + l] += Dsum[i * n + j] * v;
              }
              for (let s = 0; s < ns; s++) {
                const Dm = Ds[s];
                const Km = Kl[s];
                Km[i * n + kk] += Dm[j * n + l] * v;
                Km[j * n + l] += Dm[i * n + kk] * v;
                Km[i * n + l] += Dm[j * n + kk] * v;
                Km[j * n + kk] += Dm[i * n + l] * v;
              }
            }
          }
        }
      }
    }
  }
}

export const finishJK = (Jl: Mat, Kl: Mat[], n: number) => {
  const J = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) J[i * n + j] = 0.25 * (Jl[i * n + j] + Jl[j * n + i]);
  const K = Kl.map((k) => {
    const o = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) o[i * n + j] = 0.125 * (k[i * n + j] + k[j * n + i]);
    return o;
  });
  return { J, K };
};

export const eriGradient = (basis: Basis, Ds: Mat[], thresh = SCHWARZ, quartets?: Int32Array, derivPairs?: { pairs: PairData[]; Q: Float64Array }): Float64Array => {
  const n = basis.nbf;
  const sh = basis.shells;
  const natom = basis.atoms.length;
  const g = new Float64Array(3 * natom);
  const { pairs: dpairs, Q } = derivPairs ?? buildPairs(basis, true);
  const P = new Float64Array(n * n);
  for (const D of Ds) for (let k = 0; k < n * n; k++) P[k] += D[k];
  const rhf = Ds.length === 1;
  if (rhf) for (let k = 0; k < n * n; k++) P[k] *= 2;
  const Gam = (i: number, j: number, k: number, l: number) => {
    let x = 0;
    for (const D of Ds) x += D[i * n + k] * D[j * n + l] + D[i * n + l] * D[j * n + k];
    if (rhf) x *= 2;
    return P[i * n + j] * P[k * n + l] - 0.5 * x;
  };
  let R = new Float64Array(4096);
  const list = quartets ?? quartetList(basis, Q, thresh).quartets;
  for (let qi = 0; qi < list.length; qi += 4) {
    {
      const I = list[qi], J = list[qi + 1], K = list[qi + 2], L = list[qi + 3];
      const a = pairIndex(I, J), b = pairIndex(K, L);
      const bra = dpairs[a], ket = dpairs[b];
      const A = sh[I], B = sh[J], C = sh[K], D = sh[L];
      const nab = bra.nab, ncd = ket.nab, nh1 = bra.nh, nh2 = ket.nh;
      const G = new Float64Array(nab * ncd);
      const sameIJ = I === J, sameKL = K === L, samePair = a === b;
      for (let ia = 0; ia < A.size; ia++)
        for (let ib = 0; ib < B.size; ib++) {
          const i = A.offset + ia, j = B.offset + ib;
          if (sameIJ && j > i) continue;
          const ij = (i * (i + 1)) / 2 + j;
          for (let ic = 0; ic < C.size; ic++)
            for (let id = 0; id < D.size; id++) {
              const k = C.offset + ic, l = D.offset + id;
              if (sameKL && l > k) continue;
              if (samePair && (k * (k + 1)) / 2 + l > ij) continue;
              let deg = 8;
              if (i === j) deg *= 0.5;
              if (k === l) deg *= 0.5;
              if (samePair && i === k && j === l) deg *= 0.5;
              G[(ia * B.size + ib) * ncd + ic * D.size + id] = 0.5 * deg * Gam(i, j, k, l);
            }
        }
      let gmax = 0;
      for (let k = 0; k < G.length; k++) gmax = Math.max(gmax, Math.abs(G[k]));
      if (gmax * Q[a] * Q[b] < thresh * 1e-2) continue;
      const Ltot = bra.L + ket.L;
      const S = Ltot + 1;
      if (R.length < S * S * S) R = new Float64Array(S * S * S);
      const idx = idxTable(bra.L, ket.L);
      const sgn = new Float64Array(nh2);
      const tl = hermiteList(ket.L);
      for (let h = 0; h < nh2; h++) sgn[h] = (tl[3 * h] + tl[3 * h + 1] + tl[3 * h + 2]) % 2 ? -1 : 1;
      const gA = [0, 0, 0], gB = [0, 0, 0], gC = [0, 0, 0];
      const blk = nab * nh2;
      const GK = new Float64Array(ket.nprim * blk);
      const GKd = new Float64Array(ket.nprim * 3 * blk);
      for (let p2 = 0; p2 < ket.nprim; p2++) {
        const ko = p2 * ncd * nh2, kdo = p2 * 3 * ncd * nh2;
        const go = p2 * blk, gdo = p2 * 3 * blk;
        for (let ab = 0; ab < nab; ab++)
          for (let cd = 0; cd < ncd; cd++) {
            const gv = G[ab * ncd + cd];
            if (gv === 0) continue;
            for (let h = 0; h < nh2; h++) {
              const w = gv * sgn[h];
              GK[go + ab * nh2 + h] += w * ket.E[ko + cd * nh2 + h];
              for (let d = 0; d < 3; d++) GKd[gdo + (d * nab + ab) * nh2 + h] += w * ket.dA![kdo + (d * ncd + cd) * nh2 + h];
            }
          }
      }
      const W = new Float64Array(nh1);
      const Wc = new Float64Array(3 * nh1);
      const Rm = new Float64Array(nh1 * nh2);
      for (let p1 = 0; p1 < bra.nprim; p1++) {
        const p = bra.p[p1];
        const bo = p1 * nab * nh1, bdo = p1 * 3 * nab * nh1;
        for (let p2 = 0; p2 < ket.nprim; p2++) {
          const q = ket.p[p2];
          const pq = p + q;
          const pref = PI52 / (p * q * Math.sqrt(pq));
          hermiteR(Ltot, (p * q) / pq, bra.P[3 * p1] - ket.P[3 * p2], bra.P[3 * p1 + 1] - ket.P[3 * p2 + 1], bra.P[3 * p1 + 2] - ket.P[3 * p2 + 2], R);
          for (let h = 0; h < nh1 * nh2; h++) Rm[h] = R[idx[h]] * pref;
          const go = p2 * blk, gdo = p2 * 3 * blk;
          for (let ab = 0; ab < nab; ab++) {
            for (let h = 0; h < nh1; h++) {
              let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
              const ro = h * nh2;
              for (let k = 0; k < nh2; k++) {
                const r = Rm[ro + k];
                s0 += GK[go + ab * nh2 + k] * r;
                s1 += GKd[gdo + ab * nh2 + k] * r;
                s2 += GKd[gdo + (nab + ab) * nh2 + k] * r;
                s3 += GKd[gdo + (2 * nab + ab) * nh2 + k] * r;
              }
              W[h] = s0;
              Wc[h] = s1;
              Wc[nh1 + h] = s2;
              Wc[2 * nh1 + h] = s3;
            }
            for (let d = 0; d < 3; d++) {
              let sa = 0, sb = 0, sc = 0;
              const o = bdo + (d * nab + ab) * nh1;
              const eo = bo + ab * nh1;
              for (let h = 0; h < nh1; h++) {
                sa += bra.dA![o + h] * W[h];
                sb += bra.dB![o + h] * W[h];
                sc += bra.E[eo + h] * Wc[d * nh1 + h];
              }
              gA[d] += sa;
              gB[d] += sb;
              gC[d] += sc;
            }
          }
        }
      }
      for (let d = 0; d < 3; d++) {
        g[3 * A.atom + d] += gA[d];
        g[3 * B.atom + d] += gB[d];
        g[3 * C.atom + d] += gC[d];
        g[3 * D.atom + d] -= gA[d] + gB[d] + gC[d];
      }
    }
  }
  return g;
};
