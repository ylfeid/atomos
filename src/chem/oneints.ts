import { CART, COMPONENT_NORM, type Atom, type Basis } from './basis.ts';
import { hermite1D, hermiteR } from './hermite.ts';
import { zeros, type Mat } from './linalg.ts';

const SQPI = Math.sqrt(Math.PI);
const hx = new Float64Array(256);
const hy = new Float64Array(256);
const hz = new Float64Array(256);
const rbuf = new Float64Array(1024);

export interface OneInts {
  S: Mat;
  T: Mat;
  V: Mat;
  H: Mat;
}

const overlap1D = (E: Float64Array, imax: number, jmax: number, sp: number, out: Float64Array) => {
  const J = jmax + 1;
  const T = imax + jmax + 1;
  for (let i = 0; i <= imax; i++) for (let j = 0; j <= jmax; j++) out[i * J + j] = E[(i * J + j) * T] * sp;
};

export const oneElectron = (basis: Basis, atoms: Atom[] = basis.atoms): OneInts => {
  const n = basis.nbf;
  const S = zeros(n);
  const Tk = zeros(n);
  const V = zeros(n);
  const sh = basis.shells;
  const s1x = new Float64Array(64);
  const s1y = new Float64Array(64);
  const s1z = new Float64Array(64);
  const sbuf = new Float64Array(36);
  const tbuf = new Float64Array(36);
  const vbuf = new Float64Array(36);
  for (let I = 0; I < sh.length; I++) {
    const A = sh[I];
    for (let J = 0; J <= I; J++) {
      const B = sh[J];
      const la = A.l;
      const lb = B.l;
      const na = A.size;
      const nb = B.size;
      sbuf.fill(0);
      tbuf.fill(0);
      vbuf.fill(0);
      const ca = CART[la];
      const cb = CART[lb];
      const Ax = A.center[0], Ay = A.center[1], Az = A.center[2];
      const Bx = B.center[0], By = B.center[1], Bz = B.center[2];
      const jm = lb + 2;
      const Jd = jm + 1;
      for (let pa = 0; pa < A.exps.length; pa++) {
        const a = A.exps[pa];
        for (let pb = 0; pb < B.exps.length; pb++) {
          const b = B.exps[pb];
          const p = a + b;
          const mu = (a * b) / p;
          const Px = (a * Ax + b * Bx) / p, Py = (a * Ay + b * By) / p, Pz = (a * Az + b * Bz) / p;
          const cc = A.coefs[pa] * B.coefs[pb];
          hermite1D(la, jm, p, Px - Ax, Px - Bx, Math.exp(-mu * (Ax - Bx) ** 2), hx);
          hermite1D(la, jm, p, Py - Ay, Py - By, Math.exp(-mu * (Ay - By) ** 2), hy);
          hermite1D(la, jm, p, Pz - Az, Pz - Bz, Math.exp(-mu * (Az - Bz) ** 2), hz);
          const sp = SQPI / Math.sqrt(p);
          overlap1D(hx, la, jm, sp, s1x);
          overlap1D(hy, la, jm, sp, s1y);
          overlap1D(hz, la, jm, sp, s1z);
          const kin = (s1: Float64Array, i: number, j: number) => {
            let t = -2 * b * (2 * j + 1) * s1[i * Jd + j] + 4 * b * b * s1[i * Jd + j + 2];
            if (j >= 2) t += j * (j - 1) * s1[i * Jd + j - 2];
            return -0.5 * t;
          };
          const L = la + lb;
          const T = la + jm + 1;
          const S1 = L + 1;
          for (const nuc of atoms) {
            hermiteR(L, p, Px - nuc.xyz[0], Py - nuc.xyz[1], Pz - nuc.xyz[2], rbuf);
            const f = (-nuc.z * 2 * Math.PI) / p;
            for (let ia = 0; ia < na; ia++) {
              const [ax, ay, az] = ca[ia];
              for (let ib = 0; ib < nb; ib++) {
                const [bx, by, bz] = cb[ib];
                const ex = (ax * Jd + bx) * T;
                const ey = (ay * Jd + by) * T;
                const ez = (az * Jd + bz) * T;
                let s = 0;
                for (let t = 0; t <= ax + bx; t++) {
                  const et = hx[ex + t];
                  if (et === 0) continue;
                  for (let u = 0; u <= ay + by; u++) {
                    const eu = et * hy[ey + u];
                    if (eu === 0) continue;
                    for (let v = 0; v <= az + bz; v++) s += eu * hz[ez + v] * rbuf[t * S1 * S1 + u * S1 + v];
                  }
                }
                vbuf[ia * nb + ib] += cc * f * s;
              }
            }
          }
          for (let ia = 0; ia < na; ia++) {
            const [ax, ay, az] = ca[ia];
            for (let ib = 0; ib < nb; ib++) {
              const [bx, by, bz] = cb[ib];
              const sx = s1x[ax * Jd + bx], sy = s1y[ay * Jd + by], sz = s1z[az * Jd + bz];
              sbuf[ia * nb + ib] += cc * sx * sy * sz;
              tbuf[ia * nb + ib] += cc * (kin(s1x, ax, bx) * sy * sz + sx * kin(s1y, ay, by) * sz + sx * sy * kin(s1z, az, bz));
            }
          }
        }
      }
      const na0 = COMPONENT_NORM[la];
      const nb0 = COMPONENT_NORM[lb];
      for (let ia = 0; ia < na; ia++)
        for (let ib = 0; ib < nb; ib++) {
          const k = na0[ia] * nb0[ib];
          const i = A.offset + ia;
          const j = B.offset + ib;
          const s = sbuf[ia * nb + ib] * k;
          const t = tbuf[ia * nb + ib] * k;
          const v = vbuf[ia * nb + ib] * k;
          S[i * n + j] = S[j * n + i] = s;
          Tk[i * n + j] = Tk[j * n + i] = t;
          V[i * n + j] = V[j * n + i] = v;
        }
    }
  }
  const H = new Float64Array(n * n);
  for (let k = 0; k < n * n; k++) H[k] = Tk[k] + V[k];
  return { S, T: Tk, V, H };
};

export const dipoleInts = (basis: Basis, origin: [number, number, number] = [0, 0, 0]): [Mat, Mat, Mat] => {
  const n = basis.nbf;
  const M = [zeros(n), zeros(n), zeros(n)] as [Mat, Mat, Mat];
  const sh = basis.shells;
  for (let I = 0; I < sh.length; I++) {
    const A = sh[I];
    for (let J = 0; J <= I; J++) {
      const B = sh[J];
      const la = A.l, lb = B.l, na = A.size, nb = B.size;
      const buf = [new Float64Array(na * nb), new Float64Array(na * nb), new Float64Array(na * nb)];
      const T = la + lb + 1;
      const Jd = lb + 1;
      for (let pa = 0; pa < A.exps.length; pa++)
        for (let pb = 0; pb < B.exps.length; pb++) {
          const a = A.exps[pa], b = B.exps[pb], p = a + b, mu = (a * b) / p;
          const P = [0, 1, 2].map((d) => (a * A.center[d] + b * B.center[d]) / p);
          const hs = [hx, hy, hz];
          for (let d = 0; d < 3; d++) hermite1D(la, lb, p, P[d] - A.center[d], P[d] - B.center[d], Math.exp(-mu * (A.center[d] - B.center[d]) ** 2), hs[d]);
          const sp = SQPI / Math.sqrt(p);
          const cc = A.coefs[pa] * B.coefs[pb];
          for (let ia = 0; ia < na; ia++)
            for (let ib = 0; ib < nb; ib++) {
              const ea = CART[la][ia], eb = CART[lb][ib];
              const s = [0, 1, 2].map((d) => hs[d][(ea[d] * Jd + eb[d]) * T] * sp);
              const m = [0, 1, 2].map((d) => {
                const e = hs[d][(ea[d] * Jd + eb[d]) * T + 1] || 0;
                return (ea[d] + eb[d] > 0 ? e : 0) * sp + (P[d] - origin[d]) * s[d];
              });
              buf[0][ia * nb + ib] += cc * m[0] * s[1] * s[2];
              buf[1][ia * nb + ib] += cc * s[0] * m[1] * s[2];
              buf[2][ia * nb + ib] += cc * s[0] * s[1] * m[2];
            }
        }
      for (let ia = 0; ia < na; ia++)
        for (let ib = 0; ib < nb; ib++) {
          const k = COMPONENT_NORM[la][ia] * COMPONENT_NORM[lb][ib];
          const i = A.offset + ia, j = B.offset + ib;
          for (let d = 0; d < 3; d++) M[d][i * n + j] = M[d][j * n + i] = buf[d][ia * nb + ib] * k;
        }
    }
  }
  return M;
};

export const oneElectronGradient = (basis: Basis, P: Mat, W: Mat, atoms: Atom[] = basis.atoms): Float64Array => {
  const n = basis.nbf;
  const g = new Float64Array(3 * atoms.length);
  const sh = basis.shells;
  const s1 = [new Float64Array(64), new Float64Array(64), new Float64Array(64)];
  const hs = [hx, hy, hz];
  for (let I = 0; I < sh.length; I++) {
    const A = sh[I];
    for (let J = 0; J <= I; J++) {
      const B = sh[J];
      const la = A.l, lb = B.l, na = A.size, nb = B.size;
      const fac = I === J ? 1 : 2;
      const pb = new Float64Array(na * nb);
      const wb = new Float64Array(na * nb);
      for (let ia = 0; ia < na; ia++)
        for (let ib = 0; ib < nb; ib++) {
          const k = fac * COMPONENT_NORM[la][ia] * COMPONENT_NORM[lb][ib];
          pb[ia * nb + ib] = k * P[(A.offset + ia) * n + B.offset + ib];
          wb[ia * nb + ib] = k * W[(A.offset + ia) * n + B.offset + ib];
        }
      const im = la + 1;
      const jm = lb + 3;
      const Jd = jm + 1;
      const T = im + jm + 1;
      const gA = [0, 0, 0];
      const gB = [0, 0, 0];
      for (let pa = 0; pa < A.exps.length; pa++)
        for (let pq = 0; pq < B.exps.length; pq++) {
          const a = A.exps[pa], b = B.exps[pq], p = a + b, mu = (a * b) / p;
          const P3 = [0, 1, 2].map((d) => (a * A.center[d] + b * B.center[d]) / p);
          for (let d = 0; d < 3; d++) hermite1D(im, jm, p, P3[d] - A.center[d], P3[d] - B.center[d], Math.exp(-mu * (A.center[d] - B.center[d]) ** 2), hs[d]);
          const sp = SQPI / Math.sqrt(p);
          for (let d = 0; d < 3; d++) overlap1D(hs[d], im, jm, sp, s1[d]);
          const S1 = (d: number, i: number, j: number) => (i < 0 ? 0 : s1[d][i * Jd + j]);
          const K1 = (d: number, i: number, j: number) => {
            if (i < 0) return 0;
            let t = -2 * b * (2 * j + 1) * s1[d][i * Jd + j] + 4 * b * b * s1[d][i * Jd + j + 2];
            if (j >= 2) t += j * (j - 1) * s1[d][i * Jd + j - 2];
            return -0.5 * t;
          };
          const cc = A.coefs[pa] * B.coefs[pq];
          for (let ia = 0; ia < na; ia++)
            for (let ib = 0; ib < nb; ib++) {
              const ea = CART[la][ia], eb = CART[lb][ib];
              const sv = [S1(0, ea[0], eb[0]), S1(1, ea[1], eb[1]), S1(2, ea[2], eb[2])];
              const kv = [K1(0, ea[0], eb[0]), K1(1, ea[1], eb[1]), K1(2, ea[2], eb[2])];
              const pw = pb[ia * nb + ib] * cc;
              const ww = wb[ia * nb + ib] * cc;
              for (let d = 0; d < 3; d++) {
                const i = ea[d], j = eb[d];
                const ds = 2 * a * S1(d, i + 1, j) - i * S1(d, i - 1, j);
                const dk = 2 * a * K1(d, i + 1, j) - i * K1(d, i - 1, j);
                const o1 = (d + 1) % 3, o2 = (d + 2) % 3;
                const dS = ds * sv[o1] * sv[o2];
                const dT = dk * sv[o1] * sv[o2] + ds * (kv[o1] * sv[o2] + sv[o1] * kv[o2]);
                const val = pw * dT - ww * dS;
                gA[d] += val;
                gB[d] -= val;
              }
            }
          const L = la + lb + 1;
          const S1d = L + 1;
          for (let c = 0; c < atoms.length; c++) {
            const nuc = atoms[c];
            hermiteR(L, p, P3[0] - nuc.xyz[0], P3[1] - nuc.xyz[1], P3[2] - nuc.xyz[2], rbuf);
            const f = (-nuc.z * 2 * Math.PI) / p;
            const gc = [0, 0, 0];
            for (let ia = 0; ia < na; ia++)
              for (let ib = 0; ib < nb; ib++) {
                const ea = CART[la][ia], eb = CART[lb][ib];
                const pw = pb[ia * nb + ib] * cc * f;
                if (pw === 0) continue;
                const E = (d: number, i: number, j: number, t: number) => (i < 0 || t > i + j ? 0 : hs[d][(i * Jd + j) * T + t]);
                for (let side = 0; side < 2; side++)
                  for (let d = 0; d < 3; d++) {
                    const ex = side === 0 ? a : b;
                    let s = 0;
                    const lim = [ea[0] + eb[0], ea[1] + eb[1], ea[2] + eb[2]];
                    lim[d] += 1;
                    for (let t = 0; t <= lim[0]; t++)
                      for (let u = 0; u <= lim[1]; u++)
                        for (let v = 0; v <= lim[2]; v++) {
                          const tt = [t, u, v];
                          let prod = 1;
                          for (let k = 0; k < 3; k++) {
                            let e: number;
                            if (k !== d) e = E(k, ea[k], eb[k], tt[k]);
                            else if (side === 0) e = 2 * ex * E(k, ea[k] + 1, eb[k], tt[k]) - ea[k] * E(k, ea[k] - 1, eb[k], tt[k]);
                            else e = 2 * ex * E(k, ea[k], eb[k] + 1, tt[k]) - eb[k] * (eb[k] > 0 ? E(k, ea[k], eb[k] - 1, tt[k]) : 0);
                            prod *= e;
                            if (prod === 0) break;
                          }
                          if (prod !== 0) s += prod * rbuf[t * S1d * S1d + u * S1d + v];
                        }
                    const val = pw * s;
                    if (side === 0) gA[d] += val;
                    else gB[d] += val;
                    gc[d] -= val;
                  }
              }
            for (let d = 0; d < 3; d++) g[3 * c + d] += gc[d];
          }
        }
      for (let d = 0; d < 3; d++) {
        g[3 * A.atom + d] += gA[d];
        g[3 * B.atom + d] += gB[d];
      }
    }
  }
  return g;
};

export const nuclearRepulsion = (atoms: Atom[]) => {
  let e = 0;
  for (let i = 0; i < atoms.length; i++)
    for (let j = 0; j < i; j++) {
      const a = atoms[i].xyz, b = atoms[j].xyz;
      e += (atoms[i].z * atoms[j].z) / Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    }
  return e;
};

export const nuclearRepulsionGradient = (atoms: Atom[]) => {
  const g = new Float64Array(3 * atoms.length);
  for (let i = 0; i < atoms.length; i++)
    for (let j = 0; j < i; j++) {
      const a = atoms[i].xyz, b = atoms[j].xyz;
      const d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
      const r = Math.hypot(d[0], d[1], d[2]);
      const f = (-atoms[i].z * atoms[j].z) / (r * r * r);
      for (let k = 0; k < 3; k++) {
        g[3 * i + k] += f * d[k];
        g[3 * j + k] -= f * d[k];
      }
    }
  return g;
};
