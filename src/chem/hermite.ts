import { boys } from './boys.ts';

export const hermite1D = (imax: number, jmax: number, p: number, xpa: number, xpb: number, e00: number, out: Float64Array) => {
  const T = imax + jmax + 1;
  const J = jmax + 1;
  const h = 0.5 / p;
  out.fill(0, 0, (imax + 1) * J * T);
  out[0] = e00;
  for (let i = 0; i <= imax; i++) {
    if (i > 0) {
      const src = ((i - 1) * J) * T;
      const dst = (i * J) * T;
      for (let t = 0; t <= i; t++) {
        let v = xpa * out[src + t];
        if (t > 0) v += h * out[src + t - 1];
        if (t + 1 <= i - 1) v += (t + 1) * out[src + t + 1];
        out[dst + t] = v;
      }
    }
    for (let j = 1; j <= jmax; j++) {
      const src = (i * J + j - 1) * T;
      const dst = (i * J + j) * T;
      const tm = i + j;
      for (let t = 0; t <= tm; t++) {
        let v = t <= tm - 1 ? xpb * out[src + t] : 0;
        if (t > 0) v += h * out[src + t - 1];
        if (t + 1 <= tm - 1) v += (t + 1) * out[src + t + 1];
        out[dst + t] = v;
      }
    }
  }
  return out;
};

const tuvCache: Int32Array[] = [];
export const hermiteList = (L: number): Int32Array => {
  if (tuvCache[L]) return tuvCache[L];
  const out: number[] = [];
  for (let n = 0; n <= L; n++)
    for (let t = n; t >= 0; t--)
      for (let u = n - t; u >= 0; u--) out.push(t, u, n - t - u);
  return (tuvCache[L] = Int32Array.from(out));
};
export const nherm = (L: number) => ((L + 1) * (L + 2) * (L + 3)) / 6;

const fbuf = new Float64Array(32);
let rA = new Float64Array(0);
let rB = new Float64Array(0);
export const hermiteR = (L: number, alpha: number, X: number, Y: number, Z: number, out: Float64Array) => {
  const S = L + 1;
  const S2 = S * S;
  boys(L, alpha * (X * X + Y * Y + Z * Z), fbuf);
  if (L === 0) {
    out[0] = fbuf[0];
    return out;
  }
  if (rA.length < S2 * S) {
    rA = new Float64Array(S2 * S);
    rB = new Float64Array(S2 * S);
  }
  let prev = rA;
  let cur = rB;
  const m2a = -2 * alpha;
  let pw = 1;
  for (let k = 0; k < L; k++) pw *= m2a;
  prev[0] = pw * fbuf[L];
  for (let n = L - 1; n >= 0; n--) {
    pw /= m2a;
    const target = n === 0 ? out : cur;
    target[0] = pw * fbuf[n];
    const top = L - n;
    for (let s = 1; s <= top; s++)
      for (let t = s; t >= 0; t--)
        for (let u = s - t; u >= 0; u--) {
          const v = s - t - u;
          let r: number;
          if (t > 0) {
            r = X * prev[(t - 1) * S2 + u * S + v];
            if (t > 1) r += (t - 1) * prev[(t - 2) * S2 + u * S + v];
          } else if (u > 0) {
            r = Y * prev[(u - 1) * S + v];
            if (u > 1) r += (u - 1) * prev[(u - 2) * S + v];
          } else {
            r = Z * prev[v - 1];
            if (v > 1) r += (v - 1) * prev[v - 2];
          }
          target[t * S2 + u * S + v] = r;
        }
    if (n > 0) {
      const tmp = prev;
      prev = cur;
      cur = tmp;
    }
  }
  return out;
};
