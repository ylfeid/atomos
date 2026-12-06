export const NMAX = 20;
const TAYLOR = 8;
const STEP = 0.1;
const TMAX = 50;
const NT = Math.round(TMAX / STEP) + 1;
const NTAB = NMAX + TAYLOR + 1;

const series = (n: number, t: number) => {
  let term = 1 / (2 * n + 1);
  let sum = term;
  for (let k = 1; k < 2000; k++) {
    term *= (2 * t) / (2 * n + 2 * k + 1);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return Math.exp(-t) * sum;
};

const table = new Float64Array(NT * NTAB);
for (let i = 0; i < NT; i++) {
  const t = i * STEP;
  const et = Math.exp(-t);
  table[i * NTAB + NTAB - 1] = series(NTAB - 1, t);
  for (let n = NTAB - 1; n > 0; n--) table[i * NTAB + n - 1] = (2 * t * table[i * NTAB + n] + et) / (2 * n - 1);
}

const INV_FACT = Array.from({ length: TAYLOR }, (_, k) => {
  let f = 1;
  for (let j = 2; j <= k; j++) f *= j;
  return 1 / f;
});

export const boys = (nmax: number, t: number, out: Float64Array) => {
  if (t < TMAX) {
    const i = Math.round(t / STEP);
    const dt = i * STEP - t;
    const base = i * NTAB + nmax;
    let s = 0;
    let p = 1;
    for (let k = 0; k < TAYLOR; k++) {
      s += table[base + k] * p * INV_FACT[k];
      p *= dt;
    }
    out[nmax] = s;
    if (nmax > 0) {
      const et = Math.exp(-t);
      for (let n = nmax; n > 0; n--) out[n - 1] = (2 * t * out[n] + et) / (2 * n - 1);
    }
  } else {
    out[0] = 0.5 * Math.sqrt(Math.PI / t);
    if (nmax > 0) {
      const et = Math.exp(-t);
      const inv2t = 0.5 / t;
      for (let n = 0; n < nmax; n++) out[n + 1] = ((2 * n + 1) * out[n] - et) * inv2t;
    }
  }
  return out;
};

export const boysSeries = series;
