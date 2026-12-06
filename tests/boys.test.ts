import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boys, boysSeries, NMAX } from '../src/chem/boys.ts';
import ref from '../src/chem/reference/boys.json' with { type: 'json' };

test('Boys function matches mpmath to 1e-14 (relative), n = 0–20, T = 0–500', () => {
  const out = new Float64Array(NMAX + 1);
  for (const row of ref.values) {
    boys(NMAX, row.t, out);
    row.f.forEach((f, n) => assert.ok(Math.abs(out[n] - f) <= 1e-14 * Math.abs(f), `F_${n}(${row.t}) = ${out[n]} vs ${f}`));
  }
});

test('Boys function: lower orders agree when asking for fewer', () => {
  const a = new Float64Array(NMAX + 1);
  const b = new Float64Array(NMAX + 1);
  for (const t of [0.01, 3.3, 27.1, 61]) {
    boys(NMAX, t, a);
    boys(3, t, b);
    for (let n = 0; n <= 3; n++) assert.ok(Math.abs(a[n] - b[n]) <= 2e-15 * a[n]);
  }
});

test('Boys series reproduces F_0(T) = √π erf(√T) / (2√T)', () => {
  assert.ok(Math.abs(boysSeries(0, 4) - (Math.sqrt(Math.PI) * 0.9953222650189527) / 4) < 1e-15);
});
