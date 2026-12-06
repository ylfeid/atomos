import { test } from 'node:test';
import assert from 'node:assert/strict';
import { eigh, mul, transpose } from '../src/chem/linalg.ts';

test('eigh: A V = V Λ and VᵀV = I for a random symmetric matrix', () => {
  const n = 23;
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) a[i * n + j] = a[j * n + i] = rnd();
  const { w, v } = eigh(a, n);
  const av = mul(a, v, n, n, n);
  for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) assert.ok(Math.abs(av[i * n + k] - v[i * n + k] * w[k]) < 1e-13);
  const vtv = mul(transpose(v, n, n), v, n, n, n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) assert.ok(Math.abs(vtv[i * n + j] - (i === j ? 1 : 0)) < 1e-13);
  for (let k = 1; k < n; k++) assert.ok(w[k] >= w[k - 1]);
});

test('eigh: degenerate spectrum', () => {
  const n = 4;
  const a = new Float64Array(n * n);
  for (let i = 0; i < n; i++) a[i * n + i] = i < 2 ? 1 : 3;
  const { w } = eigh(a, n);
  assert.deepEqual([...w], [1, 1, 3, 3]);
});
