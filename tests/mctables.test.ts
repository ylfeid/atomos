import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildTables, extractCPU, MAX_TRIS } from '../src/gpu/mctables.ts';

test('marching-cubes tables: every case closes, at most MAX_TRIS triangles', () => {
  const { counts } = buildTables();
  assert.equal(counts[0], 0);
  assert.equal(counts[255], 0);
  assert.equal(counts[1], 1);
  assert.ok(Math.max(...counts) <= MAX_TRIS);
});

test('marching cubes: two overlapping blobs give a closed, crack-free surface', () => {
  const n = 24;
  const f = (x: number, y: number, z: number) =>
    Math.exp(-((x - 9) ** 2 + (y - 12) ** 2 + (z - 11) ** 2) / 18) + Math.exp(-((x - 15) ** 2 + (y - 11) ** 2 + (z - 13) ** 2) / 14) - 0.6 * Math.exp(-((x - 12) ** 2 + (y - 12) ** 2 + (z - 12) ** 2) / 4);
  const p = extractCPU(f, n, 0.35);
  assert.ok(p.length > 0);
  const key = (k: number) => `${p[3 * k].toFixed(6)},${p[3 * k + 1].toFixed(6)},${p[3 * k + 2].toFixed(6)}`;
  const edges = new Map<string, number>();
  for (let t = 0; t < p.length / 9; t++) {
    const v = [key(3 * t), key(3 * t + 1), key(3 * t + 2)];
    for (let e = 0; e < 3; e++) {
      const [a, b] = [v[e], v[(e + 1) % 3]].sort();
      if (a === b) continue;
      edges.set(a + '|' + b, (edges.get(a + '|' + b) ?? 0) + 1);
    }
  }
  const bad = [...edges.values()].filter((c) => c !== 2).length;
  assert.equal(bad, 0, `${bad} edges not shared by exactly two triangles`);
});
