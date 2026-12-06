import { test } from 'node:test';
import assert from 'node:assert/strict';
import { optimize } from '../src/chem/optimize.ts';

test('optimize: rejected steps shrink below the floor and converge', async () => {
  const k = 400;
  const seen: string[] = [];
  const res = await optimize(
    [{ z: 1, xyz: [0, 0, 0] }, { z: 1, xyz: [0, 0, 1.4001] }],
    async (atoms) => {
      seen.push(atoms.map((a) => a.xyz.join(',')).join(';'));
      const d = atoms[1].xyz[2] - atoms[0].xyz[2];
      const g = 2 * k * (d - 1.4);
      return { energy: k * (d - 1.4) ** 2, gradient: Float64Array.from([0, 0, -g, 0, 0, g]) };
    },
    { gmax: 1e-6, grms: 1e-6 },
  );
  assert.ok(res.converged);
  for (let i = 1; i < seen.length; i++) assert.notEqual(seen[i], seen[i - 1], `evaluation ${i} repeats the previous geometry`);
});
