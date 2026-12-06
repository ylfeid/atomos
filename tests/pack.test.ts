import { test } from 'node:test';
import assert from 'node:assert/strict';
import { buildBasis } from '../src/chem/basis.ts';
import { molecule, toAtoms } from '../src/chem/molecules.ts';
import { oneElectron } from '../src/chem/oneints.ts';
import { espFromHermite, packDensityHermite, spinSquared } from '../src/chem/pack.ts';
import { totalDensity } from '../src/chem/properties.ts';
import { scf } from '../src/chem/scf.ts';

test('ESP from the packed Hermite density equals nuclear-attraction integrals (H₂CO, 6-31G*)', async () => {
  const atoms = toAtoms(molecule('h2co').atoms);
  const basis = buildBasis(atoms, '6-31g*');
  const r = await scf(basis, { guess: 'sad', basisName: '6-31g*' });
  const P = totalDensity(r);
  const { data } = packDensityHermite(basis, P, 0);
  const f64 = Float64Array.from(data);
  for (const pt of [[0.3, 1.1, -2.0], [2.5, -0.7, 1.9], [0, 0, 4.5]] as [number, number, number][]) {
    const { V } = oneElectron(basis, [{ z: 1, xyz: pt }]);
    let el = 0;
    for (let k = 0; k < V.length; k++) el += P[k] * V[k];
    let nuc = 0;
    for (const a of atoms) nuc += a.z / Math.hypot(pt[0] - a.xyz[0], pt[1] - a.xyz[1], pt[2] - a.xyz[2]);
    const got = espFromHermite(f64, atoms, pt);
    assert.ok(Math.abs(got - (nuc + el)) < 2e-6 * Math.max(1, Math.abs(nuc)), `${got} vs ${nuc + el}`);
  }
});

test('⟨S²⟩: 0.75 for a doublet, 0 for a closed shell treated by UHF', async () => {
  const h = await scf(buildBasis([{ z: 1, xyz: [0, 0, 0] }], '6-31g'), { method: 'uhf', multiplicity: 2 });
  assert.ok(Math.abs(spinSquared(h.D[0], h.D[1], h.S, 1, 0) - 0.75) < 1e-12);
  const w = await scf(buildBasis(toAtoms(molecule('h2o').atoms), 'sto-3g'), { method: 'uhf' });
  assert.ok(Math.abs(spinSquared(w.D[0], w.D[1], w.S, 5, 5)) < 1e-9);
});
