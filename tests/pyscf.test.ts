import { test } from 'node:test';
import assert from 'node:assert/strict';
import { comparePyscf } from '../src/chem/cases.ts';
import inputs from '../src/chem/reference/inputs.json' with { type: 'json' };
import type { BasisName } from '../src/chem/basis.ts';
import type { Method } from '../src/chem/scf.ts';

for (const m of inputs.molecules)
  for (const basis of inputs.bases as BasisName[])
    for (const method of ['rhf', 'uhf'] as Method[])
      test(`${m.id} ${basis} ${method} vs PySCF`, async () => {
        const c = await comparePyscf(m, basis, method);
        assert.ok(c.dE < 1e-8, `ΔE ${c.dE}`);
        assert.ok(c.dEps < 1e-8, `Δε ${c.dEps}`);
        assert.ok(c.dMu < 1e-8, `Δμ ${c.dMu}`);
        assert.ok(c.dQ < 1e-8, `Δq ${c.dQ}`);
        assert.ok(c.dG < 1e-8, `Δg ${c.dG}`);
      });
