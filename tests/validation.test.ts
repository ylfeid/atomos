import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CASES, passed } from '../src/chem/cases.ts';

for (const c of CASES.filter((c) => !c.id.startsWith('pyscf-')))
  test(`validation: ${c.title}`, async () => {
    const r = await c.run({});
    const failed = r.metrics.filter((m) => m.limit !== undefined && !(m.value <= m.limit));
    assert.ok(passed(r), failed.map((m) => `${m.label}: ${m.value} > ${m.limit}`).join('; '));
  });
