import { writeFileSync } from 'node:fs';
import { MOLECULES, scanGeometry, toAtoms } from '../src/chem/molecules.ts';
import { BOHR } from '../src/chem/elements.ts';

const round = (x: number) => Number(x.toFixed(12));
const atomsOut = (atoms: ReturnType<typeof toAtoms>) => atoms.map((a) => ({ z: a.z, xyz: a.xyz.map(round) }));

const molecules = MOLECULES.map((m) => {
  const atoms = toAtoms(m.atoms);
  const s = m.scan;
  const values = Array.from({ length: s.steps }, (_, k) => round(s.from + ((s.to - s.from) * k) / (s.steps - 1)));
  return {
    id: m.id,
    charge: m.charge,
    multiplicity: m.multiplicity,
    atoms: atomsOut(atoms),
    scan: { kind: s.kind, atoms: s.atoms, values, geometries: values.map((v) => atomsOut(scanGeometry(atoms, s, v))) },
  };
});

const h2 = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0];

writeFileSync(
  'src/chem/reference/inputs.json',
  JSON.stringify({ bohr: BOHR, bases: ['sto-3g', '6-31g', '6-31g*'], molecules, h2 }, null, 0) + '\n',
);
console.log(`${molecules.length} molecules, ${molecules.reduce((s, m) => s + m.scan.values.length, 0)} scan points`);
