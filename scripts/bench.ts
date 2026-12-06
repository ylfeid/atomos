import { buildBasis, type BasisName } from '../src/chem/basis.ts';
import { Engine } from '../src/chem/engine.ts';
import { cloneAtoms, MOLECULES, toAtoms } from '../src/chem/molecules.ts';
import { LocalJK } from '../src/chem/scf.ts';

const basis = (process.argv[2] ?? '6-31g*') as BasisName;
const rows: string[][] = [];
for (const m of MOLECULES) {
  const atoms = toAtoms(m.atoms);
  const b = buildBasis(atoms, basis);
  const jk = new LocalJK(b);
  const eng = new Engine({ basis, method: 'rhf', charge: m.charge, multiplicity: m.multiplicity });
  const cold = await eng.solve(atoms, { withGradient: true });
  const moved = cloneAtoms(atoms);
  moved[moved.length - 1].xyz[0] += 0.05;
  const warm = await eng.solve(moved, { loose: true });
  rows.push([
    m.formula,
    String(b.nbf),
    String(jk.stats.quartets),
    (jk.stats.integrals / 1e6).toFixed(2),
    cold.timings.integrals.toFixed(0),
    `${cold.timings.scf.toFixed(0)} / ${cold.result.iterations}`,
    cold.timings.gradient.toFixed(0),
    `${warm.timings.total.toFixed(0)} / ${warm.result.iterations}`,
  ]);
  console.error(`${m.id} done`);
}
const head = ['molecule', 'nbf', 'shell quartets', 'integrals (M)', 'ERI ms', 'SCF ms / it', 'gradient ms', 'drag re-solve ms / it'];
console.log(`| ${head.join(' | ')} |\n|${head.map(() => '---').join('|')}|`);
for (const r of rows) console.log(`| ${r.join(' | ')} |`);
console.log(`\n${basis.toUpperCase()}, RHF, Node ${process.version}, one thread.`);
