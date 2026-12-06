import { writeFileSync } from 'node:fs';

const SETS = [
  { name: 'STO-3G', file: 'sto-3g' },
  { name: '6-31G', file: '6-31g' },
  { name: '6-31G*', file: '6-31gs' },
];

const api = 'https://www.basissetexchange.org/api';
const fetched = new Date().toISOString().slice(0, 10);

for (const set of SETS) {
  const url = `${api}/basis/${encodeURIComponent(set.name.toLowerCase())}/format/json/?elements=1-10&version=1`;
  const d = await (await fetch(url)).json();
  const elements: Record<string, { l: number[]; exps: number[]; coefs: number[][] }[]> = {};
  for (const [z, el] of Object.entries<any>(d.elements)) {
    elements[z] = el.electron_shells.map((s: any) => ({
      l: s.angular_momentum,
      exps: s.exponents.map(Number),
      coefs: s.coefficients.map((c: string[]) => c.map(Number)),
    }));
  }
  const out = {
    name: set.name,
    source: `Basis Set Exchange, ${d.name} version ${d.version} (${d.revision_description}, revised ${d.revision_date}), fetched ${fetched}`,
    url,
    cartesian: d.function_types.includes('gto_cartesian'),
    elements,
  };
  writeFileSync(`src/chem/basis/${set.file}.json`, JSON.stringify(out) + '\n');
  console.log(set.name, out.source);
}
