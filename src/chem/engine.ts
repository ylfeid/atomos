import { buildBasis, type Atom, type BasisName } from './basis.ts';
import { dipole, gradient, mulliken } from './properties.ts';
import { LocalJK, scf, type JKBuilder, type Method, type ScfResult } from './scf.ts';
import type { Basis } from './basis.ts';
import type { Mat } from './linalg.ts';

export interface EngineOptions {
  basis: BasisName;
  method: Method;
  charge: number;
  multiplicity: number;
  eTol?: number;
  dTol?: number;
  jkFactory?: (basis: Basis) => Promise<JKBuilder> | JKBuilder;
}

export interface Solution {
  result: ScfResult;
  energy: number;
  dipole: [number, number, number];
  charges: Float64Array;
  gradient?: Float64Array;
  timings: { integrals: number; scf: number; gradient: number; total: number };
}

export class Engine {
  opts: EngineOptions;
  private last: Mat[] | null = null;
  private lastAtoms: Atom[] | null = null;

  constructor(opts: EngineOptions) {
    this.opts = opts;
  }

  reset() {
    this.last = null;
    this.lastAtoms = null;
  }

  private guessFor(atoms: Atom[]): Mat[] | 'sad' {
    if (!this.last || !this.lastAtoms || this.lastAtoms.length !== atoms.length) return 'sad';
    let dmax = 0;
    for (let i = 0; i < atoms.length; i++)
      for (let c = 0; c < 3; c++) dmax = Math.max(dmax, Math.abs(atoms[i].xyz[c] - this.lastAtoms[i].xyz[c]));
    return dmax < 0.5 ? this.last : 'sad';
  }

  async solve(atoms: Atom[], { withGradient = false, breakSymmetry = false, guess, loose = false }: { withGradient?: boolean; breakSymmetry?: boolean; guess?: 'core' | 'sad'; loose?: boolean } = {}): Promise<Solution> {
    const t0 = performance.now();
    const basis = buildBasis(atoms, this.opts.basis);
    const jk: JKBuilder = this.opts.jkFactory ? await this.opts.jkFactory(basis) : new LocalJK(basis);
    const t1 = performance.now();
    const g = guess ?? (breakSymmetry ? 'core' : this.guessFor(atoms));
    const result = await scf(basis, {
      method: this.opts.method,
      charge: this.opts.charge,
      multiplicity: this.opts.multiplicity,
      guess: g,
      basisName: this.opts.basis,
      breakSymmetry,
      eTol: loose ? 1e-8 : this.opts.eTol,
      dTol: loose ? 1e-5 : this.opts.dTol,
      jk,
    });
    const t2 = performance.now();
    this.last = result.D.map((d) => Float64Array.from(d));
    this.lastAtoms = atoms.map((a) => ({ z: a.z, xyz: [...a.xyz] as [number, number, number] }));
    const grad = withGradient ? gradient(result, jk.gradient2e ? await jk.gradient2e(result.D) : undefined) : undefined;
    const t3 = performance.now();
    return {
      result,
      energy: result.energy,
      dipole: dipole(result),
      charges: mulliken(result),
      gradient: grad,
      timings: { integrals: t1 - t0, scf: t2 - t1, gradient: t3 - t2, total: t3 - t0 },
    };
  }
}
