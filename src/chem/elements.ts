export const SYMBOLS = ['', 'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne'];

export const ISOTOPE_MASS = [0, 1.00782503223, 4.00260325413, 7.0160034366, 9.012183065, 11.00930536, 12.0, 14.00307400443, 15.99491461957, 18.99840316273, 19.9924401762];

export const COVALENT_RADIUS = [0, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58];

export const ATOM_COLOR: [number, number, number][] = [
  [0, 0, 0],
  [0.9, 0.9, 0.88],
  [0.85, 1.0, 1.0],
  [0.8, 0.5, 1.0],
  [0.76, 1.0, 0.0],
  [1.0, 0.71, 0.71],
  [0.36, 0.37, 0.4],
  [0.28, 0.42, 0.95],
  [0.93, 0.24, 0.2],
  [0.56, 0.88, 0.31],
  [0.7, 0.89, 0.96],
];

export const BOHR = 0.52917721092;
export const HARTREE_EV = 27.211386245988;
export const DEBYE = 2.541746473;
export const AMU_ME = 1822.888486209;
export const HARTREE_CM = 219474.6313632;
export const IR_KM_MOL = 974.8801118;

export const atomicNumber = (sym: string) => {
  const z = SYMBOLS.indexOf(sym);
  if (z < 1) throw new Error(`unknown element ${sym}`);
  return z;
};
