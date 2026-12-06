# Atomos

Hartree–Fock quantum chemistry in the browser, fast enough to pull on. Pick a molecule, grab an atom and drag it, and the self-consistent field re-converges under your hand. The orbitals, the electron density and the electrostatic potential follow in real time. Relax the geometry with analytic gradients, compute the vibrations and the IR spectrum, scan a bond, or watch restricted Hartree–Fock fail to break H₂ while unrestricted Hartree–Fock gets it right. Every number the lab shows is checked against PySCF, against NIST's CCCBDB, and against experiment.

**[Open the lab](https://ylfeid.xyz/atomos/)** (needs WebGPU) · **[Validation suite](https://ylfeid.xyz/atomos/validation.html)**

![The HOMO of formaldehyde in 6-31G*, the 2b₂ lone pair on oxygen: copper is the positive lobe, blue the negative](docs/hero.jpg)

## What it does

- **13 molecules**, from H₂ to benzene, all at experimental geometries with their sources (NIST CCCBDB; Benedict, Gailar & Plyler for water). The molecules are H₂, HeH⁺, LiH, HF, H₂O, NH₃, CH₄, N₂, CO, HCN, H₂CO, C₂H₄ and C₆H₆.
- **Three basis sets**, STO-3G, 6-31G and 6-31G* (Cartesian d), for H through Ne, taken from the Basis Set Exchange.
- **RHF and UHF**, with ⟨S²⟩ shown for UHF.
- **Drag an atom** and the molecule re-solves from the previous density. Only the integrals that touch the moved atom are recomputed.
- **Orbitals** as copper and blue isosurfaces. An orbital ladder labels each level with its irreducible representation in the detected point group (Td, D₆h, D₃h, C₃v, D₂h, C₂v, C₂h, Cs, C₂, Ci, C₁, C∞v, D∞h). Benzene's HOMO is the 1e₁g π pair and its LUMO 1e₂u.
- **Electron density** isosurfaces, and the **electrostatic potential** mapped onto the 0.002 e/a₀³ density surface.
- **Properties**: dipole moment, Mulliken charges, and a geometry table against experiment.
- **Relax**: BFGS on analytic gradients.
- **Vibrate**: Hessian from finite differences of analytic gradients, normal modes drawn as arrows, and an IR spectrum against the experimental band centres.
- **Scan** a bond length or angle and compare the curve with PySCF. For H₂ the exact curve is plotted as well.

## What it shows

The full tables are in [docs/validation.md](docs/validation.md), written by `npm run figures` from the same cases the tests and the validation page run.

**1. Hartree–Fock bonds are too short, and they come out exactly as short as they should.** Relaxed at HF/6-31G*, every bond agrees with PySCF + geomeTRIC to 1.1·10⁻⁶ Å and every angle to 8·10⁻⁵°. Against CCCBDB's own HF/6-31G* geometries the worst bond is 0.3 mÅ off and the worst angle 0.05°. Against experiment the bonds are 3–24 mÅ short, with the multiple bonds (N≡N, C≡N, C=O, C=C) the shortest. That is the known signature of a method without electron correlation: it overweights ionic configurations, too little density goes into antibonding orbitals, and bonds contract.

| Bond | HF/6-31G* | Experiment | Δ |
| --- | --- | --- | --- |
| H₂O r(OH) | 0.9473 Å | 0.9572 Å | −9.9 mÅ |
| N₂ r(NN) | 1.0784 Å | 1.0977 Å | −19.3 mÅ |
| HCN r(CN) | 1.1325 Å | 1.1560 Å | −23.5 mÅ |
| C₂H₄ r(CC) | 1.3169 Å | 1.3390 Å | −22.1 mÅ |
| C₆H₆ r(CC) | 1.3862 Å | 1.3970 Å | −10.8 mÅ |

**2. Hartree–Fock vibrations are 10% too stiff, and one factor fixes most of it.** The harmonic frequencies agree with PySCF's analytic Hessian to 0.024 cm⁻¹ and the IR intensities to 0.003 km/mol. Unscaled they sit about 10% above experiment: short, stiff bonds, plus anharmonicity that a harmonic model leaves out. CCCBDB's scale factor for HF/6-31G*, 0.8985, brings 37 fundamentals of 11 molecules to 4.0% RMS. Water comes out at 3657, 1641 and 3764 cm⁻¹ against the experimental 3657, 1595 and 3756. The modes a single factor cannot fix are the floppy ones: the NH₃ umbrella (+14%, a double-well inversion mode) and the HCN bend (+12%).

![H₂O: scaled HF/6-31G* stick spectrum against the experimental band centres](docs/frequencies-1.svg)

**3. RHF cannot break a bond; UHF can.** RHF keeps both electrons of H₂ in one spatial orbital. As the atoms separate it is left with half H⁺ + H⁻, and at 10 a₀ it lies 0.25 Eh (6-31G) above two hydrogen atoms. UHF follows RHF until the Coulson–Fischer point near 1.2 Å, then breaks spin symmetry and reaches 2E(H) to 1·10⁻⁷ Eh. Both agree with PySCF along the whole curve to 10⁻¹³ Eh. Neither reaches the exact curve (Kołos & Wolniewicz; Sims & Hagstrom): the gap at equilibrium, about 0.05 Eh, is mostly correlation energy, with a little from the small basis.

![H₂ dissociation in 6-31G: RHF, UHF and the exact curve](docs/h2-2.svg)

**4. The integrals are right to machine precision.** Over every molecule, basis and method, against PySCF 2.10 at identical geometries:

| Quantity | Worst difference | Limit |
| --- | --- | --- |
| Total energy | 2.0·10⁻¹² Eh | 10⁻⁸ |
| Orbital energies | 1.6·10⁻⁹ Eh | 10⁻⁸ |
| Dipole | 5.0·10⁻⁹ a.u. | 10⁻⁸ |
| Mulliken charges | 3.5·10⁻⁹ e | 10⁻⁸ |
| Analytic gradient | 1.7·10⁻⁹ Eh/a₀ | 10⁻⁸ |
| Energy along 13 bond and angle scans | 1.3·10⁻¹¹ Eh | 10⁻⁸ |

The remaining differences come from the SCF convergence threshold, not from the integrals.

![The electrostatic potential of benzene on its 0.002 e/a₀³ density surface: the π face is negative (copper), the hydrogen rim positive (blue)](docs/esp.jpg)

## Speed

Everything chemical runs on the CPU in double precision, in Web Workers. Measured on an Apple M5 (4 performance and 6 efficiency cores).

**In the browser.** These numbers are for a gentle drag in 6-31G*: an atom moved a few hundredths of an ångström per frame. Rendering stays at 60 fps in every case, because the solver runs in workers and never blocks the page.

| Molecule | Basis functions | Pool workers | Drag re-solve | SCF iterations | Re-solves/s | Frame time | Relax | Vibrate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H₂O | 19 | – (in the solver) | 9 ms | 5 | 30 | 16.7 ms | 0.6 s | 1.2 s |
| NH₃ | 21 | 8 | 4 ms | 4 | 30 | 16.7 ms | 0.4 s | 0.6 s |
| HCN | 32 | 8 | 12 ms | 6 | 30 | 16.7 ms | 2.0 s | 2.4 s |
| H₂CO | 34 | 8 | 14 ms | 6 | 30 | 16.7 ms | 1.4 s | 3.4 s |
| C₂H₄ | 38 | 8 | 21 ms | 6 | 30 | 16.7 ms | 2.4 s | 6.8 s |
| C₆H₆ | 102 | 8 | 578 ms | 9 | 1.7 | 16.7 ms | 226 s | – |

Times are medians from `scripts/browser-bench.mjs` (headless Chromium 159, Metal). The benchmark moves the mouse about 30 times a second, so 30 re-solves/s means the solver kept up with every move. Relax starts from wherever the drag left the molecule. Below 20 basis functions the pool is not worth its messages, and the solver works alone.

Water re-converges in about half a frame. Everything up to ethylene keeps up with the mouse. Benzene (102 basis functions, 663k shell quartets) manages 1.7 re-solves per second. That misses the original target of ten re-solves a second for ten atoms in 6-31G*: the four-index integrals grow roughly as N⁴, and the J/K build over 14 million integrals costs ~100 ms per SCF iteration on one core. The pool spreads that over the cores, but the efficiency cores are about half as fast as the performance cores. Benzene's Relax is slow for the same reason. From the experimental geometry it takes 4 steps and 30 s, about 7 s per analytic gradient across the pool. From the distorted geometry the benchmark leaves behind it needs 24 gradients and almost four minutes.

**In Node, one thread** (`npm run bench`). Columns:

- *ERI*: building all two-electron integrals.
- *SCF*: the SCF from a superposition of atomic densities.
- *gradient*: the analytic gradient.
- *drag re-solve*: one atom moved 0.05 a₀ with a warm start.

| Molecule | nbf | Shell quartets | Integrals | ERI | SCF / iterations | Gradient | Drag re-solve / iterations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H₂O | 19 | 1,540 | 0.02 M | 6 ms | 7 ms / 11 | 124 ms | 8 ms / 7 |
| NH₃ | 21 | 3,081 | 0.03 M | 9 ms | 9 ms / 11 | 137 ms | 12 ms / 7 |
| CH₄ | 23 | 5,565 | 0.05 M | 12 ms | 9 ms / 9 | 84 ms | 15 ms / 6 |
| N₂ | 30 | 3,081 | 0.13 M | 25 ms | 8 ms / 9 | 322 ms | 32 ms / 7 |
| HCN | 32 | 5,565 | 0.17 M | 31 ms | 12 ms / 11 | 363 ms | 44 ms / 8 |
| H₂CO | 34 | 9,316 | 0.21 M | 41 ms | 17 ms / 12 | 403 ms | 53 ms / 8 |
| C₂H₄ | 38 | 22,155 | 0.31 M | 67 ms | 23 ms / 10 | 560 ms | 80 ms / 6 |
| C₆H₆ | 102 | 663,335 | 14.4 M | 2.4 s | 0.88 s / 9 | 24 s | 3.1 s / 7 |

In the browser a pool of workers splits the integrals and the J/K build into fixed stripes. It shares the gradient out in small chunks to whichever worker is free, and refreshes only the quartets that touch the moved atom. A benzene drag re-solve is about five times faster than the single-thread figure, and a gradient about 3.5 times.

## Method

**Basis sets.** STO-3G, 6-31G and 6-31G* come from the Basis Set Exchange as JSON, with six Cartesian d functions as in Pople's original definition and in PySCF with `cart=True`. Contractions are renormalised. SP shells are split into s and p.

**Integrals.** Overlap, kinetic, nuclear attraction and electron repulsion integrals use the McMurchie–Davidson scheme: Hermite expansion coefficients E from the recursion

$$
E^{ij}_{t} = \frac{1}{2p}E^{i-1,j}_{t-1} + X_{PA}\,E^{i-1,j}_{t} + (t+1)\,E^{i-1,j}_{t+1}
$$

and Hermite Coulomb integrals R<sub>tuv</sub> from the Boys function, built by downward recursion from F<sub>n</sub>(T). F<sub>n</sub> uses an 8-term Taylor expansion about a tabulated grid below T = 50 and the erf form with upward recursion above it, and matches 40-digit mpmath values to 1.7·10⁻¹⁵ relative error for n ≤ 20 over 0 ≤ T ≤ 500.

The electron repulsion integrals are computed once per geometry over unique shell quartets (8-fold permutational symmetry). Quartets are screened by the Schwarz bound √(ij|ij)·√(kl|kl) < 10⁻¹². Each primitive bra is contracted against the summed ket in Hermite space before the bra is transformed back to Cartesians.

**SCF.** Roothaan–Hall for RHF and Pople–Nesbet for UHF, with symmetric orthogonalisation. The first guess is a superposition of atomic densities; after that the previous density is used. DIIS extrapolates on the orbital gradient FDS − SDF. When DIIS stalls, the solver falls back to damping and a level shift. Convergence is 10⁻¹⁰ Eh and 10⁻⁸ on the gradient's RMS. While you drag, 10⁻⁸ Eh and 10⁻⁵ are enough, because the energy error is quadratic in the density error; when you let go, the solver tightens again. Singlet UHF starts from a guess with the HOMO and LUMO rotated by 45° in opposite senses for α and β, so it can find the broken-symmetry solution.

**Gradients and vibrations.** The analytic gradient is

$$
\frac{\partial E}{\partial X} = \sum_{\mu\nu} P_{\mu\nu}\frac{\partial h_{\mu\nu}}{\partial X} + \tfrac12\sum_{\mu\nu\lambda\sigma}\Gamma_{\mu\nu\lambda\sigma}\frac{\partial(\mu\nu|\lambda\sigma)}{\partial X} - \sum_{\mu\nu} W_{\mu\nu}\frac{\partial S_{\mu\nu}}{\partial X} + \frac{\partial V_{NN}}{\partial X}
$$

with the energy-weighted density W. It includes the derivative of the nuclear-attraction operator itself, and uses translational invariance for the fourth centre of each ERI derivative.

- **Relax** runs BFGS in Cartesian coordinates with a trust radius.
- **Vibrate** differentiates the gradient centrally at ±0.0025 a₀, mass-weights the Hessian and projects out translations and rotations before diagonalising.
- **IR intensities** come from dipole derivatives on the same displacements.

**Symmetry.** The point group is detected from the geometry. Each orbital is labelled by projecting it onto the irreducible representations with characters ⟨ψ|R̂ψ⟩. Here R̂ acts on the atomic orbitals as a permutation of centres combined with a rotation of the Cartesian components.

**Workers.**

- A solver worker owns the SCF.
- A pool of integral workers (one fewer than the logical cores, up to 8) each holds a stripe of the shell quartets, partitioned by striding so the work is balanced.
- Each J/K build is a broadcast of the density and a sum of partial matrices.
- The two-electron gradient is cut into chunks of equal estimated cost, handed to whichever worker is free, because performance and efficiency cores differ about twofold.
- When atoms move, each pool worker recomputes only the quartets that touch them, until the geometry has drifted 1 a₀ from where the quartet list was built.
- Drag events are coalesced, so the solver always works on the newest geometry.

**GPU.** The solver ships the MO coefficients and the packed basis to the GPU each solve, and four WGSL compute passes turn them into pictures:

1. Evaluate an orbital or the density on a grid: 72³ points by default, 44³ while dragging, adapting to frame time.
2. Run marching cubes, in a single pass with an atomic counter that becomes the indirect draw count. Triangles are wound along the field gradient.
3. Compute the electrostatic potential on a coarse grid from the density written as a sum of Hermite Gaussians, using the same McMurchie–Davidson R recursion in f32.
4. Draw atoms and bonds as instanced spheres and cylinders, and the surface as a two-pass transparent mesh. The ESP is sampled trilinearly onto the surface.

## Validation

[validation.html](https://ylfeid.xyz/atomos/validation.html) runs every case in the browser, in the same workers as the lab. `npm test` runs the same cases in Node, along with unit tests of the integrals, linear algebra and marching-cubes tables (100 checks, about 5 minutes).

| Case | Reference | Result |
| --- | --- | --- |
| Boys function F<sub>0</sub>–F<sub>20</sub>, T = 0–500 | mpmath, 40 digits | 1.7·10⁻¹⁵ relative |
| H₂ (R = 1.4 a₀) and HeH⁺ (R = 1.4632 a₀) in STO-3G | Szabo & Ostlund, §3.5.2 and the Appendix B program output | H₂: within half a unit of the last printed digit. HeH⁺: S₁₂ to 5·10⁻¹¹, H<sup>core</sup> to 1.5·10⁻⁷, E to 3.3·10⁻⁶ Eh (see below) |
| 13 molecules × 3 bases × RHF/UHF: E, ε, μ, q, ∇E | PySCF 2.10, `cart=True` | ≤ 2·10⁻⁹, limit 10⁻⁸ |
| 13 bond and angle scans | PySCF | 1.3·10⁻¹¹ Eh |
| HF/6-31G* geometries | PySCF + geomeTRIC; CCCBDB HF/6-31G* | 1.1·10⁻⁶ Å; 0.3 mÅ, 0.05° |
| Harmonic frequencies and IR intensities | PySCF analytic Hessian; CCCBDB HF/6-31G* | 0.024 cm⁻¹, 0.003 km/mol; 3.8 cm⁻¹ |
| Scaled frequencies | experimental fundamentals (CCCBDB) | 4.0% RMS over 37 modes |
| H₂ dissociation | PySCF; 2E(H) at 10 a₀; Kołos–Wolniewicz/Sims–Hagstrom | 10⁻¹³ Eh; UHF to 1·10⁻⁷ Eh |

Three reference values needed care:

- **HeH⁺.** Szabo & Ostlund's program does not renormalise its contraction. With six-digit coefficients the norm is 1 + 1.4·10⁻⁶, and once that is reproduced S₁₂ agrees to 5·10⁻¹¹. The program also evaluates F₀ through the Abramowitz–Stegun erf approximation (error up to 1.5·10⁻⁷), which moves its energies by a few µEh. Those rows allow 10⁻⁵.
- **CO.** CCCBDB lists 1.1073 Å for CO at HF/6-31G*. Atomos and PySCF (with geomeTRIC) both give 1.1138 Å, from the same basis and the same experimental starting point. The CCCBDB entry is shown but left out of the score.
- **CCCBDB frequencies** are whole wavenumbers from another program's optimisation, so they allow 5 cm⁻¹. PySCF, run on exactly the same footing, allows 0.5.

PySCF reference data comes from `scripts/reference.py`, CCCBDB data from `scripts/cccbdb.py`, and both are checked in under `src/chem/reference/`.

## Controls

| Input | Action |
| --- | --- |
| Drag an atom | Move it; the molecule re-solves as you go |
| Drag empty space / right-drag / wheel | Orbit / pan / zoom |
| Click a level in the ladder, ↑ / ↓ | Choose the orbital |
| O | Relax |
| V | Vibrate (then click a mode to animate it) |
| S | Scan |
| R | Reset to the experimental geometry |
| P | Screenshot |

The URL keeps the state: `?m=h2co&b=6-31g*&method=uhf&view=esp&orb=1&iso=0.03&labels=charges&q=100&cam=0.5,0.7,30`. Here `orb` is relative to the HOMO, `q` the grid size and `cam` the camera's azimuth, elevation and distance. `workers=N` overrides the pool size.

### Code map

| Path | Contents |
| --- | --- |
| `src/chem/basis.ts`, `basis/` | Basis sets from the Basis Set Exchange, normalisation, shell layout |
| `src/chem/boys.ts`, `hermite.ts` | Boys function, Hermite E and R recursions |
| `src/chem/oneints.ts` | S, T, V and their derivatives |
| `src/chem/eri.ts` | Shell pairs, Schwarz screening, ERI store, J/K, ERI gradient |
| `src/chem/scf.ts`, `engine.ts` | RHF/UHF, SAD guess, DIIS, fallbacks; geometry → solution |
| `src/chem/properties.ts`, `optimize.ts`, `vibrations.ts` | Dipole, charges, gradient; BFGS; Hessian, modes, IR |
| `src/chem/symmetry.ts` | Point groups and orbital labels |
| `src/chem/molecules.ts` | Molecules and their sourced geometries |
| `src/chem/cases.ts` | Validation cases, shared by the tests, the validation page and the figures |
| `src/chem/pack.ts` | Packing the basis and the density for the GPU |
| `src/worker/` | Solver worker, ERI pool, validation worker |
| `src/shaders/` | Grid evaluation, ESP, marching cubes, scene |
| `src/gpu/` | Renderer, camera, marching-cubes tables |
| `scripts/` | Reference data (PySCF, CCCBDB), figures, benchmarks |

## Limitations

- **Hartree–Fock only.** There is no electron correlation: bonds are short, frequencies high, and dissociation is wrong for RHF. MP2 or DFT would be the next step.
- **Small molecules, small bases.** Elements are H through Ne, with Cartesian d only and nothing beyond 6-31G*.
- **Benzene is slow to drag.** 1.7 re-solves per second, and Relax takes 30 s or more in 6-31G*. Vibrate needs 72 gradients and takes minutes, so the validation suite leaves benzene out of the frequency case.
- **The Hessian is numerical.** Central differences of analytic gradients agree with PySCF's analytic Hessian to 0.024 cm⁻¹, but they cost 6N gradients.
- **The GPU works in single precision.** Isosurfaces and the ESP map are computed in f32 for display. Every number in the panels comes from the f64 CPU solution.
- **Mulliken charges** depend on the basis set and are shown as a qualitative guide.
- **Scaled frequencies** use one factor for all modes. Low-frequency anharmonic modes such as the NH₃ inversion stay 10–15% off.

## References

- Szabo, A. & Ostlund, N. S. *Modern Quantum Chemistry: Introduction to Advanced Electronic Structure Theory* (Dover, 1996).
- McMurchie, L. E. & Davidson, E. R. [One- and two-electron integrals over Cartesian Gaussian functions](https://doi.org/10.1016/0021-9991(78)90092-X). *J. Comput. Phys.* 26(2), 218–231 (1978).
- Helgaker, T., Jørgensen, P. & Olsen, J. *Molecular Electronic-Structure Theory*, ch. 9 (Wiley, 2000).
- Pulay, P. [Improved SCF convergence acceleration](https://doi.org/10.1002/jcc.540030413). *J. Comput. Chem.* 3(4), 556–560 (1982).
- Hehre, W. J., Stewart, R. F. & Pople, J. A. [Self-consistent molecular-orbital methods. I. Use of Gaussian expansions of Slater-type atomic orbitals](https://doi.org/10.1063/1.1672392). *J. Chem. Phys.* 51, 2657 (1969).
- Hehre, W. J., Ditchfield, R. & Pople, J. A. [Self-consistent molecular orbital methods. XII](https://doi.org/10.1063/1.1677527). *J. Chem. Phys.* 56, 2257 (1972); Hariharan, P. C. & Pople, J. A. [*Theor. Chim. Acta* 28, 213 (1973)](https://doi.org/10.1007/BF00533485).
- Pritchard, B. P., Altarawy, D., Didier, B., Gibson, T. D. & Windus, T. L. [New Basis Set Exchange](https://doi.org/10.1021/acs.jcim.9b00725). *J. Chem. Inf. Model.* 59, 4814 (2019).
- Sun, Q. et al. [Recent developments in the PySCF program package](https://doi.org/10.1063/5.0006074). *J. Chem. Phys.* 153, 024109 (2020).
- Johnson, R. D. III (ed.). [NIST Computational Chemistry Comparison and Benchmark Database](https://cccbdb.nist.gov/), NIST SRD 101, Release 22 (2022).
- Kołos, W. & Wolniewicz, L. [Potential-energy curves for the X¹Σg⁺, b³Σu⁺, and C¹Πu states of the hydrogen molecule](https://doi.org/10.1063/1.1697142). *J. Chem. Phys.* 43, 2429 (1965).
- Sims, J. S. & Hagstrom, S. A. [High precision variational calculations for the Born–Oppenheimer energies of the ground state of the hydrogen molecule](https://doi.org/10.1063/1.2173250). *J. Chem. Phys.* 124, 094101 (2006).
- Coulson, C. A. & Fischer, I. [Notes on the molecular orbital treatment of the hydrogen molecule](https://doi.org/10.1080/14786444908521726). *Phil. Mag.* 40, 386 (1949).
- Lorensen, W. E. & Cline, H. E. [Marching cubes](https://doi.org/10.1145/37402.37422). *SIGGRAPH Comput. Graph.* 21(4), 163–169 (1987).
- Benedict, W. S., Gailar, N. & Plyler, E. K. [Rotation-vibration spectra of deuterated water vapor](https://doi.org/10.1063/1.1742731). *J. Chem. Phys.* 24, 1139 (1956).

## Building

Requirements:

- [Node.js](https://nodejs.org/) 22.18 or newer (includes npm)
- A browser with WebGPU to run it: a recent Chrome or Edge, Safari 26+, or a recent Firefox

Clone and install dependencies:

```bash
git clone https://github.com/ylfeid/atomos.git
cd atomos
npm install
```

Start the dev server, then open the URL it prints (usually http://localhost:5173):

```bash
npm run dev
```

Run the tests (about 5 minutes; most of it is relaxing and vibrating twelve molecules):

```bash
npm test
```

Regenerate `docs/validation.md` and the figures, and time the chemistry core:

```bash
npm run figures
npm run bench
```

Time the lab in a real browser (needs Playwright, which is not a dependency; run `npm run dev` in another terminal first):

```bash
npm i --no-save playwright && npx playwright install chromium
node scripts/browser-bench.mjs http://localhost:5173/
```

Regenerate the reference data. This needs Python 3 with PySCF and geomeTRIC in `scripts/.venv`, and takes about 6 minutes:

```bash
python3 -m venv scripts/.venv && scripts/.venv/bin/pip install pyscf geometric
npm run reference
```

Make a production build. This type-checks the code and writes the site to `dist/`:

```bash
npm run build
```

## License

MIT
