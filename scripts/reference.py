import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pyscf
from pyscf import gto, scf, lib
from pyscf.hessian import thermo

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "src" / "chem" / "reference"
BASIS_FILES = {"sto-3g": "sto-3g.json", "6-31g": "6-31g.json", "6-31g*": "6-31gs.json"}
SYMBOLS = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"]
MASS = [0, 1.00782503223, 4.00260325413, 7.0160034366, 9.012183065, 11.00930536, 12.0,
        14.00307400443, 15.99491461957, 18.99840316273, 19.9924401762]
CONV = dict(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=300)

lib.num_threads(1)

def pyscf_basis(name):
    data = json.loads((ROOT / "src" / "chem" / "basis" / BASIS_FILES[name]).read_text())
    out = {}
    for z, shells in data["elements"].items():
        entries = []
        for sh in shells:
            for k, l in enumerate(sh["l"]):
                coefs = sh["coefs"][0 if len(sh["l"]) == 1 else k]
                entries.append([l] + [[e, c] for e, c in zip(sh["exps"], coefs)])
        out[SYMBOLS[int(z)]] = entries
    return out

BASES = {name: pyscf_basis(name) for name in BASIS_FILES}

def make_mol(atoms, basis, charge=0, spin=0):
    mol = gto.Mole()
    mol.atom = [[SYMBOLS[a["z"]], a["xyz"]] for a in atoms]
    mol.unit = "Bohr"
    mol.basis = BASES[basis]
    mol.cart = True
    mol.charge = charge
    mol.spin = spin
    mol.symmetry = False
    mol.verbose = 0
    mol.build()
    return mol

def dipole_au(mol, dm):
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric("int1e_r", comp=3)
    el = np.einsum("xij,ji->x", r, dm)
    nuc = np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    return (nuc - el).tolist()

def run(mol, method, guess=None, breaksym=False, loose=False):
    mf = (scf.RHF if method == "rhf" else scf.UHF)(mol)
    for k, v in CONV.items():
        setattr(mf, k, v)
    if loose:
        mf.conv_tol_grad = 1e-6
    if breaksym:
        mf.conv_tol_grad = 1e-7
        mf.max_cycle = 1000
        import scipy.linalg
        _, c = scipy.linalg.eigh(mf.get_hcore(), mf.get_ovlp())
        nocc = mol.nelec[0]
        ca, cb = c.copy(), c.copy()
        h, l = c[:, nocc - 1].copy(), c[:, nocc].copy()
        ca[:, nocc - 1], ca[:, nocc] = (h + l) / np.sqrt(2), (-h + l) / np.sqrt(2)
        cb[:, nocc - 1], cb[:, nocc] = (h - l) / np.sqrt(2), (h + l) / np.sqrt(2)
        dm = np.array([ca[:, :nocc] @ ca[:, :nocc].T, cb[:, :mol.nelec[1]] @ cb[:, :mol.nelec[1]].T])
        mf.kernel(dm0=dm)
    elif guess is not None:
        mf.kernel(dm0=guess)
    else:
        mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(dm0=mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"PySCF did not converge: {mol.atom} {method}")
    return mf

def molecule_entry(m, basis):
    spin = m["multiplicity"] - 1
    mol = make_mol(m["atoms"], basis, m["charge"], spin)
    out = {"nbf": mol.nao_nr()}
    dm_rhf = None
    for method in ("rhf", "uhf"):
        if method == "rhf" and spin != 0:
            continue
        guess = None if dm_rhf is None else np.array([dm_rhf / 2, dm_rhf / 2])
        mf = run(mol, method, guess=guess)
        if method == "rhf":
            dm_rhf = mf.make_rdm1()
        dm = mf.make_rdm1()
        dmt = dm if method == "rhf" else dm[0] + dm[1]
        g = mf.nuc_grad_method().kernel()
        mo_e = mf.mo_energy
        out[method] = {
            "energy": mf.e_tot,
            "mo_energy": mo_e.tolist() if method == "rhf" else [mo_e[0].tolist(), mo_e[1].tolist()],
            "dipole": dipole_au(mol, dmt),
            "mulliken": (mol.atom_charges() - mulliken_pop_atoms(mol, dmt, mf.get_ovlp())).tolist(),
            "gradient": g.tolist(),
            "e_nuc": mol.energy_nuc(),
        }
    return out

def mulliken_pop_atoms(mol, dm, s):
    pop = np.einsum("ij,ji->i", dm, s)
    q = np.zeros(mol.natm)
    for i, (ia, *_rest) in enumerate(mol.ao_labels(fmt=False)):
        q[ia] += pop[i]
    return q

def optimize_and_freq(m):
    from pyscf.geomopt.geometric_solver import optimize

    mol = make_mol(m["atoms"], "6-31g*", m["charge"], m["multiplicity"] - 1)
    mf = scf.RHF(mol)
    for k, v in CONV.items():
        setattr(mf, k, v)
    conv = {"convergence_energy": 1e-10, "convergence_grms": 1e-7, "convergence_gmax": 1.5e-7,
            "convergence_drms": 1e-6, "convergence_dmax": 1.5e-6}
    mol_eq = optimize(mf, maxsteps=200, **conv)
    mol_eq.verbose = 0
    mf = scf.RHF(mol_eq)
    for k, v in CONV.items():
        setattr(mf, k, v)
    mf.kernel()
    hess = mf.Hessian().kernel()
    natm = mol_eq.natm
    masses = np.array([MASS[int(z)] for z in mol_eq.atom_charges()])
    res = thermo.harmonic_analysis(mol_eq, hess, exclude_trans=False, exclude_rot=False, imaginary_freq=True, mass=masses)
    w = np.asarray(res["freq_wavenumber"])
    w = np.where(np.abs(w.imag) > 0, -np.abs(w.imag), w.real)
    allmodes = np.asarray(res["norm_mode"]).reshape(len(w), natm * 3)
    xyz = mol_eq.atom_coords()
    linear = natm == 2 or np.linalg.matrix_rank(xyz[1:] - xyz[0], tol=1e-4) == 1
    keep = np.sort(np.argsort(np.abs(w))[(5 if linear else 6):])
    keep = keep[np.argsort(w[keep])]
    freqs = w[keep]
    modes = allmodes[keep]
    h = 1e-4
    coords = mol_eq.atom_coords()
    dmu = np.zeros((natm * 3, 3))
    dm0 = mf.make_rdm1()
    for a in range(natm):
        for c in range(3):
            mus = []
            for s in (1, -1):
                x = coords.copy()
                x[a, c] += s * h
                mm = mol_eq.set_geom_(x, unit="Bohr", inplace=False)
                f = scf.RHF(mm)
                for k, v in CONV.items():
                    setattr(f, k, v)
                f.kernel(dm0=dm0)
                mus.append(np.array(dipole_au(mm, f.make_rdm1())))
            dmu[3 * a + c] = (mus[0] - mus[1]) / (2 * h)
    ints = []
    for k in range(len(freqs)):
        q = modes[k] * np.repeat(np.sqrt(masses), 3)
        q /= np.linalg.norm(q)
        dQ = (dmu.T @ (q / np.repeat(np.sqrt(masses), 3)))
        ints.append(float(974.8801118 * dQ @ dQ))
    return {
        "energy": mf.e_tot,
        "atoms": [{"z": int(z), "xyz": xyz.tolist()} for z, xyz in zip(mol_eq.atom_charges(), mol_eq.atom_coords())],
        "frequencies": freqs.tolist(),
        "ir_intensities": ints,
    }

def main():
    inputs = json.loads((REF / "inputs.json").read_text())
    t0 = time.time()
    out = {
        "program": f"PySCF {pyscf.__version__}",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "settings": {"cart": True, "conv_tol": CONV["conv_tol"], "conv_tol_grad": CONV["conv_tol_grad"],
                     "basis": "bundled JSON (identical to Atomos)", "dipole_origin": [0, 0, 0], "units": "hartree, bohr, a.u."},
        "generated": time.strftime("%Y-%m-%d"),
        "molecules": {},
        "scans": {},
        "h2": {},
        "optimized": {},
    }
    args = sys.argv[1:]
    if args and args[0] == "--freq":
        out = json.loads((REF / "pyscf.json").read_text())
        for m in inputs["molecules"]:
            if m["id"] in out["optimized"] and (len(args) == 1 or m["id"] in args[1:]):
                out["optimized"][m["id"]] = optimize_and_freq(m)
                print(m["id"], "optimized", f"{time.time() - t0:.0f}s", flush=True)
        (REF / "pyscf.json").write_text(json.dumps(out, indent=None) + "\n")
        return
    only = set(args)
    for m in inputs["molecules"]:
        if only and m["id"] not in only:
            continue
        out["molecules"][m["id"]] = {b: molecule_entry(m, b) for b in inputs["bases"]}
        print(m["id"], "properties", f"{time.time() - t0:.0f}s", flush=True)
        es = []
        dm = None
        for geo in m["scan"]["geometries"]:
            mol = make_mol(geo, "6-31g*", m["charge"], m["multiplicity"] - 1)
            mf = run(mol, "rhf", guess=dm, loose=True)
            dm = mf.make_rdm1()
            es.append(mf.e_tot)
        out["scans"][m["id"]] = {"kind": m["scan"]["kind"], "values": m["scan"]["values"], "rhf": es}
        if m["id"] not in ("heh+",):
            out["optimized"][m["id"]] = optimize_and_freq(m)
            print(m["id"], "optimized", f"{time.time() - t0:.0f}s", flush=True)
    for basis in ("sto-3g", "6-31g"):
        rhf, uhf = [], []
        for r in inputs["h2"]:
            mol = make_mol([{"z": 1, "xyz": [0, 0, 0]}, {"z": 1, "xyz": [0, 0, r]}], basis)
            rhf.append(run(mol, "rhf").e_tot)
            uhf.append(run(mol, "uhf", breaksym=True).e_tot)
        out["h2"][basis] = {"r": inputs["h2"], "rhf": rhf, "uhf": uhf}
    (REF / "pyscf.json").write_text(json.dumps(out, indent=None) + "\n")
    print("done", f"{time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
