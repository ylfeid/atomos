import html
import http.cookiejar
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://cccbdb.nist.gov/"
MOLS = {"h2": 1333740, "lih": 7580678, "hf": 7664393, "h2o": 7732185, "nh3": 7664417, "ch4": 74828,
        "n2": 7727379, "co": 630080, "hcn": 74908, "h2co": 50000, "c2h4": 74851, "c6h6": 71432}
NAMES = {"h2": "H2", "lih": "LiH", "hf": "HF", "h2o": "H2O", "nh3": "NH3", "ch4": "CH4", "n2": "N2",
         "co": "CO", "hcn": "HCN", "h2co": "H2CO", "c2h4": "C2H4", "c6h6": "C6H6"}
INCHI = {"h2": "InChI=1S/H2/h1H", "lih": "InChI=1S/Li.H", "hf": "InChI=1S/FH/h1H", "h2o": "InChI=1S/H2O/h1H2",
         "nh3": "InChI=1S/H3N/h1H3", "ch4": "InChI=1S/CH4/h1H4", "n2": "InChI=1S/N2/c1-2", "co": "InChI=1S/CO/c1-2",
         "hcn": "InChI=1S/CHN/c1-2/h1H", "h2co": "InChI=1S/CH2O/c1-2/h1H2", "c2h4": "InChI=1S/C2H4/c1-2/h1-2H2",
         "c6h6": "InChI=1S/C6H6/c1-2-4-6-5-3-1/h1-6H"}
PAGES = [("expgeom", "expgeom2x.asp?casno={c}&charge=0"), ("hfgeom", "geom3x.asp?method=1&basis=1"),
         ("hfvib", "vibs3x.asp?method=1&basis=1"), ("exp", "exp2x.asp?casno={c}&charge=0")]

COORDS = {
    "h2": [("r", "H", "H")], "lih": [("r", "Li", "H")], "hf": [("r", "F", "H")],
    "h2o": [("r", "O", "H"), ("a", "H", "O", "H")], "nh3": [("r", "N", "H"), ("a", "H", "N", "H")],
    "ch4": [("r", "C", "H")], "n2": [("r", "N", "N")], "co": [("r", "C", "O")],
    "hcn": [("r", "C", "H"), ("r", "C", "N")], "h2co": [("r", "C", "O"), ("r", "C", "H"), ("a", "H", "C", "H")],
    "c2h4": [("r", "C", "C"), ("r", "C", "H"), ("a", "H", "C", "H")], "c6h6": [("r", "C", "C"), ("r", "C", "H")],
}

def fetch(cache):
    cache.mkdir(exist_ok=True)
    for mid, cas in MOLS.items():
        jar = http.cookiejar.CookieJar()
        op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        op.addheaders = [("User-Agent", "Mozilla/5.0 (atomos validation)")]
        inchi = INCHI[mid]
        for name, url in PAGES:
            f = cache / f"{NAMES[mid]}-{name}.html"
            if f.exists() and f.stat().st_size > 1000 and (name == "exp" or (name != "expgeom" and inchi_of(f) == inchi)):
                continue
            for _ in range(6):
                try:
                    data = op.open(BASE + url.format(c=cas), timeout=60).read()
                except Exception as e:
                    data = str(e).encode()
                if len(data) > 1000:
                    break
                time.sleep(60)
            f.write_bytes(data)
            if name in ("hfgeom", "hfvib") and inchi_of(f) != inchi:
                raise RuntimeError(f"{f.name}: page is for {inchi_of(f)}, expected {inchi}")
            time.sleep(10)

def inchi_of(path):
    m = re.search(r"InChI=1S/[^\s<\"]+", path.read_text(errors="ignore"))
    return m.group(0) if m else None

def text(path):
    s = path.read_text(errors="ignore")
    s = re.sub(r"<script.*?</script>", "", s, flags=re.S)
    t = html.unescape(re.sub(r"<[^>]+>", " ", s))
    t = re.sub(r"\s+", " ", t)
    return t[t.find("You are here"):]

def cartesians(t, start):
    i = t.find(start)
    seg = t[i:i + 4000]
    seg = seg[:seg.find("Atom - Atom")]
    atoms = []
    for m in re.finditer(r"\b([A-Z][a-z]?)(\d+) (-?\d+\.\d+) (-?\d+\.\d+) (-?\d+\.\d+)", seg):
        atoms.append((m.group(1), [float(m.group(k)) for k in (3, 4, 5)]))
    return atoms

def measure(atoms, spec):
    dist = lambda a, b: math.dist(a[1], b[1])
    if spec[0] == "r":
        _, x, y = spec
        ds = [dist(a, b) for i, a in enumerate(atoms) for j, b in enumerate(atoms) if i != j and a[0] == x and b[0] == y]
        return min(ds)
    _, x, c, y = spec
    best = None
    for k, ctr in enumerate(atoms):
        if ctr[0] != c:
            continue
        nb = sorted((dist(ctr, a), i) for i, a in enumerate(atoms) if i != k)
        nx = [i for d, i in nb if atoms[i][0] == x and d < 1.3]
        ny = [i for d, i in nb if atoms[i][0] == y and d < 1.3]
        for i in nx:
            for j in ny:
                if i == j:
                    continue
                u = [p - q for p, q in zip(atoms[i][1], ctr[1])]
                v = [p - q for p, q in zip(atoms[j][1], ctr[1])]
                cosv = sum(a * b for a, b in zip(u, v)) / (math.hypot(*u) * math.hypot(*v))
                ang = math.degrees(math.acos(max(-1, min(1, cosv))))
                best = ang if best is None else min(best, ang)
    return best

def internal_exp(t):
    i = t.find("Description Value")
    seg = t[i:i + 2500]
    end = min([x for x in (seg.find("Bond descriptions"), seg.find("Atom x")) if x > 0] or [len(seg)])
    seg = seg[:end]
    out = {}
    for m in re.finditer(r"\b([ra])([A-Z][a-zA-Z]*) (\d+\.\d+)", seg):
        out.setdefault(m.group(1) + m.group(2), float(m.group(3)))
    refs = sorted(set(re.findall(r"\b(\d{4}[A-Z][a-z]+(?:/[A-Z][a-z]+)?(?::\d+)?|Gurvich|1966Herzberg|Huber[^ ]*)", seg)))
    return out, refs

SYM = r"((?:[A-Z]|Σ|Π|Δ|Φ)(?: ?\d)?(?: ?[gu])?(?: ?['\"])?)"

def hf_vibs(t):
    i = t.find("Dep U")
    seg = t[i + 5:]
    seg = seg[:min(x for x in (seg.find("List of frequencies"), seg.find("The icon"), len(seg)) if x >= 0)]
    rows = []
    for m in re.finditer(r"(\d+) " + SYM + r" (\d+) (\d+) (-?\d+\.\d+) (\d+\.\d+)", seg):
        rows.append({"mode": int(m.group(1)), "sym": m.group(2), "freq": float(m.group(3)), "scaled": float(m.group(4)), "ir": float(m.group(5))})
    scale = re.search(r"Scaled \(by ([\d.]+)\)", t)
    return rows, float(scale.group(1)) if scale else None

def exp_vibs(t):
    i = t.find("Vibrational levels")
    if i < 0:
        return []
    seg = t[i:i + 3000]
    j = seg.find("unc. Reference")
    seg = seg[j + 14:]
    seg = seg[:max(0, seg.find("vibrational zero-point")) or len(seg)]
    rows = []
    for m in re.finditer(r"(?:^| )(\d+) " + SYM + r" (\d{2,}(?:\.\d+)?)\b", seg):
        rows.append({"mode": int(m.group(1)), "sym": m.group(2), "fundamental": float(m.group(3))})
    return rows

def main():
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".cccbdb-cache"
    fetch(cache)
    out = {"source": "NIST Computational Chemistry Comparison and Benchmark DataBase (CCCBDB), Release 22, NIST SRD 101",
           "url": BASE, "retrieved": time.strftime("%Y-%m-%d"), "method": "HF/6-31G*", "molecules": {}}
    scale = None
    for mid in MOLS:
        n = NAMES[mid]
        for page in ("hfgeom", "hfvib"):
            assert inchi_of(cache / f"{n}-{page}.html") == INCHI[mid], (n, page)
        tg = text(cache / f"{n}-expgeom.html")
        th = text(cache / f"{n}-hfgeom.html")
        tv = text(cache / f"{n}-hfvib.html")
        te = text(cache / f"{n}-exp.html")
        exp_int, refs = internal_exp(tg)
        hf_atoms = cartesians(th, "Atom Internal")
        exp_atoms = cartesians(tg, "Atom x (Å)")
        coords = []
        for spec in COORDS[mid]:
            label = ("r" if spec[0] == "r" else "∠") + ("".join(spec[1:]) if spec[0] == "r" else "".join(spec[1:]))
            coords.append({"label": label, "kind": spec[0], "elements": list(spec[1:]),
                           "hf": round(measure(hf_atoms, spec), 4 if spec[0] == "r" else 3),
                           "exp": round(measure(exp_atoms, spec), 4 if spec[0] == "r" else 3)})
        vib, sc = hf_vibs(tv)
        scale = scale or sc
        out["molecules"][mid] = {"coords": coords, "exp_internal": exp_int, "exp_refs": refs,
                                 "hf_frequencies": vib, "exp_fundamentals": exp_vibs(te)}
        print(mid, coords, len(vib), len(out["molecules"][mid]["exp_fundamentals"]))
    out["scale_factor"] = scale
    (ROOT / "src" / "chem" / "reference" / "cccbdb.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")

if __name__ == "__main__":
    main()
