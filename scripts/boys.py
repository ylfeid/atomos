import json
from pathlib import Path
import mpmath as mp

mp.mp.dps = 40
T = [0, 1e-10, 1e-3, 0.05, 0.1234567, 0.5, 1, 2.345, 4.9, 7.77, 10, 13.3, 17.3, 22.2, 29.99, 30, 33.3, 38.5, 44.4, 49.95, 50, 50.01, 55, 80, 123.4, 500]
N = 20

def boys(n, t):
    t = mp.mpf(t)
    if t == 0:
        return mp.mpf(1) / (2 * n + 1)
    return mp.gammainc(n + mp.mpf(1) / 2, 0, t) / (2 * t ** (n + mp.mpf(1) / 2))

rows = [{"t": t, "f": [float(boys(n, t)) for n in range(N + 1)]} for t in T]
out = Path(__file__).resolve().parent.parent / "src" / "chem" / "reference" / "boys.json"
out.write_text(json.dumps({"source": f"mpmath {mp.__version__}, 40 significant digits", "values": rows}) + "\n")
print(len(rows), "rows")
