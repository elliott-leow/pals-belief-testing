"""Agreement between form passes. No LLM calls. Usage: form_diag.py <catalog> <ids.json> name=path ..."""
import json
import sys

import numpy as np

C = json.load(open(sys.argv[1])); n = len(C); L = {k: json.load(open(v)) for k, v in (x.split("=") for x in sys.argv[3:])}; ids = [str(i) for i in json.load(open(sys.argv[2])) if all(str(i) in v for v in L.values())]; print("posts", len(ids))
A = {k: np.array([[v[i][str(j)] for j in range(n)] for i in ids]) for k, v in L.items()}; ns = np.array([len(c["o"]) for c in C]); st = {k: a != ns for k, a in A.items()}; isq = np.array([c["kind"] != "control" for c in C]); names = list(A)
def kap(a, b):
    a = a.ravel(); b = b.ravel(); po = (a == b).mean(); pe = sum((a == v).mean() * (b == v).mean() for v in set(a) | set(b)); return (po - pe) / (1 - pe) if pe < 1 else float("nan")
print("stated rate", {k: round(float(s[:, isq].mean()), 3) for k, s in st.items()}, "controls stated", {k: round(float(s[:, ~isq].mean()), 4) for k, s in st.items()})
pairs = [(a, b) for ii, a in enumerate(names) for b in names[ii + 1:]]
for a, b in pairs:
    both = st[a] & st[b]; print(f"{a},{b}: label kappa {kap(A[a][:, isq], A[b][:, isq]):.3f}; same answer when both stated {(A[a] == A[b])[both].mean():.3f} (n={both.sum()}); stated-flag kappa {kap(st[a][:, isq], st[b][:, isq]):.3f}")
x, y = pairs[0] if len(sys.argv) < 0 else (names[0], names[-1]); print(f"question: stated by pass; kappa {x},{y}; share 'no' or first-denial among stated, {x}")
for j in np.argsort([-st[x][:, j].mean() for j in range(n)])[:26]:
    print(f"{j:2d} {' '.join(f'{st[k][:, j].mean():.2f}' for k in names)} | {kap(A[x][:, j], A[y][:, j]):+.2f} | {C[j]['kind']:8s} {C[j]['q'][:50]} | {np.bincount(A[x][:, j], minlength=ns[j] + 1).tolist()}")
