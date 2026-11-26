"""Value of question groups, split into answer rate and value per answer, and whether belief-testing answers are the same sentences the broad questions pull out."""
import json, numpy as np
Z = np.load("/private/tmp/claude-501/-Users-elliottleow-Projects-social-acc-test/ee56cea8-9cdf-49a9-b019-718beef61a2c/scratchpad/cache/msg_table2.npz"); G = Z["G"]; A = np.load("/private/tmp/claude-501/-Users-elliottleow-Projects-social-acc-test/ee56cea8-9cdf-49a9-b019-718beef61a2c/scratchpad/cache/llm_table.npz"); assert np.array_equal(Z["S"], A["S"]); ans = A["ans"]; SS = Z["S"]
Q = json.load(open("/private/tmp/claude-501/-Users-elliottleow-Projects-social-acc-test/ee56cea8-9cdf-49a9-b019-718beef61a2c/scratchpad/cache/cross_rmhd_q.json")); store = json.load(open("/private/tmp/claude-501/-Users-elliottleow-Projects-social-acc-test/ee56cea8-9cdf-49a9-b019-718beef61a2c/scratchpad/cache/llm_table.json")); T = len(Q); m = len(G); rng = np.random.default_rng(0)
GR = {"broad: what is the problem": [21, 27, 7, 5, 10, 6, 12, 24, 23], "course and treatment": [22, 8, 66, 67, 43, 47], "belief testing (menu)": [36, 37, 38, 39, 41, 42], "feelings": [19, 40, 34, 64, 62, 63, 65, 31], "named symptoms": [44, 45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61], "life and relationships": [9, 25, 26, 28, 29, 30, 14, 3, 16, 17, 20, 32, 33, 2, 18], "service and greetings": [0, 1, 4, 11, 13, 15, 35]}
def stats(idx, rows):
    g = G[np.ix_(rows, idx)]; a = ans[np.ix_(rows, idx)]; return g.mean(), a.mean(), g[a].mean() if a.any() else 0.0
print("group, n questions: value, answer rate, value per answer [95% CI]")
for k, idx in GR.items():
    b = np.array([stats(idx, rng.integers(0, m, m)) for _ in range(800)]); v, r, p = stats(idx, np.arange(m)); print(f"  {k:30s} {len(idx):2d}: {v:+.4f} [{np.percentile(b[:,0],2.5):+.3f},{np.percentile(b[:,0],97.5):+.3f}]; rate {r:.3f}; per answer {p:+.3f} [{np.percentile(b[:,2],2.5):+.3f},{np.percentile(b[:,2],97.5):+.3f}]; answered rows {int(ans[:, idx].sum())}")
TOP = 21
def quotes(i, j):
    return set(q.strip() for q in store[str(int(i))].get(str(j), []) if q.strip())
print("\nquote overlap with the top question, same person; per-answer value when the quote is new or shared")
for j in [38, 41, 37, 39, 42, 36, 40, 22, 8, 27, 66]:
    new = []; old = []
    for a, i in enumerate(SS):
        if ans[a, j]:
            q1 = quotes(i, j); q2 = quotes(i, TOP); (old if q1 & q2 else new).append(G[a, j])
    n = len(new) + len(old); print(f"  {Q[j][:46]:46s} answered {n:3d}; shared {len(old) / max(n, 1):.2f}; per answer shared {np.mean(old) if old else 0:+.3f}, new {np.mean(new) if new else 0:+.3f}")
num = lambda s: any(w in s.lower() for w in ("every day","everyday","daily","always","never","sometimes","often","times a","once","twice","week","month","year","constantly","all the time"))
print("\nquotes containing a frequency or time word; per-answer value with and without")
for j in [38, 41, 37]:
    y_ = []; n_ = []
    for a, i in enumerate(SS):
        if ans[a, j]:
            (y_ if any(num(q) for q in quotes(i, j)) else n_).append(G[a, j])
    print(f"  {Q[j][:46]:46s} with {len(y_):3d} {np.mean(y_) if y_ else 0:+.3f}; without {len(n_):3d} {np.mean(n_) if n_ else 0:+.3f}")
# Counterfactual arithmetic only: value if the group had the top question's answer rate at its own per-answer value.
print("\nsame per-answer value at answer rate 0.57:", {k: round(float(stats(i, np.arange(m))[2] * 0.57), 3) for k, i in GR.items()})
