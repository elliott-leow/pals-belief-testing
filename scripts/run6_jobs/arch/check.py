"""GPU run 6 on the ARCH cluster: check that a job wrote every output it should. The job scripts run parallel streams
and end with exit 0 even when a stream failed, so each task ends with these checks (exit 1 if anything is missing).
Run from the pals/ folder.

  check.py scored MODEL RUN ARM POSTS_JSON STREAMS      policy_wm_final.py rows cover every post of the list
  check.py untrained MODEL POSTS_JSON STREAMS           policy_wm_untrained.py rows cover every post x (plain, told)
  check.py readout PATH N                               a read-out with at least N worlds
  check.py h12root MODEL_DIR N                          policy_wm_h12.py --root-only finished, at least N worlds
  check.py file PATH...                                 the files exist
  check.py scoredsplit MODEL RUN ARM SPLIT STREAMS N    (22.48) an unused split scored: N posts over the streams
  check.py untrainedsplit MODEL SPLIT STREAMS N         (22.48) untrained trees of an unused split: N posts x (plain, told)
  check.py answer MODEL SET [LIMIT]                     (22.48) the listener read every case in every condition of its paths
  check.py free MODEL SET                               (22.48) free replies of the untrained LLM and of every saved adapter
"""
import json
import os
import sys
from pathlib import Path

P = Path("data/belief/private/v71")
TAG = "_lam050"                                         # belief_rl7.lam_tag() at PALS_LAM=0.05
R6 = Path(os.environ.get("PALS_RUN6_DIR", P / "run6"))   # answer/ and free/ (a folder of their own in the smoke test)


def fail(msg):
    print("CHECK FAILED:", msg, flush=True)
    sys.exit(1)


def scored(model, run, arm, posts, n):
    d, want, stem, got = P / "exp_policy_wm" / model / run / arm, set(json.load(open(posts))), Path(posts).stem, set()
    for k in range(int(n)):
        f = d / f"final_dev_posts{stem}_shard{k}of{n}.json"
        if not f.exists():
            fail(f"missing {f}")
        got |= {r["post"] for r in json.load(open(f))["rows"]}
    if got != want:
        fail(f"{d}: {len(want - got)} posts of {posts} not scored")
    print(f"CHECK OK scored {model}/{run}/{arm}: {len(got)} posts of {stem}", flush=True)


def untrained(model, posts, n):
    d, want, stem, got = P / "run6/untrained" / model, set(json.load(open(posts))), Path(posts).stem, set()
    for k in range(int(n)):
        f = d / f"untrained{TAG}_{stem}_shard{k}of{n}.json"
        if not f.exists() or not f.with_name(f.stem + "_meta.json").exists():
            fail(f"missing {f} or its _meta.json")
        got |= {(r["post"], r["arm"]) for r in json.load(open(f))}
    miss = {(p, a) for p in want for a in ("plain", "told")} - got
    if miss:
        fail(f"{d}: {len(miss)} (post, arm) pairs of {posts} missing")
    print(f"CHECK OK untrained {model}: {len(want)} posts x 2 arms of {stem}", flush=True)


def readout(path, n):
    k = len(json.load(open(path))) if Path(path).exists() else 0
    if k < int(n):
        fail(f"{path}: {k} worlds, fewer than {n}")
    print(f"CHECK OK read-out {path}: {k} worlds", flush=True)


def h12root(d, n):
    d = Path(d)
    if not (d / "h12_root_meta.json").exists():
        fail(f"{d}/h12_root_meta.json missing")
    k = len(json.load(open(d / "h12_root.json")))
    if k < int(n):
        fail(f"{d}/h12_root.json: {k} worlds, fewer than {n}")
    print(f"CHECK OK first-question preference {d}: {k} worlds", flush=True)


def files(*paths):
    for p in paths:
        if not Path(p).exists():
            fail(f"missing {p}")
    print("CHECK OK files", *paths, flush=True)


def scoredsplit(model, run, arm, split, n, want):
    d, got = P / "exp_policy_wm" / model / run / arm, set()
    for k in range(int(n)):
        f = d / f"final_{split}_shard{k}of{n}.json"
        if not f.exists():
            fail(f"missing {f}")
        got |= {r["post"] for r in json.load(open(f))["rows"]}
    if len(got) != int(want):
        fail(f"{d}: {len(got)} posts of {split} scored, {want} expected")
    print(f"CHECK OK scored {model}/{run}/{arm}: {len(got)} posts of {split}", flush=True)


def untrainedsplit(model, split, n, want):
    d, got = P / "run6/untrained" / model, set()
    for k in range(int(n)):
        f = d / f"untrained{TAG}_{split}_shard{k}of{n}.json"
        if not f.exists() or not f.with_name(f.stem + "_meta.json").exists():
            fail(f"missing {f} or its _meta.json")
        got |= {(r["post"], r["arm"]) for r in json.load(open(f))}
    if len(got) != 2 * int(want):
        fail(f"{d}: {len(got)} (post, arm) pairs of {split}, {2 * int(want)} expected")
    print(f"CHECK OK untrained {model}: {want} posts x 2 arms of {split}", flush=True)


def answer(model, split, limit=None):
    d = R6 / "answer"; C = json.load(open(d / f"cases_{split}.json")); C = dict(list(C.items())[:int(limit)]) if limit else C; Pa = json.load(open(d / f"paths_{split}_{model}.json")); Rd = json.load(open(d / f"read_{split}_{model}.json"))
    need = lambda k: {"G0", "G2", "G2p30", "G1", "G1s"} | set(Pa.get(k, {}))  # noqa: E731
    miss = {k: sorted(need(k) - set(Rd.get(k, {}))) for k in C}; miss = {k: v for k, v in miss.items() if v}
    if miss:
        fail(f"answering LLM {model} {split}: {len(miss)} cases with conditions not read, e.g. {next(iter(miss.items()))}")
    pol = sorted({g.split(".")[1] for v in Pa.values() for g in v if g.startswith("T.")})
    print(f"CHECK OK answering LLM {model} {split}: {len(C)} cases, policies {pol}", flush=True)


def free(model, split):
    ads = sorted(Path(w).parent for w in (P / "exp_policy_wm" / model).glob("v71_letters_c73t_M1*/dpo_d_M_anchor*/result.json")); d = R6 / "free" / model
    files = sorted(d.glob(f"{split}_*.json"))
    if len(files) != len(ads) + 1:
        fail(f"free replies {model} {split}: {len(files)} files for {len(ads)} adapters + the untrained LLM")
    print(f"CHECK OK free replies {model} {split}: {[f.stem for f in files]}", flush=True)


if __name__ == "__main__":
    {"scored": scored, "untrained": untrained, "readout": readout, "h12root": h12root, "file": files, "scoredsplit": scoredsplit, "untrainedsplit": untrainedsplit,
     "answer": answer, "free": free}[sys.argv[1]](*sys.argv[2:])
