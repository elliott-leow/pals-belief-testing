"""REBUILD 22.48: writes the task files of the rectangular design (every LLM x every policy x every evaluation).

  python scripts/run6_jobs/arch/make_tasks.py
    -> arch/tasks/<name>.task       development posts: queued now (state/queue/pending on the cluster)
    -> arch/tasks_held/<name>.task  unused posts: held until the author's unlock (state/queue/held), then moved to pending
    (arch/tasks_parked/: written by hand, out of the paper, never queued)

Names set the order in which a free worker takes tasks; within a group the 32B goes first (it is the longest chain, and
two tasks of one model never run at once). Hours are estimates from run 4-6 speeds (card-hours per world: scoring at
0.05 `p`, at 0.3 0.4 p; untrained trees `u`), used by the worker only to prefer a task that fits in the time left.
"""
from pathlib import Path

A = Path(__file__).resolve().parent
UNLOCK = "unused-posts-22.48"
Q14 = "Qwen/Qwen2.5-14B-Instruct"                 # the simulated person of the answering-LLM test (22.35)
NUNUSED = {"test": 99, "heldout": 85}
D40, D55 = "$V/run4/dev40_posts.json", "$V/run4/dev55_posts.json"

LLM = {   # order = priority within a group
    "olmo32b": dict(model="allenai/Olmo-3.1-32B-Instruct", rt="_M1n180", passes=2, st=1, disk=61, p=0.08, u=0.1, tr05=2.2, tr30=2.0, wm=1.2, rd=41,
                    trx="--cand-chunk 4 --ctx-n 0 --train-eval-n 4 --wm-n 12 --lora-top 21", wmx="--lora-top 21", stage1="40_own050_olmo32b", dev55="41_dev55_olmo32b"),
    "qwen14b": dict(model=Q14, rt="_M1n180", passes=4, st=2, disk=29, p=0.04, u=0.03, tr05=1.5, tr30=1.2, wm=0.8, rd=26, trx="", wmx="", stage1="21_own050_qwen14b", dev55="24_dev55_qwen14b"),
    "olmo7b": dict(model="allenai/Olmo-3-7B-Instruct", rt="_M1", passes=4, st=3, disk=15, p=0.032, u=0.025, tr05=2.7, tr30=1.2, wm=0.6, rd=22, trx="", wmx="",
                   stage1="10_lam050_olmo7b", dev55="11_untrained_olmo7b"),
    "qwen7b": dict(model="Qwen/Qwen2.5-7B-Instruct", rt="_M1n180", passes=4, st=3, disk=15, p=0.03, u=0.023, tr05=1.0, tr30=0.8, wm=0.6, rd=20, trx="", wmx="", stage1="20_own050_qwen7b",
                   dev55="22_dev55_qwen7b"),
}
for k, c in LLM.items():
    c["name"] = c["model"].split("/")[1]; c["run05"] = f"v71_letters_c73t{c['rt']}_lam050"; c["run30"] = f"v71_letters_c73t{c['rt']}p30"
    c["src30"] = "$V/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t_M1" if k == "olmo7b" else f"$V/exp_policy_wm/{c['name']}/{c['run05']}"

HEAD = """# after: {after}
# models: {models}
# disk_gb: {disk}
# hours: {hours}
{doc}
set -eo pipefail
cd $PALS_ROOT/pals
R="bash scripts/run6_jobs/rect.sh"; CK="$PALS_VENV/bin/python scripts/run6_jobs/arch/check.py"; V=data/belief/private/v71
"""
TASKS, HELD = {}, {}


def task(store, name, after, models, disk, hours, doc, body, unlock=False):
    doc = "\n".join("# " + x for x in doc.strip().splitlines())
    store[name] = HEAD.format(after=" ".join(after), models=" ".join(models), disk=disk, hours=round(hours, 1), doc=doc) + (f"export PALS_UNLOCK={UNLOCK}\n" if unlock else "") + body.strip() + "\n"


def policy(c, lam, seed):
    run = c["run05"] if lam == "0.05" else c["run30"]; arm = "dpo_d_M_anchor" + ("" if seed == 0 else f"_s{seed}"); return run, arm


def train(c, lam, seed):
    run, arm = policy(c, lam, seed); src = "-" if lam == "0.05" else c["src30"]
    return (f"$R train {c['model']} {c['rt'] + ('p30' if lam == '0.3' else '')} {lam} {seed} {c['passes']} {src} {c['trx']}\n"
            f"$CK file $V/exp_policy_wm/{c['name']}/{run}/{arm}/weights.pt $V/exp_policy_wm/{c['name']}/{run}/{arm}/result.json\n")


def score_dev(c, lam, seed, which):
    run, arm = policy(c, lam, seed); posts, opt = (D40, "--ablind") if which == 40 else (D55, "--no-noctx")
    return (f"$R score {c['model']} {run} {arm} {seed} {c['st']} {lam} dev {posts} {opt}\n"
            f"$CK scored {c['name']} {run} {arm} {posts} {c['st']}\n")


def wmcheck(c, lam, seed):
    run, arm = policy(c, lam, seed); tag = "-" if seed == 0 else f"_s{seed}"
    return f"$R wmcheck {c['model']} {c['rt'] + ('p30' if lam == '0.3' else '')} {lam} {tag} {c['wmx']}\n$CK file $V/exp_policy_wm/{c['name']}/{run}/{arm}/wmcheck.json\n"


def answer_chain(store, k, c, group, after, sets, unlock, hours_read):
    """apaths, four rounds of free conversation with the simulated person, the listener's letters, free replies."""
    ul = " $PALS_UNLOCK" if unlock else ""; checks = "".join(f"$CK answer {c['name']} {s}\n" for s in sets); fchk = "".join(f"$CK free {c['name']} {s}\n" for s in sets)
    doc = (f"REBUILD 22.48 V6 + V7 on the {'unused' if unlock else 'development'} posts, {c['name']}: the answering-LLM test for every policy of this LLM "
           f"(paths from the saved trees; free conversation with the simulated person {Q14.split('/')[1]}, four rounds; the listener's letters), then free replies.")
    if k != "olmo32b":                                # the LLM and the person fit on the disk together
        models = [c["model"]] + ([Q14] if c["model"] != Q14 else []); disk = c["disk"] + (29 if c["model"] != Q14 else 0)
        task(store, f"{group}_answer_{k}", after, models, disk, hours_read + 1.5, doc,
             f"$R apaths {c['model']}{ul}\n$R talk4 {c['model']}{ul}\n$R aread {c['model']}{ul}\n{checks}$R free {c['model']} {','.join(sets)}{ul}\n{fchk}", unlock)
        return
    prev = after                                      # the 32B (60 GiB) and the person (28 GiB) do not fit under the cap together: half-rounds alternate
    for i, (who, ch) in enumerate([(w, ch) for r in range(4) for w, ch in (("listener", "abcdefgh"[2 * r]), ("person", "abcdefgh"[2 * r + 1]))]):
        nm = f"{group}{ch}_answer_{k}_{who}{i // 2 + 1}"; m, d = ((c["model"], c["disk"]) if who == "listener" else (Q14, 29))
        task(store, nm, prev, [m], d, 0.8 if who == "listener" else 0.5, doc + f"\nHalf-round {i + 1} of 8 ({who}).",
             (f"$R apaths {c['model']}{ul}\n" if i == 0 else "") + f"$R talk {c['model']} {who}{ul}\n", unlock)
        prev = [nm]
    task(store, f"{group}i_answer_{k}_read", prev, [c["model"]], c["disk"], hours_read + 1.0, doc + "\nThe listener's letters and the free replies.",
         f"$R aread {c['model']}{ul}\n{checks}$R free {c['model']} {','.join(sets)}{ul}\n{fchk}", unlock)


# ------------------------------------------------------------------ development posts (queued now)
SM = ["02_smoke_rect"]
for k, c in LLM.items():                                     # the other 55 for the three LLMs that stage 1 scored on the 40
    if k != "olmo7b":
        task(TASKS, c["dev55"], [c["stage1"]] + SM, [c["model"]], c["disk"], 55 * (c["p"] + c["u"]) + 0.3,
             f"REBUILD 22.48 V1: {c['name']} trained at 0.05 (seed 0) scored on the other 55 development worlds (no extra measures, as Olmo 7B's 55), and its untrained trees there.",
             score_dev(c, "0.05", 0, 55) + f"$R untrained {c['model']} dev {D55} {c['st']}\n$CK untrained {c['name']} {D55} {c['st']}\n")
WMN = {"olmo32b": "42", "qwen14b": "25", "olmo7b": "12", "qwen7b": "23"}
for k, c in LLM.items():
    task(TASKS, f"{WMN[k]}_wm_{k}_p05s0", [c["stage1"]] + SM, [c["model"]], c["disk"], c["wm"] + 0.3,
         f"REBUILD 22.48 V5: the belief check of {c['name']} trained at 0.05, seed 0 (its tables read with the adapter off and on, 40 worlds).", wmcheck(c, "0.05", 0))
for i, (k, c) in enumerate(LLM.items()):                     # the second condition: trained at 0.3 with run-6 code, scored on all 95, belief check
    dev = 175 * 0.4 * c["p"]; base = ([c["stage1"]] if k != "olmo7b" else []) + SM
    if k == "olmo32b":
        task(TASKS, "50a_p30_olmo32b", base, [c["model"]], c["disk"], c["tr30"] + 120 * 0.4 * c["p"] + 0.3, "REBUILD 22.48 I3: Olmo 3.1 32B trained at 0.3 (run-6 code), scored on the 40 (answer-blind, opening hidden).",
             train(c, "0.3", 0) + score_dev(c, "0.3", 0, 40))
        task(TASKS, "50b_p30_olmo32b", ["50a_p30_olmo32b"], [c["model"]], c["disk"], 55 * 0.4 * c["p"] + c["wm"] + 0.3, "REBUILD 22.48 I3: Olmo 3.1 32B at 0.3 on the other 55, then its belief check.",
             score_dev(c, "0.3", 0, 55) + wmcheck(c, "0.3", 0))
    else:
        task(TASKS, f"5{i}_p30_{k}", base, [c["model"]], c["disk"], c["tr30"] + dev + c["wm"] + 0.3, f"REBUILD 22.48 I3: {c['name']} trained at 0.3 in its own world (run-6 code), scored on all 95 development worlds, belief check.",
             train(c, "0.3", 0) + score_dev(c, "0.3", 0, 40) + score_dev(c, "0.3", 0, 55) + wmcheck(c, "0.3", 0))
n = 0
for k, c in LLM.items():                                     # seeds 1 and 2 at 0.05
    for s in (1, 2):
        if k == "olmo32b":
            a, b = f"6{n}a_s{s}_olmo32b", f"6{n}b_s{s}_olmo32b"
            task(TASKS, a, [c["stage1"]] + SM, [c["model"]], c["disk"], c["tr05"] + 120 * c["p"] + 0.3, f"REBUILD 22.48 I2: Olmo 3.1 32B at 0.05, seed {s}: training, the 40 (answer-blind, opening hidden).",
                 train(c, "0.05", s) + score_dev(c, "0.05", s, 40))
            task(TASKS, b, [a], [c["model"]], c["disk"], 55 * c["p"] + c["wm"] + 0.3, f"REBUILD 22.48 I2: Olmo 3.1 32B at 0.05, seed {s}: the other 55, belief check.", score_dev(c, "0.05", s, 55) + wmcheck(c, "0.05", s))
        else:
            task(TASKS, f"6{n}_s{s}_{k}", [c["stage1"]] + SM, [c["model"]], c["disk"], c["tr05"] + 175 * c["p"] + c["wm"] + 0.3,
                 f"REBUILD 22.48 I2: {c['name']} trained at 0.05, seed {s} (another draw of select worlds and conversations), scored on all 95 development worlds, belief check.",
                 train(c, "0.05", s) + score_dev(c, "0.05", s, 40) + score_dev(c, "0.05", s, 55) + wmcheck(c, "0.05", s))
        n += 1


def dev_done(k):
    return sorted(x for x in TASKS if x.endswith(k) or f"_{k}_" in x or x.endswith(f"_{k}") or x == LLM[k]["stage1"] or x == LLM[k]["dev55"])


for i, (k, c) in enumerate(LLM.items()):
    after = sorted(set(dev_done(k)) | {LLM[k]["stage1"], LLM[k]["dev55"]} | ({"11_untrained_olmo7b"} if k == "olmo7b" else set()))
    answer_chain(TASKS, k, c, f"7{i}", after, ["dev"], False, 0.5 if k != "olmo32b" else 1.0)

# ------------------------------------------------------------------ unused posts (held until the unlock)
task(HELD, "80_unused_cases", [], [], 1, 1.0, "REBUILD 22.48 V6: the answering-LLM cases R and W of the unused posts (no model; no labels on unused posts).",
     "export PALS_LAM=0.05\n$R cases test,heldout $PALS_UNLOCK\n$CK file $V/run6/answer/cases_test.json $V/run6/answer/cases_heldout.json\n", True)
for k, c in LLM.items():
    task(HELD, f"81_unused_readout_{k}", [], [c["model"]], c["disk"], 184 * c["rd"] / 3600 + 0.3, f"REBUILD 22.48 V4: {c['name']}'s own prior and answer tables on the unused posts (K=4, as on the development worlds).",
         "".join(f"$R readout {c['model']} {s}\n$CK readout $V/run6/unused_read/{c['name']}/readout_{s}.json {NUNUSED[s]}\n" for s in NUNUSED), True)
GROUPS = [("82", "untrained", None, None), ("83", "p05s0", "0.05", 0), ("84", "p30s0", "0.3", 0), ("89", "p05s1", "0.05", 1), ("90", "p05s2", "0.05", 2)]   # seeds last (22.48)
for g, lab, lam, seed in GROUPS:
    for k, c in LLM.items():
        for s, nn in NUNUSED.items():
            nm = f"{g}_unused_{lab}_{k}_{s}"
            if lam is None:
                task(HELD, nm, [], [c["model"]], c["disk"], nn * c["u"] + 0.3, f"REBUILD 22.48: the untrained {c['name']}'s trees (plain, told) on the {s} posts.",
                     f"$R untrained {c['model']} {s} - {c['st']}\n$CK untrainedsplit {c['name']} {s} {c['st']} {nn}\n", True)
                continue
            run, arm = policy(c, lam, seed); src = {(0.05, 0): c["stage1"], (0.3, 0): "50a_p30_olmo32b" if k == "olmo32b" else f"5{list(LLM).index(k)}_p30_{k}"}.get((float(lam), seed))
            if src is None:
                src = next(x for x in TASKS if x.startswith("6") and f"_s{seed}_{k}" in x and (k != "olmo32b" or x.endswith("a_s%d_olmo32b" % seed) or "a_s" in x))
            pc = c["p"] * (0.4 if lam == "0.3" else 1.0)
            task(HELD, nm, [src], [c["model"]], c["disk"], (nn + 60) * pc + 0.3,
                 f"REBUILD 22.48 V1, V2: {c['name']} {lab} on the {s} posts (answer-blind and opening hidden on the first 30 in post order).",
                 f"$R score {c['model']} {run} {arm} {seed} {c['st']} {lam} {s} - --ablind --variants-n 30\n$CK scoredsplit {c['name']} {run} {arm} {s} {c['st']} {nn}\n", True)
for i, (k, c) in enumerate(LLM.items()):              # answering LLM and free replies with the seed-0 policies (85-88), before the seeds are scored
    after = ["80_unused_cases"] + sorted(x for x in HELD if x[:2] in ("82", "83", "84") and f"_{k}_" in x) + [x for x in TASKS if x.startswith("7") and f"_{k}" in x and ("read" in x or k != "olmo32b")]
    answer_chain(HELD, k, c, f"8{5 + i}", sorted(set(after)), ["test", "heldout"], True, 1.0 if k != "olmo32b" else 2.0)
for i, (k, c) in enumerate(LLM.items()):              # then the seeds' paths and letters (the conversations G1/G1s are the same: no policy in them)
    last = [x for x in HELD if x.startswith(f"8{5 + i}") and ("read" in x or k != "olmo32b")]
    after = sorted(set(last + [x for x in HELD if x[:2] in ("89", "90") and f"_{k}_" in x]))
    checks = "".join(f"$CK answer {c['name']} {s}\n$CK free {c['name']} {s}\n" for s in NUNUSED)
    task(HELD, f"9{1 + i}_answer_seeds_{k}", after, [c["model"]], c["disk"], 1.0 if k == "olmo32b" else 0.5,
         f"REBUILD 22.48 V6 + V7 on the unused posts, {c['name']}: the paths and the listener's letters of the seeds 1 and 2 (the rest is done; every step skips what exists).",
         f"$R apaths {c['model']} $PALS_UNLOCK\n$R aread {c['model']} $PALS_UNLOCK\n$R free {c['model']} test,heldout $PALS_UNLOCK\n{checks}", True)

LATER = ("olmo32b", "qwen14b", "qwen7b")   # author 2026-12-11: Olmo 7B first; the other three LLMs' tasks wait in state/queue/later/
later = lambda n: any(k in n for k in LATER)  # noqa: E731

if __name__ == "__main__":
    hand = {"00_setup", "01_smoke", "02_smoke_rect", "10_lam050_olmo7b", "11_untrained_olmo7b", "20_own050_qwen7b", "21_own050_qwen14b", "40_own050_olmo32b"}
    # tasks_parked/30_chain_olmo7b_stages.task: out of the paper (22.48); goes to state/queue/parked, never to pending
    OUT = {"tasks": {n: b for n, b in TASKS.items() if not later(n)}, "tasks_later": {n: b for n, b in TASKS.items() if later(n)},
           "tasks_held": {n: b for n, b in HELD.items() if not later(n)}, "tasks_held_later": {n: b for n, b in HELD.items() if later(n)}}
    for dn, store in OUT.items():
        d = A / dn; d.mkdir(exist_ok=True)
        for old in d.glob("*.task"):                  # written by hand: stage 1 and the smoke tests (in tasks/ or tasks_later/)
            if old.stem not in hand and old.stem not in store:
                old.unlink()
        for nm, body in store.items():
            (d / f"{nm}.task").write_text(body)
        print(dn, len(store), "generated tasks")
    alln = set(TASKS) | set(HELD) | hand
    for dn, store in OUT.items():
        for nm, body in store.items():
            dep = body.split("\n")[0][len("# after: "):].split()
            assert not [x for x in dep if x not in alln], (nm, dep)
            if "later" not in dn:                     # a task queued now never waits for a task queued later
                assert not [x for x in dep if later(x)], (nm, [x for x in dep if later(x)])
    for x in hand:
        assert (A / ("tasks_later" if later(x) else "tasks") / f"{x}.task").exists(), f"hand-written task {x} is not in its folder"
    tot = lambda st: sum(float(b.split("\n")[3].split(": ")[1]) for b in st.values())  # noqa: E731
    print("estimated card-hours (generated tasks): " + ", ".join(f"{dn} {tot(st):.0f}" for dn, st in OUT.items()))
