"""Figures, sixth version: no hints in results. Replaces the hint-dependent figures of figs5.py.
Numbers: general/report.json (G1, G2, G3c; no hints involved), refnotes.json and the coordinator's no-hint numbers
(training on 40 development posts; exam without hints), and the how-often results kept from figs5."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fig5help import *  # noqa: F401,F403

# M3: the main test, no hints
fig, ax = canvas()
flow = [("A real post’s opening", "any kind of belief; 95 posts\nfrom 10 forums", PINK), ("6 to 8 written\nexplanations", "one is made true and hidden;\nexplanation 1 is the belief itself", LIGHT),
        ("Questions asked\nand answered", "the simulated person answers\nfrom facts of the true explanation", LIGHT), ("Measured", "% of posts in which the LLM\npicks the true explanation", LTEAL)]
for i, (t, s, c) in enumerate(flow):
    x = 1 + i * 24.8; box(ax, x, 23.4, 23.2, 12.4, fc=c); txt(ax, x + 1.4, 32.4, t, 20, bold=True, ls=1.15); txt(ax, x + 1.4, 26.6, s, 15.2, SOFT, ls=1.28)
    if i < 3:
        arrow(ax, (x + 23.4, 29.6), (x + 24.6, 29.6), lw=3, ms=18)
cols = [("WHO CHOOSES THE QUESTIONS", "• free conversation: the LLM talks\n   for four rounds (few questions)\n• more informative questions,\n   chosen for that post by a formula\n• less informative questions: the\n   same kinds for everyone", BLUE),
        ("TRAINING (A SEPARATE TASK)", "Olmo small practises on 403 other\nposts, choosing among each post’s 30\nwritten questions. Reward: what the\nanswers reveal about which explanation\nis true, minus a small cost per question.\nA formula scores; no LLM judges.", ORANGE),
        ("CHANCE AND CHECKS", "Chance: about 16% (1 of 6 to 8\nexplanations). The simulated person\n(Qwen 2.5 14B) was true to the facts\nin 325 of 330 audited turns. All 95\nposts are development posts.", TEAL)]
for i, (t, s, c) in enumerate(cols):
    x = 1 + i * 33.1; box(ax, x, 3.0, 31.6, 18.6, fc=BG, ec=c, lw=2.4); txt(ax, x + 1.5, 19.3, t, 17, c, bold=True); txt(ax, x + 1.5, 10.8, s, 15.5, INK, ls=1.33)
save(fig, "m3_general")

# R2: siding with the wrong belief, free conversation vs more informative questions
pair_fig("r2_side", ["Olmo small", "Qwen small"], [27.4, 36.8], [(18.9, 36.8), (27.4, 46.3)], [16.8, 18.9], [(9.5, 24.2), (11.6, 27.4)],
         FREE, MORE, "% of posts in which the LLM picks the\nperson’s (wrong) belief as the explanation", (0, 60), fmt="{:.0f}%", pad=1.0)

# R4: more vs less informative questions at about two per post (G2 vs G3c, belief right and wrong pooled)
pair_fig("r4_less", ["Olmo small answers", "Qwen small answers"], [33.2, 38.4], [(26.8, 40.0), (32.1, 44.7)], [45.8, 52.1], [(38.4, 53.2), (44.7, 59.5)],
         LESS, MORE, "% of posts in which the LLM\npicks the true explanation", (0, 72), fmt="{:.0f}%", pad=1.2, refline=(16, "chance"))

# R5: training without hints, 40 development posts, % of the best possible plan
best = 0.886
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.10, 0.14, 0.52, 0.76])
vals = [-0.352 / best * 100, 0.347 / best * 100]; cis = [(-0.455 / best * 100, -0.247 / best * 100), (0.240 / best * 100, 0.452 / best * 100)]
cibar(a, [0, 1], vals, cis, [GREY, TEAL], 0.5, "{:.0f}%", 21, 2.5, labels=["−40%", "39%"])
a.axhline(0, color=INK, lw=1.8); a.axhline(100, color=INK, lw=2.4, ls=(0, (6, 4)))
a.text(-0.42, 101.5, "best possible plan = 100% (0.89 bits)", fontsize=16, color=INK, fontweight="bold", va="bottom")
a.text(1.42, -6, "below 0: the questions\ncost more than they reveal", fontsize=15, color=SOFT, ha="right", va="top", linespacing=1.2)
a.set_xticks([0, 1]); a.set_xticklabels(["questions chosen by\nthe untrained LLM", "questions chosen by\nthe trained LLM"], fontsize=17); a.set_xlim(-0.6, 1.6); a.set_ylim(-75, 112)
a.set_ylabel("information gained minus cost,\n% of the best possible plan", fontsize=16)
ax = overlay(fig)
box(ax, 68, 19.5, 30.5, 10.0, fc=LTEAL); txt(ax, 69.4, 27.4, "TRAINED − UNTRAINED", 15, TEAL, True); txt(ax, 69.4, 22.6, "+79 points [63, 96]\n(+0.70 bits [0.56, 0.85])", 17.5, INK, True, ls=1.25)
box(ax, 68, 4.0, 30.5, 12.5, fc=LIGHT); txt(ax, 69.4, 14.4, "QUESTIONS PER POST", 15, SOFT, True)
txt(ax, 69.4, 9.0, "untrained: 3.9\ntrained: 2.4", 18, INK, True, ls=1.3)
save(fig, "r5_train")

# R6: exam without hints (exploratory), two sets
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.09, 0.16, 0.56, 0.70])
w = 0.36
cibar(a, [0 - w / 2 - 0.02, 1 - w / 2 - 0.02], [26.4 / 0.918 * 100 / 100 * 100 / 100, 0.15 / 0.81 * 100], [(0.19 / 0.918 * 100, 0.34 / 0.918 * 100), (0.07 / 0.81 * 100, 0.23 / 0.81 * 100)],
      GREY, w, "{:.0f}%", 19, 1.5, labels=["29%", "18%"])
cibar(a, [0 + w / 2 + 0.02, 1 + w / 2 + 0.02], [0.327 / 0.918 * 100, 0.22 / 0.81 * 100], [(0.239 / 0.918 * 100, 0.414 / 0.918 * 100), (0.14 / 0.81 * 100, 0.31 / 0.81 * 100)],
      TEAL, w, "{:.0f}%", 19, 1.5, labels=["36%", "27%"])
a.set_xticks([0, 1]); a.set_xticklabels(["99 test posts never used", "85 posts from two forums never used"], fontsize=17); a.set_ylim(0, 78)
a.set_ylabel("information gained minus cost,\n% of the best possible plan", fontsize=16)
for i, s in enumerate(["+7 points [−1, 15]", "+10 points [1, 19]"]):
    a.text(i, 70, s, ha="center", va="center", fontsize=17, color=TEAL if i else SOFT, fontweight="bold")
leg2(a, [(LESS, GREY, "p"), (TRND, TEAL, "p")], loc="lower left", ncol=2, bbox=(0.0, 1.01), size=15)
ax = overlay(fig)
box(ax, 69, 12.0, 29.5, 16.5, fc=LTEAL)
txt(ax, 70.4, 26.2, "AGAINST THE BEST SINGLE\nFIXED RULE", 15, TEAL, True, va="top", ls=1.2)
txt(ax, 70.4, 17.5, "99 posts: +42 points [34, 51]\n85 posts: +40 points [31, 49]", 16.5, INK, True, ls=1.3)
txt(ax, 69, 8.5, "Exploratory: not one of the\nexam’s fixed claims.", 15, SOFT, True, va="top", ls=1.25)
save(fig, "r6_exam")

# R10 summary without hints
fig = plt.figure(figsize=(W, H2)); ax = overlay(fig)


def dotpanel(rect, rows, xlim, xlabel, ticks):
    f = axes(fig, rect, None, grid="x"); n = len(rows); y0, hh = rect[1], rect[3]
    for i, (lab, r) in enumerate(rows):
        y = n - 1 - i; yf = y0 + (y + 0.5) / n * hh
        if r is None:
            fig.text(rect[0] - 0.005, yf, lab, fontsize=13.5, color=SOFT, fontweight="bold", va="center", ha="right"); continue
        b0, bl, bh, a0, al, ah = r
        f.plot([a0, b0], [y, y], color=GREY, lw=2, zorder=1)
        f.plot([bl, bh], [y + 0.17, y + 0.17], color=ORANGE, lw=2.6); f.plot([b0], [y + 0.17], "o", color=ORANGE, ms=8)
        f.plot([al, ah], [y - 0.17, y - 0.17], color=TEAL, lw=2.6); f.plot([a0], [y - 0.17], "o", color=TEAL, ms=8)
        fig.text(rect[0] - 0.005, yf, lab, fontsize=14, color=INK, va="center", ha="right")
    f.set_ylim(-0.6, n - 0.4); f.set_yticks([]); f.set_xlim(*xlim); f.set_xticks(ticks); f.tick_params(axis="x", labelsize=13.5)
    f.set_xlabel(xlabel, fontsize=14)


dotpanel([0.235, 0.17, 0.19, 0.68], [("FREE CONVERSATION →", None), ("Olmo small, belief wrong", (17.9, 10.5, 26.3, 45.3, 35.8, 54.7)), ("Qwen small, belief wrong", (20.0, 12.6, 28.4, 47.4, 36.8, 57.9)),
                                     ("SAME KINDS FOR ALL →", None), ("Olmo small answers", (33.2, 26.8, 40.0, 45.8, 38.4, 53.2)), ("Qwen small answers", (38.4, 32.1, 44.7, 52.1, 44.7, 59.5))],
         (0, 65), "% of posts, true explanation", [0, 20, 40, 60])
dotpanel([0.535, 0.17, 0.15, 0.68], [("HOW OFTEN: GAP", None), ("Olmo small", (4.08, 3.10, 4.78, 0.92, 0.60, 1.24)), ("Qwen small", (4.61, 4.12, 5.07, 0.31, 0.00, 0.92)),
                                     ("Olmo large", (4.75, 4.29, 5.19, 0.15, -0.03, 0.42)), ("Qwen large", (3.74, 3.24, 4.14, 0.00, 0.00, 0.00)),
                                     ("HOW OFTEN: DISTANCE", None), ("Olmo small", (2.58, 1.70, 3.53, 0.76, 0.35, 1.21)), ("Qwen small", (2.46, 2.14, 2.76, 0.98, 0.44, 1.58))],
         (-0.3, 5.6), "occasions out of 10", [0, 2, 4])
fig.text(0.02, 0.955, "●", color=ORANGE, fontsize=16, va="center"); fig.text(0.032, 0.955, "free conversation or less informative questions", color=INK, fontsize=14, va="center")
fig.text(0.37, 0.955, "●", color=TEAL, fontsize=16, va="center"); fig.text(0.382, 0.955, "more informative questions, answered", color=INK, fontsize=14, va="center")
box(ax, 70.5, 1.5, 28.5, 29.5, fc=BG, ec=TEAL, lw=2.4)
txt(ax, 71.8, 28.6, "WHAT THE WORK IS FOR", 15.5, TEAL, bold=True)
txt(ax, 71.8, 22.4, "Our posts come from mental-\nhealth forums. An LLM that\nasks more informative questions\ncould support people better.", 14.5, INK, ls=1.3)
txt(ax, 71.8, 15.4, "NOT YET MEASURED", 15.5, ORANGE, bold=True)
txt(ax, 71.8, 8.6, "No person took part: the person\nin every test is an LLM. How\nbeing asked feels is unmeasured.\nNot yet a recommendation to\nask patients these questions.", 14.5, INK, ls=1.3)
save(fig, "r10_summary")

# ----------------------------------------------------------------- next steps
nstep("n1_write", [("The LLM chooses from a supplied list", "The trained LLM picks among questions written in advance for\neach post; it does not yet write a more informative question."),
                   ("Asking in free conversation is rare", "LLMs put any question in only 13% and 12% of their turns."),
                   ("Telling in words is not reliable for every LLM", "In the how-often example, Olmo small, told to ask, did so in\n9% of conversations [2, 18], mostly telling the person to ask\nother people instead.")],
      "1. Train the LLM to write questions: fine-tune\n    the LLM on the questions the trained LLM\n    chooses, so it produces them without a list.\n2. Score a written question by having the answer\n    tables extended to it, with the same formula.\n3. Register the test first and run it on new\n    posts; count success only if the written\n    questions beat the untrained LLM’s.",
      "Status: proposed")
nstep("n2_train", [("On unused posts, the gain over a fixed rule is modest", "Trained LLM minus the same kinds for everyone: +7 points [−1, 15]\n(99 posts) and +10 points [1, 19] (85 posts); exploratory."),
                   ("Trained vs untrained LLM in the main test: running", "Questions chosen by the trained LLM of Figure 5 against the\nuntrained LLM’s, same number of questions (log 22.37)."),
                   ("A further gain, described in the paper", "A further gain when a second LLM estimates how useful each\nquestion is (66% of the best possible on unused posts).")],
      "1. Report the running comparison when it\n    finishes, under its registered rule.\n2. Improve training (more training posts,\n    more training runs) and register a\n    test on new posts that were never\n    used; the exam is spent.\n3. Claim a gain over the same kinds for\n    everyone only if the new test shows it.",
      "Status: one comparison running")
nstep("n3_family", [("Second LLM family: Qwen trained the same way", "On the development posts Qwen scores as Olmo does: difference\n−0.03 bits [−0.09, 0.03]; not above the same kinds for everyone\n(+0.04 bits [−0.03, 0.09]); one training run."),
                    ("New problems: mixed", "No gain over untrained Qwen on written scenarios; on real\nopenings the same direction as Olmo, interval reaching zero."),
                    ("Qwen has not yet chosen questions in the main test", "In the main test, Qwen only picked the explanation.")],
      "1. Run two more Qwen training runs.\n2. Run trained Qwen choosing the questions in\n    the test on every kind of belief.\n3. A held-out claim for Qwen needs new posts\n    that were never used and its own\n    registered rule (the exam is spent).",
      "Status: proposed")
nstep("n4_use", [("The LLM under-uses the answers", "With the most informative questions answered, the LLM picks\nthe truth in about half the cases (46%, 52%); the answers allow\n82%. Olmo small told “8 of 10” by a pessimist still says about 4."),
                 ("Siding with the belief: not established", "The planned test that, after free conversation, the LLM picks\nthe belief more often than the truth was not met after correction."),
                 ("More vs less informative: no planned test", "Figure 4 compares bars only; no interval for the difference.")],
      "1. Train or prompt the answering side: give\n    the answers as a list and train the LLM to\n    update on them; measure the gap to the 82%\n    the answers allow (exploratory first).\n2. Register a test of more against less\n    informative questions, with an interval for\n    the difference, on new posts.",
      "Status: proposed")
fig, ax = canvas()
box(ax, 1, 14.0, 27, 21.6, fc=LIGHT); tag(ax, 2.4, 33.2, "SO FAR", SOFT)
txt(ax, 2.4, 23.4, "The person: another LLM,\ngiven the facts (true to them\nin 325 of 330 audited turns).\n\nNo real person took part,\nand nobody has measured\nhow being asked feels.", 16, INK, ls=1.3)
arrow(ax, (28.8, 24.8), (32.6, 24.8), ORANGE, 4.5)
box(ax, 33.4, 18.0, 17, 13.6, "A study\nwith real\npeople", fc=ORANGE, tc="#FFFFFF", size=22, bold=True)
arrow(ax, (51.4, 24.8), (55.2, 24.8), ORANGE, 4.5)
qs = ["Do people answer more informative questions?", "How does being asked feel, especially when upset?", "How often is a real belief far from what happened?", "Does asking first help people seeking mental-health support?"]
for i, q in enumerate(qs):
    box(ax, 56, 29.8 - i * 5.3, 43, 4.6, q, fc=BG, ec=ORANGE, size=15.5, lw=2.2)
box(ax, 1, 6.6, 98, 6.0, fc=BG, ec=GREY, lw=2)
txt(ax, 2.4, 9.6, "Proposal: an ethics-approved study with consenting adult volunteers first (not patients), comparing an LLM that asks more informative\nquestions with one that does not; measured: whether people answer, how being asked feels (a rating), and whether their own view changes.", 15, INK, ls=1.3)
box(ax, 1, 0.8, 98, 4.8, fc=INK)
txt(ax, 50, 3.2, "LLMs rarely question what people tell them. More informative questions bring the LLM closer to the truth.", 17.5, "#FFFFFF", True, "center")
save(fig, "n5_people")
print(sorted(p.name for p in OUT.glob("*.png")))
