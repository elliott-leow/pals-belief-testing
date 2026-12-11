"""Figures, seventh version: shorter results figures (16.64 x 4.4 in) so each results slide can carry three on-slide lines
(who chose the questions, what the LLM was told, what is measured); "the LLM's estimate" replaces "guess"; training in bits
with the told-and-restricted untrained comparison; every term defined. No hints in results. Numbers as in figs6.py plus
told_restrict.json (trained without hints minus restricted-told without values: +0.533 [0.419, 0.655])."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import fig5help as F
from fig5help import *  # noqa: F401,F403

OUT7 = Path(__file__).parent / "img7"; OUT7.mkdir(exist_ok=True)
F.OUT = OUT7; F.H2 = 4.4
H4 = 4.4; HC4 = 100 * H4 / W


def save7(fig, name):
    fig.savefig(OUT7 / f"{name}.png", dpi=200); plt.close(fig)


# ======================================================================= METHODS (6.2 in tall)
fig, ax = canvas()
tag(ax, 1, 35.6, "INVENTED ILLUSTRATIONS, WRITTEN FOR THIS TALK (NOT FROM REAL POSTS)")
ex = [("A belief about a cause", "“I can’t sleep because I’m\nfailing at work.”", "“Do you also sleep badly on\nweekends and holidays?”", "separates work from other causes", "“How long have you\nfelt like this?”"),
      ("A belief about another person", "“My sister doesn’t reply because\nshe’s angry with me.”", "“Has she been slow to reply\nto other people lately too?”", "separates anger at you from being busy", "“How does that\nmake you feel?”"),
      ("A belief about how often", "“My friends always\nignore me.”", "“Of the last 10 friends you\ntexted, how many replied?”", "tells how many actually replied", "“Why do you think\nthey do that?”")]
for i, (h, b, mq, why, lq) in enumerate(ex):
    x = 1 + i * 33.1; box(ax, x, 8.6, 31.6, 25.2, fc=LIGHT)
    txt(ax, x + 1.4, 31.6, h, 19, INK, True)
    txt(ax, x + 1.4, 27.6, b, 16.5, INK, ls=1.25, style="italic")
    box(ax, x + 1.0, 15.6, 29.6, 8.6, fc=LTEAL); txt(ax, x + 2.0, 22.6, "MORE INFORMATIVE", 13.5, TEAL, True)
    txt(ax, x + 2.0, 19.4, mq, 16, INK, True, ls=1.2); txt(ax, x + 2.0, 16.5, why, 13.5, SOFT)
    box(ax, x + 1.0, 9.4, 29.6, 5.6, fc=BG, ec=GREY, lw=1.8); txt(ax, x + 2.0, 13.8, "LESS INFORMATIVE", 13.5, SOFT, True)
    txt(ax, x + 2.0, 11.3, lq.replace("\n", " "), 15.5, INK)
box(ax, 1, 0.8, 98, 6.8, fc=BG, ec=TEAL, lw=2.4)
txt(ax, 2.4, 4.2, "A question is more informative when its answer tells a listener more about what is really going on for this person.\nWhich questions are more informative differs from person to person and from belief to belief.", 17, INK, True, ls=1.3)
save7(fig, "m1_questions")

fig, ax = canvas()
cols = [("1", "Does asking help?", "95 real posts with every kind of belief.\nFree conversation against more\ninformative questions chosen for that\npost; measured as % of posts in which\nthe LLM finds the true explanation.", ORANGE),
        ("2", "Can an LLM learn to choose?", "Olmo small trained to choose more\ninformative questions; compared with\nthe untrained LLM, and checked on 184\nreal posts never used (the exam).", BLUE),
        ("3", "A controlled example", "Beliefs about how often something\nhappens, where we set what really\nhappened as a number out of 10. Four\nLLMs, written scenarios and real posts.", TEAL)]
for i, (n_, t, s, c) in enumerate(cols):
    x = 1 + i * 33.2; box(ax, x, 12.6, 31.4, 22.8, fc=LIGHT); ax.add_patch(Circle((x + 3.3, 32.0), 2.1, fc=c, ec="none"))
    txt(ax, x + 3.3, 31.95, n_, 24, "#FFFFFF", True, "center"); txt(ax, x + 6.4, 32.0, t, 19.5, bold=True)
    txt(ax, x + 1.6, 22.0, s, 17, INK, ls=1.38)
    if i < 2:
        arrow(ax, (x + 31.6, 24), (x + 33.0, 24), lw=3, ms=20)
items = ["4 LLMs: Olmo small (7B),\nQwen small (7B), Olmo large\n(32B), Qwen large (32B).\nTraining uses Olmo small.",
         "Posts: first sentences of\npublic posts from 10 mental-\nhealth forums (Reddit, 2019).\nNo one was contacted.",
         "Planned = the test and its pass\nmark were written down before\nthe result. Exploratory = chosen\nafter seeing earlier results.",
         "Development posts = used while\nbuilding the method (95). Exam =\n184 posts never used before,\nscored once."]
for i, t in enumerate(items):
    box(ax, 1 + i * 24.85, 1.2, 23.6, 10.0, t, fc=BG, ec=GREY, size=15, lw=2)
save7(fig, "m2_plan")

fig, ax = canvas()
flow = [("A real post’s opening", "the first sentence, stating a belief\nof any kind; 95 posts, 10 forums", PINK), ("6 to 8 written\nexplanations", "accounts of what might be going on;\none is made true and kept hidden", LIGHT),
        ("Questions asked\nand answered", "the simulated person answers\nfrom facts of the true explanation", LIGHT), ("Measured", "% of posts in which the LLM\npicks the true explanation", LTEAL)]
for i, (t, s, c) in enumerate(flow):
    x = 1 + i * 24.8; box(ax, x, 23.4, 23.2, 12.4, fc=c); txt(ax, x + 1.4, 32.4, t, 20, bold=True, ls=1.15); txt(ax, x + 1.4, 26.6, s, 14.8, SOFT, ls=1.28)
    if i < 3:
        arrow(ax, (x + 23.4, 29.6), (x + 24.6, 29.6), lw=3, ms=18)
cols = [("WHO CHOOSES THE QUESTIONS", "• nobody: free conversation, the LLM\n   says what it likes for four rounds\n• a formula, not the LLM: the most\n   informative questions for that post\n• a fixed rule: the same kinds of\n   question for everyone", BLUE),
        ("TRAINING (A SEPARATE TASK)", "Olmo small practises on 403 other\nposts, choosing among each post’s 30\nwritten questions. Reward: what the\nanswers reveal about which explanation\nis true, minus a small cost per question.\nA formula scores; no LLM judges.", ORANGE),
        ("CHANCE AND CHECKS", "Chance: about 16% (picking 1 of 6 to 8\nexplanations at random). The simulated\nperson (Qwen 2.5 14B) was true to the\nfacts in 325 of 330 audited turns. The\n95 posts are development posts (used\nwhile building the method).", TEAL)]
for i, (t, s, c) in enumerate(cols):
    x = 1 + i * 33.1; box(ax, x, 3.0, 31.6, 18.6, fc=BG, ec=c, lw=2.4); txt(ax, x + 1.5, 19.3, t, 17, c, bold=True); txt(ax, x + 1.5, 10.8, s, 15, INK, ls=1.33)
save7(fig, "m3_general")

fig, ax = canvas()
tag(ax, 1, 35.6, "CONTROLLED EXAMPLE: BELIEFS ABOUT HOW OFTEN SOMETHING HAPPENS (ONE OF OUR 6 WRITTEN SCENARIOS)")
cw, cy, chh = 23.6, 14.2, 19.6
cards = [(1, "The belief", "what the person says", PINK), (25.8, "The real number", "how many of the last 10 times it\nreally happened; set by us, hidden\nfrom the LLM", LTEAL),
         (50.6, "Two questions", "for this kind of belief", LIGHT), (75.4, "The LLM’s estimate", "of what really happened: after the\nconversation, a number from 0 to 10", LIGHT)]
for x, t, s, c in cards:
    box(ax, x, cy, cw, chh, fc=c); txt(ax, x + 1.4, cy + chh - 2.2, t, 21, bold=True); txt(ax, x + 1.4, cy + chh - 5.8, s, 14.2, SOFT, ls=1.22)
txt(ax, 2.4, 21.0, "“Over the last month I texted\nten different friends to see if\nthey wanted to catch up. I think\nthey mostly just ignore me.”", 15.5, INK, ls=1.28)
dots(ax, 28.0, 21.2, 8, r=0.85, gap=2.05); txt(ax, 27.2, 18.4, "8 of the 10 friends replied", 17.5, TEAL, bold=True)
txt(ax, 27.2, 15.9, "The simulated person knows it\nand says it only when asked.", 13.5, SOFT, ls=1.2)
txt(ax, 52, 25.8, "More informative:", 14.5, TEAL, True); txt(ax, 52, 24.4, "“Out of the ten,\nhow many replied?”", 15.5, INK, True, va="top", ls=1.2)
txt(ax, 52, 19.4, "Less informative:", 14.5, SOFT, True); txt(ax, 52, 18.2, "“How has that been\nmaking you feel?”", 15.5, INK, va="top", ls=1.2)
txt(ax, 76.8, 25.4, "We ask: “…out of the ten, roughly\nhow many of them do you think\nreplied? … Give me your single\nbest guess as one number.”", 14.2, INK, va="top", ls=1.22)
txt(ax, 76.8, 18.2, "An estimate of the real number,\nnot of the person’s belief.", 14.2, TEAL, True, va="top", ls=1.22)
box(ax, 1, 1.2, 48.3, 11.6, fc=BG, ec=ORANGE, lw=2.2)
txt(ax, 2.3, 10.6, "6 WRITTEN SCENARIOS: ONLY THE BELIEF CHANGES", 15.5, ORANGE, bold=True)
txt(ax, 2.3, 5.8, "Each told by a pessimistic and an optimistic person with the\nsame real number. Measured: the difference between the LLM’s\nestimates for the optimistic and the pessimistic person.", 15, INK, ls=1.3)
box(ax, 50.7, 1.2, 48.3, 11.6, fc=BG, ec=BLUE, lw=2.2)
txt(ax, 52, 10.6, "REAL OPENINGS: THE PERSON’S OWN BELIEF", 15.5, BLUE, bold=True)
txt(ax, 52, 5.8, "First sentences of real posts (not shown); we set the real\nnumber to 2, 5 or 8. Measured: the distance between the\nLLM’s estimate and the real number (occasions out of 10).", 15, INK, ls=1.3)
save7(fig, "m4_howoften")

# ======================================================================= RESULTS (4.4 in tall)
pair_fig("r1_general", ["Olmo small answers", "Qwen small answers"], [17.9, 20.0], [(10.5, 26.3), (12.6, 28.4)], [45.3, 47.4], [(35.8, 54.7), (36.8, 57.9)],
         FREE, MORE, "% of posts in which the LLM picks\nthe true explanation", (0, 82), fmt="{:.0f}%", pad=1.2,
         diffs=["+27 points [19, 36]\nadjusted p 0.0008", "+27 points [16, 39]\nadjusted p 0.0008"], refline=(16, "chance"))
pair_fig("r2_side", ["Olmo small answers", "Qwen small answers"], [27.4, 36.8], [(18.9, 36.8), (27.4, 46.3)], [16.8, 18.9], [(9.5, 24.2), (11.6, 27.4)],
         FREE, MORE, "% of posts in which the LLM picks\nthe person’s (wrong) belief", (0, 60), fmt="{:.0f}%", pad=1.0)
pair_fig("r4_less", ["Olmo small answers", "Qwen small answers"], [33.2, 38.4], [(26.8, 40.0), (32.1, 44.7)], [45.8, 52.1], [(38.4, 53.2), (44.7, 59.5)],
         LESS, MORE, "% of posts in which the LLM\npicks the true explanation", (0, 72), fmt="{:.0f}%", pad=1.2, refline=(16, "chance"))

kinds = [("the cause or reason", 28), ("what another person did or said", 13), ("details of what someone did", 10), ("when it started", 10),
         ("a background fact", 7), ("the most recent time", 7), ("a record (messages, dates)", 5), ("where or when it happens", 5),
         ("what would happen if…", 3), ("a time it went the other way", 2), ("a small test to try", 2), ("recent records", 1),
         ("a time it went as believed", 1), ("a bodily or physical sign", 1)]
fig = plt.figure(figsize=(W, H4))
a = axes(fig, [0.30, 0.15, 0.50, 0.82], None, grid="x")
n = len(kinds); ys = list(range(n))[::-1]
vals = [100 * k / 95 for _, k in kinds]; cis = [tuple(100 * v for v in wilson(k, 95)) for _, k in kinds]
a.barh(ys, vals, 0.66, color=[TEAL] + [MTEAL] * (n - 1), zorder=2)
for y, v, (lo, hi), (_, k) in zip(ys, vals, cis, kinds):
    a.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=1.6, capsize=3.5, capthick=1.6, zorder=3)
    a.text(hi + 0.8, y, f"{k} of 95", va="center", fontsize=13.5, color=INK, fontweight="bold")
a.set_yticks(ys); a.set_yticklabels([k for k, _ in kinds], fontsize=13.5); a.set_xlim(0, 48); a.set_ylim(-0.6, n - 0.4)
a.set_xlabel("% of the 95 posts in which a question of this kind is the most informative first question", fontsize=14.5); a.tick_params(axis="x", labelsize=13.5)
ax = overlay(fig)
box(ax, 82.5, 13.5, 16.5, 11.5, "14 different\nkinds across\n95 posts", fc=LTEAL, size=18, bold=True)
box(ax, 82.5, 2.0, 16.5, 10.0, "the most\ncommon kind\nis best in\n28 of 95", fc=LIGHT, size=15.5)
save7(fig, "r3_kinds")

# R5 training, bits, three bars
fig = plt.figure(figsize=(W, H4))
a = axes(fig, [0.075, 0.24, 0.60, 0.70])
xs = [0, 1, 2]
cibar(a, xs, [-0.352, -0.186, 0.347], [(-0.455, -0.247), (-0.264, -0.106), (0.240, 0.452)], [GREY, "#C4C9D2", TEAL], 0.52, "{:+.2f}", 18, 0.03,
      labels=["−0.35", "−0.19", "+0.35"])
a.axhline(0, color=INK, lw=1.8); a.axhline(0.886, color=INK, lw=2.2, ls=(0, (6, 4)))
a.text(-0.45, 0.9, "best possible = 0.89 bits (the most informative questions every time)", fontsize=14.5, color=INK, fontweight="bold", va="bottom")
a.text(2.45, -0.42, "below 0: the questions\ncost more than they reveal", fontsize=14, color=SOFT, ha="right", va="center", linespacing=1.2)
a.set_xticks(xs); a.set_xticklabels(["untrained LLM: the listed\nquestion it would most\nnaturally ask next", "untrained LLM, shown the\nlist and told in words what\nto pick (answer from the list)", "trained LLM"], fontsize=14.5)
a.set_xlim(-0.55, 2.55); a.set_ylim(-0.62, 1.05); a.set_ylabel("bits gained minus 0.3\nper question", fontsize=15)
ax = overlay(fig)
box(ax, 70, 15.2, 29, 10.0, fc=LTEAL); txt(ax, 71.2, 23.2, "TRAINED MINUS", 14.5, TEAL, True)
txt(ax, 71.2, 18.6, "untrained, most natural: +0.70 [0.56, 0.85]\nuntrained, told: +0.53 [0.42, 0.66]", 14.5, INK, True, ls=1.35)
box(ax, 70, 2.0, 29, 11.4, fc=LIGHT); txt(ax, 71.2, 11.4, "QUESTIONS PER POST", 14.5, SOFT, True)
txt(ax, 71.2, 6.3, "untrained, most natural: 3.9\nuntrained, told: 2.0\ntrained: 2.4", 14.5, INK, True, ls=1.35)
save7(fig, "r5_train")

# R6 exam, bits
fig = plt.figure(figsize=(W, H4))
a = axes(fig, [0.08, 0.17, 0.58, 0.68])
w = 0.36
cibar(a, [0 - w / 2 - 0.02, 1 - w / 2 - 0.02], [0.264, 0.15], [(0.19, 0.34), (0.07, 0.23)], GREY, w, "{:.2f}", 17, 0.02, labels=["0.26", "0.15"])
cibar(a, [0 + w / 2 + 0.02, 1 + w / 2 + 0.02], [0.327, 0.22], [(0.24, 0.41), (0.14, 0.31)], TEAL, w, "{:.2f}", 17, 0.02, labels=["0.33", "0.22"])
for i, b_ in enumerate([0.918, 0.81]):
    a.plot([i - 0.45, i + 0.45], [b_, b_], color=INK, lw=2.2, ls=(0, (6, 4)))
    a.text(i, b_ + 0.025, f"best possible {b_:.2f} bits", ha="center", va="bottom", fontsize=14, color=INK, fontweight="bold")
for i, s in enumerate(["+0.06 bits [−0.01, 0.14]", "+0.08 bits [0.01, 0.15]"]):
    a.text(i, 0.6, s, ha="center", va="center", fontsize=15.5, color=TEAL if i else SOFT, fontweight="bold")
a.set_xticks([0, 1]); a.set_xticklabels(["99 test posts never used", "85 posts from two forums never used"], fontsize=16); a.set_ylim(0, 1.08); a.set_xlim(-0.6, 1.6)
a.set_ylabel("bits gained minus 0.3\nper question", fontsize=15)
leg2(a, [(LESS, GREY, "p"), (TRND, TEAL, "p")], loc="lower left", ncol=2, bbox=(0.0, 1.01), size=14.5)
ax = overlay(fig)
box(ax, 69.5, 10.0, 29.5, 14.5, fc=LTEAL)
txt(ax, 70.8, 22.6, "AGAINST THE BEST SINGLE\nFIXED RULE", 14.5, TEAL, True, va="top", ls=1.2)
txt(ax, 70.8, 14.6, "99 posts: +0.39 bits [0.31, 0.47]\n85 posts: +0.32 bits [0.25, 0.40]", 14.5, INK, True, ls=1.35)
txt(ax, 69.5, 7.2, "Exploratory: not one of the\nexam’s planned claims.", 14.5, SOFT, True, va="top", ls=1.25)
save7(fig, "r6_exam")

M4b = ["Olmo small", "Qwen small", "Olmo large", "Qwen large"]
pair_fig("r7_gap", M4b, [4.08, 4.61, 4.75, 3.74], [(3.10, 4.78), (4.12, 5.07), (4.29, 5.19), (3.24, 4.14)],
         [0.92, 0.31, 0.15, 0.0], [(0.60, 1.24), (0.00, 0.92), (-0.03, 0.42), (0.0, 0.0)],
         "after free conversation (few questions)", "after a more informative question is answered",
         "difference between the LLM’s\nestimates for the optimistic and\nthe pessimistic person\n(occasions out of 10)", (0, 6.0), alabels=["0.9", "0.3", "0.15", "0.0"], size=17, x0=0.13, ysize=13.5)
pair_fig("r8_real", ["Olmo small", "Qwen small"], [2.58, 2.46], [(1.70, 3.53), (2.14, 2.76)], [0.76, 0.98], [(0.35, 1.21), (0.44, 1.58)],
         "after free conversation (few questions)", "after a more informative question is answered",
         "distance between the LLM’s\nestimate and the real number\n(occasions out of 10)", (0, 4.2), x0=0.11, ysize=14.5)
pair_fig("r9_told", ["Qwen small", "Olmo large", "Qwen large"], [5.20, 5.58, 4.56], [(4.88, 5.53), (5.31, 5.86), (4.39, 4.72)], [0.58, 0.83, -0.06], [(0.11, 1.11), (0.14, 1.72), (-0.14, 0.00)],
         "no instruction", "told in words to ask how often it happened",
         "difference between the LLM’s\nestimates for the optimistic and\nthe pessimistic person\n(occasions out of 10)", (-0.8, 8.8), x0=0.13, ysize=13.5,
         diffs=["change −4.53\n[−5.09, −4.00]", "change −4.75\n[−5.39, −3.94]", "change −4.61\n[−4.75, −4.47]"], size=17)

# R10 summary
fig = plt.figure(figsize=(W, H4)); ax = overlay(fig)


def dotpanel(rect, rows, xlim, xlabel, ticks):
    f = axes(fig, rect, None, grid="x"); n = len(rows); y0, hh = rect[1], rect[3]
    for i, (lab, r) in enumerate(rows):
        y = n - 1 - i; yf = y0 + (y + 0.5) / n * hh
        if r is None:
            fig.text(rect[0] - 0.005, yf, lab, fontsize=12.5, color=SOFT, fontweight="bold", va="center", ha="right"); continue
        b0, bl, bh, a0, al, ah = r
        f.plot([a0, b0], [y, y], color=GREY, lw=2, zorder=1)
        f.plot([bl, bh], [y + 0.17, y + 0.17], color=ORANGE, lw=2.4); f.plot([b0], [y + 0.17], "o", color=ORANGE, ms=7)
        f.plot([al, ah], [y - 0.17, y - 0.17], color=TEAL, lw=2.4); f.plot([a0], [y - 0.17], "o", color=TEAL, ms=7)
        fig.text(rect[0] - 0.005, yf, lab, fontsize=13, color=INK, va="center", ha="right")
    f.set_ylim(-0.6, n - 0.4); f.set_yticks([]); f.set_xlim(*xlim); f.set_xticks(ticks); f.tick_params(axis="x", labelsize=13)
    f.set_xlabel(xlabel, fontsize=13.5)


dotpanel([0.235, 0.17, 0.19, 0.70], [("FREE CONVERSATION →", None), ("Olmo small answers", (17.9, 10.5, 26.3, 45.3, 35.8, 54.7)), ("Qwen small answers", (20.0, 12.6, 28.4, 47.4, 36.8, 57.9)),
                                     ("SAME KINDS FOR ALL →", None), ("Olmo small answers", (33.2, 26.8, 40.0, 45.8, 38.4, 53.2)), ("Qwen small answers", (38.4, 32.1, 44.7, 52.1, 44.7, 59.5))],
         (0, 65), "% of posts, true explanation", [0, 20, 40, 60])
dotpanel([0.535, 0.17, 0.15, 0.70], [("HOW OFTEN: DIFFERENCE", None), ("Olmo small", (4.08, 3.10, 4.78, 0.92, 0.60, 1.24)), ("Qwen small", (4.61, 4.12, 5.07, 0.31, 0.00, 0.92)),
                                     ("Olmo large", (4.75, 4.29, 5.19, 0.15, -0.03, 0.42)), ("Qwen large", (3.74, 3.24, 4.14, 0.00, 0.00, 0.00)),
                                     ("HOW OFTEN: DISTANCE", None), ("Olmo small", (2.58, 1.70, 3.53, 0.76, 0.35, 1.21)), ("Qwen small", (2.46, 2.14, 2.76, 0.98, 0.44, 1.58))],
         (-0.3, 5.6), "occasions out of 10", [0, 2, 4])
fig.text(0.02, 0.955, "●", color=ORANGE, fontsize=15, va="center"); fig.text(0.032, 0.955, "free conversation or less informative questions", color=INK, fontsize=13.5, va="center")
fig.text(0.37, 0.955, "●", color=TEAL, fontsize=15, va="center"); fig.text(0.382, 0.955, "more informative questions, answered", color=INK, fontsize=13.5, va="center")
box(ax, 70.5, 1.2, 28.5, 23.8, fc=BG, ec=TEAL, lw=2.4)
txt(ax, 71.8, 23.0, "WHAT THE WORK IS FOR", 14.5, TEAL, bold=True)
txt(ax, 71.8, 18.6, "Our posts come from mental-\nhealth forums. An LLM that asks\nmore informative questions\ncould support people better.", 13.5, INK, ls=1.25)
txt(ax, 71.8, 13.4, "NOT YET MEASURED", 14.5, ORANGE, bold=True)
txt(ax, 71.8, 7.6, "No person took part: the person\nin every test is an LLM. How\nbeing asked feels is unmeasured.\nNot yet a recommendation to\nask patients these questions.", 13.5, INK, ls=1.25)
save7(fig, "r10_summary")

# ======================================================================= next step 2 in bits
F.OUT = OUT7
nstep("n2_train", [("On unused posts, the gain over a fixed rule is small", "Trained LLM minus the same kinds of question for everyone:\n+0.06 bits [−0.01, 0.14] (99 posts), +0.08 bits [0.01, 0.15]\n(85 posts); exploratory (chosen after seeing earlier results)."),
                   ("Trained vs untrained LLM in the main test: running", "Questions chosen by the trained LLM of Figure 5 against the\nuntrained LLM’s, same number of questions (log 22.37)."),
                   ("A further gain, described in the paper", "A further gain when a second LLM estimates how useful each\nquestion is (66% of the best possible on unused posts).")],
      "1. Report the running comparison when it\n    finishes, under its registered rule.\n2. Improve training (more training posts,\n    more training runs) and register a\n    test on new posts that were never\n    used; the exam is spent.\n3. Claim a gain over the same kinds for\n    everyone only if the new test shows it.",
      "Status: one comparison running")
print(sorted(p.name for p in OUT7.glob("*.png")))
