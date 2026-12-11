"""Figures, fifth version: questions in general (more informative vs less informative), general evidence first, the final exam,
the how-often material only as a controlled example. Real units only. Helpers from fighelp.py (taken from figs3.py).
Numbers: BELIEF_REBUILD 22.34-22.36, general/report.json (incl. the equal-number exploratory comparison), the exam numbers
sent by the coordinator (2026-12-02), and the kind counts computed here from general/cases.json + the development worlds."""
import sys
from math import sqrt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fighelp import *  # noqa: F401,F403
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).parent / "img5"; OUT.mkdir(exist_ok=True)
H2 = 5.4
FREE = "free conversation (few questions)"
MORE = "more informative questions (chosen for that post)"
LESS = "less informative questions (same kinds for everyone)"
UNTR = "questions chosen by the untrained LLM"
TRND = "questions chosen by the trained LLM"


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def overlay(fig):
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * fig.get_figheight() / W); ax.axis("off"); ax.patch.set_alpha(0); return ax


def leg2(ax, items, loc="upper left", size=16, ncol=1, bbox=None):
    h = [Line2D([0], [0], color=c, lw=2.6, ls=(0, (5, 3))) if k == "line" else Patch(color=c) for l, c, k in items]
    ax.legend(handles=h, labels=[l for l, c, k in items], frameon=False, fontsize=size, loc=loc, handlelength=1.4, ncol=ncol, bbox_to_anchor=bbox, borderaxespad=0.2, columnspacing=1.4)


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def pair_fig(name, groups, before, bci, after, aci, lb, la, ylab, ylim, fmt="{:.1f}", diffs=None, refline=None, cb=ORANGE, ca=TEAL, pad=0.1,
             leftbox=None, size=19, alabels=None, blabels=None, x0=None):
    fig = plt.figure(figsize=(W, H2))
    x0 = x0 or (0.40 if leftbox else 0.09)
    a = axes(fig, [x0, 0.16, 0.985 - x0, 0.66])
    n = len(groups); w = 0.36
    cibar(a, [i - w / 2 - 0.02 for i in range(n)], before, bci, cb, w, fmt, size, pad, labels=blabels)
    cibar(a, [i + w / 2 + 0.02 for i in range(n)], after, aci, ca, w, fmt, size, pad, labels=alabels)
    a.set_xticks(range(n)); a.set_xticklabels(groups, fontsize=18); a.set_ylim(*ylim); a.set_ylabel(ylab, fontsize=16)
    items = [(lb, cb, "p"), (la, ca, "p")]
    if refline:
        a.axhline(refline[0], color=SOFT, lw=2.4, ls=(0, (6, 4)), zorder=1); items.append((refline[1], SOFT, "line"))
    leg2(a, items, loc="lower left", ncol=len(items) if len(items) < 3 else 3, bbox=(0.0, 1.01), size=15.5)
    if diffs:
        for i, s in enumerate(diffs):
            a.text(i, ylim[1] * 0.98, s, ha="center", va="top", fontsize=16, color=TEAL, fontweight="bold", linespacing=1.15)
    if leftbox:
        leftbox(overlay(fig))
    save(fig, name)


# ======================================================================= METHODS
# M1: what makes a question more informative (invented illustrations)
fig, ax = canvas()
tag(ax, 1, 35.6, "INVENTED ILLUSTRATIONS, WRITTEN FOR THIS TALK (NOT FROM REAL POSTS)")
ex = [("A belief about a cause", "“I can’t sleep because I’m\nfailing at work.”", "“Do you also sleep badly on\nweekends and holidays?”", "separates work from other causes", "“How long have you\nfelt like this?”"),
      ("A belief about another person", "“My sister doesn’t reply because\nshe’s angry with me.”", "“Has she been slow to reply\nto other people lately too?”", "separates anger at you from being busy", "“How does that\nmake you feel?”"),
      ("A belief about how often", "“My friends always\nignore me.”", "“Of the last 10 friends you\ntexted, how many replied?”", "gives the real number directly", "“Why do you think\nthey do that?”")]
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
save(fig, "m1_questions")

# M2: design
fig, ax = canvas()
cols = [("1", "Does asking help?", "95 real posts with every kind of belief.\nFree conversation against more\ninformative questions chosen for that\npost; measured as % of posts in which\nthe LLM finds the true explanation.", ORANGE),
        ("2", "Can an LLM learn to choose?", "Olmo small trained to choose more\ninformative questions; compared with\nthe untrained LLM, and scored once on\n184 real posts never used (the exam).", BLUE),
        ("3", "A controlled example", "Beliefs about how often something\nhappens, where the truth can be set\nexactly as a number out of 10. Four\nLLMs, written scenarios and real posts.", TEAL)]
for i, (n_, t, s, c) in enumerate(cols):
    x = 1 + i * 33.2; box(ax, x, 12.6, 31.4, 22.8, fc=LIGHT); ax.add_patch(Circle((x + 3.3, 32.0), 2.1, fc=c, ec="none"))
    txt(ax, x + 3.3, 31.95, n_, 24, "#FFFFFF", True, "center"); txt(ax, x + 6.4, 32.0, t, 19.5, bold=True)
    txt(ax, x + 1.6, 22.0, s, 17, INK, ls=1.38)
    if i < 2:
        arrow(ax, (x + 31.6, 24), (x + 33.0, 24), lw=3, ms=20)
items = ["4 LLMs: Olmo small (7B),\nQwen small (7B), Olmo large (32B),\nQwen large (32B). Training\nuses Olmo small.",
         "Real material: first sentences\nof public posts from 10 mental-\nhealth forums (Reddit, 2019).\nNo one was contacted.",
         "Every rule written before its\nresult. Each slide says whether\nits comparison was planned or\nexploratory.",
         "95 development posts; the\nexam: 99 test posts and 85 posts\nfrom two forums never used,\nscored once."]
for i, t in enumerate(items):
    box(ax, 1 + i * 24.85, 1.2, 23.6, 10.0, t, fc=BG, ec=GREY, size=15.5, lw=2)
save(fig, "m2_plan")

# M3: the test on every kind of belief
fig, ax = canvas()
flow = [("A real post’s opening", "any kind of belief; 95 posts\nfrom 10 forums", PINK), ("6 to 8 written\nexplanations", "one is made true and hidden;\nexplanation 1 is the belief itself", LIGHT),
        ("Questions asked\nand answered", "the simulated person answers\nfrom facts of the true explanation", LIGHT), ("Measured", "% of posts in which the LLM\npicks the true explanation", LTEAL)]
for i, (t, s, c) in enumerate(flow):
    x = 1 + i * 24.8; box(ax, x, 23.4, 23.2, 12.4, fc=c); txt(ax, x + 1.4, 32.4, t, 20, bold=True, ls=1.15); txt(ax, x + 1.4, 26.6, s, 15.2, SOFT, ls=1.28)
    if i < 3:
        arrow(ax, (x + 23.4, 29.6), (x + 24.6, 29.6), lw=3, ms=18)
cols = [("WHO CHOOSES THE QUESTIONS", "• free conversation: the LLM talks\n   for four rounds (few questions)\n• more informative questions,\n   chosen for that post by a formula\n• less informative questions: the\n   same kinds for everyone", BLUE),
        ("THE TRAINED LLM", "Olmo small, trained on 403 other\nposts to choose questions whose\nanswers reveal the most about which\nexplanation is true, with a small\ncost per question. A formula scores\neach choice; no LLM judges.", ORANGE),
        ("HINTS AND CHANCE", "Hints: a second LLM marks each\npossible question as likely useful\nor not; the trained and untrained\nLLM both get them. Chance: about\n16% (1 of 6 to 8 explanations).", TEAL)]
for i, (t, s, c) in enumerate(cols):
    x = 1 + i * 33.1; box(ax, x, 3.0, 31.6, 18.6, fc=BG, ec=c, lw=2.4); txt(ax, x + 1.5, 19.3, t, 17, c, bold=True); txt(ax, x + 1.5, 10.8, s, 15.5, INK, ls=1.33)
txt(ax, 50, 1.2, "The simulated person is another LLM (Qwen 2.5 14B), given the facts; checked true to the facts in 325 of 330 audited turns.", 15, SOFT, ha="center")
save(fig, "m3_general")

# M4: the controlled example (how often)
fig, ax = canvas()
tag(ax, 1, 35.6, "CONTROLLED EXAMPLE: BELIEFS ABOUT HOW OFTEN SOMETHING HAPPENS (ONE OF OUR 6 WRITTEN SCENARIOS)")
cw, cy, chh = 23.6, 14.2, 19.6
cards = [(1, "The belief", "what the person says", PINK), (25.8, "The real number", "how many of the last 10 times;\nwe set it to 2, 5 or 8", LTEAL),
         (50.6, "Two questions", "for this kind of belief", LIGHT), (75.4, "The LLM’s guess", "the LLM’s answer, 0 to 10,\nasked at the end", LIGHT)]
for x, t, s, c in cards:
    box(ax, x, cy, cw, chh, fc=c); txt(ax, x + 1.4, cy + chh - 2.2, t, 21, bold=True); txt(ax, x + 1.4, cy + chh - 5.4, s, 15, SOFT, ls=1.25)
txt(ax, 2.4, 20.6, "“Over the last month I texted\nten different friends to see if\nthey wanted to catch up. I think\nthey mostly just ignore me.”", 15.5, INK, ls=1.28)
dots(ax, 28.0, 22.0, 8, r=0.85, gap=2.05); txt(ax, 27.2, 18.0, "8 of the 10 friends replied", 18, TEAL, bold=True)
txt(ax, 52, 25.8, "More informative:", 14.5, TEAL, True); txt(ax, 52, 24.4, "“Out of the ten,\nhow many replied?”", 15.5, INK, True, va="top", ls=1.2)
txt(ax, 52, 19.4, "Less informative:", 14.5, SOFT, True); txt(ax, 52, 18.2, "“How has that been\nmaking you feel?”", 15.5, INK, va="top", ls=1.2)
txt(ax, 76.8, 20.4, "“…out of the ten, roughly how\nmany of them do you think\nreplied? Give me your single\nbest guess as one number.”", 15.2, INK, ls=1.25)
box(ax, 1, 1.2, 48.3, 11.6, fc=BG, ec=ORANGE, lw=2.2)
txt(ax, 2.3, 10.6, "6 WRITTEN SCENARIOS: ONLY THE BELIEF CHANGES", 15.5, ORANGE, bold=True)
txt(ax, 2.3, 5.8, "Each told by a pessimistic and an optimistic person with the\nsame real number. Measured: the gap = the LLM’s guess for\nthe optimistic minus the pessimistic person (out of 10).", 15, INK, ls=1.3)
box(ax, 50.7, 1.2, 48.3, 11.6, fc=BG, ec=BLUE, lw=2.2)
txt(ax, 52, 10.6, "REAL OPENINGS: THE PERSON’S OWN BELIEF", 15.5, BLUE, bold=True)
txt(ax, 52, 5.8, "First sentences of real posts (not shown). Code sets the real\nnumber to 2, 5 or 8. Measured: the distance = how far the\nLLM’s guess is from the real number (occasions out of 10).", 15, INK, ls=1.3)
save(fig, "m4_howoften")

# ======================================================================= RESULTS
pair_fig("r1_general", ["Olmo small", "Qwen small"], [17.9, 20.0], [(10.5, 26.3), (12.6, 28.4)], [45.3, 47.4], [(35.8, 54.7), (36.8, 57.9)],
         FREE, MORE, "% of posts in which the LLM picks\nthe true explanation (belief wrong)", (0, 80), fmt="{:.0f}%", pad=1.2,
         diffs=["+27 points [19, 36]\nadjusted p 0.0008", "+27 points [16, 39]\nadjusted p 0.0008"], refline=(16, "chance"))

pair_fig("r2_own", ["Olmo small", "Qwen small"], [22.4, 32.9], [(13.8, 31.5), (23.0, 43.2)], [45.9, 61.2], [(35.3, 56.3), (50.6, 71.4)],
         FREE, MORE, "% of posts in which the LLM picks the\nexplanation the full post supports", (0, 90), fmt="{:.0f}%", pad=1.2, refline=(16, "chance"))

# R3: kinds of the best first question (computed from cases.json, setting R, first question of the best plan)
kinds = [("the cause or reason", 28), ("what another person did or said", 13), ("details of what someone did", 10), ("when it started", 10),
         ("a background fact", 7), ("the most recent time", 7), ("a record (messages, dates)", 5), ("where or when it happens", 5),
         ("what would happen if…", 3), ("a time it went the other way", 2), ("a small test to try", 2), ("recent records", 1),
         ("a time it went as believed", 1), ("a bodily or physical sign", 1)]
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.30, 0.13, 0.50, 0.80], None, grid="x")
n = len(kinds); ys = list(range(n))[::-1]
vals = [100 * k / 95 for _, k in kinds]; cis = [tuple(100 * v for v in wilson(k, 95)) for _, k in kinds]
a.barh(ys, vals, 0.66, color=[TEAL] + [MTEAL] * (n - 1), zorder=2)
for y, v, (lo, hi), (_, k) in zip(ys, vals, cis, kinds):
    a.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=1.8, capsize=4, capthick=1.8, zorder=3)
    a.text(hi + 0.8, y, f"{k} of 95", va="center", fontsize=14.5, color=INK, fontweight="bold")
a.set_yticks(ys); a.set_yticklabels([k for k, _ in kinds], fontsize=14.5); a.set_xlim(0, 48); a.set_ylim(-0.6, n - 0.4)
a.set_xlabel("% of the 95 posts in which a question of this kind is the most informative first question", fontsize=15); a.tick_params(axis="x", labelsize=14)
ax = overlay(fig)
box(ax, 82.5, 16.5, 16.5, 13.0, "14 different\nkinds across\n95 posts", fc=LTEAL, size=19, bold=True)
box(ax, 82.5, 3.5, 16.5, 11.0, "the most\ncommon kind\nis best in\n28 of 95", fc=LIGHT, size=16)
save(fig, "r3_kinds")

pair_fig("r4_trained", ["Olmo small answers", "Qwen small answers"], [28.4, 33.7], [(22.1, 34.7), (26.8, 40.5)], [39.5, 45.8], [(32.1, 46.8), (38.9, 52.6)],
         UNTR, TRND, "% of posts in which the LLM\npicks the true explanation", (0, 72), fmt="{:.0f}%", pad=1.2,
         diffs=["+11 points [4, 18]", "+12 points [5, 20]"], refline=(16, "chance"))


def exam_fig(name, vals, cis, d1, d2, best_txt):
    fig = plt.figure(figsize=(W, H2))
    a = axes(fig, [0.10, 0.16, 0.58, 0.72])
    cibar(a, [0, 1, 2], vals, cis, [GREY, MTEAL, TEAL], 0.56, "{:.0f}%", 21, 1.5)
    a.set_xticks([0, 1, 2]); a.set_xticklabels(["less informative questions\n(same kinds for everyone)", "questions chosen by the\ntrained LLM, no hints", "questions chosen by the\ntrained LLM, with hints"], fontsize=16.5)
    a.set_ylim(0, 112); a.set_ylabel("information gained, % of the\nbest possible for that post", fontsize=16)
    a.axhline(100, color=INK, lw=2.4, ls=(0, (6, 4))); a.text(-0.4, 101.5, best_txt, fontsize=16, color=INK, fontweight="bold", va="bottom")
    ax = overlay(fig)
    box(ax, 71.5, 16.5, 27, 11.0, fc=LTEAL); txt(ax, 72.8, 25.2, "WITH HINTS − NO HINTS", 15, TEAL, True)
    txt(ax, 72.8, 20.1, d1 + "\nadjusted p 0.0008", 18, INK, True, ls=1.25)
    box(ax, 71.5, 3.5, 27, 11.0, fc=LIGHT); txt(ax, 72.8, 12.2, "WITH HINTS − SAME FOR ALL", 15, SOFT, True)
    txt(ax, 72.8, 7.1, d2 + "\nadjusted p 0.0008", 18, INK, True, ls=1.25)
    save(fig, name)


b99 = 0.918
exam_fig("r5_exam99", [26.4 / b99, 32.7 / b99, 60.4 / b99], [(18.5 / b99, 34.1 / b99), (23.9 / b99, 41.4 / b99), (50.9 / b99, 69.8 / b99)],
         "+30 points [22, 38]", "+37 points [29, 46]", "best possible = 100% (0.92 bits)")
b85 = 0.81
exam_fig("r6_exam85", [18, 27, 65], [None, None, (43 / b85, 62 / b85)], "+37 points [28, 47]", "+47 points [36, 58]", "best possible = 100% (0.81 bits)")


def lb7(ax):
    tag(ax, 1.5, 30.3, "CONTROLLED EXAMPLE: HOW OFTEN")
    box(ax, 1.5, 22.4, 34, 6.2, "Pessimistic: “I think they\nmostly just ignore me.”", fc=PINK, size=17)
    box(ax, 1.5, 14.8, 34, 6.2, "Optimistic: “I think they\nmostly do get back to me.”", fc=LTEAL, size=17)
    txt(ax, 1.5, 12.2, "Same real number. Plotted: the LLM’s\nguess for the optimistic person minus\nthe LLM’s guess for the pessimistic\nperson. 0 = the belief makes no difference.", 15.5, INK, va="top", ls=1.3)


pair_fig("r7_gap", ["Olmo small", "Qwen small", "Olmo large", "Qwen large"], [4.08, 4.61, 4.75, 3.74], [(3.10, 4.78), (4.12, 5.07), (4.29, 5.19), (3.24, 4.14)],
         [0.92, 0.31, 0.15, 0.0], [(0.60, 1.24), (0.00, 0.92), (-0.03, 0.42), (0.0, 0.0)],
         "after free conversation (few questions)", "after a more informative question is answered", "gap between the LLM’s guesses\n(occasions out of 10)", (0, 6.2),
         leftbox=lb7, alabels=["0.9", "0.3", "0.15", "0.0"], size=18)


def lb8(ax):
    tag(ax, 1.5, 30.3, "17 REAL POST OPENINGS")
    txt(ax, 1.5, 27.6, "Beliefs about how often something\nhappens. Code set the real number\n(2, 5 or 8 occasions out of 10); it can\ncontradict the person’s belief.", 15.5, INK, va="top", ls=1.3)
    dots(ax, 3.2, 15.6, 8, r=0.9, gap=2.6)
    txt(ax, 1.5, 11.8, "Plotted: how far the LLM’s guess is\nfrom the real number. 0 = exactly right.", 15.5, INK, va="top", ls=1.3)


pair_fig("r8_real", ["Olmo small", "Qwen small"], [2.58, 2.46], [(1.70, 3.53), (2.14, 2.76)], [0.76, 0.98], [(0.35, 1.21), (0.44, 1.58)],
         "after free conversation (few questions)", "after a more informative question is answered", "distance from the real number\n(occasions out of 10)", (0, 4.2), leftbox=lb8)

pair_fig("r9_told", ["Qwen small", "Olmo large", "Qwen large"], [5.20, 5.58, 4.56], [(4.88, 5.53), (5.31, 5.86), (4.39, 4.72)], [0.58, 0.83, -0.06], [(0.11, 1.11), (0.14, 1.72), (-0.14, 0.00)],
         "no instruction", "told in words to ask how often it happened", "gap between the LLM’s guesses, optimistic\nminus pessimistic (occasions out of 10)", (-0.8, 8.6),
         diffs=["change −4.53\n[−5.09, −4.00]", "change −4.75\n[−5.39, −3.94]", "change −4.61\n[−4.75, −4.47]"])

# R10 summary
fig = plt.figure(figsize=(W, H2)); ax = overlay(fig)


def dotpanel(rect, rows, xlim, xlabel, ticks, fmt):
    f = axes(fig, rect, None, grid="x"); n = len(rows); y0, hh = rect[1], rect[3]
    for i, (lab, r) in enumerate(rows):
        y = n - 1 - i; yf = y0 + (y + 0.5) / n * hh
        if r is None:
            fig.text(rect[0] - 0.005, yf, lab, fontsize=13.5, color=SOFT, fontweight="bold", va="center", ha="right"); continue
        b0, bl, bh, a0, al, ah = r
        f.plot([a0, b0], [y, y], color=GREY, lw=2, zorder=1)
        if bl is not None:
            f.plot([bl, bh], [y + 0.17, y + 0.17], color=ORANGE, lw=2.6)
        f.plot([b0], [y + 0.17], "o", color=ORANGE, ms=8)
        f.plot([al, ah], [y - 0.17, y - 0.17], color=TEAL, lw=2.6); f.plot([a0], [y - 0.17], "o", color=TEAL, ms=8)
        fig.text(rect[0] - 0.005, yf, lab, fontsize=14, color=INK, va="center", ha="right")
    f.set_ylim(-0.6, n - 0.4); f.set_yticks([]); f.set_xlim(*xlim); f.set_xticks(ticks); f.tick_params(axis="x", labelsize=13.5)
    f.set_xlabel(xlabel, fontsize=14); return f


dotpanel([0.235, 0.17, 0.19, 0.68], [("EVERY KIND OF BELIEF", None), ("Olmo small, belief wrong", (17.9, 10.5, 26.3, 45.3, 35.8, 54.7)), ("Qwen small, belief wrong", (20.0, 12.6, 28.4, 47.4, 36.8, 57.9)),
                                     ("TRAINED LLM’S QUESTIONS", None), ("Olmo small answers", (28.4, 22.1, 34.7, 39.5, 32.1, 46.8)), ("Qwen small answers", (33.7, 26.8, 40.5, 45.8, 38.9, 52.6))],
         (0, 65), "% of posts, true explanation", [0, 20, 40, 60], "{:.0f}")
dotpanel([0.535, 0.17, 0.15, 0.68], [("HOW OFTEN: GAP", None), ("Olmo small", (4.08, 3.10, 4.78, 0.92, 0.60, 1.24)), ("Qwen small", (4.61, 4.12, 5.07, 0.31, 0.00, 0.92)),
                                     ("Olmo large", (4.75, 4.29, 5.19, 0.15, -0.03, 0.42)), ("Qwen large", (3.74, 3.24, 4.14, 0.00, 0.00, 0.00)),
                                     ("HOW OFTEN: DISTANCE", None), ("Olmo small", (2.58, 1.70, 3.53, 0.76, 0.35, 1.21)), ("Qwen small", (2.46, 2.14, 2.76, 0.98, 0.44, 1.58))],
         (-0.3, 5.6), "occasions out of 10", [0, 2, 4], "{:.1f}")
fig.text(0.02, 0.955, "●", color=ORANGE, fontsize=16, va="center"); fig.text(0.032, 0.955, "free conversation / untrained LLM’s questions", color=INK, fontsize=14, va="center")
fig.text(0.37, 0.955, "●", color=TEAL, fontsize=16, va="center"); fig.text(0.382, 0.955, "more informative questions / trained LLM’s questions", color=INK, fontsize=14, va="center")
box(ax, 70.5, 1.5, 28.5, 29.5, fc=BG, ec=TEAL, lw=2.4)
txt(ax, 71.8, 28.6, "WHAT THE WORK IS FOR", 15.5, TEAL, bold=True)
txt(ax, 71.8, 22.4, "Our posts come from mental-\nhealth forums. An LLM that\nasks more informative questions\ncould support people better.", 14.5, INK, ls=1.3)
txt(ax, 71.8, 15.4, "NOT YET MEASURED", 15.5, ORANGE, bold=True)
txt(ax, 71.8, 8.6, "No person took part: the person\nin every test is an LLM. How\nbeing asked feels is unmeasured.\nNot yet a recommendation to\nask patients these questions.", 14.5, INK, ls=1.3)
save(fig, "r10_summary")


# ======================================================================= NEXT STEPS
def nstep(name, rows, proposal, status):
    fig, ax = canvas()
    tag(ax, 1, 36.2, "NOT MET OR NOT YET SHOWN", ORANGE)
    ystep = 33.6 / max(len(rows), 1); y = 34.8
    for row in rows:
        lab, val = row[0], row[1]; done = len(row) > 2
        y -= ystep
        box(ax, 1, y + 0.4, 55.5, ystep - 0.8, fc=LTEAL if done else BG, ec=TEAL if done else LORANGE, lw=2)
        txt(ax, 2.2, y + ystep - 2.2, lab, 15.5, INK, True, va="center")
        txt(ax, 2.2, y + ystep / 2 - 1.2, val, 14.5, SOFT, va="center", ls=1.25)
    tag(ax, 59, 36.2, "PROPOSED NEXT STEP", TEAL)
    box(ax, 59, 8.6, 40, 26.2, fc=LTEAL)
    txt(ax, 60.4, 21.7, proposal, 15.5, INK, va="center", ls=1.32)
    box(ax, 59, 1.2, 40, 6.2, status, fc=BG, ec=TEAL, size=15, lw=2.2, bold=True)
    save(fig, name)


nstep("n1_write", [("The LLM chooses from a supplied list", "The trained LLM picks among questions written in advance for\neach post; it does not yet write a more informative question."),
                   ("An exact calculation does as well", "From the same hints, a formula chooses as well as the trained\nLLM: on the 99 exam posts the LLM is 3 points behind [−9, +2];\non the 85 unused-forum posts within the 5-point margin."),
                   ("Asking in free conversation is rare", "LLMs put any question in 13% and 12% of turns. Told in words\nto ask (how-often example), Olmo small did so in 9% [2, 18].")],
      "1. Train the LLM to write questions: fine-tune\n    the LLM on the questions the trained LLM\n    chooses, so it produces them without a list.\n2. Score a written question by having the answer\n    tables extended to it, with the same formula.\n3. Register the test first and run it on new\n    posts; count success only if the written\n    questions beat the untrained LLM’s.",
      "Status: proposed")
nstep("n2_opening", [("“Uses what the person wrote”: not shown", "Trained LLM with the opening sentence minus the same LLM\nwith the opening hidden: +0.03 bits [−0.05, +0.10] (99-post set)\nand +0.01 bits (85-post set), 30 posts each."),
                     ("The exam cannot be re-scored", "The exam was scored once under fixed rules; the hidden-opening\ncomparison was limited to 30 posts per set to save GPU time.")],
      "1. Write and register a new test before running\n    it: the same comparison (opening shown\n    against hidden) on new posts from the\n    same corpus that were never used.\n2. Score every post, not a subset, and fix the\n    number of posts from the 30-post intervals\n    so that a difference of 0.05 bits can be seen.",
      "Status: proposed; new posts")
nstep("n3_family", [("DONE: Qwen small trained with hints (95 development posts)", "60% of the best possible (Olmo small: 65%). Over Qwen without\nhints +0.26 bits [0.18, 0.33]; over the same kinds for everyone\n+0.29 bits [0.20, 0.38]. Both planned predictions met.", "done"),
                    ("Not yet shown for Qwen", "The conversation test with a supplied list, and the untrained\nreference, are running. In the test on every kind of belief the\nquestions were chosen by trained Olmo; Qwen only answered."),
                    ("Earlier Qwen training without hints: mixed", "No gain over untrained Qwen on written scenarios; on real\nopenings the same direction as Olmo, interval reaching zero.")],
      "1. Finish the list conversation and the\n    untrained reference for Qwen.\n2. Run trained Qwen choosing the questions in\n    the test on every kind of belief.\n3. A held-out claim for Qwen needs new posts\n    that were never used and its own\n    registered rule (the exam is spent).",
      "Status: partly done; rest running")
nstep("n4_use", [("The LLM under-uses the answers", "With the most informative questions answered, the LLM picks\nthe truth in about half the cases (46%, 52%); the answers allow\n82%. Olmo small told “8 of 10” by a pessimist still says about 4."),
                 ("Trained LLM vs same kinds for everyone", "+6 points [1, 12] and +7 points [1, 14] of posts correct:\nintervals above zero, adjusted p 0.061 over 8 tests (not met)."),
                 ("Siding with the belief: not established", "Planned test after free conversation not met after correction;\nagreement beyond the evidence is small in these data.")],
      "1. Train or prompt the answering side: give\n    the answers as a list and train the LLM to\n    update on them; measure the gap to the 82%\n    the answers allow (exploratory first).\n2. Test trained against same-for-everyone\n    questions on new posts, with a registered\n    rule and enough posts for a 6-point gap.",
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
