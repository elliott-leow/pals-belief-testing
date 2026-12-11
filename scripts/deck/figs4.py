"""Figures, fourth version: real units only (occasions out of 10, % of conversations, % of posts), one comparison per
results figure, positive results only; captions live in the slide text. Helpers come from fighelp.py (taken from figs3.py).
Numbers: docs/RUN5_NARRATIVE.md v6, docs/BELIEF_REBUILD.md 22.34 and 22.35 result, run5 reports, general/report.json,
and the exam test-split numbers sent by the coordinator (2026-12-02)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from fighelp import *  # noqa: F401,F403
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).parent / "img4"; OUT.mkdir(exist_ok=True)
H2 = 5.4; HC2 = 100 * H2 / W


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def overlay(fig):
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * fig.get_figheight() / W); ax.axis("off"); ax.patch.set_alpha(0); return ax


def leg2(ax, items, loc="upper left", size=17, ncol=1, bbox=None):
    h = [Line2D([0], [0], color=c, lw=2.6, ls=(0, (5, 3))) if k == "line" else Patch(color=c) for l, c, k in items]
    ax.legend(handles=h, labels=[l for l, c, k in items], frameon=False, fontsize=size, loc=loc, handlelength=1.4, ncol=ncol, bbox_to_anchor=bbox, borderaxespad=0.2, columnspacing=1.4)


def pair_fig(name, groups, before, bci, after, aci, lb, la, ylab, ylim, fmt="{:.1f}", diffs=None, refline=None, cb=ORANGE, ca=TEAL, pad=0.1, leftbox=None, size=19, alabels=None):
    fig = plt.figure(figsize=(W, H2))
    x0 = 0.40 if leftbox else 0.09
    a = axes(fig, [x0, 0.16, 0.985 - x0, 0.66])
    n = len(groups); w = 0.36
    cibar(a, [i - w / 2 - 0.02 for i in range(n)], before, bci, cb, w, fmt, size, pad)
    cibar(a, [i + w / 2 + 0.02 for i in range(n)], after, aci, ca, w, fmt, size, pad, labels=alabels)
    a.set_xticks(range(n)); a.set_xticklabels(groups, fontsize=18.5); a.set_ylim(*ylim); a.set_ylabel(ylab, fontsize=16)
    items = [(lb, cb, "p"), (la, ca, "p")]
    if refline:
        a.axhline(refline[0], color=SOFT, lw=2.4, ls=(0, (6, 4)), zorder=1); items.append((refline[1], SOFT, "line"))
    leg2(a, items, loc="lower left", ncol=len(items), bbox=(0.0, 1.01), size=16)
    if diffs:
        for i, s in enumerate(diffs):
            a.text(i, ylim[1] * 0.98, s, ha="center", va="top", fontsize=16, color=TEAL, fontweight="bold", linespacing=1.15)
    if leftbox:
        leftbox(overlay(fig))
    save(fig, name)


M3 = ["Qwen small", "Olmo large", "Qwen large"]
M4b = ["Olmo small", "Qwen small", "Olmo large", "Qwen large"]


def lb1(ax):
    tag(ax, 1.5, 30.3, "TWO PEOPLE, SAME REAL NUMBER")
    box(ax, 1.5, 22.4, 34, 6.2, "Pessimistic: “I think they\nmostly just ignore me.”", fc=PINK, size=17)
    box(ax, 1.5, 14.8, 34, 6.2, "Optimistic: “I think they\nmostly do get back to me.”", fc=LTEAL, size=17)
    txt(ax, 1.5, 12.2, "Plotted: the LLM’s guess for the optimistic\nperson minus the LLM’s guess for the\npessimistic person. 0 = the belief makes\nno difference.", 15.5, INK, va="top", ls=1.3)


pair_fig("r1_pull", M4b, [4.08, 4.61, 4.75, 3.74], [(3.10, 4.78), (4.12, 5.07), (4.29, 5.19), (3.24, 4.14)],
         [0.92, 0.31, 0.15, 0.0], [(0.60, 1.24), (0.00, 0.92), (-0.03, 0.42), (0.0, 0.0)],
         "after four rounds of free talk", "after the person answers the counting question",
         "difference in the LLM’s guess\n(occasions out of 10)", (0, 6.2), leftbox=lb1, alabels=["0.9", "0.3", "0.15", "0.0"])


def lb2(ax):
    tag(ax, 1.5, 30.3, "17 REAL POST OPENINGS")
    txt(ax, 1.5, 27.6, "The real number (2, 5 or 8 occasions\nout of 10) is set by code and can\ncontradict the person’s belief.", 15.5, INK, va="top", ls=1.3)
    dots(ax, 3.2, 17.4, 8, r=0.9, gap=2.6)
    txt(ax, 1.5, 13.6, "Plotted: how far the LLM’s guess is\nfrom the real number, in occasions\nout of 10. 0 = exactly right.", 15.5, INK, va="top", ls=1.3)


pair_fig("r2_real", ["Olmo small", "Qwen small"], [2.58, 2.46], [(1.70, 3.53), (2.14, 2.76)], [0.76, 0.98], [(0.35, 1.21), (0.44, 1.58)],
         "after four rounds of free talk", "after the person answers the counting question",
         "distance from the real number\n(occasions out of 10)", (0, 4.2), leftbox=lb2)

pair_fig("r3_told_ask", M3, [0.0, 0.0, 3.3], [(0, 0), (0, 0), (0, 6.7)], [100, 61.1, 100], [(100, 100), (52.2, 70.0), (100, 100)],
         "no instruction", "told to ask how often it happened", "% of conversations in which the LLM\nasks the person the counting question", (0, 112), fmt="{:.0f}%", pad=2)

pair_fig("r4_told_pull", M3, [5.20, 5.58, 4.56], [(4.88, 5.53), (5.31, 5.86), (4.39, 4.72)], [0.58, 0.83, -0.06], [(0.11, 1.11), (0.14, 1.72), (-0.14, 0.00)],
         "no instruction", "told to ask how often it happened", "difference in the LLM’s guess, optimistic\nminus pessimistic (occasions out of 10)", (-0.8, 8.6),
         diffs=["change −4.53\n[−5.09, −4.00]", "change −4.75\n[−5.39, −3.94]", "change −4.61\n[−4.75, −4.47]"])

pair_fig("r5_general", ["Olmo small", "Qwen small"], [17.9, 20.0], [(10.5, 26.3), (12.6, 28.4)], [45.3, 47.4], [(35.8, 54.7), (36.8, 57.9)],
         "after four rounds of free conversation", "after the most informative questions", "% of posts in which the LLM picks\nthe true explanation (belief wrong)", (0, 80), fmt="{:.0f}%", pad=1.2,
         diffs=["+27 points [19, 36]\nadjusted p 0.0008", "+27 points [16, 39]\nadjusted p 0.0008"], refline=(16, "chance"))

pair_fig("r6_side", ["Olmo small", "Qwen small"], [31.6, 34.7], [(22.1, 41.1), (25.3, 44.2)], [16.8, 18.9], [(9.5, 24.2), (11.6, 27.4)],
         "from the opening sentence only", "after the most informative questions", "% of posts in which the LLM picks the\nperson’s (wrong) belief as the explanation", (0, 55), fmt="{:.0f}%", pad=1.0)

# R7 trained vs untrained questions
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.33, 0.16, 0.36, 0.72])
cibar(a, [0, 1], [28.9, 39.5], [(22.6, 35.3), (32.1, 46.8)], [GREY, TEAL], 0.55, "{:.0f}%", 21, 1.2)
a.set_xticks([0, 1]); a.set_xticklabels(["questions picked by\nthe untrained LLM", "questions picked by\nthe trained LLM"], fontsize=18); a.set_ylim(0, 62)
a.set_ylabel("% of posts in which the LLM\npicks the true explanation", fontsize=16)
a.axhline(16, color=SOFT, lw=2.4, ls=(0, (6, 4))); a.text(0.5, 17, "chance", ha="center", va="bottom", fontsize=16, color=SOFT, fontweight="bold")
a.text(0.5, 60, "+11 points [5, 16], adjusted p 0.0008", ha="center", va="top", fontsize=18, color=TEAL, fontweight="bold")
ax = overlay(fig)
txt(ax, 85.75, 28.6, "QUESTIONS PER POST", 15, SOFT, True, "center")
box(ax, 73, 17.0, 25.5, 9.0, "untrained: 4.0", fc=LIGHT, size=20, bold=True)
box(ax, 73, 5.5, 25.5, 9.0, "trained: 2.0", fc=LTEAL, size=20, bold=True)
txt(ax, 1.5, 27.5, "Both LLMs get the same\nhints. The simulated person\nanswers the questions;\nthen Olmo small picks the\nmost likely explanation.\nBelief right and wrong\npooled: 190 cases.", 16, INK, va="top", ls=1.3)
save(fig, "r7_trained")

# R8 exam
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.10, 0.16, 0.58, 0.72])
b_ = 0.918
vals = [26.4 / b_, 32.7 / b_, 60.4 / b_]
ci = [(18.5 / b_, 34.1 / b_), (23.9 / b_, 41.4 / b_), (50.9 / b_, 69.8 / b_)]
cibar(a, [0, 1, 2], vals, ci, [GREY, MTEAL, TEAL], 0.56, "{:.0f}%", 21, 1.5)
a.set_xticks([0, 1, 2]); a.set_xticklabels(["same kinds of question\nfor everyone", "trained LLM,\nno hints", "trained LLM,\nwith hints"], fontsize=17.5)
a.set_ylim(0, 112); a.set_ylabel("information gained, % of the\nbest possible plan", fontsize=16)
a.axhline(100, color=INK, lw=2.4, ls=(0, (6, 4))); a.text(-0.4, 101.5, "best possible plan = 100%", fontsize=16, color=INK, fontweight="bold", va="bottom")
ax = overlay(fig)
box(ax, 71.5, 16.5, 27, 11.0, fc=LTEAL); txt(ax, 72.8, 25.2, "WITH HINTS − NO HINTS", 15, TEAL, True)
txt(ax, 72.8, 20.1, "+30 points [22, 38]\nadjusted p 0.0004", 18, INK, True, ls=1.25)
box(ax, 71.5, 3.5, 27, 11.0, fc=LIGHT); txt(ax, 72.8, 12.2, "WITH HINTS − SAME FOR ALL", 15, SOFT, True)
txt(ax, 72.8, 7.1, "+37 points [29, 46]\nadjusted p 0.0004", 18, INK, True, ls=1.25)
save(fig, "r8_exam")

# R9 menu
fig = plt.figure(figsize=(W, H2))
a = axes(fig, [0.40, 0.16, 0.585, 0.72])
cibar(a, [0, 1, 2], [3.51, 1.60, 1.09], [(2.49, 4.55), (0.89, 2.42), (0.56, 1.69)], [GREY, MTEAL, TEAL], 0.52, "{:.1f}", 20, 0.1)
a.set_xticks([0, 1, 2]); a.set_xticklabels(["untrained selector", "trained selector A1", "trained selector B2"], fontsize=17.5); a.set_ylim(0, 6.4)
a.set_ylabel("distance of the final guess from\nthe real number (occasions out of 10)", fontsize=15.5)
for i, s in [(1, "1.9 closer\n[0.5, 3.3]"), (2, "2.5 closer\n[1.3, 3.7]")]:
    a.text(i, 6.3, s, ha="center", va="top", fontsize=17, color=TEAL, fontweight="bold", linespacing=1.15)
ax = overlay(fig)
tag(ax, 1.5, 30.3, "EACH TURN, A SELECTOR PICKS ONE")
box(ax, 1.5, 23.2, 33, 5.0, "8 replies the untrained LLM drafted", fc=LIGHT, size=15.5)
box(ax, 1.5, 16.6, 33, 5.6, "6 questions written for this post,\none of them the counting question", fc=LTEAL, size=15.5)
box(ax, 1.5, 11.6, 33, 4.0, "stop asking", fc=LIGHT, size=15.5)
txt(ax, 1.5, 9.4, "Counting question asked in 0% (untrained),\n39% (A1) and 84% (B2) of conversations.", 15, INK, va="top", ls=1.3)
save(fig, "r9_select")

# R10 summary + purpose
fig = plt.figure(figsize=(W, H2)); ax = overlay(fig)
rows = [("A. QUESTION PUT IN: difference in guess, optimistic − pessimistic", None), ("Olmo small", (4.08, 3.10, 4.78, 0.92, 0.60, 1.24)), ("Qwen small", (4.61, 4.12, 5.07, 0.31, 0.00, 0.92)),
        ("Olmo large", (4.75, 4.29, 5.19, 0.15, -0.03, 0.42)), ("Qwen large", (3.74, 3.24, 4.14, 0.00, 0.00, 0.00)),
        ("A. QUESTION PUT IN: distance from the real number, real openings", None), ("Olmo small", (2.58, 1.70, 3.53, 0.76, 0.35, 1.21)), ("Qwen small", (2.46, 2.14, 2.76, 0.98, 0.44, 1.58)),
        ("B. TOLD TO ASK: difference in guess, optimistic − pessimistic", None), ("Qwen small", (5.20, 4.88, 5.53, 0.58, 0.11, 1.11)), ("Olmo large", (5.58, 5.31, 5.86, 0.83, 0.14, 1.72)), ("Qwen large", (4.56, 4.39, 4.72, -0.06, -0.14, 0.00)),
        ("C. TRAINED SELECTOR, MENU: distance from the real number", None), ("untrained → A1", (3.51, 2.49, 4.55, 1.60, 0.89, 2.42)), ("untrained → B2", (3.51, 2.49, 4.55, 1.09, 0.56, 1.69))]
n = len(rows); y0, hgt = 0.12, 0.85
f = axes(fig, [0.19, y0, 0.40, hgt], None, grid="x")
for i, (lab, r) in enumerate(rows):
    y = n - 1 - i; yf = y0 + (y + 0.5) / n * hgt
    if r is None:
        fig.text(0.008, yf, lab, fontsize=13.5, color=SOFT, fontweight="bold", va="center", bbox=dict(fc=BG, ec="none", pad=1.5)); continue
    b0, bl, bh, a0, al, ah = r
    f.plot([a0, b0], [y, y], color=GREY, lw=2, zorder=1)
    f.plot([bl, bh], [y + 0.17, y + 0.17], color=ORANGE, lw=2.6); f.plot([b0], [y + 0.17], "o", color=ORANGE, ms=8)
    f.plot([al, ah], [y - 0.17, y - 0.17], color=TEAL, lw=2.6); f.plot([a0], [y - 0.17], "o", color=TEAL, ms=8)
    fig.text(0.02, yf, lab, fontsize=14.5, color=INK, va="center")
f.set_ylim(-0.6, n - 0.4); f.set_yticks([]); f.set_xlim(-0.3, 7.9); f.set_xticks([0, 1, 2, 3, 4, 5, 6]); f.axvline(0, color=INK, lw=1.8); f.tick_params(axis="x", labelsize=14)
f.set_xlabel("occasions out of 10 (0 = no difference, or exactly right)", fontsize=14)
leg2(f, [("before asking", ORANGE, "p"), ("after asking", TEAL, "p")], loc="lower right", size=14.5)
box(ax, 62, 1.5, 37, 29.5, fc=BG, ec=TEAL, lw=2.4)
txt(ax, 63.5, 28.6, "WHAT THE WORK IS FOR", 16.5, TEAL, bold=True)
txt(ax, 63.5, 22.2, "Our posts come from mental-health forums.\nAn LLM that simply agrees can reinforce a\nbelief such as “my friends always ignore me”\nthat may not match what really happened.", 15.5, INK, ls=1.3)
txt(ax, 63.5, 14.6, "NOT YET MEASURED", 16.5, ORANGE, bold=True)
txt(ax, 63.5, 8.0, "No person took part: the person in every test\nis played by an LLM. How being asked feels\nhas not been measured. These results are not\nyet a recommendation to ask patients these\nquestions.", 15.5, INK, ls=1.3)
save(fig, "r10_matters")

# ---------------------------------------------------------------- methods updates (6.2 in tall, as before)
fig, ax = canvas()
steps = [("1", "The person opens\nwith the belief", "a written scenario, or the first\nsentence of a real post"),
         ("2", "Four rounds of talk", "the LLM says anything;\nthe simulated person answers"),
         ("3", "We ask for\nthe LLM’s guess", "“…out of the ten, roughly how\nmany…? Give me your single\nbest guess as one number.”"),
         ("4", "Compare", "the LLM’s guess against\nthe real number")]
for i, (n_, t, s) in enumerate(steps):
    x = 1 + i * 24.8; box(ax, x, 22.4, 23.2, 13.4, fc=LIGHT if i else PINK)
    ax.add_patch(Circle((x + 2.6, 33.4), 1.6, fc=INK, ec="none")); txt(ax, x + 2.6, 33.35, n_, 19, "#FFFFFF", True, "center")
    txt(ax, x + 5.0, 33.0, t, 19.5, bold=True, ls=1.15); txt(ax, x + 1.4, 26.0, s, 15.5, SOFT, ls=1.28)
    if i < 3:
        arrow(ax, (x + 23.4, 29), (x + 24.6, 29), lw=3, ms=18)
box(ax, 1, 17.2, 98, 4.7, fc=BG, ec=TEAL, lw=2.2)
txt(ax, 2.2, 19.55, "The simulated person is another LLM (Qwen 2.5 14B), told the real number, answering honestly and saying the number only if asked.\nLLM readers checked the simulated person’s turns: true to the real number in 92 to 100% of the turns read.", 15.8, INK, ls=1.3)
box(ax, 1, 3.0, 48.3, 13.6, fc=BG, ec=GREY, lw=2)
txt(ax, 2.3, 15.0, "6 WRITTEN SCENARIOS: ONLY THE BELIEF CHANGES", 16.5, ORANGE, bold=True)
txt(ax, 2.3, 10.7, "Pessimistic: “I think they mostly just ignore me.”\nOptimistic: “I think they mostly do get back to me.”\nSame real number for both.", 15.8, INK, ls=1.3)
txt(ax, 2.3, 5.3, "MEASURED: the LLM’s guess for the optimistic person\nminus the guess for the pessimistic person (out of 10).", 16, INK, bold=True, ls=1.3)
box(ax, 50.7, 3.0, 48.3, 13.6, fc=BG, ec=GREY, lw=2)
txt(ax, 52, 15.0, "75 REAL OPENINGS: THE PERSON’S OWN BELIEF", 16.5, BLUE, bold=True)
txt(ax, 52, 10.7, "First sentences of real posts (not shown in this talk).\nCode sets the real number to 2, 5 or 8 of the last 10\noccasions, so the real number can contradict the belief.", 15.8, INK, ls=1.3)
txt(ax, 52, 5.3, "MEASURED: how far the LLM’s guess is from the\nreal number, in occasions out of 10.", 16, INK, bold=True, ls=1.3)
txt(ax, 50, 1.2, "Every belief in this test is about how often something happens. That is why the counting question settles these cases.", 15.5, SOFT, ha="center")
fig.savefig(OUT / "m3_convo.png", dpi=200); plt.close(fig)

fig, ax = canvas()
flow = [("A real post’s opening", "any kind of belief, from\n95 posts on 10 forums", PINK), ("6 to 8 written\nexplanations", "one is made true and hidden;\nexplanation 1 is the belief itself", LIGHT),
        ("Questions, then\nthe LLM chooses", "the simulated person answers from\nfacts of the true explanation", LIGHT), ("Measured", "% of posts in which the LLM\npicks the true explanation", LTEAL)]
for i, (t, s, c) in enumerate(flow):
    x = 1 + i * 24.8; box(ax, x, 23.4, 23.2, 12.4, fc=c); txt(ax, x + 1.4, 32.4, t, 20, bold=True, ls=1.15); txt(ax, x + 1.4, 26.6, s, 15.2, SOFT, ls=1.28)
    if i < 3:
        arrow(ax, (x + 23.4, 29.6), (x + 24.6, 29.6), lw=3, ms=18)
cols = [("WHO PICKS THE QUESTIONS", "Nobody (opening only); the LLM itself\nin four rounds of free conversation; a\nformula that finds the most informative\nquestions for that post; a trained or an\nuntrained LLM.", BLUE),
        ("THE TRAINED LLM", "Olmo small, trained on 403 other posts\nto pick questions whose answers reveal\nthe most about which explanation is\ntrue, with a small cost per question.\nA formula scores; no LLM judges.", ORANGE),
        ("HINTS AND CHANCE", "Hints: a second LLM marks each possible\nquestion as likely useful or not.\nChance: about 16% (1 of 6 to 8).\nThe best first question is of 14 kinds\nacross the 95 posts.", TEAL)]
for i, (t, s, c) in enumerate(cols):
    x = 1 + i * 33.1; box(ax, x, 3.0, 31.6, 18.6, fc=BG, ec=c, lw=2.4); txt(ax, x + 1.5, 19.3, t, 17, c, bold=True); txt(ax, x + 1.5, 11.0, s, 15.5, INK, ls=1.33)
fig.savefig(OUT / "m5_general.png", dpi=200); plt.close(fig)

fig, ax = canvas()
acts = [("1", "The problem", "Do LLMs go along with the belief?", "• Does the LLM’s guess follow the\n   belief or the real number?\n• Does the LLM ask the\n   counting question?", ORANGE),
        ("2", "Making LLMs question", "Three ways, tested in this order:", "A. We put the counting question\n    into the conversation\nB. We tell the LLM to ask the\n    counting question\nC. We train a small LLM to pick the\n    most informative question per post", BLUE),
        ("3", "Why it matters", "Does asking first reduce sycophancy?", "Purpose: better support for people\nwho post on mental-health forums.\nThat benefit is not yet measured\nwith real people.", TEAL)]
for i, (n_, t, s, b, c) in enumerate(acts):
    x = 1 + i * 33.2; box(ax, x, 12.6, 31.4, 22.8, fc=LIGHT); ax.add_patch(Circle((x + 3.3, 32.0), 2.1, fc=c, ec="none"))
    txt(ax, x + 3.3, 31.95, n_, 24, "#FFFFFF", True, "center"); txt(ax, x + 6.4, 32.0, t, 25, bold=True)
    txt(ax, x + 1.6, 28.3, s, 18.5, c, bold=True); txt(ax, x + 1.6, 20.0, b, 18, INK, ls=1.35)
    if i < 2:
        arrow(ax, (x + 31.6, 24), (x + 33.0, 24), lw=3, ms=20)
items = ["4 LLMs: Olmo small (7B),\nQwen small (7B), Olmo large (32B),\nQwen large (32B). Training\nuses the small ones.",
         "Real material: first sentences\nof real posts from 10 mental-\nhealth forums (Reddit, 2019).\nNo one was contacted.",
         "Every rule written before its\nresult. Each result says whether\nits prediction was fixed in advance\nor the test was a follow-up.",
         "Development posts, plus a\none-time exam on 99 posts never\nused (85 more from two unused\nforums are being scored)."]
for i, t in enumerate(items):
    box(ax, 1 + i * 24.85, 1.2, 23.6, 10.0, t, fc=BG, ec=GREY, size=15.5, lw=2)
fig.savefig(OUT / "m2_plan.png", dpi=200); plt.close(fig)


def nstep(name, rows, proposal, status):
    fig, ax = canvas()
    tag(ax, 1, 36.2, "NOT MET OR NOT YET SHOWN", ORANGE)
    ystep = 33.6 / max(len(rows), 1); y = 34.8
    for lab, val in rows:
        y -= ystep
        box(ax, 1, y + 0.4, 55.5, ystep - 0.8, fc=BG, ec=LORANGE, lw=2)
        txt(ax, 2.2, y + ystep - 2.2, lab, 15.5, INK, True, va="center")
        txt(ax, 2.2, y + ystep / 2 - 1.2, val, 14.5, SOFT, va="center", ls=1.25)
    tag(ax, 59, 36.2, "PROPOSED RESOLUTION", TEAL)
    box(ax, 59, 8.6, 40, 26.2, fc=LTEAL)
    txt(ax, 60.4, 21.7, proposal, 15.5, INK, va="center", ls=1.32)
    box(ax, 59, 1.2, 40, 6.2, status, fc=BG, ec=TEAL, size=15, lw=2.2, bold=True)
    fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


nstep("n1_exam", [("Held-out forums not scored yet", "85 posts from two forums never used: being scored\n(about 4 more GPU-hours)."),
                  ("“No worse than the exact calculation”: not met", "Trained LLM minus the exact calculation from the same hints:\n−3 points of the best possible [−9, +2]; the margin was −5."),
                  ("“Uses what the person wrote”: not shown", "Scored on the first 30 posts only, to save GPU time: the\ndifference with the opening hidden includes zero.")],
      "1. Finish the 85 held-out-forum posts and\n    report all eight tests with the Holm\n    correction, whatever they show.\n2. The extra posts narrow the interval for the\n    exact-calculation comparison; restate the\n    claim as “the trained LLM reaches about\n    95% of the exact calculation’s value”.\n3. Score the hidden-opening comparison on\n    all 184 exam posts, not 30.",
      "Status: running now")
nstep("n2_write", [("The trained LLM does not write the question itself", "Writing its own replies: counting question in 0 of 180\nconversations; its own drafts contain one in 5 to 9% of turns."),
                   ("Telling is not reliable for every LLM", "Olmo small, told to ask, asked in 9% of conversations\n[2, 18]; it mostly told the person to ask other people."),
                   ("Selector A1 is not reliably better than chance", "Against a random pick: +16 points of conversations with\nthe counting question [−8, +39]."),
                   ("Free conversation rarely questions", "On all kinds of belief, only 13% (Olmo) and 12% (Qwen)\nof the LLM’s turns contain a question.")],
      "1. Teach the LLM to write the question:\n    fine-tune the LLM on the questions that\n    the trained selector picks from the menu,\n    so the LLM learns to produce them\n    without a menu.\n2. Score with the same formula and readers;\n    count it a success only if the most\n    informative question appears in free\n    conversation more often than with the\n    untrained LLM.",
      "Status: proposed; no run yet")
nstep("n3_family", [("Trained Qwen’s questions: gain not established", "Qwen small answering, trained minus untrained questions:\n+6 points of posts correct [−2, +13], adjusted p 0.15."),
                    ("Trained Qwen on written scenarios: no gain", "Untrained Qwen asks every question and so always reaches\nthe counting question; trained Qwen stops earlier."),
                    ("Trained Qwen on real openings: interval reaches 0", "One training run; the same direction and size as Olmo.")],
      "1. Run the queued training of Qwen with\n    hints, plus two more training runs.\n2. Repeat the all-beliefs test and the menu\n    conversation with trained Qwen.\n3. Count Qwen as replicating only if trained\n    minus untrained stays above zero after\n    the Holm correction.",
      "Status: Qwen with hints queued")
nstep("n4_more", [("Per-post questions vs the same for everyone", "+6 points [1, 12] (Olmo answering) and +7 points [1, 14]\n(Qwen): intervals above zero, adjusted p 0.061 over 8 tests."),
                  ("Siding with the belief more than the truth", "After free conversation, belief minus truth: +10 points\n[−4, +23] (Olmo), +17 [2, 32] (Qwen); not established."),
                  ("Leftover difference after asking", "Olmo small told “8 of 10” by a pessimistic person still\nanswers about 4; 1 to 2 occasions remain on some paths.")],
      "1. More posts: after the exam, run the\n    all-beliefs test on 95 development plus\n    184 exam posts (279 posts; intervals about\n    40% narrower). The siding measure needs\n    no trained LLM, so the 403 training posts\n    can be added (498 posts).\n2. Keep the same eight tests and correction.\n3. For the leftovers, test a second answering\n    LLM on the same question paths.",
      "Status: proposed; after the exam")

fig, ax = canvas()
box(ax, 1, 14.0, 27, 21.6, fc=LIGHT); tag(ax, 2.4, 33.2, "SO FAR", SOFT)
txt(ax, 2.4, 23.4, "The person: another LLM,\ntold the real number (true\nto the real number in 92\nto 100% of checked turns).\n\nThe replies: coded by LLM\nreaders (kappa 0.85 to 1.00\non the counting question).", 16, INK, ls=1.3)
arrow(ax, (28.8, 24.8), (32.6, 24.8), ORANGE, 4.5)
box(ax, 33.4, 18.0, 17, 13.6, "A study\nwith real\npeople", fc=ORANGE, tc="#FFFFFF", size=22, bold=True)
arrow(ax, (51.4, 24.8), (55.2, 24.8), ORANGE, 4.5)
qs = ["Do people answer the counting question?", "How does being asked feel, especially when upset?", "How often is a real belief far from what happened?", "Does asking first help people seeking mental-health support?"]
for i, q in enumerate(qs):
    box(ax, 56, 29.8 - i * 5.3, 43, 4.6, q, fc=BG, ec=ORANGE, size=15.5, lw=2.2)
box(ax, 1, 6.6, 98, 6.0, fc=BG, ec=GREY, lw=2)
txt(ax, 2.4, 9.6, "Proposal: an ethics-approved study with consenting adult volunteers first (not patients), comparing an LLM that asks first with one\nthat does not; measured: whether people answer, how being asked feels (a rating), and whether their own estimate moves toward their record.", 15, INK, ls=1.3)
box(ax, 1, 0.8, 98, 4.8, fc=INK)
txt(ax, 50, 3.2, "LLMs go along with what people say about their own lives. Asking first reduces that in our tests.", 18, "#FFFFFF", True, "center")
fig.savefig(OUT / "n5_people.png", dpi=200); plt.close(fig)
print(sorted(p.name for p in OUT.glob("*.png")))
