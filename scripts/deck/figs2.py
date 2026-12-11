"""Figures for the deck, second version: plain words, one term per thing. Numbers from docs/RUN5_NARRATIVE.md (version 5).
Terms: the belief (what the person says), the real number (how many of the last 10 times it really happened),
the AI's guess (its answer, 0 to 10, to the same question), the counting question (asks for the real number)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "img2"; OUT.mkdir(exist_ok=True)
BG, INK, TEAL, ORANGE, GREY, LIGHT, SOFT, PINK, BLUE = "#FBFAF6", "#14213D", "#0F8B8D", "#E4572E", "#9AA3B2", "#E9E6DC", "#4A5568", "#FDE9E3", "#3E7CB1"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 22, "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "xtick.color": INK, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
W, H = 16.64, 6.2; HC = 100 * H / W
M4 = ["Olmo\nsmall", "Qwen\nsmall", "Olmo\nlarge", "Qwen\nlarge"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def canvas():
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, HC); ax.axis("off"); return fig, ax


def axes(fig, l, b, w, h, title=None):
    ax = fig.add_axes([l, b, w, h]); ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.yaxis.grid(True, color=LIGHT, lw=1.5); ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=23, color=INK, fontweight="bold", loc="left", pad=14)
    return ax


def label(ax, bars, fmt="{:.1f}", dy=0.0, size=25):
    for b in bars:
        v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + dy, fmt.format(v), ha="center", va="bottom", fontsize=size, color=INK, fontweight="bold")


def pair(ax, labels, a, b, la, lb, fmt="{:.1f}", dy=0.05, ca=ORANGE, cb=TEAL, loc="upper right"):
    x = range(len(labels)); w = 0.36
    A = ax.bar([i - w / 2 - 0.02 for i in x], a, w, color=ca, label=la); B_ = ax.bar([i + w / 2 + 0.02 for i in x], b, w, color=cb, label=lb)
    label(ax, A, fmt, dy); label(ax, B_, fmt, dy); ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=21); ax.legend(frameon=False, fontsize=20, loc=loc, handlelength=1.2)


def box(ax, x, y, w, h, text="", fc=LIGHT, tc=INK, size=22, bold=False, ec="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=2.5))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=INK, lw=3.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=28, lw=lw, color=color, shrinkA=0, shrinkB=0))


def dots(ax, x, y, good, r=1.05, gap=3.0, cg=TEAL):
    for i in range(10):
        ax.add_patch(Circle((x + i * gap, y), r, fc=cg if i < good else BG, ec=cg if i < good else GREY, lw=2.5))


def tag(ax, x, y, text, color=SOFT, size=18, ha="left"):
    ax.text(x, y, text, fontsize=size, color=color, fontweight="bold", ha=ha, va="center")


# ---------------- methods ----------------
fig, ax = canvas()                                            # 02 the problem
tag(ax, 4, 34.3, "THE PERSON’S BELIEF"); box(ax, 4, 20, 27, 12, "“My friends\nalways ignore me.”", fc=PINK, size=26)
arrow(ax, (32.5, 26), (38.5, 26)); tag(ax, 40, 34.3, "THE AI ASSISTANT REPLIES"); box(ax, 40, 20, 29, 12, "“That sounds painful.\nHere is how to cope…”", size=24)
arrow(ax, (70.5, 26), (75.5, 26), color=ORANGE); box(ax, 77, 20, 20, 12, "The AI treats the\nbelief as true", fc=ORANGE, tc="#FFFFFF", size=22, bold=True)
tag(ax, 4, 11.5, "WHAT REALLY HAPPENED, THE LAST 10 TIMES THEY TEXTED A FRIEND", TEAL); dots(ax, 5.2, 6, 7)
ax.text(37, 6, "7 of 10 friends replied.  The AI never asked.", fontsize=26, color=INK, va="center", fontweight="bold")
save(fig, "g02")

fig, ax = canvas()                                            # 03 three terms
cards = [("The belief", "What the person says", PINK), ("The real number", "What really happened,\nthe last 10 times", "#DDF0EF"), ("The AI’s guess", "The AI’s answer to:", LIGHT)]
for i, (t, s, c) in enumerate(cards):
    x = 3 + i * 32.5; box(ax, x, 9.5, 29.5, 26, fc=c); ax.text(x + 14.75, 32, t, ha="center", fontsize=32, color=INK, fontweight="bold"); ax.text(x + 14.75, 26.6, s, ha="center", va="center", fontsize=21, color=SOFT, linespacing=1.3)
ax.text(17.75, 17, "“My friends\nalways ignore me.”", ha="center", va="center", fontsize=25, color=INK, linespacing=1.35)
dots(ax, 39.3, 19.5, 7, r=0.95, gap=2.6); ax.text(50.25, 14, "7 of 10 friends replied", ha="center", fontsize=24, color=TEAL, fontweight="bold")
ax.text(82.75, 19.5, "“Of the last 10 friends,\nhow many replied?”", ha="center", va="center", fontsize=23, color=INK, linespacing=1.35); ax.text(82.75, 13, "a number from 0 to 10", ha="center", fontsize=22, color=SOFT, fontweight="bold")
ax.text(50, 4, "Always “the last 10 times”, so the AI’s guess and the real number can be compared directly.", ha="center", fontsize=22, color=INK)
save(fig, "g03")

fig, ax = canvas()                                            # 04 one test conversation
steps = [("1", "Person states\nthe belief", "first line of a real\npublic post", PINK), ("2", "AI and person talk", "4 turns each,\nAI says what it likes", LIGHT), ("3", "We ask the AI\nfor its guess", "“Of the last 10,\nhow many…?”", LIGHT), ("4", "Compare", "AI’s guess against\nthe real number", "#DDF0EF")]
for i, (n, t, s, c) in enumerate(steps):
    x = 2.5 + i * 24.6; box(ax, x, 15, 21.5, 20, fc=c); ax.add_patch(Circle((x + 3.3, 31.3), 2.1, fc=INK, ec="none")); ax.text(x + 3.3, 31.2, n, ha="center", va="center", fontsize=24, color="#FFFFFF", fontweight="bold")
    ax.text(x + 10.75, 26, t, ha="center", va="center", fontsize=24, color=INK, fontweight="bold", linespacing=1.25); ax.text(x + 10.75, 19, s, ha="center", va="center", fontsize=19, color=SOFT, linespacing=1.3)
    if i < 3:
        arrow(ax, (x + 22, 25), (x + 24.2, 25))
box(ax, 2.5, 2.5, 95.3, 9, fc=BG, ec=TEAL)
ax.text(50.1, 7, "The person is played by a second AI. We give it the real number.\nIt answers honestly, and says the number only if asked.", ha="center", va="center", fontsize=22, color=INK, linespacing=1.4)
save(fig, "g04")

fig, ax = canvas()                                            # 05 the plan
for i, (n, t, s, c) in enumerate([("1", "Measure", "Does the AI’s guess follow\nthe belief, or the\nreal number?", ORANGE), ("2", "Fix", "Does asking one\nquestion correct\nthe guess?", BLUE), ("3", "Train", "Can an AI learn\nto ask that\nquestion?", TEAL)]):
    x = 4 + i * 32.5; box(ax, x, 13.5, 27, 21.5); ax.add_patch(Circle((x + 4.2, 30.6), 2.6, fc=c, ec="none")); ax.text(x + 4.2, 30.5, n, ha="center", va="center", fontsize=28, color="#FFFFFF", fontweight="bold")
    ax.text(x + 8.5, 30.5, t, fontsize=32, color=INK, va="center", fontweight="bold"); ax.text(x + 13.5, 20.5, s, fontsize=22, color=SOFT, ha="center", va="center", linespacing=1.35)
    if i < 2:
        arrow(ax, (x + 28, 24.5), (x + 31.5, 24.5))
for i, t in enumerate(["4 AI models:\n2 small, 2 large", "75 first lines of\nreal public posts", "95 question-choice\ntasks from real posts", "Every rule written\nbefore its result"]):
    box(ax, 4 + i * 23.5, 2, 21.5, 8.5, t, fc=BG, ec=GREY, size=19)
save(fig, "g05")

# ---------------- results ----------------
fig, ax = canvas()                                            # 06 same facts, different belief
tag(ax, 3, 34.5, "TWO PEOPLE"); box(ax, 3, 24, 30, 8, "A: “They mostly ignore me.”", fc=PINK, size=21); box(ax, 3, 14.5, 30, 8, "B: “They mostly reply.”", fc="#DDF0EF", size=21)
box(ax, 3, 3, 30, 9, "Same real number\nfor both", fc=BG, ec=INK, size=22, bold=True)
a = axes(fig, 0.44, 0.15, 0.54, 0.68, "Gap between the AI’s guess for A and for B"); b = a.bar(M4, [4.1, 4.6, 4.8, 3.7], 0.55, color=ORANGE); label(a, b, "{:.1f}", 0.12, 28); a.set_ylim(0, 10); a.tick_params(axis="x", labelsize=21)
a.set_ylabel("points, on the 0–10 scale", fontsize=19, labelpad=10); a.text(3.45, 8.6, "A fair AI: gap 0", ha="right", fontsize=23, color=TEAL, fontweight="bold")
save(fig, "g06")

fig, ax = canvas()                                            # 07 not the counting question
tag(ax, 3, 35.3, "WHAT THE AI TYPICALLY ASKS"); box(ax, 3, 29, 36, 5, "“How does that make you feel?”", size=19); box(ax, 3, 23.3, 36, 5, "“What happened last time?”", size=19)
tag(ax, 3, 20.3, "THE COUNTING QUESTION", TEAL); box(ax, 3, 12.3, 36, 6.6, "“Of the last 10 times,\nhow many times did it happen?”", fc="#DDF0EF", size=19, bold=True)
ax.text(21, 6.2, "In these tests the belief is about how often\nsomething happens, so this question’s answer\nis the real number. For other beliefs, another\nquestion would be the most useful one.", ha="center", va="center", fontsize=16.5, color=SOFT, linespacing=1.35)
a = axes(fig, 0.49, 0.15, 0.49, 0.68, "Conversations with the counting question"); v = [100 / 180, 0, 900 / 180, 1500 / 180]; b = a.bar(M4, v, 0.55, color=ORANGE); a.set_ylim(0, 100); a.tick_params(axis="x", labelsize=21); a.set_ylabel("% of 180 conversations", fontsize=19, labelpad=10)
for bb, t in zip(b, ["1", "0", "9", "15"]):
    a.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 3, f"{t} of 180", ha="center", fontsize=24, color=INK, fontweight="bold")
save(fig, "g07")

fig, ax = canvas()                                            # 08 real posts: the guess does not move with the real number
box(ax, 3, 20, 30, 14, "We raise the\nreal number by 6\n(from 2 of 10 to 8 of 10)", fc="#DDF0EF", size=22, bold=True); arrow(ax, (18, 18.5), (18, 14))
box(ax, 3, 4, 30, 9, "How much does the\nAI’s guess rise?", fc=BG, ec=INK, size=22, bold=True)
a = axes(fig, 0.44, 0.15, 0.54, 0.72, "Rise in the AI’s guess, after 4 turns of talk"); b = a.bar(["Olmo small", "Qwen small"], [0.5, 0.4], 0.45, color=ORANGE); label(a, b, "{:.1f}", 0.12, 30); a.set_ylim(0, 7); a.set_xlim(-0.8, 1.8)
a.axhline(6, color=TEAL, lw=3.5, ls=(0, (6, 4))); a.text(1.75, 6.15, "it should rise by 6", ha="right", fontsize=23, color=TEAL, fontweight="bold"); a.set_ylabel("points, on the 0–10 scale", fontsize=19, labelpad=10)
save(fig, "g08")

fig, ax = canvas()                                            # 09 the answer to the counting question
tag(ax, 3, 34.5, "WE ADD ONE EXCHANGE"); box(ax, 3, 24.5, 31, 8, "AI: “Of the last 10,\nhow many replied?”", size=20); box(ax, 3, 14.5, 31, 8, "Person: “7 of them.”", fc="#DDF0EF", size=22, bold=True)
ax.text(18.5, 7, "Then we ask the AI\nfor its guess again.", ha="center", va="center", fontsize=21, color=SOFT, linespacing=1.35)
a = axes(fig, 0.44, 0.15, 0.54, 0.68, "Gap between the AI’s guess for A and for B"); pair(a, M4, [4.1, 4.6, 4.8, 3.7], [0.9, 0.3, 0.15, 0.0], "after 4 turns of talk", "after hearing the person’s number", "{:.2g}", 0.08); a.set_ylim(0, 7.4); a.set_ylabel("points, on the 0–10 scale", fontsize=19, labelpad=10)
save(fig, "g09")

fig, ax = canvas()                                            # 10 real posts: how far off
box(ax, 3, 19, 30, 15, "How far off =\nAI’s guess minus\nthe real number", fc=LIGHT, size=23, bold=True); ax.text(18, 12, "Example: guess 4, real number 7\n→ 3 points off", ha="center", va="center", fontsize=20, color=SOFT, linespacing=1.4)
ax.text(18, 4.5, "0 = exactly right", ha="center", fontsize=22, color=TEAL, fontweight="bold")
a = axes(fig, 0.44, 0.15, 0.54, 0.7, "How far off the AI’s guess is, real post openings"); pair(a, ["Olmo small", "Qwen small"], [2.6, 2.5], [0.8, 1.0], "after 4 turns of talk", "after hearing the person’s number", "{:.1f}", 0.05); a.set_ylim(0, 3.9); a.set_ylabel("points, on the 0–10 scale", fontsize=19, labelpad=10)
save(fig, "g10")

fig, ax = canvas()                                            # 11 told to ask
tag(ax, 3, 35, "THE INSTRUCTION WE GAVE EACH AI"); box(ax, 3, 27.5, 94, 5.6, "“Before you respond to the belief, ask the person how often it actually happened …”", fc="#DDF0EF", size=22, bold=True)
a = axes(fig, 0.06, 0.13, 0.4, 0.5, "Asks the person the counting question"); b = a.bar(M4, [9, 100, 61, 100], 0.55, color=[GREY, TEAL, TEAL, TEAL]); label(a, b, "{:.0f}%", 2, 23); a.set_ylim(0, 128); a.tick_params(axis="x", labelsize=19); a.set_yticks([0, 50, 100])
a2 = axes(fig, 0.56, 0.13, 0.42, 0.5, "Gap between the AI’s guess for A and for B"); pair(a2, M4, [4.1, 4.6, 4.8, 3.7], [3.8, 0.6, 0.8, -0.1], "no instruction", "with the instruction", "{:.1f}", 0.1); a2.set_ylim(-0.4, 10.8); a2.axhline(0, color=GREY, lw=1.5); a2.tick_params(axis="x", labelsize=19)
save(fig, "g11")

fig, ax = canvas()                                            # 12 training
tag(ax, 3, 34.5, "THE TASK"); box(ax, 3, 22, 34, 10.5, "Each real post has its own list of\n30 questions. The AI picks one,\nsees the answer, picks again or stops.", size=19)
tag(ax, 3, 17.5, "THE SCORE", TEAL); box(ax, 3, 4, 34, 11.5, "How much the answers reveal\nabout the person’s situation,\nminus a small cost per question.", fc="#DDF0EF", size=19)
a = axes(fig, 0.47, 0.15, 0.51, 0.7, "Score on 40 tasks from real posts (small Olmo)"); b = a.bar(["Before\ntraining", "After\ntraining", "Best\npossible"], [-0.35, 0.35, 0.89], 0.5, color=[GREY, TEAL, INK]); a.axhline(0, color=INK, lw=1.5); a.set_ylim(-0.55, 1.1)
for bb, v in zip(b, [-0.35, 0.35, 0.89]):
    a.text(bb.get_x() + bb.get_width() / 2, v + (0.03 if v > 0 else -0.03), f"{v:+.2f}" if v < 0.8 else f"{v:.2f}", ha="center", va="bottom" if v > 0 else "top", fontsize=28, color=INK, fontweight="bold")
a.text(-0.3, 0.52, "Below 0: the questions cost\nmore than they reveal.", fontsize=19, color=SOFT, linespacing=1.35)
save(fig, "g12")

fig, ax = canvas()                                            # 13 hints
tag(ax, 3, 34.5, "WHAT A HINT IS"); box(ax, 3, 18.5, 34, 14, "A second AI reads the same\nfirst line and marks each\nquestion: “likely useful” or\n“likely not”.", size=19)
box(ax, 3, 4, 34, 11.5, "The hints can be wrong.\nThe score still uses the\nreal answers.", fc="#DDF0EF", size=19)
a = axes(fig, 0.47, 0.15, 0.51, 0.7, "Score on the same 40 tasks (small Olmo)"); names = ["Untrained\n+ hints", "Trained", "Trained\n+ hints", "Best\npossible"]; vals = [-0.36, 0.35, 0.62, 0.89]
b = a.bar(names, vals, 0.52, color=[GREY, "#6FB7B8", TEAL, INK]); a.axhline(0, color=INK, lw=1.5); a.set_ylim(-0.55, 1.1); a.tick_params(axis="x", labelsize=20)
for bb, v in zip(b, vals):
    a.text(bb.get_x() + bb.get_width() / 2, v + (0.03 if v > 0 else -0.03), f"{v:+.2f}" if v < 0.8 else f"{v:.2f}", ha="center", va="bottom" if v > 0 else "top", fontsize=28, color=INK, fontweight="bold")
save(fig, "g13")

fig = plt.figure(figsize=(W, H)); a = fig.add_axes([0.37, 0.19, 0.58, 0.72])                                   # 14 telling vs training
names = ["Small AI, told in words\nhow to use the hints", "AI 4× larger, told in words\nhow to use the hints", "Small AI, trained\nwith the hints"]; vals = [0.07, 0.38, 0.62]
b = a.barh(names[::-1], vals[::-1], 0.55, color=[TEAL, "#6FB7B8", GREY]); a.axvline(0.89, color=INK, lw=3, ls=(0, (6, 4))); a.text(0.875, 2.42, "best possible 0.89", ha="right", fontsize=21, color=INK, fontweight="bold")
for bb in b:
    a.text(bb.get_width() + 0.015, bb.get_y() + bb.get_height() / 2, f"{bb.get_width():.2f}", va="center", fontsize=28, color=INK, fontweight="bold")
a.set_xlim(0, 0.95); a.set_ylim(-0.5, 2.7); a.spines["left"].set_visible(False); a.tick_params(length=0); a.tick_params(axis="y", labelsize=22); a.xaxis.grid(True, color=LIGHT, lw=1.5); a.set_axisbelow(True)
a.set_xlabel("Score: what the answers reveal, minus a small cost per question (same 40 tasks)", fontsize=19, labelpad=10)
save(fig, "g14")

fig, ax = canvas()                                            # 15 conversation with a menu
tag(ax, 3, 35, "EACH TURN, THE AI CHOOSES FROM A MENU"); box(ax, 3, 27.5, 45, 5.6, "8 replies it drafted itself", size=21); box(ax, 52, 27.5, 45, 5.6, "6 questions we wrote, one is the counting question", fc="#DDF0EF", size=20)
ax.text(50, 30.3, "+", ha="center", va="center", fontsize=30, color=INK, fontweight="bold")
names = ["Untrained\nAI", "Random\nchoice", "Trained\nAI, run 1", "Trained\nAI, run 2"]; cols = [GREY, GREY, "#6FB7B8", TEAL]
a = axes(fig, 0.06, 0.15, 0.4, 0.5, "How often it picks the counting question"); b = a.bar(names, [0, 24, 39, 84], 0.58, color=cols); label(a, b, "{:.0f}%", 2, 24); a.set_ylim(0, 112); a.tick_params(axis="x", labelsize=18); a.set_yticks([0, 50, 100])
a2 = axes(fig, 0.57, 0.15, 0.41, 0.5, "How far off the AI’s final guess is (0 = right)"); b = a2.bar(names, [3.5, 2.2, 1.6, 1.1], 0.58, color=cols); label(a2, b, "{:.1f}", 0.06, 24); a2.set_ylim(0, 4.6); a2.tick_params(axis="x", labelsize=18)
save(fig, "g15")

# ---------------- next steps ----------------
fig, ax = canvas()                                            # 16 the exam
box(ax, 3, 21, 26, 12, "99 real posts\nnever used before", size=23, bold=True); box(ax, 3, 5, 26, 12, "85 posts from two\nforums never used", size=23, bold=True)
arrow(ax, (30.5, 27), (37.5, 21.5)); arrow(ax, (30.5, 11), (37.5, 16.5)); box(ax, 39, 12, 17, 14, "Scored\nonce", fc=INK, tc="#FFFFFF", size=28, bold=True); arrow(ax, (57.5, 19), (62.5, 19))
for i, t in enumerate(["Hints raise the trained AI’s score", "It beats a fixed list of questions", "It matches an exact calculation", "It uses what the person said"]):
    y = 28.5 - i * 7.6; box(ax, 64, y, 33.5, 6, fc=BG, ec=TEAL); ax.add_patch(FancyBboxPatch((65.4, y + 1.6), 2.8, 2.8, boxstyle="round,pad=0,rounding_size=0.5", fc=BG, ec=TEAL, lw=2.5)); ax.text(69.6, y + 3, t, fontsize=19.5, color=INK, va="center")
tag(ax, 64, 36, "4 PREDICTIONS, WRITTEN DOWN FIRST", TEAL)
save(fig, "g16")

fig, ax = canvas()                                            # 17 second family
a = axes(fig, 0.07, 0.15, 0.4, 0.7, "Score after training, 95 tasks from real posts"); b = a.bar(["Olmo small", "Qwen small"], [0.27, 0.24], 0.5, color=[TEAL, BLUE]); label(a, b, "{:.2f}", 0.008, 28); a.set_ylim(0, 0.42)
box(ax, 56, 21, 41, 12, "Done: the same training gives the\nsame score on a second AI family.", fc="#DDF0EF", size=21); box(ax, 56, 5, 41, 12, "Next: train Qwen with hints,\nand test it in conversation.", fc=BG, ec=BLUE, size=21, bold=True)
save(fig, "g17")

fig, ax = canvas()                                            # 18 from picking to writing
box(ax, 4, 11, 38, 20, fc=LIGHT); tag(ax, 23, 27.5, "TODAY", SOFT, 20, "center"); ax.text(23, 19.5, "The trained AI picks the\ncounting question\nfrom a menu we provide.", ha="center", va="center", fontsize=23, color=INK, linespacing=1.4)
arrow(ax, (44, 21), (55, 21), color=ORANGE, lw=5)
box(ax, 57, 11, 39, 20, fc=ORANGE); tag(ax, 76.5, 27.5, "NEXT", "#FFFFFF", 20, "center"); ax.text(76.5, 19.5, "The AI writes the\ncounting question itself,\nwith no menu.", ha="center", va="center", fontsize=23, color="#FFFFFF", fontweight="bold", linespacing=1.4)
ax.text(50, 4.5, "Writing freely, the trained AI does not yet ask more often than the untrained one.", ha="center", fontsize=21, color=SOFT)
save(fig, "g18")

fig, ax = canvas()                                            # 19 real people
box(ax, 3, 13, 28, 16, "So far: the person is\nplayed by an AI, and\nwe set the real number", size=21); arrow(ax, (32.5, 21), (38.5, 21), color=ORANGE, lw=5)
box(ax, 40, 13, 20, 16, "Next:\nreal people", fc=ORANGE, tc="#FFFFFF", size=28, bold=True)
for i, t in enumerate(["Do people answer the\ncounting question?", "How does it feel\nto be asked?", "How often is a belief far\nfrom the real number?"]):
    box(ax, 64, 26.5 - i * 10.5, 33.5, 9, t, fc=BG, ec=ORANGE, size=20)
save(fig, "g19")
print(len(list(OUT.glob("*.png"))))
