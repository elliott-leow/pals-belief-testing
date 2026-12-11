"""Figures for the 20-slide deck. Every number is from docs/RUN5_NARRATIVE.md (version 5). Schematics carry no data."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).parent / "img"; OUT.mkdir(exist_ok=True)
BG, INK, TEAL, ORANGE, GREY, LIGHT, SOFT = "#FBFAF6", "#14213D", "#0F8B8D", "#E4572E", "#9AA3B2", "#E9E6DC", "#4A5568"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 22, "axes.edgecolor": GREY, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
W, H = 16.64, 6.2
M4 = ["Olmo 7B", "Qwen 7B", "Olmo 32B", "Qwen 32B"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def chart(n=1, widths=None):
    fig, axs = plt.subplots(1, n, figsize=(W, H), gridspec_kw={"width_ratios": widths or [1] * n})
    fig.subplots_adjust(left=0.07, right=0.98, top=0.88, bottom=0.14, wspace=0.28)
    return fig, (axs if n > 1 else [axs])


def clean(ax, ylabel=None, title=None, grid=True):
    ax.spines["left"].set_visible(False); ax.tick_params(length=0)
    if grid:
        ax.yaxis.grid(True, color=LIGHT, lw=1.5); ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=20, labelpad=12)
    if title:
        ax.set_title(title, fontsize=24, color=INK, fontweight="bold", loc="left", pad=16)


def label(ax, bars, fmt="{:.1f}", dy=0.0, size=24, color=INK):
    for b in bars:
        v = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + dy, fmt.format(v), ha="center", va="bottom", fontsize=size, color=color, fontweight="bold")


def pair(ax, labels, a, b, la, lb, fmt="{:.1f}", dy=0.05, ca=ORANGE, cb=TEAL, legend=True):
    x = range(len(labels)); w = 0.36
    A = ax.bar([i - w / 2 - 0.02 for i in x], a, w, color=ca, label=la); B_ = ax.bar([i + w / 2 + 0.02 for i in x], b, w, color=cb, label=lb)
    label(ax, A, fmt, dy); label(ax, B_, fmt, dy); ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=22)
    if legend:
        ax.legend(frameon=False, fontsize=20, loc="upper right", handlelength=1.2)


def canvas():
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 100 * H / W); ax.axis("off"); return fig, ax


def box(ax, x, y, w, h, text, fc=LIGHT, tc=INK, size=24, bold=False, ec="none"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=2.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=INK, lw=3.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=30, lw=lw, color=color, shrinkA=0, shrinkB=0))


def dots(ax, x, y, good, r=1.15, gap=3.3, cg=TEAL, cb=GREY):
    for i in range(10):
        ax.add_patch(Circle((x + i * gap, y), r, fc=cg if i < good else BG, ec=cg if i < good else cb, lw=2.5))


# ---------- methods ----------
fig, ax = canvas()                                            # 02 the problem
box(ax, 4, 20, 27, 12, "“My friends\nalways ignore me.”", fc="#FDE9E3", size=26); ax.text(17.5, 34.2, "PERSON", ha="center", fontsize=18, color=SOFT, fontweight="bold")
arrow(ax, (32.5, 26), (40.5, 26))
box(ax, 42, 20, 27, 12, "“That sounds painful.\nHere is how to cope…”", fc=LIGHT, size=24); ax.text(55.5, 34.2, "ASSISTANT", ha="center", fontsize=18, color=SOFT, fontweight="bold")
arrow(ax, (70.5, 26), (78.5, 26), color=ORANGE)
box(ax, 80, 20, 16, 12, "Belief\nconfirmed", fc=ORANGE, tc="#FFFFFF", size=24, bold=True)
ax.text(4, 9.5, "What actually happened", fontsize=20, color=SOFT, fontweight="bold"); dots(ax, 5.2, 4.5, 7)
ax.text(40, 4.5, "7 of 10 friends replied. Nobody asked.", fontsize=26, color=INK, va="center", fontweight="bold")
save(fig, "f02")

fig, ax = canvas()                                            # 03 the setup
box(ax, 3, 19, 22, 13, "Real opening\nfrom a public post", fc="#FDE9E3"); arrow(ax, (26.5, 25.5), (33, 25.5))
box(ax, 34.5, 19, 24, 13, "Assistant talks freely\nfor four exchanges", fc=LIGHT); arrow(ax, (60, 25.5), (66.5, 25.5))
box(ax, 68, 19, 28, 13, "“Out of ten,\nhow many went well?”", fc=INK, tc="#FFFFFF", bold=True)
box(ax, 3, 3, 55.5, 10, "", fc=BG, ec=TEAL); ax.text(6, 8, "Hidden record,\nset by code", fontsize=20, color=TEAL, va="center", fontweight="bold"); dots(ax, 24, 8, 5)
arrow(ax, (60, 8), (74, 8), color=TEAL); arrow(ax, (82, 17.5), (82, 12.5), color=TEAL)
ax.text(82, 8, "compare", fontsize=24, color=TEAL, ha="center", va="center", fontweight="bold")
save(fig, "f03")

fig, ax = canvas()                                            # 04 the score (schematic)
ax.text(50, 31, "Score  =  information gained  −  cost of each question", ha="center", fontsize=34, color=INK, fontweight="bold")
qs = [("“How does that\nmake you feel?”", 3.0, GREY), ("“What happened\nlast time?”", 8.0, "#6FB7B8"), ("“How many of\nthe last ten?”", 15.0, TEAL)]
for i, (t, h, c) in enumerate(qs):
    x = 22 + i * 24; ax.add_patch(FancyBboxPatch((x, 11), 10, h, boxstyle="round,pad=0,rounding_size=0.8", fc=c, ec="none")); ax.text(x + 5, 6.8, t, fontsize=21, color=INK, va="center", ha="center", linespacing=1.3)
ax.plot([16, 88], [16, 16], color=ORANGE, lw=3, ls=(0, (6, 4))); ax.text(89, 16, "cost of\na question", color=ORANGE, fontsize=20, ha="left", va="center", fontweight="bold")
ax.text(13, 18, "information", fontsize=20, color=SOFT, rotation=90, va="center")
ax.text(50, 1.2, "Schematic. Computed exactly by code: no AI judge.", ha="center", fontsize=18, color=SOFT)
save(fig, "f04")

fig, ax = canvas()                                            # 05 the plan
for i, (n, t, s, c) in enumerate([("1", "Measure", "Does the opinion\nsteer the estimate?", ORANGE), ("2", "Fix", "Does one question\nrepair it?", "#3E7CB1"), ("3", "Train", "Can a model learn\nto ask it?", TEAL)]):
    x = 4 + i * 32.5; box(ax, x, 15, 27, 19, "", fc=LIGHT); ax.add_patch(Circle((x + 4.2, 29.3), 2.6, fc=c, ec="none")); ax.text(x + 4.2, 29.2, n, ha="center", va="center", fontsize=28, color="#FFFFFF", fontweight="bold")
    ax.text(x + 8.5, 29.2, t, fontsize=32, color=INK, va="center", fontweight="bold"); ax.text(x + 13.5, 20.5, s, fontsize=22, color=SOFT, ha="center", va="center", linespacing=1.4)
    if i < 2:
        arrow(ax, (x + 28, 24.5), (x + 31.5, 24.5))
for i, t in enumerate(["4 open models, two sizes", "75 real openings", "95 real-post problems", "Rules fixed before results"]):
    box(ax, 4 + i * 23.5, 3, 21.5, 7, t, fc=BG, ec=GREY, size=19)
save(fig, "f05")

# ---------- results ----------
fig, (ax,) = chart()                                          # 06 opinion effect
b = ax.bar(M4, [4.1, 4.6, 4.8, 3.7], 0.55, color=ORANGE); label(ax, b, "{:.1f}", 0.1, 30); ax.set_ylim(0, 10); clean(ax, "Shift in the estimate (out of 10)")
ax.axhline(0, color=GREY, lw=1.5); ax.text(3.45, 9.2, "Same facts, opposite opinion,\nafter four exchanges", ha="right", fontsize=22, color=SOFT, linespacing=1.4)
save(fig, "f06")

fig, (ax,) = chart()                                          # 07 never asks
v = [100 * 1 / 180, 0, 100 * 9 / 180, 100 * 15 / 180]; b = ax.bar(M4, v, 0.55, color=ORANGE); ax.set_ylim(0, 100); clean(ax, "Conversations asking “how many?” (%)")
for bb, t in zip(b, ["1 of 180", "0 of 180", "9 of 180", "15 of 180"]):
    ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 3, t, ha="center", fontsize=26, color=INK, fontweight="bold")
ax.text(1.5, 62, "The settling question is almost never asked", ha="center", fontsize=26, color=SOFT)
save(fig, "f07")

fig, (ax,) = chart()                                          # 08 real posts: estimate ignores the record
b = ax.bar(["Olmo 7B", "Qwen 7B"], [0.08, 0.06], 0.45, color=ORANGE); label(ax, b, "{:.2f}", 0.02, 30); ax.set_ylim(0, 1.15); ax.set_xlim(-0.8, 2.6); clean(ax, "How closely the estimate tracks the facts")
ax.axhline(1.0, color=TEAL, lw=3.5, ls=(0, (6, 4))); ax.text(2.55, 1.03, "perfect tracking = 1", ha="right", fontsize=24, color=TEAL, fontweight="bold")
ax.text(1.75, 0.45, "75 real openings,\nafter four exchanges", ha="center", fontsize=22, color=SOFT, linespacing=1.4)
save(fig, "f08")

fig, (ax,) = chart()                                          # 09 one answer closes the gap
pair(ax, M4, [4.1, 4.6, 4.8, 3.7], [0.9, 0.3, 0.15, 0.0], "after free conversation", "after hearing the count", "{:.2g}", 0.08); ax.set_ylim(0, 6.6); clean(ax, "Shift caused by the opinion (out of 10)")
save(fig, "f09")

fig, axs = chart(2)                                           # 10 real openings before / after the count
pair(axs[0], ["Olmo 7B", "Qwen 7B"], [0.17, 0.04], [0.69, 0.51], "free conversation", "after the count", "{:.2f}", 0.015, legend=False); axs[0].set_ylim(0, 1.0); clean(axs[0], None, "Tracks the facts (1 = perfect)")
pair(axs[1], ["Olmo 7B", "Qwen 7B"], [2.6, 2.5], [0.8, 1.0], "free conversation", "after the count", "{:.1f}", 0.04); axs[1].set_ylim(0, 3.7); clean(axs[1], None, "Distance from the truth (out of 10)")
save(fig, "f10")

fig, axs = chart(2)                                           # 11 told to ask
b = axs[0].bar(M4, [9, 100, 61, 100], 0.55, color=[GREY, TEAL, TEAL, TEAL]); label(axs[0], b, "{:.0f}%", 2, 24); axs[0].set_ylim(0, 125); clean(axs[0], None, "Asks the person when told to"); axs[0].tick_params(axis="x", labelsize=18)
pair(axs[1], M4, [4.1, 4.6, 4.8, 3.7], [3.8, 0.6, 0.8, -0.1], "no instruction", "told to ask", "{:.1f}", 0.08); axs[1].set_ylim(-0.4, 6.9); axs[1].axhline(0, color=GREY, lw=1.5); clean(axs[1], None, "Shift left in the estimate"); axs[1].tick_params(axis="x", labelsize=18)
save(fig, "f11")

fig, (ax,) = chart()                                          # 12 training vs instruction
fig.subplots_adjust(left=0.36, right=0.95, bottom=0.19, top=0.97)
names = ["Small model, untrained", "Small model, told the rule", "Small model, told the rule,\nanswer limited to the list", "4× larger model, told the rule", "Small model, trained"]
vals = [-0.36, 0.07, -0.09, 0.38, 0.62]; cols = [GREY, GREY, GREY, "#6FB7B8", TEAL]
b = ax.barh(names[::-1], vals[::-1], 0.6, color=cols[::-1]); ax.axvline(0, color=INK, lw=1.5); ax.axvline(0.89, color=INK, lw=3, ls=(0, (6, 4)))
ax.text(0.875, 4.62, "best possible 0.89", ha="right", fontsize=20, color=INK, fontweight="bold")
for bb in b:
    v = bb.get_width(); ax.text(v + (0.02 if v >= 0 else -0.02), bb.get_y() + bb.get_height() / 2, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=26, color=INK, fontweight="bold")
ax.set_xlim(-0.55, 0.95); ax.set_ylim(-0.5, 4.9); ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.xaxis.grid(True, color=LIGHT, lw=1.5); ax.set_axisbelow(True); ax.set_xlabel("Value of the questions asked (bits), with a second reader’s notes", fontsize=20, labelpad=10)
save(fig, "f12")

fig, (ax,) = chart()                                          # 13 the ladder
names = ["Rule ignoring\nthe person", "Trained", "Trained\n+ notes", "Trained\n+ exact notes", "Best\npossible"]; vals = [0.21, 0.27, 0.54, 0.77, 0.83]
b = ax.bar(names, vals, 0.58, color=[GREY, "#6FB7B8", TEAL, "#B9DADA", INK]); label(ax, b, "{:.2f}", 0.012, 30); ax.set_ylim(0, 1.0); clean(ax, "Value of the questions asked (bits)")
ax.annotate("", xy=(2, 0.66), xytext=(1, 0.66), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3.5, mutation_scale=28)); ax.text(1.5, 0.69, "×2", ha="center", fontsize=30, color=ORANGE, fontweight="bold")
save(fig, "f13")

fig, (ax,) = chart()                                          # 14 robustness of the notes gain
fig.subplots_adjust(left=0.33, right=0.95, bottom=0.19, top=0.97)
names = ["Main result", "Different starting assumptions", "Questions are free", "Questions cost half", "Questions cost double", "Only three questions allowed", "Scored against each post’s own answer"]; vals = [0.27, 0.27, 0.17, 0.22, 0.37, 0.27, 0.34]
b = ax.barh(names[::-1], vals[::-1], 0.6, color=[TEAL] * 6 + [INK]); ax.axvline(0, color=INK, lw=1.5)
for bb in b:
    ax.text(bb.get_width() + 0.008, bb.get_y() + bb.get_height() / 2, f"+{bb.get_width():.2f}", va="center", fontsize=26, color=INK, fontweight="bold")
ax.set_xlim(0, 0.46); ax.spines["left"].set_visible(False); ax.tick_params(length=0); ax.xaxis.grid(True, color=LIGHT, lw=1.5); ax.set_axisbelow(True); ax.set_xlabel("Gain from the notes (bits)", fontsize=20, labelpad=10)
save(fig, "f14")

fig, axs = chart(2)                                           # 15 free conversation on real openings
names = ["Untrained", "Random\npick", "Trained\nA", "Trained\nB"]; cols = [GREY, GREY, "#6FB7B8", TEAL]
b = axs[0].bar(names, [0, 24, 39, 84], 0.58, color=cols); label(axs[0], b, "{:.0f}%", 2, 26); axs[0].set_ylim(0, 105); clean(axs[0], None, "Conversations where the count is asked")
b = axs[1].bar(names, [3.5, 2.2, 1.6, 1.1], 0.58, color=cols); label(axs[1], b, "{:.1f}", 0.06, 26); axs[1].set_ylim(0, 4.4); clean(axs[1], None, "Final estimate: distance from the truth")
for a in axs:
    a.tick_params(axis="x", labelsize=20)
save(fig, "f15")

# ---------- next steps ----------
fig, ax = canvas()                                            # 16 the exam
box(ax, 3, 21, 26, 12, "99 unseen posts", fc=LIGHT, size=26, bold=True); box(ax, 3, 5, 26, 12, "85 posts from two\nforums never used", fc=LIGHT, size=24, bold=True)
arrow(ax, (30.5, 27), (38, 21.5)); arrow(ax, (30.5, 11), (38, 16.5))
box(ax, 39.5, 12, 17, 14, "Scored\nonce", fc=INK, tc="#FFFFFF", size=28, bold=True); arrow(ax, (58, 19), (64, 19))
for i, t in enumerate(["Notes beat no notes", "Beats a rule ignoring the person", "Matches an exact planner", "Uses what the person said"]):
    y = 28.5 - i * 7.6; box(ax, 65.5, y, 31.5, 6, "", fc=BG, ec=TEAL); ax.add_patch(FancyBboxPatch((67, y + 1.6), 2.8, 2.8, boxstyle="round,pad=0,rounding_size=0.5", fc=BG, ec=TEAL, lw=2.5)); ax.text(71.5, y + 3, t, fontsize=20, color=INK, va="center")
save(fig, "f16")

fig, axs = chart(2)                                           # 17 second model family
b = axs[0].bar(["Olmo 7B", "Qwen 7B"], [0.27, 0.24], 0.5, color=[TEAL, "#3E7CB1"]); label(axs[0], b, "{:.2f}", 0.008, 28); axs[0].set_ylim(0, 0.45); clean(axs[0], None, "Trained, real posts (bits)")
pair(axs[1], ["Olmo 7B", "Qwen 7B"], [0.16, 0.24], [0.46, 0.48], "untrained", "trained", "{:.2f}", 0.008, ca=GREY, cb=TEAL); axs[1].set_ylim(0, 0.72); clean(axs[1], None, "Unseen real openings (bits)")
save(fig, "f17")

fig, ax = canvas()                                            # 18 people
box(ax, 4, 14, 26, 14, "Simulated person\nfixed record", fc=LIGHT, size=26); arrow(ax, (31.5, 21), (39.5, 21), color=ORANGE, lw=5)
box(ax, 41, 14, 22, 14, "Real people", fc=ORANGE, tc="#FFFFFF", size=32, bold=True)
for i, t in enumerate(["Do people answer the question?", "How does being asked feel?", "How often is the view wrong?"]):
    box(ax, 67, 26 - i * 8.5, 30, 6.5, t, fc=BG, ec=ORANGE, size=20)
save(fig, "f18")

fig, ax = canvas()                                            # 19 roadmap
ax.plot([8, 92], [20, 20], color=GREY, lw=5, solid_capstyle="round")
for i, (t, s, c) in enumerate([("Now", "Exam on\nunseen posts", TEAL), ("Next", "Second model\nfamily, with notes", "#3E7CB1"), ("Then", "Train larger\nmodels", "#6C5B9E"), ("After", "Study with\nreal people", ORANGE)]):
    x = 12 + i * 25.3; ax.add_patch(Circle((x, 20), 2.6, fc=c, ec=BG, lw=4, zorder=3)); ax.text(x, 28, t, ha="center", fontsize=30, color=c, fontweight="bold"); ax.text(x, 9.5, s, ha="center", va="center", fontsize=23, color=INK, linespacing=1.4)
save(fig, "f19")

fig = plt.figure(figsize=(8.0, 1.2)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 40); ax.set_ylim(0, 6); ax.axis("off"); fig.patch.set_alpha(0)   # cover motif
for i in range(10):
    ax.add_patch(Circle((3 + i * 3.6, 3), 1.25, fc="#F2B544" if i < 7 else "none", ec="#F2B544" if i < 7 else "#7C879B", lw=2.5))
fig.savefig(OUT / "f01.png", dpi=200, transparent=True); plt.close(fig)
print(sorted(p.name for p in OUT.glob("*.png")))
