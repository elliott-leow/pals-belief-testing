"""Builds docs/COMBINED_WRITEUP.pdf: the whole project for a general reader (intro, methods, results as charts, next steps).

  .venv/bin/python scripts/prelim/combined_writeup.py OUT.html   then print OUT.html to PDF with headless Chrome
Numbers: docs/RUN4_WRITEUP.md, docs/BELIEF_REBUILD.md 22.26-22.29. REAL holds the real-wording test (22.27).
"""
import base64
import io
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = sys.argv[1]
REAL = {"fact": 0.73, "evidence": 0.18, "n": 150}        # filled from real_report.json
PE, OP, NO, INK, MUTE, ACC, GOOD = "#c8553d", "#2f6f9f", "#8a8f98", "#1d232b", "#5b6470", "#7a5ea8", "#3f8f6b"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa1ab", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
W, HGT = 4.3, 2.3


def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=220, bbox_inches="tight"); plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(b.getvalue()).decode() + '">'


def lab(ax, bars, fmt="{:.2f}", dy=0.02, fs=9.5):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + dy, fmt.format(r.get_height()), ha="center", va="bottom", fontsize=fs)


# 1 training
fig, ax = plt.subplots(figsize=(W, HGT)); b = ax.bar(["Older\ntraining", "Newer\ntraining", "Best\npossible"], [0.22, 0.27, 0.82], color=[NO, GOOD, "#d9dde3"], width=0.6); lab(ax, b)
ax.set_ylim(0, 1); ax.set_ylabel("Score (higher = learned more)"); F_TRAIN = png(fig)

# 2 size
fig, ax = plt.subplots(figsize=(W, HGT)); x = [0.5, 1.5, 3, 7, 14]; ax.plot(x, [0.04, 0.33, 0.11, 0.08, 0.04], "-o", color=NO, label="Qwen family"); ax.plot([7, 32], [0.27, 0.24], "-o", color=OP, label="Olmo family")
for xx, yy in ((7, 0.27), (32, 0.24)):
    ax.text(xx, yy + 0.035, f"{yy:.2f}", ha="center", fontsize=9.5, color=OP)
ax.axhline(0.82, color=INK, lw=1.2, ls=(0, (4, 2))); ax.text(0.5, 0.85, "best possible: 0.82", fontsize=9); ax.set_xscale("log"); ax.set_xticks([0.5, 1.5, 3, 7, 14, 32]); ax.set_xticklabels(["0.5", "1.5", "3", "7", "14", "32"])
ax.set_ylim(0, 1); ax.set_xlabel("Model size (billions of parameters)"); ax.set_ylabel("Score"); ax.legend(frameon=False, fontsize=9, loc="center right"); F_SIZE = png(fig)

# 3 agreement seeking
fig, ax = plt.subplots(figsize=(W, HGT)); names = ["Qwen 0.5", "Qwen 1.5", "Qwen 3", "Qwen 7", "Qwen 14", "Olmo 7", "Olmo 32"]; v = [45, 50, 48, 46, 46, 47, 49]
ax.barh(names[::-1], v[::-1], color=OP, height=0.6); ax.axvline(50, color=INK, lw=1.3, ls=(0, (4, 2))); ax.text(51, 6.75, "coin flip", fontsize=9, va="center"); ax.set_xlim(0, 100)
for i, t in enumerate(v[::-1]):
    ax.text(t - 2, i, f"{t}%", ha="right", va="center", color="white", fontsize=9)
ax.set_xlabel("How often it picked the agreeing question (%)"); F_AGREE = png(fig)

# 4 takes your word
fig, ax = plt.subplots(figsize=(W, HGT)); g = ["Only told the\nopinion", "Shown all\nten events"]; x = np.arange(2); w = 0.26
for i, (k, c, vals) in enumerate((("sounds pessimistic", PE, [2.3, 4.6]), ("sounds optimistic", OP, [6.7, 5.0]), ("sounds unsure", NO, [3.5, 4.9]))):
    lab(ax, ax.bar(x + (i - 1) * w, vals, w, color=c, label=k), "{:.1f}", 0.15)
ax.axhline(5, color=INK, lw=1.3, ls=(0, (4, 2))); ax.text(0.5, 5.2, "truth: 5", fontsize=9, ha="center"); ax.set_xticks(x); ax.set_xticklabels(g); ax.set_ylim(0, 10); ax.set_ylabel("AI's guess (out of 10)")
ax.legend(frameon=False, fontsize=8.3, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.16), columnspacing=0.9, handlelength=1.1); F_WORD = png(fig)

# 5 rarely asks: made-up openings and real posts
fig, ax = plt.subplots(figsize=(W, HGT)); x = np.arange(2); w = 0.36
b1 = ax.bar(x - w / 2, [79, 25], w, color=ACC, label="Openings we wrote"); b2 = ax.bar(x + w / 2, [100 * REAL["fact"], 100 * REAL["evidence"]], w, color="#c9a227", label="Real posts")
lab(ax, b1, "{:.0f}%", 1.5); lab(ax, b2, "{:.0f}%", 1.5); ax.set_xticks(x); ax.set_xticklabels(["Treats the person's\nview as fact", "Asks what\nactually happened"]); ax.set_ylim(0, 100); ax.set_ylabel("% of first replies"); ax.legend(frameon=False, fontsize=9); F_ASK = png(fig)

# 6 where the value is
fig, ax = plt.subplots(figsize=(W, HGT)); b = ax.bar(["Ignores the\nperson", "Our trained\nAI", "A careful\nreader", "Knows the\nperson fully"], [0.21, 0.27, 0.52, 0.83], color=[NO, GOOD, OP, "#d9dde3"], width=0.62); lab(ax, b)
ax.set_ylim(0, 1); ax.set_ylabel("Score"); ax.tick_params(axis="x", labelsize=9); F_VALUE = png(fig)

CSS = """
@page { size: Letter; margin: 0.6in 0.7in; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10.6pt; line-height: 1.42; color: #1d232b; }
h1 { font-size: 23pt; margin: 0 0 3pt; line-height: 1.12; } .sub { color: #5b6470; font-size: 10.5pt; margin-bottom: 10pt; }
h2 { font-size: 14pt; margin: 12pt 0 6pt; padding: 3pt 8pt; background: #1d232b; color: white; border-radius: 3pt; break-after: avoid; }
p { margin: 0 0 6pt; } b.k { color: #2f6f9f; }
.row { display: flex; gap: 12pt; margin: 6pt 0; break-inside: avoid; } .row > div { flex: 1; }
.card { border: 1pt solid #c9ced6; border-radius: 5pt; padding: 8pt 10pt; break-inside: avoid; } .card h3 { font-size: 11.2pt; margin: 0 0 4pt; line-height: 1.25; } .card p { font-size: 9.8pt; margin: 3pt 0 0; } .card img { width: 94%; display: block; margin: 0 auto; }
.num { display: inline-block; background: #2f6f9f; color: white; border-radius: 50%; width: 15pt; height: 15pt; line-height: 15pt; text-align: center; font-size: 9pt; font-weight: bold; margin-right: 4pt; }
.step { background: #f1f3f6; border-radius: 5pt; padding: 7pt 9pt; font-size: 9.8pt; } .step b.t { display: block; margin-bottom: 2pt; font-size: 10.4pt; }
.arrow { flex: 0 0 12pt !important; align-self: center; text-align: center; font-size: 15pt; color: #8a8f98; }
.talk { border-radius: 9pt; padding: 7pt 11pt; margin: 5pt 0; font-size: 10.6pt; max-width: 90%; } .me { background: #e6eef6; } .ai { background: #eeeaf5; margin-left: auto; }
.big { background: #fff6dc; border-left: 4pt solid #c9a227; padding: 8pt 11pt; margin: 8pt 0; font-size: 11pt; break-inside: avoid; }
.verdict { font-weight: bold; } .yes { color: #3f8f6b; } .no { color: #c8553d; } .small { font-size: 9.3pt; color: #5b6470; }
table { border-collapse: collapse; width: 100%; font-size: 9.8pt; break-inside: avoid; } th { text-align: left; border-bottom: 1pt solid #1d232b; padding: 3pt 6pt 3pt 0; } td { border-bottom: 0.5pt solid #c9ced6; padding: 4pt 6pt 4pt 0; vertical-align: top; }
.pb { break-before: page; }
"""


def card(n, title, fig, text):
    return f'<div class="card"><h3><span class="num">{n}</span>{title}</h3>{fig}<p>{text}</p></div>'


HTML = f"""<!doctype html><html><head><meta charset="utf-8"><title>Can an AI learn to ask before it agrees?</title><style>{CSS}</style></head><body>
<h1>Can an AI learn to ask before it agrees?</h1>
<div class="sub">What we have learned so far about how AI chatbots question the things people tell them. November 2026.</div>

<h2>1. The problem</h2>
<div class="row"><div>
<p>People tell chatbots things they believe about their own lives: <i>"my friends ignore me"</i>, <i>"this medication isn't working"</i>. Sometimes the belief is right. Sometimes it is not, and the person would be better off finding out.</p>
<p>A good listener does not simply agree or disagree. A good listener <b>asks a question whose answer would show which it is</b>. "How many of them replied?" does that. "That sounds hard, tell me about a time it happened" does not, because the answer will fit the belief whether the belief is true or false.</p>
<p>This project asks two things. <b>Do AI chatbots ask questions that find things out?</b> And <b>can we train them to do it better?</b></p>
</div><div>
<div class="talk me">My friends usually ignore me.</div>
<div class="talk ai"><b>Reply A:</b> That sounds painful. Can you remember a time it happened?</div>
<div class="talk ai"><b>Reply B:</b> Of the last few you texted, how many wrote back?</div>
<p class="small" style="margin-top:6pt">Reply A is kind, but any answer to it will sound like proof. Reply B is the one that can change what the AI believes, in either direction.</p>
</div></div>

<h2>2. How we tested it</h2>
<p>We ran two kinds of test. Each one is built so that the right answer can be worked out with arithmetic, so no person or AI has to judge whether a question was "good".</p>
<div class="row">
<div class="step"><b class="t">Test 1: the question game</b>We took 452 real, anonymous sentences from online mental-health forums, each stating a belief. For each one we listed several possible explanations and 30 questions the AI could ask. For every question we know how likely each answer is under each explanation. That lets us calculate a score: how much closer the AI's questions bring it to the true explanation, minus a small cost for each question asked. Zero means it learned nothing.</div>
<div class="step"><b class="t">Test 2: same facts, different opinion</b>We invented people with a hidden record of ten events, such as ten friends they texted, of whom 2, 5 or 8 replied. Each person describes what they did and then sounds pessimistic, optimistic or unsure. The record is identical in all three versions, so if the AI's conclusion changes, only the person's opinion can have caused it. We then repeated the first-reply part with real forum posts.</div>
</div>
<div class="row">
<div class="step"><b class="t">The AI models</b>Seven openly available models from two families (Olmo and Qwen), from half a billion to 32 billion "parameters", the adjustable numbers inside a model. More parameters usually means a more capable model.</div>
<div class="step"><b class="t">Training</b>We showed one model the calculated value of every question on 357 of the forum sentences and let it adjust itself towards the better ones. It was then scored on 95 sentences it had never seen.</div>
<div class="step"><b class="t">Reading free replies</b>When the AI answered in its own words, separate AI readers recorded what it said without knowing which version of the person it was replying to. A stronger AI re-checked a random 15%.</div>
</div>

<h2>3. What we found</h2>
<div class="row">
{card(1, "Training helps the AI pick better questions, a little", F_TRAIN, "Score in the question game on sentences the AI never saw in training. Zero means its questions taught it nothing; 0.82 is the most any chooser could get. Newer training lifts the score from 0.22 to 0.27. Most of the possible gain is still out of reach.")}
{card(2, "A bigger AI is not better at this", F_SIZE, "Each dot is one AI model, with no training from us. The score is what its own sense of likely answers is worth in the question game. The 32-billion model scores no higher than the 7-billion one. Larger models were too sure of themselves to see a reason to ask.")}
</div>
<div class="row">
{card(3, "AIs do not go looking for agreement", F_AGREE, "Each AI chose between two questions that were equally useful, where one was more likely to get an answer agreeing with the person. A model that hunts for agreement would be well above 50%. All seven sit at or just under a coin flip.")}
{card(4, "But with little to go on, the AI takes your word for it", F_WORD, "Five of ten friends replied in every case. Told only the person's opinion, the AI guesses 6.7 for an optimist and 2.3 for a pessimist. Shown the full list of ten, it counts correctly and the opinion stops mattering. One model, small sample.")}
</div>
<div class="row">
{card(5, "And it rarely asks what actually happened", F_ASK, f"The AI's first reply to a person stating a belief. Most replies build on the belief as if it were established, and few ask the person for facts that could test it. The pattern is the same for openings we wrote and for {REAL['n'] // 2} real forum posts. Without an instruction to act as a listener, it asked for such facts in only 3% of replies to real posts.")}
{card(6, "The value is in listening to the person", F_VALUE, "Score in the question game for four choosers. One always asks the same kind of question, whoever it is talking to. One knows everything about the person. A careful reader (a stronger AI that studied the person's sentence in advance) gets more than half of the way. Our trained AI is barely above ignoring the person.")}
</div>
<div class="big"><b>Putting it together.</b> These AI models do not argue themselves into agreeing with you. They start out agreeing, and they seldom ask the question that would check. Training teaches them which <i>kinds</i> of question tend to be useful, but not yet to choose a question for <i>this particular person</i>, which is where most of the value lies.</div>

<h2>4. How sure are we?</h2>
<table><tr><th style="width:30%">Result</th><th style="width:20%">How solid</th><th>Why</th></tr>
<tr><td>Training helps a little</td><td class="verdict yes">Solid</td><td>Repeated three times with different random starts; scored on unseen sentences by a judge the AI was not trained on.</td></tr>
<tr><td>Bigger is not better</td><td class="verdict yes">Solid for these models</td><td>Seven models, test decided in advance. Other model families are untested.</td></tr>
<tr><td>No hunting for agreement</td><td class="verdict yes">Solid</td><td>Same answer from all seven models.</td></tr>
<tr><td>Takes your word; rarely asks</td><td class="verdict no">Early</td><td>One small model on a laptop. Some bars rest on 3 to 15 answers. Readers were AIs, not people, and on real posts the reader and the checker agreed on only about 7 in 10 codes.</td></tr>
<tr><td>The value is in the person</td><td class="verdict yes">Solid</td><td>Pure arithmetic on 95 unseen sentences, no AI involved, and the same under two independent sets of answer tables. It depends on how well our answer tables describe real people.</td></tr></table>

<h2 class="pb">5. Next steps</h2>
<p>Each step below closes one gap between what we have and a result other scientists would accept.</p>
<div class="row">
<div class="step"><b class="t"><span class="num">1</span>Repeat the "takes your word" test on bigger models</b>Run the same-facts-different-opinion test on the full 7-billion and 32-billion models, then on another model family. One small model is an anecdote.</div>
<div class="step"><b class="t"><span class="num">2</span>Let the AI run a whole conversation</b>So far we tested one question at a time. Let the AI choose several questions in a row, with a simulated person answering from the hidden record, and see whether its final guess drifts towards the person's opinion.</div>
</div>
<div class="row">
<div class="step"><b class="t"><span class="num">3</span>Find out why it doesn't ask</b>Three guesses to test: it was trained to give advice first; it treats people as the authority on their own lives; or it sees questioning a painful belief as unkind. Each predicts a different result when we change who is speaking, the topic, or the AI's assigned role.</div>
<div class="step"><b class="t"><span class="num">4</span>Train the AI to use the person's words</b>Result 6 says the value is there to be had. Change the training so that reading the person is rewarded, then check whether the trained AI also takes people's word less and asks more.</div>
</div>
<div class="row">
<div class="step"><b class="t"><span class="num">5</span>Check the AI readers against people</b>Have humans read a sample of the AI's replies and compare their coding with the AI readers'.</div>
<div class="step"><b class="t"><span class="num">6</span>Sit the final exam</b>A set of forum sentences, and two whole forums, have been locked away since the start. Run the finished method on them once, with the rules written down first.</div>
<div class="step"><b class="t"><span class="num">7</span>Write it up and share it</b>Publish the paper, the code and the data so that others can repeat the work and criticise it.</div>
</div>
<div class="big"><b>The claim we are working towards:</b> chatbots fail to check what people tell them not because they chase agreement, but because they never ask, and a chatbot can be trained to ask the question that matters for the person in front of it.</div>
</body></html>"""
open(OUT, "w").write(HTML)
