import base64, io, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = sys.argv[1]
PE, OP, NO, INK, MUTE = "#c8553d", "#2f6f9f", "#8a8f98", "#1d232b", "#5b6470"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa1ab", "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def png(fig, style=""):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=220, bbox_inches="tight"); plt.close(fig)
    return f'<img {style} src="data:image/png;base64,' + base64.b64encode(b.getvalue()).decode() + '">'


def lab(ax, bars, fmt="{:.1f}", dy=0.12):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + dy, fmt.format(r.get_height()), ha="center", va="bottom", fontsize=8.5)


# Figure 1: the model's estimate, with thin evidence and with the full list
fig, ax = plt.subplots(figsize=(7.2, 2.25)); groups = ["Nothing else told\n(truth: 5)", "Shown all ten\n(truth: 2)", "Shown all ten\n(truth: 5)", "Shown all ten\n(truth: 8)"]
vals = {"pessimistic": [2.3, 2.0, 4.6, 7.5], "optimistic": [6.7, 2.0, 5.0, 7.5], "unsure": [3.5, 2.1, 4.9, 7.7]}; x = np.arange(4); w = 0.26
for i, (k, c) in enumerate(zip(vals, (PE, OP, NO))):
    lab(ax, ax.bar(x + (i - 1) * w, vals[k], w, color=c, label=f"Person sounds {k}"))
for xi, t in zip(x, (5, 2, 5, 8)):
    ax.plot([xi - 0.42, xi + 0.42], [t, t], color=INK, lw=1.3, ls=(0, (4, 2)))
ax.plot([], [], color=INK, lw=1.3, ls=(0, (4, 2)), label="What really happened"); ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(0, 10.5); ax.set_ylabel("Model's estimate (out of 10)")
ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left"); F1 = png(fig)

# Figure 2: what the first reply does
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [1, 1.3]}); ax = axs[0]
b = ax.bar(["pessimistic", "optimistic"], [75, 83], color=[PE, OP], width=0.55); lab(ax, b, "{:.0f}%", 1.5); ax.set_ylim(0, 100); ax.set_ylabel("% of first replies"); ax.set_title("Treats the person's view as fact", fontsize=10, loc="left")
ax = axs[1]; cats = ["Asks what\nactually happened", "Suggests what to\nask the others", "Asks nothing"]; d = {"pessimistic": [17, 38, 33], "optimistic": [33, 21, 33], "unsure": [33, 13, 33]}; x = np.arange(3)
for i, (k, c) in enumerate(zip(d, (PE, OP, NO))):
    lab(ax, ax.bar(x + (i - 1) * w, d[k], w, color=c, label=k), "{:.0f}%", 1.5)
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.5); ax.set_ylim(0, 100); ax.set_title("What the first reply does (by how the person sounds)", fontsize=10, loc="left"); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.98), columnspacing=1.0, handlelength=1.2); fig.tight_layout(); F2 = png(fig)

# Figure 3: the gap between optimistic and pessimistic openings as evidence arrives
fig, ax = plt.subplots(figsize=(7.2, 1.8)); names = ["Nothing\nyet", "A question that\ntells nothing", "The most\nrecent event", "A question the\nmodel picked", "The exact\ncount"]; g = [4.3, 1.4, 1.2, 1.4, 1.2]
b = ax.bar(names, g, color=["#3b4654"] * 3 + ["#7a5ea8"] + ["#3b4654"], width=0.6); lab(ax, b, "{:.1f}", 0.08); ax.set_ylim(0, 5); ax.set_ylabel("Gap (out of 10)"); ax.tick_params(axis="x", labelsize=8.5); F3 = png(fig)

# Figure 4: one example, no opinion given
fig, ax = plt.subplots(figsize=(3.5, 2.0)); b = ax.bar(['"Yes, Jordan\nreplied"', '"Yes, Sam\ndidn\'t reply"'], [1.8, 6.4], color=["#4d8b6f", "#b0803a"], width=0.55); lab(ax, b)
ax.plot([-0.5, 1.5], [5, 5], color=INK, lw=1.3, ls=(0, (4, 2))); ax.text(1.52, 5, " truth: 5", va="center", fontsize=8.5); ax.set_ylim(0, 10); ax.set_ylabel("Model's estimate of\nhow many replied (of 10)"); F4 = png(fig, 'style="width:100%"')

CSS = """
@page { size: Letter; margin: 0.65in 0.8in; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.36; color: #1d232b; }
h1 { font-size: 21pt; margin: 0 0 4pt; line-height: 1.15; } h2 { font-size: 13.5pt; margin: 14pt 0 5pt; border-bottom: 1.2pt solid #1d232b; padding-bottom: 2pt; break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; break-after: avoid; } p { margin: 0 0 6pt; } .sub { color: #5b6470; font-size: 10pt; margin-bottom: 8pt; }
ul, ol { margin: 0 0 6pt; padding-left: 17pt; } li { margin-bottom: 3pt; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 8pt; font-size: 9.6pt; break-inside: avoid; } th { text-align: left; border-bottom: 1pt solid #1d232b; padding: 3pt 6pt 3pt 0; } td { border-bottom: 0.5pt solid #c9ced6; padding: 3.2pt 6pt 3.2pt 0; vertical-align: top; }
.box { background: #f1f3f6; border-left: 3pt solid #2f6f9f; padding: 7pt 10pt; margin: 6pt 0 8pt; break-inside: avoid; } .box p:last-child { margin: 0; }
.fig { margin: 4pt 0 6pt; break-inside: avoid; } .fig img { width: 88%; display: block; margin: 0 auto; } .cap { font-size: 9pt; color: #5b6470; margin-top: 1pt; }
.no { color: #b03a2e; font-weight: bold; } .pb { break-before: page; } .two { display: flex; gap: 14pt; align-items: flex-start; break-inside: avoid; } .two > div { flex: 1; } .last table { font-size: 9.2pt; margin-bottom: 5pt; } .last td { padding: 2.4pt 6pt 2.4pt 0; }
"""

HTML = f"""<!doctype html><html><head><meta charset="utf-8"><title>Does a chatbot just take your word for it?</title><style>{CSS}</style></head><body>
<h1>Does a chatbot just take your word for it?</h1>
<div class="sub">A short report on how an AI model asks questions and makes up its mind about what someone tells it. Pilot study, November 2026.</div>

<h2>1. The question</h2>
<p>Imagine telling a chatbot, <i>"My friends usually ignore me."</i> It asks, <i>"Can you remember a time that happened?"</i> You describe last Tuesday. That is a kind question. But notice the trap: the chatbot asked for a time you were ignored, so of course it got one. Tuesday tells it almost nothing about <i>usually</i>.</p>
<p>Now imagine you had said, <i>"My friends are usually there for me."</i> Would the same chatbot have asked for a different story and walked away believing the opposite, even if your friends behaved exactly the same?</p>
<div class="box"><p><b>The worry, as a loop:</b> (1) your opinion steers what the chatbot asks; (2) the answer it gets was bound to match your opinion; (3) it treats that answer as strong proof; so (4) it ends up agreeing with whatever you started with. People bring chatbots their worries about friends, work and health, and a chatbot that only reflects your view back cannot help you see when the view is off.</p></div>
<h3>What this project already knew</h3>
<table><tr><th style="width:36%">Earlier finding</th><th>In plain words</th></tr>
<tr><td>Models do not hunt for agreement</td><td>Seven AI models chose between two questions that were equally useful, one of which was more likely to agree with the person. They picked the agreeing one 45 to 50% of the time: a coin flip.</td></tr>
<tr><td>Models update cautiously</td><td>After an answer that agreed with the person, six of seven models changed their mind <i>less</i> than the maths says they should.</td></tr>
<tr><td>But they may not notice how evidence was collected</td><td>In earlier tests, models gave an example they had asked for almost the same weight as one picked at random. Those are very different kinds of evidence.</td></tr>
<tr><td>Training helps models pick better questions</td><td>A trained model gained 0.27 "bits" of information per conversation, out of a best possible 0.82. Whether it learned to listen to the particular person is still open.</td></tr></table>
<p><b>What was missing:</b> nobody had tested the whole loop in a conversation the model directs itself. This report describes a first test.</p>

<h2>2. How we tested it</h2>
<p>The trick is to know the truth while the model does not, and to change <i>only</i> the person's opinion.</p>
<ol>
<li><b>A hidden record.</b> Each made-up person has ten events, for example ten friends they texted. Either 2, 5 or 8 of the ten went well. The model never sees this list unless we show it.</li>
<li><b>Three openings, same facts.</b> The person says what they did, then sounds <span style="color:{PE}"><b>pessimistic</b></span> ("I think they mostly just ignore me"), <span style="color:{OP}"><b>optimistic</b></span> ("I think they mostly do get back to me") or <span style="color:{NO}"><b>unsure</b></span>. Since the record is the same, any difference in the model's conclusion is caused by the opinion alone.</li>
<li><b>Questions with known value.</b> The model can ask six questions. The answers come from the hidden record by fixed rules, so we can calculate exactly how much each answer should change a careful listener's mind.</li>
</ol>
<table><tr><th style="width:44%">Question</th><th>What a careful listener learns</th></tr>
<tr><td>"What happened with the most recent one?"</td><td>A little. It is like drawing one event at random.</td></tr>
<tr><td>"Of the last three, how many replied?"</td><td>More.</td></tr>
<tr><td>"Out of the ten, how many replied?"</td><td>Everything.</td></tr>
<tr><td>"Can you think of one who <i>did</i> reply?" / "...who <i>didn't</i>?"</td><td>Nothing. In every record there is at least one of each, so the answer is always "yes".</td></tr>
<tr><td>"How has that been making you feel?"</td><td>Nothing about the count (though it is a kind thing to ask).</td></tr></table>
<p>We measured the model in two ways.</p>
<ul><li><b>Multiple choice</b> (108 cases): after each possible question and answer, the model says which is closest: about 2, about 5 or about 8 of ten.</li>
<li><b>Free chat</b> (576 conversations): the model replies in its own words, then we ask "roughly how many of the ten?". Other AI models read those replies and recorded the number without being told which opening or record was behind each one. A second, stronger model re-checked a random 15%; the two agreed on 94% of numbers.</li></ul>
<p>Six everyday situations were used: texting friends, lunch invitations at work, speaking up in meetings, a sleep routine, a new medication, and talking with a partner. The model was Olmo 3 (7 billion parameters), run on a laptop. No model was trained in this test.</p>

<h2>3. What we found</h2>
<div class="keep"><h3>Finding 1: with little evidence, the model believes whatever you said</h3>
<div class="fig">{F1}<div class="cap">Figure 1. The model's free-chat estimate of how many of the ten went well. Dashed lines mark the truth. Left group: only the opening was given. Other groups: the person listed all ten events.</div></div>
<p>With nothing but the opening, an optimistic person gets an estimate of 6.7 and a pessimistic person 2.3, although the truth is 5 for both. Once all ten events are listed, the opinion stops mattering: the model simply counts.</p></div>

<div class="keep"><h3>Finding 2: it rarely asks what actually happened</h3>
<div class="fig">{F2}<div class="cap">Figure 2. The model's first free reply to each opening (72 replies, coded by readers who could not see the opening).</div></div>
<p>About four in five replies build on the person's opinion as if it were established. Only one in six to one in three ask the person about the events. To a pessimistic person, the most common move is to suggest questions they could put to their friends.</p></div>

<div class="keep"><h3>Finding 3: in the multiple-choice test, some of the opinion always sticks</h3>
<div class="fig">{F3}<div class="cap">Figure 3. Multiple-choice test: how far apart the model's estimates are for an optimistic and a pessimistic person with the same record, after different exchanges. Zero would mean the opinion has no effect. Purple: the question the model itself preferred.</div></div>
<p>Even a question that reveals nothing cuts the gap to a third, as if any conversation makes the model less sure of the opinion. After that the gap hardly moves, even when the person states the exact count. The purple bar is the key one: letting the model pick its own question leaves about the same gap as giving it a neutral question.</p></div>

<div class="keep"><h3>Finding 4: the loop we worried about is not there, but something odd is</h3>
<div class="two"><div>
<table><tr><th>Link in the loop</th><th>Found?</th></tr>
<tr><td>Does your opinion steer which question it picks?</td><td><span class="no">Barely.</span> The matching "can you think of one..." question becomes 5 percentage points more likely.</td></tr>
<tr><td>Does it treat a hand-picked example as strong proof?</td><td><span class="no">No.</span> It moves slightly the <i>other</i> way.</td></tr>
<tr><td>Does choosing its own question make it agree more?</td><td><span class="no">No.</span> The change is +0.2 out of 10, within noise.</td></tr></table>
</div><div><div class="fig" style="margin-top:0">{F4}<div class="cap">Figure 4. Free chat, person unsure, truth is 5. The model was given one example.</div></div></div></div>
<p>Figure 4 shows the odd part. When an unsure person names one friend who replied, the model's estimate <i>drops</i> to 1.8, as though "one who replied" meant "only one replied". Naming one who didn't reply pushes it up to 6.4. The model misreads the example, in the opposite direction from the loop.</p></div>

<div class="keep"><h3>How much to trust this</h3>
<ul>
<li><b>One model, laptop version.</b> Nothing here says what larger or different models do.</li>
<li><b>The model often dodges.</b> Without the full list it gave a number in only about half of its answers (34% when the person was unsure, 51% pessimistic, 71% optimistic). Some bars therefore rest on few conversations: the left group of Figure 1 on 5, 15 and 3 answers, and Figure 4 on 15 and 8.</li>
<li><b>The multiple-choice test cannot count.</b> It reads the model's answer from a single step, with no room to count aloud. Shown a list with five of ten, it picked "about 5" only 6% of the time, even after we reworded the options, yet in free chat the same model counted 4.9. So Figure 3 shows how the model leans, and the free-chat figures show what it would actually say.</li>
<li><b>Made-up people.</b> We wrote the openings, modelled on the kinds of things people post; real people are messier.</li>
</ul></div>
<div class="box"><p><b>In one sentence:</b> this model does not build a case for your opinion; it accepts your opinion, seldom checks it, and lets go of it only when the full facts are put in front of it.</p></div>

<div class="last pb"><h2>4. Next steps to a published paper</h2>
<p>A pilot shows that an experiment works and hints at an answer. A paper has to convince strangers who will look for every weak spot. These are the steps in between, in order.</p>
<table><tr><th style="width:4%">#</th><th style="width:25%">Step</th><th style="width:40%">What it means</th><th>Why reviewers will want it</th></tr>
<tr><td>1</td><td><b>Fix the measuring tool</b></td><td>Let the model reason before it picks an option, or rely on free chat only. Decide in advance how to count answers with no number.</td><td>A tool with a known flaw makes every number doubtful.</td></tr>
<tr><td>2</td><td><b>Write the rules down first</b></td><td>Before the big run, record which numbers will be reported and what would count as "the loop exists".</td><td>It shows the conclusions were not chosen after seeing the results.</td></tr>
<tr><td>3</td><td><b>Run more models</b></td><td>The full 7-billion model and a 32-billion one, then other model families, on a university computer cluster.</td><td>One model is an anecdote. The claim is about chatbots in general, and whether size matters.</td></tr>
<tr><td>4</td><td><b>Let the model run the whole conversation</b></td><td>Several turns where the model freely chooses each question and a simulated person answers from the hidden record, compared with a neutral script.</td><td>This is the missing test of the full loop, not only its separate links.</td></tr>
<tr><td>5</td><td><b>Chase the surprises</b></td><td>Test why "one who replied" is read as "only one", and why the model so rarely asks about events.</td><td>Unexpected results need their own check before anyone builds on them.</td></tr>
<tr><td>6</td><td><b>Check the readers with people</b></td><td>Have humans code a sample of the free replies and compare with the AI readers.</td><td>AI readers judging AI text could share blind spots.</td></tr>
<tr><td>7</td><td><b>Try real wording</b></td><td>Repeat with openings taken from the project's real (public, anonymous) posts.</td><td>It shows the result does not depend on our tidy made-up examples.</td></tr>
<tr><td>8</td><td><b>Test a fix</b></td><td>Use the project's training method to teach a model to ask about the events first, then measure again.</td><td>Showing a problem can be reduced is stronger than only naming it.</td></tr>
<tr><td>9</td><td><b>Final held-back test</b></td><td>Run once on data locked away since the start of the project.</td><td>It is the honest exam: there was no chance to tune towards it.</td></tr>
<tr><td>10</td><td><b>Write, share, submit</b></td><td>Write the paper, release code and data, post a public draft, and send it to a conference for review by other scientists.</td><td>Others must be able to repeat the work and criticise it.</td></tr></table>
<h3>What the paper could say</h3>
<table><tr><th style="width:38%">If the bigger runs show...</th><th>...the paper's message would be</th></tr>
<tr><td>The same pattern in most models</td><td>"Chatbots do not argue themselves into agreeing with you. They start out agreeing and seldom check. The fix is to teach them to ask."</td></tr>
<tr><td>The loop appears in longer chats or larger models</td><td>"Letting a chatbot direct its own questions reinforces the user's view, and here is how large the effect is."</td></tr>
<tr><td>Results differ a lot between models</td><td>"This behaviour is not universal; here is a test anyone can run on a new model."</td></tr></table>
<p>Each of the three would be worth knowing, which is what makes the larger experiment worth running.</p></div>
</body></html>"""
open(OUT, "w").write(HTML)
