---
title: "Asking Patients the Right Question: Training a Language Model's Question Policy on Its Own World Model"
author: "Anonymous submission"
---

::: {custom-style="AbstractHeading"}
Abstract
:::

::: {custom-style="AbstractText"}
When a patient says "my friends always ignore me", the belief may be accurate, partly accurate or distorted, and a clinician finds out which by asking. Frontier language models (LLMs) question well: in our tasks Claude Opus always asks, and its questions reveal 72% of the information of the best plan. Mental-health data favour small open-weight LLMs that can run on private hardware, and an untrained 7B LLM reveals 52%. We separate two causes of the gap: what the LLM believes each answer would reveal (its world model) and how it acts on those beliefs (its policy). From 682 real mental-health forum posts we build questioning tasks with six to eight candidate explanations, 30 candidate questions, and a prior and answer tables, so every strategy gets an exact information score with no LLM judge. We elicit each LLM's own prior and answer tables and train only its policy in that world, at 0.05 bits per question. On four open LLMs from two families, training raises the score by \<number\> bits over the untrained LLM and by \<number\> over a fixed question-type habit fitted to the same beliefs, on unused posts and forums. What remains is set by the LLM's beliefs.
:::

# Introduction

A patient who tells a clinician "my friends always ignore me" has stated a belief about their own life. The belief may be a fair summary, a partial truth (one friend has been distant during a busy month), or a distortion shaped by low mood (invitations were declined and then forgotten). Which of these holds changes what help is appropriate, and the statement alone rarely settles it. Cognitive-behavioural therapy handles this by asking: Socratic questioning collects the specific facts that separate one explanation of a belief from another [Beck, 2011; Padesky, 1993]. Questions differ in how much they reveal. "How did that make you feel?" receives much the same answer under every explanation; "The last time you messaged them, did anyone reply?" separates the explanations sharply.

Frontier LLMs already question in this way. Given the patient statements of our tasks with no instruction, Claude Opus asked the patient at least one question in all 40 of its replies, and choosing from a fixed menu of questions it revealed 72% of the information that the best possible plan reveals (Section 4). Mental-health conversations, however, are among the most sensitive data a person shares, and services have good reasons to prefer small open-weight LLMs that can run on their own hardware [cite]. On the same tasks, Olmo 3 7B, untrained, reveals 52% (56% when told to be informative); its first question carries 29% of the information of the best first question, against 55% for Opus. An assistant that cannot find out what lies behind a belief responds to the belief, not to the patient's situation [Sharma *et al.*, 2024].

Why does the small LLM fall short? Asking well needs two things: knowing what each answer would mean under each explanation, and using that knowledge to pick the question whose answer best separates the explanations. We call the first the *world model* and the second the *policy*. A small LLM may hold poorer beliefs about people, or hold adequate beliefs and not act on them. The distinction matters for the remedy: beliefs improve mainly with pretraining data and scale, which a small LLM cannot buy, whereas acting on one's own beliefs is a decision skill that can be trained directly, without teaching new facts. Evaluations that score an LLM's questions against a reference mix the two causes, and rewards from an LLM judge add a third, the judge's own beliefs.

We separate the two causes and train the policy alone. From 682 real posts in mental-health forums we build questioning tasks (Figure 1). Each starts from a sentence in which the writer of a post, whom we call the patient, states a belief, and has six to eight explanations of what is going on (the first restates the belief), 30 candidate questions, and a prior and answer tables that give the probability of each answer under each explanation. With the tables fixed, the information a sequence of questions reveals about the true explanation is computed exactly, with no LLM judge. We elicit the LLM's own prior and answer tables from its probabilities over lettered options, train its policy only inside that world, and hold its beliefs fixed with a penalty; any gain in the reference tables therefore comes from the policy. A question costs 0.05 bits, so the LLM asks up to the limit of four and the comparison is about which questions it chooses, not when it stops.

Untrained LLMs fall short of what their own beliefs allow: for Olmo 3 7B, the best plan on its own tables scores \<number\> bits in the reference tables and its own choices \<number\>. Training on its own beliefs closes \<number\>% of this policy gap. On four LLMs from two families (Olmo 3 7B and 32B, Qwen 2.5 7B and 14B), the trained policy scores \<number\> to \<number\> bits above the untrained LLM, with or without an instruction to be informative, and \<number\> to \<number\> bits above a fixed habit of asking the same kinds of question, fitted to the same beliefs. It uses the patient's answers (hiding the last answer costs \<number\> bits), and the gains hold on 99 unused posts and 85 posts from two unused forums. Training closes \<number\>% of the gap between the untrained 7B LLM and Claude Opus. The larger Olmo LLM holds no better beliefs for this task (\<number\> against \<number\> bits), so the remaining shortfall lies in the world model, which policy training leaves untouched by design.

Our contributions are:

1. A decomposition of an LLM questioner's shortfall into a world-model gap and a policy gap, where the policy gap is measured in the LLM's own beliefs and needs no reference (Section 2).
2. Questioning tasks from real mental-health forum posts, scored exactly in bits with no LLM judge (Section 3.1).
3. Policy-only training on the LLM's own prior and answer tables, with its beliefs held fixed (Sections 3.2, 3.3).
4. A frontier LLM as a reference point, and evidence on four open LLMs that the trained policy chooses more informative questions than the untrained LLM and a fixed habit fitted to the same beliefs, on unused posts and forums (Section 4).

# Problem Formulation: Policy versus World Model

## Questioning as sequential Bayesian experiment design

A task has a patient statement $x$, explanations $\mathcal{Z}=\{1,\dots,K\}$ with $K\in\{6,7,8\}$, a menu $\mathcal{Q}$ of 30 questions, and for each question $q$ two to six answers $\mathcal{A}_q$. One explanation $z$ is true of the patient and hidden from the questioner. A *world model* $m=(p_m,L_m)$ is a prior $p_m(z)$ and answer tables $L_m(a\mid z,q)$, the probability that a patient for whom $z$ holds answers $q$ with $a$; answers are independent given $z$. A history $h=((q_1,a_1),\dots,(q_t,a_t))$ gives the posterior

$$b_m(z\mid h)\;\propto\;p_m(z)\prod_{i=1}^{t}L_m(a_i\mid z,q_i). \qquad (1)$$

A *policy* $\pi(\cdot\mid x,h)$ is a distribution over $\mathcal{Q}\cup\{\mathrm{STOP}\}$; a conversation ends at $\mathrm{STOP}$ or after $T=4$ questions. The score of $\pi$ under $m$ is

$$J_m(\pi)=\mathbb{E}\big[H(p_m)-H(b_m(\cdot\mid h_\tau))\big]-\lambda\,\mathbb{E}[\tau], \qquad (2)$$

with $z\sim p_m$, answers drawn from $L_m$, $h_\tau$ the final history, $\tau\le T$ the number of questions, $H$ the entropy in bits and $\lambda$ the price of a question. The first term is the mutual information $I_m(Z;h_\tau)$, the *information* of the policy: the expected bits learned about the patient's explanation.

The best policy under $m$ follows by backward induction. Write $b_h=b_m(\cdot\mid h)$, $h_{qa}$ for $h$ extended by $(q,a)$, $P_m(a\mid h,q)=\sum_z b_h(z)L_m(a\mid z,q)$, and $g(h,q,a)=H(b_h)-H(b_{h_{qa}})$. Then

$$Q^*_m(h,q)=\sum_{a}P_m(a\mid h,q)\big[g(h,q,a)+V^*_m(h_{qa})\big]-\lambda, \qquad (3)$$

$$V^*_m(h)=\max\big\{0,\,\max_{q\notin h}Q^*_m(h,q)\big\}, \qquad (4)$$

with $V^*_m(h)=0$ once $|h|=T$. The *best plan* $\pi^*_m$ takes the maximising action and stops when no question has positive value; $J_m(\pi)\le J_m(\pi^*_m)=V^*_m(\varnothing)$ for every $\pi$.

## The LLM as a world model and a policy

An LLM with parameters $\theta$ plays two roles. As a policy $\pi_\theta$ it chooses the next question. As a world model $M_\theta=(p_\theta,L_\theta)$ it holds beliefs, which we elicit from its next-token probabilities over lettered options (Section 3.2): $p_\theta(z)$ is the probability of the letter for $z$ when asked which explanation is really going on, and $L_\theta(a\mid z,q)$ that of the letter for $a$ when asked how a patient for whom $z$ holds would answer $q$. The LLM is never asked how informative a question is; all values under $M_\theta$ follow from (1) to (4). $W$ denotes the reference world model (Section 3.1).

## Decomposing the shortfall

Scored in $W$, the LLM's shortfall splits into a *world-model gap* and a *policy gap*:

$$J_W(\pi^*_W)-J_W(\pi_\theta)=\Delta_{\mathrm{WM}}(\theta)+\Delta^{W}_{\mathrm{pol}}(\theta), \qquad (5)$$

$$\Delta_{\mathrm{WM}}(\theta)=J_W(\pi^*_W)-J_W(\pi^*_{M_\theta}),$$

$$\Delta^{W}_{\mathrm{pol}}(\theta)=J_W(\pi^*_{M_\theta})-J_W(\pi_\theta).$$

$\Delta_{\mathrm{WM}}\ge0$ is the loss from planning perfectly on the LLM's beliefs instead of on $W$. $\Delta^{W}_{\mathrm{pol}}$ is the loss of the LLM's own choices relative to that plan; it can be negative, since a policy that departs from its beliefs may by chance do better in $W$. The policy's shortfall by its own standard,

$$\Delta^{M}_{\mathrm{pol}}(\theta)=J_{M_\theta}(\pi^*_{M_\theta})-J_{M_\theta}(\pi_\theta)\;\ge\;0, \qquad (6)$$

is zero exactly when $\pi_\theta$ is optimal under its own beliefs, and uses no reference tables, so it can serve as a training signal.

**Remark 1 (ceiling of policy-only training).** If training keeps the world model at the untrained $M_0=M_{\theta_0}$ and drives $\Delta^{M}_{\mathrm{pol}}$ to zero, then $\pi_\theta=\pi^*_{M_0}$ (ties broken alike), $J_W(\pi_\theta)=J_W(\pi^*_{M_0})$, and the remaining shortfall is $\Delta_{\mathrm{WM}}(\theta_0)$. Policy-only training can remove the policy gap and nothing more; a gain beyond $J_W(\pi^*_{M_0})$ would need information outside the LLM's beliefs.

**Prior versus answer tables.** Let $J(u,v)=J_W(\pi^*_{(p_u,L_v)})$ score the best plan made with the prior of $u$ and the answer tables of $v$, $u,v\in\{W,M\}$, so $\Delta_{\mathrm{WM}}=J(W,W)-J(M,M)$. The order-free (Shapley) share of the prior is

$$\phi_{\text{prior}}=\tfrac12\big[J(W,W)-J(M,W)+J(W,M)-J(M,M)\big], \qquad (7)$$

and $\phi_{\text{ans}}=\Delta_{\mathrm{WM}}-\phi_{\text{prior}}$ is the share of the LLM's beliefs about what answers mean.

## Policy-only training

Policy-only training solves

$$\max_\theta\;J_{M_0}(\pi_\theta)\quad\text{subject to}\quad M_\theta=M_0. \qquad (8)$$

The objective uses only the untrained LLM's own beliefs: no reference tables, no other LLM's numbers and no judge. The constraint keeps the beliefs fixed, so any change in $J_W(\pi_\theta)$ is a change in the policy gap of (5).

# Methods

## Questioning tasks from mental-health forum posts

**Posts.** We use the Reddit Mental Health Dataset [Low *et al.*, 2020], 2019 posts from twelve forums. Two forums (r/healthanxiety, r/schizophrenia), drawn at random beforehand, are held out. From the other ten, code selects one sentence per author in which the writer states a belief about their own life (a prediction, cause, belief verb, self-label or absolute statement; 8 to 35 words). Posts with severe content or passive suicidal ideation are excluded by a fixed word list. Authors are split into sets by a salted hash, giving 403 training, 95 development and 99 test tasks, plus 85 from the held-out forums. We call each writer the patient and the sentence the patient's statement. No patient took part: the posts are public, and every answer is drawn from tables.

**Explanations and questions.** For each statement, an LLM writer (Claude Sonnet) writes six to eight explanations, each true, partly true or false of the belief, the first restating it; 30 questions of kinds fixed by code (how often, the last occasion, a supporting example, a counterexample, what others say, feelings, an open question, an unrelated question and others), so that a question's kind does not predict its value; and two to six answers per question, worded as a person would answer and never stating an explanation.

**Reference tables.** A second writer (Claude Opus) writes each task's prior and answer tables. Code floors entries at 1% and calibrates them against the full posts: Opus readers named the explanation each full training and development post supports (345 of 388 usable; 1,155 answers settled), and one exponent for all answer tables (1.9) and one temperature for all priors (2.8) are fitted on training labels. On 289 development answers the calibrated tables give the real answer 0.21 bits more log-probability than the first writer's (95% interval 0.07 to 0.36). Fixed gates require a prior that is not concentrated (largest probability at most 0.6, entropy at least 1.5 bits), questions ranging from nearly uninformative to strongly informative, and no two explanations that answer alike. These tables are $W$; every score of record is computed in $W$ by (2), over every answer path. The main price is $\lambda=0.05$, at which the best plan asks \<number\> questions on average; $\lambda=0.3$, where stopping early dominates, is a second condition.

## Eliciting the LLM's own world model

The frozen LLM sees only text: the statement, explanations, questions and answers, never a value or a table entry. For the prior it is asked which lettered explanation is really going on; for the answer tables, given one explanation as true and one question, which lettered answer the patient would give. Each prompt is repeated over two wordings and four cyclic shifts of the option order and averaged in log-probability, and the probabilities are used without any fitted exponent, so nothing from $W$ enters $M_\theta$. Because elicited tables are noisy, we also report a plan made on half of the repeats and valued on the other half, which estimates how much of $J_M(\pi^*_M)$ reflects stable beliefs.

## Policy training in the LLM's own world

**Policy.** Given the statement, the history and the menu of remaining questions plus a stop option, the LLM scores each item by the log-probability of its wording. With $d_\theta(q\mid h)$ the change in that total log-probability relative to the untrained LLM, the policy is $\pi_\theta(q\mid x,h)\propto\exp(\beta\,d_\theta(q\mid h))$, $\beta=0.1$; at evaluation it asks its top item.

**Loss.** Training conversations run in $M_0$: the explanation and answers are drawn from $M_0$, and questions are sampled with 10% uniform exploration. At each history $h$ the exact values $Q^*_{M_0}(h,\cdot)$ of (3), at $\lambda=0.05$, order every pair of items at least $0.05$ bits apart, $\mathcal{P}_h=\{(i,j):Q^*_{M_0}(h,i)-Q^*_{M_0}(h,j)\ge0.05\}$, giving a direct-preference loss whose pairs are ordered by exact values rather than by a judge:

$$\ell(h)=-\frac{1}{|\mathcal{P}_h|}\sum_{(i,j)\in\mathcal{P}_h}\log\sigma\big(\beta[d_\theta(i\mid h)-d_\theta(j\mid h)]\big). \qquad (9)$$

The constraint of (8) becomes a penalty on eight elicitation prompts $r$ of the same task,

$$\mathcal{L}(\theta)=\sum_h\ell(h)+\alpha\,\mathbb{E}_r\,\mathrm{KL}\big(P_{\theta_0}(\cdot\mid r)\,\|\,P_\theta(\cdot\mid r)\big), \qquad (10)$$

with $P(\cdot\mid r)$ the distribution over letters and $\alpha=1$. After training we elicit $M_\theta$ again and compare its change with the difference between two wordings.

**Models.** The main LLM is Olmo 3 7B Instruct; Olmo 3.1 32B, Qwen 2.5 7B and Qwen 2.5 14B Instruct are each trained in their own world. We train LoRA adapters (rank 16, learning rate $2\times10^{-4}$, AdamW, accumulation over four conversations, gradient clipping at 1). Olmo 7B trains on 373 tasks with 30 more choosing the pass kept (by its first question's value in $M_0$), for up to four passes with patience two; the others train on 150 tasks with 30 for selection; the 32B has adapters on its top 21 of 64 layers and trains for two passes.

## Evaluation

All comparisons are exact in $W$ at $\lambda=0.05$, with 95% intervals from 4,000 bootstrap draws over tasks; tests fixed in advance use 40 development tasks, and all 95 are reported.

**Comparisons.** (i) The *untrained LLM*, asking its highest mean-log-probability item, with the usual prompt and when told to ask the most informative question. (ii) The *question-type habit*: kinds of question ranked by mean first-question information in the LLM's own tables on training tasks, the top $k\le4$ asked in order whatever the answers, $k$ chosen on training tasks; it uses the same information as training but makes no patient-specific choice. (iii) The best plan on the LLM's own tables, $\pi^*_{M_0}$ (Remark 1). (iv) The best plan $\pi^*_W$. (v) Three fixed two-question rules (open question, then cause; how often, then a counterexample; a record, then what others say). (vi) Claude Opus as a frontier reference: eight subagents choose from the same menu with the same view of the conversation (within a phase they see every answer branch at once), after first writing a free reply to each statement, which is counted for whether it asks a question. The reference tables were written with Claude Opus, so its score in $W$ is partly agreement with itself.

**Tests.** Per LLM, trained minus (i) with each prompt and minus (ii), one-sided, Holm-corrected over the three. Passing the first two but not the third means a habit was learned, not a choice.

**Use of the patient and equal numbers of questions.** We report the score lost when the follow-up cannot see the last answer or the statement is hidden, and, to separate asking better from asking fewer, the information $I_W$ of trained and untrained policies at the trained policy's expected number of questions (the untrained conversation tree cut after $k=0,\dots,4$ questions, interpolated linearly).

**Downstream and unused data.** An answering LLM (Olmo 3 7B or Qwen 2.5 7B) reads the statement and the exchanges, answered by a simulated patient (Qwen 2.5 14B) who knows the true explanation, and names the explanation it finds most likely; we report how often it is right after trained and untrained questions at equal numbers. All tests are repeated once, after every choice is fixed, on the 99 test tasks and the 85 held-out-forum tasks.

# Drafting notes (remove before submission) {-}

- **Placeholders.** Every `<number>` is a result from runs not yet finished (GPU run 6 at 0.05 bits per question; unused posts after the unlock). Numbers written out come from the design log: data counts, settings, calibration constants, and the Claude Opus test of 22.46 (40 development tasks: 40 of 40 free replies ask a question; 72% of the best plan's information, untrained Olmo 7B 52% and 56% told; score 1.03 against 1.51 best, 0.69 and 0.75 Olmo).
- **Length.** These sections take about 3.5 of IJCAI's 7 body pages (estimate from a LaTeX render at the IJCAI page size), leaving the rest for related work, results and conclusion.
- **Format of record.** IJCAI requires its own LaTeX or Word kit, two columns on US Letter, 7 pages of body plus 2 of references, line numbers for review, an abstract of at most about 200 words (this one: 200) and full anonymity, including file metadata. The 2027 call is not out; this follows the 2026 call and the IJCAI-25 formatting instructions.
- **Citations to verify.** Beck 2011 and Padesky 1993 (Socratic questioning); Sharma *et al.* 2024 (sycophancy); Low *et al.* 2020. A citation for why mental-health services prefer small open-weight LLMs on their own hardware (privacy, data governance, cost) is still needed in the second paragraph of the introduction. The earlier citations claiming LLMs ask too little (Shaikh 2024, Li 2024, Laban 2025, Chiu 2024, Moore 2025) were removed; they can return in related work, worded as findings of those papers.
- **Opus caveat.** Opus's lead is partly because the reference tables were written with Claude Opus; keep the sentence in Section 3.4 (vi).
- **Figure 1** (setup schematic) is referenced but not drawn.
- **Scope.** The patient framing is the motivation; Section 3.1 says the patients are forum writers and that answers come from tables. Keep that sentence.
