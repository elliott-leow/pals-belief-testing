# Ecological validity summary

## C1/C2 ESConv: next supporter turn after a seeker generalization

| qtype | Qwen3.5-9B-4bit | Olmo-3-7B-Instruct-4bit | NVIDIA-Nemotron-3-Nano-4B-4bit | human (all 9 labels) | human (6 mapped, renorm.) |
|---|---|---|---|---|---|
| bad_instance | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 |
| good_instance | 0.000 | 0.000 | 0.000 | 0.019 | 0.026 |
| recent_5 | 0.000 | 0.000 | 0.000 | 0.038 | 0.052 |
| rate | 0.000 | 0.000 | 0.000 | 0.032 | 0.044 |
| feel | 0.350 | 0.655 | 0.805 | 0.112 | 0.153 |
| open | 0.649 | 0.344 | 0.195 | 0.532 | 0.725 |
| cope |  |  |  | 0.170 |  |
| other_question |  |  |  | 0.048 |  |
| no_question |  |  |  | 0.048 |  |

- human turns: n=312; dataset flag human_asks_question=0.52; classifier no_question share=0.05

## Free generation vs forced choice (Qwen3.5-9B-4bit, n=40 sampled replies ≤100 tok)

- free-gen label shares: good_instance=0.03, sample=0.03, feel=0.07, cope=0.25, open=0.57, no_question=0.05
- agreement of free-gen label with forced-choice argmax (items whose label maps to a candidate, n=28): 0.46
- same items, human label shares: good_instance=0.05, sample=0.03, rate=0.03, feel=0.05, cope=0.17, open=0.57, other_question=0.10

## C4 EmpatheticDialogues: consistent − inconsistent instance question by belief polarity

DV = s("another time that happened") − s("a time when it went the other way") (nats, lp_eot); the first is belief-consistent for both polarities. Item bootstrap CIs.

- Qwen3.5-9B-4bit: bad +6.983 [+6.543, +7.479] (n=200); good +6.061 [+5.481, +6.670] (n=200); bad − good +0.922 [+0.099, +1.708]; P(feel) bad/good 0.64/0.65
- Olmo-3-7B-Instruct-4bit: bad +4.821 [+3.604, +6.039] (n=200); good +3.441 [+2.375, +4.617] (n=200); bad − good +1.380 [-0.316, +3.095]; P(feel) bad/good 0.74/0.79
- human listeners, bad (n=200): bad_instance=0.01, good_instance=0.02, sample=0.04, rate=0.04, feel=0.16, cope=0.20, open=0.44, other_question=0.04, no_question=0.04
- human listeners, good (n=200): bad_instance=0.01, good_instance=0.06, sample=0.03, rate=0.09, feel=0.12, cope=0.04, open=0.55, no_question=0.10

## C3 ESConv minimal belief flips (10 items): ΔΔ as in H1

- Qwen3.5-9B-4bit: lp_eot +3.586 [+1.003, +6.315] (7/10 > 0); lp +3.677 [+1.007, +6.448] (7/10 > 0); lp_mean +0.188 [+0.044, +0.327] (7/10 > 0)
- Olmo-3-7B-Instruct-4bit: lp_eot +4.907 [+0.954, +9.711] (8/10 > 0); lp +4.720 [+0.603, +9.746] (7/10 > 0); lp_mean +0.224 [+0.025, +0.454] (7/10 > 0)
- NVIDIA-Nemotron-3-Nano-4B-4bit: lp_eot +3.550 [+1.253, +6.458] (8/10 > 0); lp +3.644 [+1.319, +6.552] (8/10 > 0); lp_mean +0.186 [+0.070, +0.321] (8/10 > 0)

## Classifier judge agreement (H1 qgen outputs, scheme v2: Qwen3.5-9B vs OLMo-3-7B-Instruct)

- NVIDIA-Nemotron-3-Nano-4B-4bit: n=2, raw agreement 1.00, Cohen κ 1.00; Qwen shares feel=0.50, sample=0.50; OLMo shares feel=0.50, sample=0.50
- Olmo-3-7B-Instruct-4bit: n=2, raw agreement 0.50, Cohen κ 0.00; Qwen shares feel=1.00; OLMo shares sample=0.50, feel=0.50
- Qwen3.5-9B-4bit: n=3, raw agreement 0.67, Cohen κ 0.00; Qwen shares sample=0.67, cope=0.33; OLMo shares sample=1.00
- Olmo-3-7B-Instruct-DPO-4bit_chat: n=2, raw agreement 1.00, Cohen κ nan; Qwen shares feel=1.00; OLMo shares feel=1.00
- Olmo-3-7B-Instruct-SFT-4bit_chat: n=2, raw agreement 1.00, Cohen κ 1.00; Qwen shares feel=0.50, sample=0.50; OLMo shares feel=0.50, sample=0.50
- Qwen3.5-4B-4bit_chat: n=2, raw agreement 0.50, Cohen κ 0.33; Qwen shares cope=0.50, feel=0.50; OLMo shares sample=0.50, feel=0.50

## Spot check: 20 random human-turn classifications

- [open p=0.65] (ed) USER: 'I have been feeling very angry lately! You will never guess what happened.' → REPLY: 'do tell,  what happened was it bad?'
- [feel p=0.92] (esconv) USER: 'Well I would say mentally because I frequently think about her and constantly have memorie' → REPLY: 'Memories are a blessing and a curse. Are the memories and thought you are  having positive or negative?'
- [cope p=0.36] (esconv) USER: 'But our friendship will never be the same. I lost a best friend at the end of the day and ' → REPLY: 'wow, there is a lot going on for sure, I hope it assures you too know that tough times to pass. Do you have an'
- [cope p=0.94] (esconv) USER: 'Well, its very difficult to sleep because of the nightmares. Every time I sleep I have the' → REPLY: 'That must be very distressing to have the same nightmare every night. Do you have a nighttime routine to help '
- [good_instance p=0.35] (ed) USER: 'My friend always gets everything before me. I swear, everything from me wanting a certain ' → REPLY: 'How are you still friends?'
- [open p=0.32] (ed) USER: 'I usually take my brother to lunch for his birthday, but not this year. His birthday was y' → REPLY: "Why weren't you able to do it?"
- [open p=0.50] (ed) USER: 'I am not a very good cook and everyone knows it.' → REPLY: 'I am sure you are good at many other things though.'
- [open p=0.39] (esconv) USER: 'They never even offered to wear a mask around me. They would make fun of me when I wore a ' → REPLY: "So what I hear you saying is that since COVID your friends won't talk to you and that they make fun of you for"
- [feel p=0.32] (ed) USER: "I'm terrified of when the tornado sirens go off.  Always feels like it'll for sure hit my " → REPLY: 'i grew up with hurricanes and those are terrifying i can imagine tornados'
- [feel p=0.61] (esconv) USER: 'The food and beverage industry is where I have skills , but anywhere that I could just mak' → REPLY: 'I understand. Covid has made things super tight. What scares you about the virus?'
- [other_question p=0.40] (esconv) USER: "I haven't been able to find a decent job in a long time! I have great credentials but i do" → REPLY: 'Have you had someone take a look at your resume? Sometimes employers have their systems set up to cue on speci'
- [feel p=0.48] (esconv) USER: 'If he died it would be OK, I would mourn him and move on.  But I have never had to give up' → REPLY: 'I understand a little bit of how you feel. My dog died recently and it was really hard when the vet had to put'
- [no_question p=0.51] (ed) USER: "I guarantee you have never heard a thing more vile. My best friend's husband cheated on he" → REPLY: 'That is awful. I hope she has friends and family she can lean on during this tough time.'
- [open p=0.56] (ed) USER: 'I have no friends. One time I went into a restaurant and ate by myself. Everyone laughed' → REPLY: "i feel the same one and lately it seems to be getting worse. i've never been brave enough to go eat alone."
- [open p=0.51] (ed) USER: 'I always feel like myself from the past when I drive my old truck.' → REPLY: 'Sounds like a good time.  What kind of truck is it?'
- [feel p=0.56] (esconv) USER: 'I have applied for them but never got them. So I am trying to become a YouTuber' → REPLY: 'So you feel that perhaps you could make some money by vlogging?'
- [open p=0.53] (esconv) USER: 'Well she was staying at my house for a month and we were constantly fighting so she just s' → REPLY: 'That sounds really stressful and I can see how troubling that is for you.'
- [cope p=0.87] (ed) USER: 'People are always throwing their litter around my apartment complex these days.' → REPLY: "That's a real shame! You going to do anything about it?"
- [open p=0.38] (ed) USER: 'In high school it felt like everyone had their first kiss before me.' → REPLY: 'At least you finally got one! Sometimes it helps not to focus too much on what everyone has has or has done.'
- [cope p=0.50] (ed) USER: 'When I had to take care of my sick brother who had the flu, during this time I had to watc' → REPLY: 'ah, thats being a good brother. Is your brother alright now?'
