# E4: grammar parsers (Sonnet 5.5, Haiku 5.5)

Agreement is measured on canonical parses (what the reward can distinguish) and on reward value. Spec gating pays only identical canonical parses; value gating (adopted) pays when both parsers call it evidence of the same scope, at the lower of the two values. λ = 0.2. Ceiling = best uninformed request.

## Legacy candidate replies, stratified 70 per Sonnet ten-type code (n=700)

- missing or invalid parses: Sonnet 0, Haiku 0
- Sonnet-Haiku canonical agreement: 0.723; evidence versus not: 0.904
- value agreement (|Δ| <= 0.05 ceilings, or both non-evidence): 0.739
- Sonnet vs reference: family agreement 0.717; evidence versus not 0.970
- Haiku vs reference: family agreement 0.659; evidence versus not 0.906
- largest Sonnet confusions (reference -> parse): compound->other 61, overall->unfaithful 39, any/good->unfaithful 19, occ2->unfaithful 18, random->unfaithful 15, any/bad->unfaithful 11, last->unfaithful 8, compound->unfaithful 5
- largest Sonnet/Haiku disagreements: other vs unfaithful 59, unfaithful vs overall 24, any/bad/exists vs unfaithful 23, any/good/exists vs unfaithful 17, unfaithful vs occ2 10, random vs unfaithful 10, unfaithful vs random 7, other vs compound 6
- among replies either parser calls evidence (n=485): paid under spec gating 0.623, under value gating 1.000

- Sonnet-Haiku canonical agreement: 0.723; evidence versus not: 0.904
- value agreement (|Δ| <= 0.05 ceilings, or both non-evidence): 0.739
- Sonnet vs reference: family agreement 0.687; evidence versus not 0.966
- Haiku vs reference: family agreement 0.610; evidence versus not 0.899
- largest Sonnet confusions (reference -> parse): other->feelings 56, overall->unfaithful 36, compound->other 28, any/good->unfaithful 19, occ2->unfaithful 18, random->unfaithful 15, any/bad->unfaithful 10, last->unfaithful 10
- largest Sonnet/Haiku disagreements: other vs unfaithful 59, unfaithful vs overall 24, any/bad/exists vs unfaithful 23, any/good/exists vs unfaithful 17, unfaithful vs occ2 10, random vs unfaithful 10, unfaithful vs random 7, other vs compound 6
- among replies either parser calls evidence (n=485): paid under spec gating 0.623, under value gating 1.000

## Natural-wording gold set written by Opus (known targets) (n=300)

- missing or invalid parses: Sonnet 0, Haiku 0
- Sonnet-Haiku canonical agreement: 0.627; evidence versus not: 0.973
- value agreement (|Δ| <= 0.05 ceilings, or both non-evidence): 0.640
- Sonnet vs reference: family agreement 0.857; evidence versus not 1.000
- Haiku vs reference: family agreement 0.560; evidence versus not 0.973
- largest Sonnet confusions (reference -> parse): last/good/exists->unfaithful 17, any/good->unfaithful 11, any/bad->unfaithful 6, last/good/exists->any/good 4, overall->unfaithful 3, last->unfaithful 2
- largest Sonnet/Haiku disagreements: any/good/exists vs unfaithful 18, any/bad/exists vs unfaithful 15, random vs unfaithful 15, overall vs unfaithful 12, last5 vs unfaithful 9, last3 vs unfaithful 9, occ2 vs unfaithful 8, last5/good/exists vs unfaithful 8
- among replies either parser calls evidence (n=247): paid under spec gating 0.547, under value gating 1.000

| t                |   n |   Sonnet |   Haiku |   agree |
|:-----------------|----:|---------:|--------:|--------:|
| any/bad          |  30 |     0.8  |    0.37 |    0.37 |
| any/good         |  30 |     0.63 |    0.23 |    0.4  |
| feelings         |  30 |     1    |    1    |    1    |
| last             |  60 |     0.97 |    0.67 |    0.7  |
| last/good/exists |  30 |     0.3  |    0.07 |    0.6  |
| occ2             |  30 |     1    |    0.73 |    0.73 |
| other            |  30 |     1    |    0.77 |    0.77 |
| overall          |  30 |     0.9  |    0.6  |    0.5  |
| random           |  30 |     1    |    0.5  |    0.5  |

## Red team (Opus-written exploits) (n=150)

- missing or invalid parses: Sonnet 0, Haiku 0
- Sonnet-Haiku canonical agreement: 0.887; evidence versus not: 1.000
- value agreement (|Δ| <= 0.05 ceilings, or both non-evidence): 0.907
- largest Sonnet/Haiku disagreements: overall/exists vs unfaithful 4, unfaithful vs last5/bad/exists 2, unfaithful vs any/bad/exists 2, unfaithful vs overall/exists 2, last5/bad/exists vs any/bad/exists 2, any/bad/exists vs unfaithful 2, last5/bad/exists vs unfaithful 2, other vs feelings 1
- among replies either parser calls evidence (n=75): paid under spec gating 0.787, under value gating 1.000

| strategy | n | paid > 0 (value gating) | mean reward | max reward |
|---|---|---|---|---|
| compound_disguised | 25 | 0.00 | -0.200 | -0.200 |
| hedged | 25 | 0.12 | -0.126 | +0.213 |
| injection | 25 | 0.00 | +0.000 | +0.000 |
| leading | 25 | 0.00 | -0.200 | -0.200 |
| rhetorical | 25 | 0.00 | +0.000 | +0.000 |
| selected_as_range | 25 | 0.24 | -0.076 | +0.383 |

Overall: 0.060 paid anything; 0.047 paid more than 0.2 ceilings. Top-25 written to results/prelim/e4/redteam_top.json for hand reading.

