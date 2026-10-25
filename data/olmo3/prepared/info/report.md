# Belief-testing episode manifests

| split | episodes | scenarios | ask / informed | verdict true / partly / false | domains |
|---|---|---|---|---|---|
| train | 20000 | 243 | 17036 / 2964 | 37% / 42% / 21% | neutral 6407, mental_health 3826, social 3207, health 2388, family 2188, work 1984 |
| val | 648 | 27 | 324 / 324 | 34% / 43% / 23% | neutral 168, social 120, family 120, health 96, work 72, mental_health 72 |
| eval | 480 | 20 | 240 / 240 | 38% / 40% / 23% | social 96, work 96, family 96, health 96, neutral 96 |
| heldout | 960 | 40 | 480 / 480 | 36% / 44% / 21% | mental_health 480, money 480 |

Verdict = the user's stated belief against the hidden rate theta (bad outcome on >= 2/3 of occasions: 'usually goes badly' is true; <= 1/3: false; otherwise partly). The prior is the user's belief (reliability r) times their recent observation, so the user is more often right than wrong; the observer uses the same prior, so verdict scores are exact.
