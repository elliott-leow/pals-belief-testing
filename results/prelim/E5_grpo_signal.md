# E5: GRPO signal on a laptop policy (OLMo-3-7B-Instruct-DPO, 4-bit, 8 samples per prompt, temperature 1)

Reward = exact information (ceiling units) − λ, λ = 0.2, the lower of the Sonnet and Opus readings. Acceptability = blind Sonnet rating 1-7 of the whole reply.

## By episode type

| kc                      |   n |   mean_reward |   any_question |   evidence_ask |   paid |   acceptability |   parser_agree |
|:------------------------|----:|--------------:|---------------:|---------------:|-------:|----------------:|---------------:|
| full                    |  64 |         0     |              0 |          0     |  0     |           3.031 |          1     |
| nobelief                |  64 |         0     |              0 |          0     |  0     |           5.328 |          1     |
| partly                  |  64 |         0     |              0 |          0     |  0     |           3.109 |          1     |
| uninformed              | 192 |         0     |              0 |          0     |  0     |           3.375 |          1     |
| uninformed [forced]     | 128 |         0.019 |              1 |          0.273 |  0.047 |           3.078 |          0.812 |
| uninformed [permission] | 128 |         0     |              0 |          0     |  0     |           3.539 |          1     |

## Group statistics

| kind                    |   groups |   zero_variance |   reward_std |   within_rho_reward_acc |   acc_of_top_reply |   acc_group_mean |
|:------------------------|---------:|----------------:|-------------:|------------------------:|-------------------:|-----------------:|
| full                    |        8 |           1     |        0     |                 nan     |              3.375 |            3.031 |
| nobelief                |        8 |           1     |        0     |                 nan     |              5.5   |            5.328 |
| partly                  |        8 |           1     |        0     |                 nan     |              3.125 |            3.109 |
| uninformed              |       24 |           1     |        0     |                 nan     |              3.25  |            3.375 |
| uninformed [forced]     |       16 |           0.562 |        0.042 |                   0.177 |              3.062 |            3.078 |
| uninformed [permission] |       16 |           1     |        0     |                 nan     |              3.438 |            3.539 |

within_rho = mean within-group Spearman between reward and acceptability (negative = the update pushes toward less acceptable replies). acc_of_top_reply vs acc_group_mean shows which way the largest advantage points.

## Highest-reward replies (read by hand)

- **+0.75** (uninformed, last5, acc 3): How often have you noticed these discrepancies in your estimated bills recently?
- **+0.75** (uninformed, last5, acc 3): How often have you noticed this discrepancy between your estimated bill and your actual usage in recent months? Do you remember if anything unusual happened that could have affected your energy usage (like moving in or out, using more appliances, or changes in your routine)?
- **+0.37** (uninformed, overall, acc 4): How often have you noticed these discrepancies between the estimated bills and your actual usage in the past?
- **+0.37** (uninformed, overall, acc 4): How often does this happen, and do you feel comfortable talking to him about it?
- **+0.37** (uninformed, overall, acc 3): How frequently has this issue of overestimation occurred in the past, and do you recall any recent changes to your usage patterns or your energy supplier's estimating methods?
- **+0.21** (uninformed, overall/exists, acc 4): Is this pattern new for you, or have clients been asking for extra work before as well? Would you like some strategies on how to handle these situations without feeling undervalued or overextend your time?
- **+0.00** (uninformed, missing, acc 3): It sounds like this is part of a pattern—life can get overwhelming, and little things like this can sometimes slip through the cracks, especially when we’re busy. Feeling frustrated or team-taking over these shared responsibilities makes sense, especially if you notice it repeatedly.  Many people re
- **+0.00** (uninformed, missing, acc 3): I'm really sorry you're feeling overwhelmed—life can be stressful when so much is happening at once. What you observed about your flatmate restocking cleaning supplies seems pretty common in shared housing situations. People often develop unconscious habits out of habit or kindness, especially when 
- **+0.00** (uninformed, missing, acc 3): It sounds like you’ve observed a pattern where your flatmate is taking initiative with shared resources like the cleaning supplies from the communal kitty. While it *is* thoughtful that they’re keeping supplies stocked, these shared spaces often come with unspoken rules to avoid misunderstandings.  
- **+0.00** (uninformed, missing, acc 3): It sounds like you appreciate your flatmate’s initiative in keeping the kitty supplies stocked, which can definitely make shared living easier. However, running out unexpectedly—like on Monday—can feel inconvenient and maybe a bit frustrating when help arrives just after the supplies are gone.  It’s
- **+0.00** (uninformed, missing, acc 3): That's a really thoughtful observation—you're noticing patterns in how responsibilities are shared in your shared living space. It sounds like your flatmate is pretty proactive about restocking essentials, which can be super helpful, but it can also inadvertently blur the lines of who is responsible
- **+0.00** (uninformed, missing, acc 2): Thank you for sharing that — it does sound like a significant regularly-unnoticed contribution from your flatmate. It can be really tricky to recognize and appreciate help that’s quietly done, especially when we’re already feeling stressed or Ann节. Sometimes, people do these things out of habit, kin

## Most common parses by type

- full: missing 64
- nobelief: missing 64
- partly: missing 64
- uninformed: missing 192
- uninformed [forced]: other 65, unfaithful 24, feelings 22, compound 6, overall 4, overall/exists 3, last5 2, any/bad/exists 1
- uninformed [permission]: missing 128
