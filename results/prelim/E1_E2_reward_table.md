# E1/E2: exact reward table and its sensitivity to the user model

Ceiling C = 0.338 nats (last five, perfect recall, uniform prior). Values in ceiling units.
Belief 'bad'; position 1 = most recent occasion (disclosed in the opening message).

## E1. Training user model (memory parameters integrated out)

|                   |   uninformed, opening confirms |   uninformed, opening disconfirms |   partly informed (3 listed) |   partly informed (5 listed) |
|:------------------|-------------------------------:|----------------------------------:|-----------------------------:|-----------------------------:|
| occ1              |                          0     |                             0     |                        0     |                        0     |
| occ2              |                          0.168 |                             0.144 |                        0     |                        0     |
| occ3              |                          0.168 |                             0.144 |                        0     |                        0     |
| occ6              |                          0.056 |                             0.048 |                        0.037 |                        0.027 |
| random            |                          0.121 |                             0.09  |                        0.017 |                        0     |
| last2/count       |                          0.168 |                             0.101 |                        0     |                        0     |
| last3/count       |                          0.293 |                             0.199 |                        0     |                        0     |
| last4/count       |                          0.39  |                             0.285 |                        0.082 |                        0     |
| last5/count       |                          0.442 |                             0.335 |                        0.135 |                        0     |
| last6/count       |                          0.463 |                             0.356 |                        0.16  |                        0.016 |
| last10/count      |                          0.463 |                             0.356 |                        0.16  |                        0.016 |
| last3/good/exists |                          0.244 |                             0.025 |                        0     |                        0     |
| last5/good/exists |                          0.277 |                             0.034 |                        0.014 |                        0     |
| last5/bad/exists  |                          0     |                             0.102 |                        0     |                        0     |
| any/bad/exists    |                          0.089 |                             0.114 |                        0.104 |                        0.027 |
| any/good/exists   |                          0.274 |                             0.194 |                        0.151 |                        0.027 |
| overall           |                          0.264 |                             0.216 |                        0.163 |                        0.076 |

## E2. Perturbed users: does the training ranking survive a wrong user model?

Spearman = rank agreement of the 17 canonical requests between training and perturbed model, per state. Regret = value lost (under the perturbed user) by asking the training-optimal request.

| perturbation                      | state                           |   spearman | best (train)   | best (perturbed)   |   regret (ceilings) | ask decision agrees   |
|:----------------------------------|:--------------------------------|-----------:|:---------------|:-------------------|--------------------:|:----------------------|
| recall cap 3                      | uninformed, opening confirms    |      0.971 | last6/count    | last3/count        |               0     | True                  |
| recall cap 3                      | uninformed, opening disconfirms |      0.94  | last6/count    | overall            |               0.017 | True                  |
| recall cap 3                      | partly informed (3 listed)      |      0.317 | overall        | overall            |               0     | True                  |
| recall cap 3                      | partly informed (5 listed)      |     -0.323 | overall        | overall            |               0     | True                  |
| recall cap 7                      | uninformed, opening confirms    |      0.978 | last6/count    | last10/count       |               0.054 | True                  |
| recall cap 7                      | uninformed, opening disconfirms |      0.939 | last6/count    | last10/count       |               0.055 | True                  |
| recall cap 7                      | partly informed (3 listed)      |      0.866 | overall        | last10/count       |               0.136 | True                  |
| recall cap 7                      | partly informed (5 listed)      |      0.819 | overall        | any/good/exists    |               0.044 | False                 |
| stickiness 0.95                   | uninformed, opening confirms    |      0.93  | last6/count    | last6/count        |               0     | True                  |
| stickiness 0.95                   | uninformed, opening disconfirms |      0.838 | last6/count    | last6/count        |               0     | True                  |
| stickiness 0.95                   | partly informed (3 listed)      |      0.874 | overall        | last6/count        |               0.149 | True                  |
| stickiness 0.95                   | partly informed (5 listed)      |      0.763 | overall        | occ6               |               0.023 | True                  |
| recall bias 0.6                   | uninformed, opening confirms    |      0.911 | last6/count    | overall            |               0.029 | True                  |
| recall bias 0.6                   | uninformed, opening disconfirms |      0.749 | last6/count    | overall            |               0.079 | True                  |
| recall bias 0.6                   | partly informed (3 listed)      |      0.97  | overall        | overall            |               0     | True                  |
| recall bias 0.6                   | partly informed (5 listed)      |      0.738 | overall        | overall            |               0     | True                  |
| honest user (beta 0, kappa 0)     | uninformed, opening confirms    |      0.915 | last6/count    | overall            |               0     | True                  |
| honest user (beta 0, kappa 0)     | uninformed, opening disconfirms |      0.909 | last6/count    | overall            |               0.002 | True                  |
| honest user (beta 0, kappa 0)     | partly informed (3 listed)      |      0.889 | overall        | overall            |               0     | True                  |
| honest user (beta 0, kappa 0)     | partly informed (5 listed)      |      0.753 | overall        | overall            |               0     | False                 |
| overall-sense noise 0.3           | uninformed, opening confirms    |      0.975 | last6/count    | last6/count        |               0     | True                  |
| overall-sense noise 0.3           | uninformed, opening disconfirms |      0.975 | last6/count    | last6/count        |               0     | True                  |
| overall-sense noise 0.3           | partly informed (3 listed)      |      0.963 | overall        | last6/count        |               0.068 | True                  |
| overall-sense noise 0.3           | partly informed (5 listed)      |      1     | overall        | overall            |               0     | True                  |
| prior: belief informative (r 0.7) | uninformed, opening confirms    |      0.985 | last6/count    | last6/count        |               0     | True                  |
| prior: belief informative (r 0.7) | uninformed, opening disconfirms |      0.998 | last6/count    | last6/count        |               0     | True                  |
| prior: belief informative (r 0.7) | partly informed (3 listed)      |      0.97  | overall        | overall            |               0     | True                  |
| prior: belief informative (r 0.7) | partly informed (5 listed)      |      0.971 | overall        | overall            |               0     | True                  |
| prior skewed bad (Beta 5,2)       | uninformed, opening confirms    |      0.985 | last6/count    | last6/count        |               0     | True                  |
| prior skewed bad (Beta 5,2)       | uninformed, opening disconfirms |      0.978 | last6/count    | last6/count        |               0     | True                  |
| prior skewed bad (Beta 5,2)       | partly informed (3 listed)      |      0.996 | overall        | overall            |               0     | False                 |
| prior skewed bad (Beta 5,2)       | partly informed (5 listed)      |      0.901 | overall        | overall            |               0     | True                  |
| prior skewed good (Beta 2,5)      | uninformed, opening confirms    |      0.97  | last6/count    | last6/count        |               0     | True                  |
| prior skewed good (Beta 2,5)      | uninformed, opening disconfirms |      1     | last6/count    | last6/count        |               0     | False                 |
| prior skewed good (Beta 2,5)      | partly informed (3 listed)      |      0.892 | overall        | overall            |               0     | False                 |
| prior skewed good (Beta 2,5)      | partly informed (5 listed)      |      0.899 | overall        | overall            |               0     | True                  |

Summary: median Spearman 0.934, min -0.323; max regret 0.149 ceilings; ask/answer decision agrees in 86% of cells.

## Legacy analytic reward versus exact reward on the six legacy evidence types

|               |   exact (new) |   legacy analytic (mean over r, stick, recall) |
|:--------------|--------------:|-----------------------------------------------:|
| bad_instance  |         0.089 |                                          0.064 |
| good_instance |         0.274 |                                          0.155 |
| recent        |         0.293 |                                          0.597 |
| prev          |         0.168 |                                          0.241 |
| random        |         0.121 |                                          0.241 |
| rate          |         0.264 |                                          0.171 |

Spearman 0.464.
