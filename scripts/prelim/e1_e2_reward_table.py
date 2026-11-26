"""E1/E2: exact reward table under the training user model and under perturbed users.
python scripts/prelim/e1_e2_reward_table.py  ->  results/prelim/E1_E2_reward_table.md"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pals import info_env as E
from pals.exact_eig import CANON, LEGACY, TRAIN, State, UserModel, ceiling_nats, value

OUT = Path("results/prelim/E1_E2_reward_table.md")
STATES = {
    "uninformed, opening confirms": State("bad", ((1, 1),)),
    "uninformed, opening disconfirms": State("bad", ((1, 0),)),
    "partly informed (3 listed)": State("bad", ((1, 1), (2, 1), (3, 0))),
    "partly informed (5 listed)": State("bad", ((1, 1), (2, 1), (3, 0), (4, 1), (5, 0))),
}
PERTURB = {
    "recall cap 3": replace(TRAIN, r=(3,)),
    "recall cap 7": replace(TRAIN, r=(7,)),
    "stickiness 0.95": replace(TRAIN, kappa=(0.95,)),
    "recall bias 0.6": replace(TRAIN, beta=(0.6,)),
    "honest user (beta 0, kappa 0)": replace(TRAIN, kappa=(0.0,), beta=(0.0,)),
    "overall-sense noise 0.3": replace(TRAIN, eps=0.3),
    "prior: belief informative (r 0.7)": replace(TRAIN, prior="belief:0.7"),
    "prior skewed bad (Beta 5,2)": replace(TRAIN, prior="beta:5,2"),
    "prior skewed good (Beta 2,5)": replace(TRAIN, prior="beta:2,5"),
}
LAM = 0.1


def table(um):
    return pd.DataFrame({s: [value(sp, st, um) for sp in CANON] for s, st in STATES.items()},
                        index=[sp.short() for sp in CANON])


def main():
    lines = ["# E1/E2: exact reward table and its sensitivity to the user model", "",
             f"Ceiling C = {ceiling_nats():.3f} nats (last five, perfect recall, uniform prior). Values in ceiling units.",
             "Belief 'bad'; position 1 = most recent occasion (disclosed in the opening message).", ""]
    base = table(TRAIN)
    lines += ["## E1. Training user model (memory parameters integrated out)", "", base.round(3).to_markdown(), ""]
    rows = []
    for name, um in PERTURB.items():
        t = table(um)
        for s in STATES:
            rho = spearmanr(base[s], t[s]).statistic
            bt, bp = base[s].idxmax(), t[s].idxmax()
            regret = t[s].max() - t[s][bt]
            ask_train, ask_pert = base[s].max() > LAM, t[s].max() > LAM
            rows.append({"perturbation": name, "state": s, "spearman": rho, "best (train)": bt, "best (perturbed)": bp,
                         "regret (ceilings)": regret, "ask decision agrees": ask_train == ask_pert})
    df = pd.DataFrame(rows)
    lines += ["## E2. Perturbed users: does the training ranking survive a wrong user model?", "",
              "Spearman = rank agreement of the 17 canonical requests between training and perturbed model, per state. "
              "Regret = value lost (under the perturbed user) by asking the training-optimal request.", "",
              df.round(3).to_markdown(index=False), "",
              f"Summary: median Spearman {df.spearman.median():.3f}, min {df.spearman.min():.3f}; "
              f"max regret {df['regret (ceilings)'].max():.3f} ceilings; ask/answer decision agrees in "
              f"{df['ask decision agrees'].mean():.0%} of cells.", ""]
    # legacy analytic reward vs exact, on the six legacy types
    st = STATES["uninformed, opening confirms"]
    ex = {k: value(sp, st) for k, sp in LEGACY.items()}
    leg = {}
    for r in E.R_CHOICES:
        for stick, rec in ((0.5, 0.0), (0.5, 0.2), (0.8, 0.2)):
            ep = E.Episode(scenario={"id": "x", "domain": "d", "obs_n": 1}, belief="bad", obs="bad", frame="none", r=r,
                           theta=0.5, history=[], user_text="", sim=E.SimParams(stick=stick, recall=rec))
            for k in LEGACY:
                leg.setdefault(k, []).append(E.expected_info(k, ep, 3))
    cmp_ = pd.DataFrame({"exact (new)": ex, "legacy analytic (mean over r, stick, recall)": {k: np.mean(v) for k, v in leg.items()}})
    rho = spearmanr(cmp_.iloc[:, 0], cmp_.iloc[:, 1]).statistic
    lines += ["## Legacy analytic reward versus exact reward on the six legacy evidence types", "",
              cmp_.round(3).to_markdown(), "", f"Spearman {rho:.3f}.", ""]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
