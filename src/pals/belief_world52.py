"""Environment v5.2 (docs/BELIEF_REBUILD.md section 18): v5.1's World5 unchanged, with settings our data cannot ground
moved to the ends of their documented ranges on the side that favours adapting, chosen by the section-18 rule on a
development sweep (scripts/prelim/belief_v52_sweep.py). belief_world5.py stays frozen (FREEZE_v5_1.sha256).

Scripts pick the version from the environment variable BELIEF_VERSION ("5.1", the default, or "5.2"), so worker
processes started by multiprocessing see the same constants.
"""
import os
from dataclasses import replace

from .belief_world5 import Consts5

OVERRIDES = {}                     # filled by the section-18 rule
CONSTS52 = replace(Consts5(), **OVERRIDES)


def base_consts():
    v = os.environ.get("BELIEF_VERSION", "5.1")
    if v == "5.1":
        return Consts5()
    if v == "5.2":
        return CONSTS52
    raise ValueError(f"unknown BELIEF_VERSION {v!r}")
