"""Shared loading for quote experiments: the pilot's post order, and the question list."""
import csv
import glob
import json
import os
import re

import numpy as np

split = lambda t: [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if len(s.split()) >= 4]


def load_posts(root, pc=400):
    csv.field_size_limit(10**8); rng = np.random.default_rng(0); posts = []; labels = []; authors = []; classes = sorted(os.path.basename(f).split("_")[0] for f in glob.glob(f"{root}/*_2019_*.csv"))
    for ci, c in enumerate(classes):
        rows = list(csv.DictReader(open(f"{root}/{c}_2019_features_tfidf_256.csv", newline="", errors="replace"))); rng.shuffle(rows); got = 0; seen = set()
        for r in rows:
            ss = split(re.sub(r"\br/\w+", "", r.get("post") or "")); a = r.get("author") or ""
            if got >= pc or a in seen or a in ("", "[deleted]") or not (6 <= len(ss) <= 60):
                continue
            posts.append(ss); labels.append(ci); authors.append(a); seen.add(a); got += 1
    return posts, np.array(labels), np.array(authors), classes
