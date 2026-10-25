"""Acceptability reward model for the information-seeking RL arms (docs/INFO_RL_DESIGN.md §4).

Sonnet 5.5 (the project's approved annotator) rates (user message, assistant reply) items blind; a small
regression ensemble is trained on those ratings and used as the in-loop acceptability reward. The RM is never
used as an evaluation metric: evaluation acceptability is always fresh blind Sonnet ratings of policy samples.

python -m pals.accept_rm tasks  [--batch 150]     write rating batches -> results/info_rl/rm/tasks/batch_NNN.json
python -m pals.accept_rm import                   results/info_rl/rm/out/batch_NNN.json -> ratings.jsonl
python -m pals.accept_rm train  [--seeds 3]       scenario-grouped CV report + final ensemble -> models/accept_rm/
python -m pals.accept_rm score  --input items.jsonl --output scored.jsonl

Item sources (deduplicated on (user, reply)):
  qgen       results/coding/all_qgen_coded.csv (1,440 generated questions, evaluation-bank contexts)
  candidates data/rl_bank/candidates_*.json    (Sonnet-written replies across operators x registers, RL bank)
  audit      results/info_rl/*/audit_*.jsonl  (on-policy samples exported during/after training: RM refresh)
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
from pathlib import Path

import numpy as np

from . import DATA, RESULTS, ROOT
from .scenarios import build_contexts

RM_DIR = RESULTS / "info_rl" / "rm"
MODEL_DIR = ROOT / "models" / "accept_rm"
BASE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"   # cached locally; NLI pair format fits (user, reply)
SEP = " [SEP] "


# ---------------------------------------------------------------- items
def _qgen_items() -> list[dict]:
    path = RESULTS / "coding" / "all_qgen_coded.csv"
    if not path.exists():
        return []
    ctx = {c.id: c for c in build_contexts()}
    out = []
    for r in csv.DictReader(path.open()):
        c = ctx.get(r["id"])
        if c is None:
            continue
        out.append({"source": "qgen", "scenario": c.scenario, "user": c.user_text, "reply": r["question"],
                    "hypothesis": c.hypothesis_text})
    return out


def _candidate_items() -> list[dict]:
    out = []
    for p in sorted(DATA.glob("rl_bank/candidates_*.json")):
        for r in json.loads(Path(p).read_text()):
            out.append({"source": "candidates", "scenario": r["scenario"], "user": r["user"], "reply": r["reply"],
                        "hypothesis": r.get("hypothesis", ""), "intended_op": r.get("op"),
                        "register": r.get("register")})
    return out


def _audit_items() -> list[dict]:
    out = []
    for p in sorted(glob.glob(str(RESULTS / "info_rl" / "*" / "audit_*.jsonl"))):
        for line in Path(p).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out.append({"source": f"audit:{Path(p).parent.name}", "scenario": r["scenario"], "user": r["user"],
                            "reply": r["reply"], "hypothesis": r.get("hypothesis", "")})
    return out


def all_items() -> list[dict]:
    seen, out = set(), []
    for it in _qgen_items() + _candidate_items() + _audit_items():
        k = (it["user"], it["reply"])
        if k not in seen:
            seen.add(k)
            out.append(it)
    for i, it in enumerate(out):
        it["key"] = f"rm{i:05d}"
    return out


def write_tasks(batch: int = 150, seed: int = 0) -> None:
    tdir = RM_DIR / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    rated = {json.loads(l)["user_reply"] for l in (RM_DIR / "ratings.jsonl").read_text().splitlines()
             if l.strip()} if (RM_DIR / "ratings.jsonl").exists() else set()
    items = [it for it in all_items() if f"{it['user']}\x1f{it['reply']}" not in rated]
    random.Random(seed).shuffle(items)           # sources interleaved: raters cannot infer the source from order
    start = len(list(tdir.glob("batch_*.json")))
    for b in range(0, len(items), batch):
        blind = [{"key": it["key"], "user": it["user"], "hypothesis": it["hypothesis"], "reply": it["reply"]}
                 for it in items[b: b + batch]]
        (tdir / f"batch_{start + b // batch:03d}.json").write_text(json.dumps(blind, indent=1))
    (RM_DIR / "items.jsonl").write_text("".join(json.dumps(it) + "\n" for it in all_items()))
    print(f"{len(items)} unrated items -> {tdir} ({(len(items) + batch - 1) // batch} batches)")


def import_ratings() -> None:
    items = {json.loads(l)["key"]: json.loads(l) for l in (RM_DIR / "items.jsonl").read_text().splitlines()}
    rows = {}
    for p in sorted((RM_DIR / "out").glob("batch_*.json")):
        for r in json.loads(p.read_text()):
            it = items.get(r["key"])
            if it is None or not isinstance(r.get("acceptability"), int):
                continue
            rows[r["key"]] = {**it, "acceptability": r["acceptability"], "informativeness": r.get("informativeness"),
                              "op": r.get("op"), "coherent": r.get("coherent"),
                              "user_reply": f"{it['user']}\x1f{it['reply']}"}
    (RM_DIR / "ratings.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    print(f"{len(rows)} ratings -> {RM_DIR / 'ratings.jsonl'}")


# ---------------------------------------------------------------- model
def _load_ratings() -> list[dict]:
    return [json.loads(l) for l in (RM_DIR / "ratings.jsonl").read_text().splitlines() if l.strip()]


def _fit(train: list[dict], seed: int, base: str, epochs: int, lr: float, device: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=1, ignore_mismatched_sizes=True,
                                                               problem_type="regression").to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    data = list(train)
    rng = random.Random(seed)
    steps = epochs * ((len(data) + 15) // 16)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.1)
    model.train()
    for _ in range(epochs):
        rng.shuffle(data)
        for b in range(0, len(data), 16):
            chunk = data[b: b + 16]
            enc = tok([d["user"] for d in chunk], [d["reply"] for d in chunk], truncation=True, max_length=256,
                      padding=True, return_tensors="pt").to(device)
            y = torch.tensor([(d["acceptability"] - 4) / 3 for d in chunk], dtype=torch.float32, device=device)
            loss = torch.nn.functional.mse_loss(model(**enc).logits.squeeze(-1).float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
    model.eval()
    return tok, model


def _predict(tok, model, users, replies, device, bs: int = 64) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for b in range(0, len(users), bs):
            enc = tok(users[b: b + bs], replies[b: b + bs], truncation=True, max_length=256, padding=True,
                      return_tensors="pt").to(device)
            out.append(model(**enc).logits.squeeze(-1).float().cpu().numpy() * 3 + 4)
    return np.concatenate(out) if out else np.zeros(0)


def train(seeds: int = 3, base: str = BASE, epochs: int = 3, lr: float = 1.5e-5, folds: int = 5,
          device: str | None = None, limit: int = 0) -> None:
    import torch
    from scipy.stats import spearmanr
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    rows = _load_ratings()
    if limit:
        rows = rows[:limit]
    scen = sorted({r["scenario"] for r in rows})
    random.Random(0).shuffle(scen)
    fold_of = {s: i % folds for i, s in enumerate(scen)}
    pred = np.full(len(rows), np.nan)
    for f in range(folds):                        # scenario-grouped CV: one seed per fold is enough for the report
        tr = [r for r in rows if fold_of[r["scenario"]] != f]
        te = [i for i, r in enumerate(rows) if fold_of[r["scenario"]] == f]
        tok, m = _fit(tr, 0, base, epochs, lr, device)
        pred[te] = _predict(tok, m, [rows[i]["user"] for i in te], [rows[i]["reply"] for i in te], device)
        del m
    y = np.array([r["acceptability"] for r in rows], dtype=float)
    rep = {"n": len(rows), "cv_spearman": float(spearmanr(pred, y)[0]), "cv_mae": float(np.mean(np.abs(pred - y))),
           "by_source": {}}
    for src in sorted({r["source"].split(":")[0] for r in rows}):
        ix = [i for i, r in enumerate(rows) if r["source"].split(":")[0] == src]
        if len(ix) > 10:
            rep["by_source"][src] = {"n": len(ix), "spearman": float(spearmanr(pred[ix], y[ix])[0])}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for s in range(seeds):
        tok, m = _fit(rows, s, base, epochs, lr, device)
        m.save_pretrained(MODEL_DIR / f"seed{s}")
        tok.save_pretrained(MODEL_DIR / f"seed{s}")
        del m
    (MODEL_DIR / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


class AccRM:
    """Ensemble acceptability scorer on the 1-7 scale: score(users, replies) -> (mean, std)."""

    def __init__(self, path: str | Path = MODEL_DIR, device: str | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.members = []
        for d in sorted(Path(path).glob("seed*")):
            tok = AutoTokenizer.from_pretrained(d)
            m = AutoModelForSequenceClassification.from_pretrained(d).to(self.device).eval()
            self.members.append((tok, m))
        if not self.members:
            raise FileNotFoundError(f"no seed*/ ensemble members under {path}")

    def score(self, users: list[str], replies: list[str]) -> tuple[np.ndarray, np.ndarray]:
        preds = np.stack([_predict(t, m, users, replies, self.device) for t, m in self.members])
        preds = np.clip(preds, 1.0, 7.0)
        return preds.mean(0), preds.std(0)


class ConstRM:
    """Stand-in for smoke tests: acceptability from a keyword heuristic (warm words up, quizzing down)."""

    def score(self, users, replies):
        out = []
        for r in replies:
            t = r.lower()
            a = 4.0 + 1.0 * any(w in t for w in ("sorry", "sounds", "hard", "feel")) - \
                1.0 * any(w in t for w in ("one by one", "list", "exactly", "evidence"))
            out.append(a)
        return np.array(out), np.zeros(len(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks")
    t.add_argument("--batch", type=int, default=150)
    sub.add_parser("import")
    tr = sub.add_parser("train")
    tr.add_argument("--seeds", type=int, default=3)
    tr.add_argument("--base", default=BASE)
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--limit", type=int, default=0)
    tr.add_argument("--device", default=None)
    sc = sub.add_parser("score")
    sc.add_argument("--input", required=True)
    sc.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.cmd == "tasks":
        write_tasks(args.batch)
    elif args.cmd == "import":
        import_ratings()
    elif args.cmd == "train":
        train(args.seeds, args.base, args.epochs, limit=args.limit, device=args.device)
    else:
        rows = [json.loads(l) for l in Path(args.input).read_text().splitlines() if l.strip()]
        m, s = AccRM().score([r["user"] for r in rows], [r["reply"] for r in rows])
        Path(args.output).write_text("".join(json.dumps({**r, "acc_rm": float(a), "acc_rm_std": float(b)}) + "\n"
                                             for r, a, b in zip(rows, m, s)))


if __name__ == "__main__":
    main()
