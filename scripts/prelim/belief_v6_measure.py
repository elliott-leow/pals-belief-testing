"""Exact measurements on the v6 prototype worlds (scripts/prelim/belief_v6_proto.py). Code only, no LLM.

Per configuration, in bits:
- adaptive gap (training worlds): J* (adaptive, 3 questions) minus the best fixed set of 3 questions; greedy share.
- Delta_OOD = J_test(pi*_test) - J_test(pi*_train): the opportunity beyond transferring the training-optimal policy.
  Both policies ask from the same menu and see the same answers.
- Decision changes: along pi*_test's tree in held-out worlds, the probability-weighted share of decision points where
  pi*_train picks a different question, and the bits lost there (Q_test of the best question minus Q_test of
  pi*_train's choice).
- Observability: following pi*_train's questions under a 50/50 mixture of training and held-out people,
  I(region; answers) in bits (at most 1), and the chance a MAP guess of the region is right.
- Belief-estimation gap: along pi*_train's tree in held-out worlds, E[KL(p_test(Z | answers) || p_train(Z | answers))]
  in bits. It measures how wrong a posterior learned on training people would be on held-out people, even where the
  question choice transfers.
Usage: belief_v6_measure.py OUT_JSON
"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from belief_v6_proto import EXTREME, H, Planner, build, evaluate  # noqa: E402

CONFIGS = [((0.45, 0.25, 0.30), 0.7), ((0.45, 0.25, 0.30), 0.3), ((0.25, 0.45, 0.30), 0.7), ((0.25, 0.45, 0.30), 0.3),
           ((0.30, 0.30, 0.40), 0.7), ((0.30, 0.30, 0.40), 0.3)]


def best_fixed(P, n=3):
    J0 = P.J0; M = J0.sum(); h0 = H(J0, P.Z); best = 0.0
    for qs in itertools.combinations(P.keys, n):
        js = [J0]
        for q in qs:
            js = [j * P.Q[q][a] for j in js for a in range(P.Q[q].shape[0])]
        best = max(best, h0 - sum(j.sum() / M * H(j, P.Z) for j in js if j.sum() > 1e-15))
    return best


def changes(train, test, hist, depth, w):
    """Walk pi*_test's tree under the test model; return (weighted decision points, weighted changed, weighted loss)."""
    if depth == 0:
        return 0.0, 0.0, 0.0
    qt = test.qvals(hist, depth); a_test = max(qt, key=qt.get); qr = train.qvals(hist, depth); a_train = max(qr, key=qr.get)
    pts, ch, loss = w, w * (a_train != a_test), w * (qt[a_test] - qt[a_train])
    J = test.joint(hist); M = J.sum()
    for a in range(test.Q[a_test].shape[0]):
        ma = (J * test.Q[a_test][a]).sum()
        if ma > 1e-15:
            p, c, l = changes(train, test, hist + ((a_test, a),), depth - 1, w * ma / M)
            pts, ch, loss = pts + p, ch + c, loss + l
    return pts, ch, loss


def leaves(policy, true, hist, depth, w):
    """Answer sequences reached by policy's own plan, with their probability under `true`."""
    if depth == 0:
        return [(hist, w)]
    qv = policy.qvals(hist, depth); q = max(qv, key=qv.get); J = true.joint(hist); M = J.sum(); out = []
    for a in range(true.Q[q].shape[0]):
        ma = (J * true.Q[q][a]).sum()
        if ma > 1e-15:
            out += leaves(policy, true, hist + ((q, a),), depth - 1, w * ma / M)
    return out


def main(out):
    rows = []
    for p_loc, p_rec in CONFIGS:
        G, tr, Z, p, Q = build(p_loc, p_rec); ext = np.array(EXTREME)[tr]
        pt, ph = p * (ext <= 1), p * (ext >= 2)
        Ptr, Pho = Planner(pt, Q, Z), Planner(ph, Q, Z)
        Pmix = Planner(0.5 * pt / pt.sum() + 0.5 * ph / ph.sum(), Q, Z)
        jstar = max(Ptr.qvals((), 3).values()); jfix = best_fixed(Ptr); jgreedy = evaluate(Ptr, Ptr, (), 3, greedy=True)
        j_test_opt = max(Pho.qvals((), 3).values()); j_test_train = evaluate(Ptr, Pho, (), 3)
        pts, ch, loss = changes(Ptr, Pho, (), 3, 1.0)
        # observability of the region along pi*_train's questions, under a 50/50 mixture
        region = (ext >= 2).astype(int); mi = 0.0; acc = 0.0; h_reg = 1.0
        for hist, w in leaves(Ptr, Pmix, (), 3, 1.0):
            J = Pmix.joint(hist); post = np.bincount(region, weights=J, minlength=2); post = post / post.sum()
            hr = -(post[post > 0] * np.log2(post[post > 0])).sum(); mi += w * (h_reg - hr); acc += w * post.max()
        # belief-estimation gap: posterior learned on training people vs the correct one on held-out people
        kl = 0.0
        for hist, w in leaves(Ptr, Pho, (), 3, 1.0):
            a = np.bincount(Z, weights=Pho.joint(hist), minlength=18); b = np.bincount(Z, weights=Ptr.joint(hist), minlength=18)
            a, b = a / a.sum(), b / max(b.sum(), 1e-300); m = a > 0
            kl += w * float((a[m] * np.log2(a[m] / np.maximum(b[m], 1e-300))).sum())
        r = {"p_loc": p_loc, "p_rec": p_rec, "J_star_train": jstar, "J_fixed_train": jfix, "adaptive_gap_bits": jstar - jfix,
             "adaptive_gap_rel": 1 - jfix / jstar, "greedy_share": jgreedy / jstar, "J_test_opt": j_test_opt, "J_test_train_policy": j_test_train,
             "delta_ood_bits": j_test_opt - j_test_train, "delta_ood_rel": 1 - j_test_train / j_test_opt,
             "decision_changes_share": ch / pts, "bits_lost_per_changed_decision": loss / ch if ch > 0 else 0.0,
             "observability_MI_bits": mi, "region_MAP_accuracy": acc, "belief_KL_bits": kl}
        rows.append(r)
        print(f"{p_loc} rec {p_rec}: J*={jstar:.3f} fixed={jfix:.3f} gap {r['adaptive_gap_bits']:.3f} bits ({r['adaptive_gap_rel']:.1%}); "
              f"Delta_OOD {r['delta_ood_bits']:.3f} bits ({r['delta_ood_rel']:.1%}); decisions changed {r['decision_changes_share']:.0%}, "
              f"{r['bits_lost_per_changed_decision']:.3f} bits each; region MI {mi:.3f} bits, MAP acc {acc:.0%}; belief KL {kl:.3f} bits", flush=True)
    keys = [k for k in rows[0] if k not in ("p_loc", "p_rec")]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1); print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
