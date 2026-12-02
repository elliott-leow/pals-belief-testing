"""Exit 0 if seed 0 of the kind head start passed the rule of REBUILD 22.30 D1 (more seeds are then worth their hours)."""
import json
import sys

R = "data/belief/private/v71/exp_policy_wm/Olmo-3-7B-Instruct/v71_letters_c73t/softk_d_anchor/result.json"
try:
    s = json.load(open(R))["summary"]
except FileNotFoundError:
    print("gate: no result"); sys.exit(1)
ok = s["J"] > 0.271 and s.get("J_minus_type_ci", [-1])[0] > 0
print(f"gate: J {s['J']:.3f}, J minus the question-type policy {s.get('J_minus_type')} {s.get('J_minus_type_ci')}: {'more seeds' if ok else 'no more seeds'}"); sys.exit(0 if ok else 1)
