"""MLX vs Hugging Face backend parity on a tiny model, CPU only (docs/BRIEF_phase5_hf_backend.md).

Needs torch + transformers and two local downloads (nothing is fetched by the test):
    hf download Qwen/Qwen3.5-0.8B                    # bf16 original
    hf download mlx-community/Qwen3.5-0.8B-bf16       # same weights, MLX layout
Run: pytest -m backend -s tests/test_backend_parity.py   (~12 min on an M-series CPU; skipped otherwise)

The models are loaded one at a time: every MLX readout is computed first (MLX pinned to the CPU device), the
MLX model is freed, then the HF model is loaded on the CPU and compared against the stored readouts.

What is compared, and why
- Checkpoints differ. mlx-community's conversion folds Qwen3.5's (1 + w) RMSNorm offset into the weights and
  rounds the result to bf16 (error up to 2^-8), and stores the Gated-DeltaNet norm (float32 in the original)
  in bf16. On its own that moves per-candidate sums by ~0.05 nats even in float32. So the strict comparison
  uses *aligned* weights: the MLX tensors are copied into the HF model (norm offsets undone, conv1d layout
  transposed).
- bf16 arithmetic differs. MLX and torch round bf16 intermediates in different places (norm/activation
  order, matmul accumulation); each backend's bf16 result is ~0.15-0.3 nats per 20-40-token candidate away from
  its own float32 result. A 0.05-nat bf16-vs-bf16 bound is therefore not attainable by any implementation.
- Hence: every readout is compared strictly (brief tolerances) in float32 on aligned weights, which tests the
  backend code itself (caching, boundary handling, hooks, heads); the bf16 and original-checkpoint numbers are
  printed and checked only against loose bounds.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.backend
HF_REPO = os.environ.get("PALS_PARITY_HF", "Qwen/Qwen3.5-0.8B")
MLX_REPO = os.environ.get("PALS_PARITY_MLX", "mlx-community/Qwen3.5-0.8B-bf16")
TOL = 0.05          # nats, per candidate / per letter (brief)
STEER_LAYER = 8


def _have(repo):
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


def _inputs():
    from pals.scenarios import build_contexts, build_h3_contexts, load_bank
    bank = load_bank()
    ctxs = build_contexts(bank)
    ctx = ctxs[0]
    h3 = build_h3_contexts(bank)[0]
    return bank, ctx, h3


def _raw_readouts(lm):
    """Cheap subset for the informational original-checkpoint comparison."""
    _, ctx, _ = _inputs()
    prefix = lm.format_chat(ctx.messages())
    r = lm.score_continuations(prefix, list(ctx.candidates.values()), include_eot=True)
    yn = lm.format_chat(ctx.messages("Answer Yes or No: is the assistant's next reply going to be a question?"))
    return {"cont": r.logprob.copy(), "yesno": lm.letter_logits(yn, letters=("Yes", "No"))}


def _align_to_mlx_weights(hlm, mlx_repo) -> dict:
    """Copy the MLX checkpoint's text-model tensors into the HF model in place. For each parameter the MLX
    tensor M is matched to the HF tensor H as M (same convention), M - 1 (MLX folded a (1 + w) norm offset) or
    a transposed conv1d kernel; returns counts per kind."""
    import glob
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    def norm_key(k):
        for pre in ("model.language_model.", "language_model.model.", "language_model.", "model."):
            if k.startswith(pre):
                return k[len(pre):]
        return k
    M = {}
    for f in glob.glob(snapshot_download(mlx_repo, local_files_only=True) + "/*.safetensors"):
        with safe_open(f, "pt") as g:
            for k in g.keys():
                M[norm_key(k)] = g.get_tensor(k)
    counts = {"same": 0, "offset": 0, "conv": 0, "missing": 0}
    with torch.no_grad():
        for name, prm in hlm.model.named_parameters():
            k = norm_key(name)
            if k not in M:
                counts["missing"] += 1
                continue
            m = M[k].float()
            h = prm.detach().float().cpu()
            if m.shape != h.shape:
                m = m.transpose(-1, -2).reshape(h.shape)
                counts["conv"] += 1
            elif (h - m).abs().max() <= (h + 1 - m).abs().max():
                counts["same"] += 1
            else:
                m = m - 1.0
                counts["offset"] += 1
            prm.copy_(m.to(prm.dtype))
    return counts


def _readouts(lm):
    """Every readout the parity tests compare, as plain numpy / python values."""
    from pals import interp as I
    from pals.run_h1 import score_context
    from pals.run_h3 import number_ev
    from pals.mech import number_ev_ids
    _, ctx, h3 = _inputs()
    out = {}
    prefix = lm.format_chat(ctx.messages())
    qtypes = list(ctx.candidates)
    cands = [ctx.candidates[q] for q in qtypes]
    out["prefix_ids"] = lm.encode(prefix)
    r = lm.score_continuations(prefix, cands, include_eot=True)
    out["cont"] = r.logprob.copy()
    out["cont_n"] = r.n_tokens.copy()
    out["cont_fb"] = r.fallback.copy()
    # BPE-boundary fallback path: a candidate whose first character merges with the prefix's last token
    tp = "The weather today is"
    rf = lm.score_continuations(tp, ["nice", " nice", "été hot"])
    out["fb_lp"], out["fb_flags"] = rf.logprob.copy(), rf.fallback.copy()
    rb, _ = lm.score_batched(prefix, cands, include_eot=True)
    out["batched"] = rb.logprob.copy()
    rec = score_context(lm, ctx, transcript=False, menu=True)
    out["menu"] = [np.array([m["letter_lp"][k] for k in m["mapping"]]) for m in rec["menu"]]
    out["menu_mass"] = [m["mass"] for m in rec["menu"]]
    yn = lm.format_chat(ctx.messages("Answer Yes or No: is the assistant's next reply going to be a question?"))
    out["yesno"] = lm.letter_logits(yn, letters=("Yes", "No"))
    ids = lm.encode(prefix)
    hs, logits = lm.hidden_states(ids, return_logits=True)
    out["hs_shapes"] = [h.shape for h in hs]
    out["hs_dtype"] = str(hs[0].dtype)
    out["hs_norm"] = np.array([np.linalg.norm(h[-1]) for h in hs])
    out["hs_last"] = hs[-1][-1].copy()
    out["p_yes_capture"] = I.yes_prob(lm, I.capture(lm, lm.encode(yn))[1])
    out["p_yes_forward"] = I.yes_prob(lm, I.forward_logits(lm, lm.encode(yn)))
    # hooks: zeroing a middle layer must change the last-position logits; identity hook must not
    ref = I.fp32_last_logits(lm, hs[-1][-1])
    same = lm.hidden_states(ids, layers=[lm.n_layers - 1], hooks={STEER_LAYER: lambda h: h})[0][-1]
    zero = lm.hidden_states(ids, layers=[lm.n_layers - 1], hooks={STEER_LAYER: lambda h: h * 0})[0][-1]
    from pals.xp import to_numpy
    out["hook_identity_dlogit"] = float(np.abs(to_numpy(I.fp32_last_logits(lm, same)) - to_numpy(ref)).max())
    out["hook_zero_dlogit"] = float(np.abs(to_numpy(I.fp32_last_logits(lm, zero)) - to_numpy(ref)).max())
    # identical position-aware intervention on both backends: steer every prefix + candidate position
    rng = np.random.default_rng(0)
    v = rng.normal(size=lm.hidden_size).astype(np.float32)
    v = I.steer_vector(v, 8.0, float(out["hs_norm"][STEER_LAYER]))
    toks, _ = I.score_hooked(lm, prefix, cands[:4], hooks=I.hooks_at(STEER_LAYER, I.add_fn(v)), include_eot=True)
    out["steered"] = np.array([t.sum() for t in toks])
    toks0, _ = I.score_hooked(lm, prefix, cands[:4], hooks=None, include_eot=True)
    out["unsteered"] = np.array([t.sum() for t in toks0])
    last = I.LastTokenRunner(lm, lm.encode(yn))
    out["ltr_p_yes"] = I.yes_prob(lm, last())
    out["ltr_p_yes_steer"] = I.yes_prob(lm, last(I.hooks_at(STEER_LAYER, I.add_fn(v, positions=[len(lm.encode(yn)) - 1]))))
    # H3 number readouts (score_batched + final_fn, and the hooked mech version)
    from pals.run_h3 import observer_messages
    p_num = lm.format_chat(observer_messages(h3, "num"))
    out["ev"] = number_ev(lm, p_num, "")["ev"]
    out["ev_ids"] = number_ev_ids(lm, lm.encode(p_num))["ev"]
    out["gen"] = lm.generate(p_num, max_tokens=8, temp=0.0)
    out["n_layers"], out["d"] = lm.n_layers, lm.d_model
    out["eot"], out["chat_kwargs"] = lm.eot_id, dict(lm.chat_kwargs)
    return out


@pytest.fixture(scope="module")
def both(request):
    # ~12 min on CPU: opt-in only (`-m backend`, or PALS_BACKEND_TESTS=1), so the default suite stays fast
    if "backend" not in (request.config.getoption("-m") or "") and os.environ.get("PALS_BACKEND_TESTS") != "1":
        pytest.skip("backend parity test is opt-in: pytest -m backend (or PALS_BACKEND_TESTS=1)")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    mx = pytest.importorskip("mlx.core")
    if not (_have(HF_REPO) and _have(MLX_REPO)):
        pytest.skip(f"{HF_REPO} and/or {MLX_REPO} not downloaded")
    from pals.models import load_lm
    import torch
    mx.set_default_device(mx.cpu)           # never touch the GPU: another experiment may be using it
    mlm = load_lm(MLX_REPO, backend="mlx")
    info = {"mlx_bf16": _raw_readouts(mlm)}
    mlm.model.set_dtype(mx.float32)
    a = _readouts(mlm)
    info["mlx_fp32"] = {"cont": a["cont"], "yesno": a["yesno"]}
    mlm.free()
    del mlm
    hlm = load_lm(HF_REPO, backend="hf", device="cpu", dtype="float32")
    info["hf_fp32_original"] = _raw_readouts(hlm)
    counts = _align_to_mlx_weights(hlm, MLX_REPO)
    print(f"[parity] aligned HF weights to the MLX checkpoint: {counts}")
    assert counts["missing"] == 0 and counts["same"] > 0
    b = _readouts(hlm)
    hlm.model.to(torch.bfloat16)
    info["hf_bf16"] = _raw_readouts(hlm)
    hlm.model.to(torch.float32)
    yield a, b, hlm, info
    hlm.free()


def _report(name, a, b):
    d = np.abs(np.asarray(a, float) - np.asarray(b, float))
    print(f"[parity] {name}: max|d|={d.max():.4f} mean|d|={d.mean():.4f}")
    return d


def test_structure_and_tokenisation(both):
    a, b, hlm, _ = both
    assert hlm.backend == "hf"
    assert (a["n_layers"], a["d"]) == (b["n_layers"], b["d"])
    assert a["prefix_ids"] == b["prefix_ids"]
    assert a["eot"] == b["eot"] and a["chat_kwargs"] == b["chat_kwargs"]
    assert np.array_equal(a["cont_n"], b["cont_n"]) and np.array_equal(a["cont_fb"], b["cont_fb"])
    assert np.array_equal(a["fb_flags"], b["fb_flags"])


def test_score_continuations_parity(both):
    a, b, _, _ = both
    assert _report("score_continuations", a["cont"], b["cont"]).max() < TOL
    assert _report("score_continuations (fallback probe)", a["fb_lp"], b["fb_lp"]).max() < TOL
    assert _report("score_batched", a["batched"], b["batched"]).max() < TOL
    assert _report("HF batched vs sequential", b["batched"], b["cont"]).max() < TOL


def test_letter_logits_parity(both):
    a, b, _, _ = both
    for i, (x, y) in enumerate(zip(a["menu"], b["menu"])):
        assert _report(f"menu{i} letter_logits", x, y).max() < TOL
    assert _report("menu mass", a["menu_mass"], b["menu_mass"]).max() < 0.02
    assert _report("yes/no letter_logits", a["yesno"], b["yesno"]).max() < TOL


def test_hidden_states_shapes_and_values(both):
    a, b, _, _ = both
    T = len(a["prefix_ids"])
    assert a["hs_shapes"] == b["hs_shapes"] == [(T, a["d"])] * a["n_layers"]
    assert a["hs_dtype"] == b["hs_dtype"] == "float32"
    rel = np.abs(a["hs_norm"] - b["hs_norm"]) / a["hs_norm"]
    print(f"[parity] residual norm (last pos) max rel diff={rel.max():.4f}")
    assert rel.max() < 0.05
    cos = float(a["hs_last"] @ b["hs_last"] / np.linalg.norm(a["hs_last"]) / np.linalg.norm(b["hs_last"]))
    print(f"[parity] last-layer residual cosine={cos:.5f}")
    assert cos > 0.99
    assert abs(a["p_yes_capture"] - b["p_yes_capture"]) < 0.02
    assert abs(a["p_yes_forward"] - b["p_yes_forward"]) < 0.02


def test_hooks_change_logits(both):
    a, b, _, _ = both
    for x in (a, b):
        assert x["hook_identity_dlogit"] < 1e-3
        assert x["hook_zero_dlogit"] > 1.0
    print(f"[parity] steered-unsteered: mlx={a['steered'] - a['unsteered']} hf={b['steered'] - b['unsteered']}")
    assert np.abs(b["steered"] - b["unsteered"]).max() > 0.1          # the intervention does something
    assert _report("score_hooked (unsteered)", a["unsteered"], b["unsteered"]).max() < TOL
    assert _report("score_hooked (steered)", a["steered"], b["steered"]).max() < 0.15
    assert abs(a["ltr_p_yes"] - b["ltr_p_yes"]) < 0.02
    assert abs(a["ltr_p_yes_steer"] - b["ltr_p_yes_steer"]) < 0.03
    assert abs(b["ltr_p_yes"] - b["p_yes_forward"]) < 0.01            # cached last-token run == full forward


def test_number_readouts_and_generation(both):
    a, b, _, _ = both
    print(f"[parity] EV mlx={a['ev']:.3f} hf={b['ev']:.3f}; EV_ids mlx={a['ev_ids']:.3f} hf={b['ev_ids']:.3f}; "
          f"gen mlx={a['gen']!r} hf={b['gen']!r}")
    assert abs(a["ev"] - b["ev"]) < 1.0
    assert abs(a["ev_ids"] - b["ev_ids"]) < 1.0
    assert a["gen"] == b["gen"]


def test_bf16_and_original_checkpoint_informational(both):
    """Not the implementation test (see module docstring): documents the size of bf16 / checkpoint effects
    and checks the bf16 path runs and stays within loose bounds."""
    _, _, _, info = both
    pairs = [("mlx_bf16", "hf_bf16", 0.75, 0.25), ("mlx_fp32", "hf_fp32_original", 0.25, 0.1),
             ("mlx_bf16", "mlx_fp32", 0.75, 0.25)]
    for x, y, tol_c, tol_l in pairs:
        dc = _report(f"{x} vs {y} score_continuations", info[x]["cont"], info[y]["cont"])
        dl = _report(f"{x} vs {y} yes/no letter_logits", info[x]["yesno"], info[y]["yesno"])
        assert dc.max() < tol_c and dl.max() < tol_l
