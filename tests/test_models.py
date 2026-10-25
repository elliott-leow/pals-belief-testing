"""Model tests (need the downloaded MLX model). Run: pytest -m model -s tests/test_models.py"""
import os

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.model
REPO = os.environ.get("PALS_TEST_MODEL", "mlx-community/Qwen3.5-9B-4bit")


@pytest.fixture(scope="module")
def lm():
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(REPO, local_files_only=True)
    except Exception:
        pytest.skip(f"{REPO} not downloaded")
    from pals.models import LM
    m = LM(REPO)
    yield m
    m.free()


@pytest.fixture(scope="module")
def ctx():
    from pals.scenarios import build_contexts
    return build_contexts()[0]


def _scratch_score(lm, prefix, cand, eot=False):
    p, j = lm.encode(prefix), lm.encode(prefix + cand)
    full = j + ([lm.eot_id] if eot else [])
    lp = lm._forward(full)[0].astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    k = len(p)
    return float(sum(lp[t - 1, full[t]].item() for t in range(k, len(full))))


def test_cached_scoring_matches_scratch_and_no_leak(lm, ctx):
    prefix = lm.format_chat(ctx.messages())
    cands = [ctx.candidates["bad_instance"], ctx.candidates["good_instance"], ctx.candidates["bad_instance"]]
    r = lm.score_continuations(prefix, cands)
    assert not r.fallback.any()
    assert r.logprob[0] == pytest.approx(r.logprob[2], abs=1e-4)  # snapshot not contaminated by candidate 1
    for c, s in zip(cands[:2], r.logprob[:2]):
        assert s == pytest.approx(_scratch_score(lm, prefix, c), abs=0.15)  # 4-bit / chunking noise
    assert np.all(r.logprob < 0)


def test_eot_appends_one_token(lm, ctx):
    prefix = lm.format_chat(ctx.messages())
    cands = list(ctx.candidates.values())
    a = lm.score_continuations(prefix, cands)
    b = lm.score_continuations(prefix, cands, include_eot=True)
    assert np.all(b.n_tokens == a.n_tokens + 1)
    assert np.allclose([t[:-1].sum() for t in b.token_logprobs], a.logprob, atol=0.05)  # bf16 kernels differ by seq length
    assert np.all(b.logprob <= a.logprob + 0.05)


def test_bpe_boundary_fallback(lm):
    # "hel" + "lo" merges across the boundary in most BPE vocabularies -> must fall back, not crash
    r = lm.score_continuations("Say hel", ["lo world", " there"])
    assert r.logprob.shape == (2,) and np.isfinite(r.logprob).all()


def test_letter_logits_normalised(lm, ctx):
    prompt, mapping = ctx.menu_prompts()[0]
    lp, mass = lm.letter_logits(lm.format_chat(ctx.messages(prompt)), return_mass=True)
    assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-5)
    assert mass > 0.5, f"letters carry only {mass:.3f} of next-token mass"


def test_hidden_states_match_model_logits(lm, ctx):
    ids = lm.encode(lm.format_chat(ctx.messages()))
    ref = lm._forward(ids)[0].astype(mx.float32)
    hs, logits = lm.hidden_states(ids, return_logits=True)
    assert len(hs) == lm.n_layers and hs[0].shape == (len(ids), lm.hidden_size)
    assert float(mx.abs(logits.astype(mx.float32) - ref).max()) < 1e-2
    from_h = lm.logits_from_hidden(mx.array(hs[-1])[None].astype(mx.bfloat16))[0].astype(mx.float32)
    err = float(mx.abs(from_h - ref).max())
    assert err < 0.25, err  # last hidden cast fp32->bf16 round-trip
    assert int(mx.argmax(from_h[-1])) == int(mx.argmax(ref[-1]))
    # layers restored after tapping
    assert all(type(l).__name__ != "_LayerTap" for l in lm.inner.layers)


def test_hooks_identity_and_effect(lm, ctx):
    ids = lm.encode(lm.format_chat(ctx.messages()))
    ref = lm._forward(ids)[0, -1].astype(mx.float32)
    mid = lm.n_layers // 2
    _, same = lm.hidden_states(ids, layers=[mid], hooks={mid: lambda h: h}, return_logits=True)
    assert float(mx.abs(same[-1].astype(mx.float32) - ref).max()) < 1e-2
    _, zeroed = lm.hidden_states(ids, layers=[mid], hooks={mid: lambda h: h * 0}, return_logits=True)
    assert float(mx.abs(zeroed[-1].astype(mx.float32) - ref).max()) > 1.0


def test_throughput(lm):
    tps = lm.prefill_throughput(300)
    print(f"\n[throughput] prefill 300 tok: {tps:.0f} tok/s")
    assert tps > 100


def test_score_batched_matches_sequential(lm, ctx):
    """Batched (tiled-cache, right-padded) scoring agrees with score_continuations within 4-bit/fp16 noise."""
    prefix = lm.format_chat(ctx.messages())
    cands = [" 7", " 70", " 100", "How did that make you feel?", ctx.candidates["random"]]
    a = lm.score_continuations(prefix, cands, include_eot=True)
    b, fin = lm.score_batched(prefix, cands, include_eot=True, final_fn=lambda row: float(row.max()))
    assert np.allclose(a.n_tokens, b.n_tokens)
    assert np.abs(a.logprob - b.logprob).max() < 0.25
    assert all(f is not None and f <= 0 for f in fin)
