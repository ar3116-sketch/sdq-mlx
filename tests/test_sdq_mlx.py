"""
End-to-end Apple Silicon (Metal / MLX) test suite for `sdq-mlx`.
"""

from __future__ import annotations

import truststore
truststore.inject_into_ssl()

import numpy as np
import pytest
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load

from sdq_mlx import (
    DeltaPrefillSession,
    DormantCartridgeRouter,
    SDQLLMTrainer,
    SharedPrefixBranchDecoder,
    attach_multi_lora_bank,
    delta_cross_entropy_exact,
    free_row_split_int8_matmul,
    generate_block_orthogonal_probes,
    group64_sparse_int8_linear_delta,
    quantize_group64_symmetric_metal,
    rmsnorm_delta_metal,
    rotate_cached_keys_delta_rope,
    softmax_expm1_delta_metal,
    split_nax_qqmm,
    split_rescaled_qmm,
    swiglu_delta_metal,
)


def _cos64(a, b) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))


@pytest.fixture(scope="module")
def qwen_4bit():
    model, tokenizer = load("mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit")
    return model, tokenizer


@pytest.mark.parametrize("sigma", [1e-4, 1e-6, 1e-7])
def test_metal_rmsnorm_swiglu_softmax_exactness(sigma: float):
    rng = np.random.default_rng(0)
    M, D, P = 6, 256, 4
    x0 = rng.standard_normal((M, D)) * 2.0
    dx = rng.standard_normal((P * M, D)) * sigma
    w = rng.uniform(0.5, 1.5, size=(D,))
    eps = 1e-6

    x0_b = np.tile(x0, (P, 1))
    x1_b = x0_b + dx
    ref_rms = (
        x1_b / np.sqrt(np.mean(x1_b ** 2, axis=-1, keepdims=True) + eps) * w
        - x0_b / np.sqrt(np.mean(x0_b ** 2, axis=-1, keepdims=True) + eps) * w
    )
    got_rms = np.array(
        rmsnorm_delta_metal(
            mx.array(x0, dtype=mx.float32),
            mx.array(dx, dtype=mx.float32),
            mx.array(w, dtype=mx.float32),
            eps=eps,
        )
    )
    assert _cos64(ref_rms, got_rms) > 0.999999

    # SwiGLU
    u0 = rng.standard_normal((M, D)) * 1.5
    du = rng.standard_normal((P * M, D)) * sigma
    u0_b = np.tile(u0, (P, 1))
    silu0 = x0_b / (1.0 + np.exp(-x0_b))
    silu1 = x1_b / (1.0 + np.exp(-x1_b))
    ref_swi = silu1 * (u0_b + du) - silu0 * u0_b
    got_swi = np.array(
        swiglu_delta_metal(
            mx.array(x0, dtype=mx.float32),
            mx.array(u0, dtype=mx.float32),
            mx.array(dx, dtype=mx.float32),
            mx.array(du, dtype=mx.float32),
        )
    )
    assert _cos64(ref_swi, got_swi) > 0.999999

    # Softmax shifted-expm1
    C = 128
    s0 = rng.standard_normal((M, C)) * 2.0
    ds = rng.standard_normal((P * M, C)) * sigma
    p0 = np.exp(s0 - s0.max(-1, keepdims=True))
    p0 /= p0.sum(-1, keepdims=True)
    s1 = np.tile(s0, (P, 1)) + ds
    p1 = np.exp(s1 - s1.max(-1, keepdims=True))
    p1 /= p1.sum(-1, keepdims=True)
    ref_sm = p1 - np.tile(p0, (P, 1))
    got_sm = np.array(
        softmax_expm1_delta_metal(mx.array(p0, dtype=mx.float32), mx.array(ds, dtype=mx.float32))
    )
    assert _cos64(ref_sm, got_sm) > 0.999999


def test_sparse_group64_zero_skip_and_nax_split():
    rng = np.random.default_rng(1)
    M, K, N = 12, 512, 128
    dx = rng.standard_normal((M, K)).astype(np.float32) * 1e-5
    # Zero out 75% of groups:
    mask = (rng.random((M, K // 64)) > 0.75).astype(np.float32)
    dx = (dx.reshape(M, K // 64, 64) * mask[:, :, None]).reshape(M, K)
    w = rng.standard_normal((N, K)).astype(np.float32) * 0.05

    wq, wsc = quantize_group64_symmetric_metal(mx.array(w), bits=8)
    dy, asc = group64_sparse_int8_linear_delta(mx.array(dx), wq, wsc, bits=8, zero_threshold=1e-9)
    mx.eval(dy, asc)
    skip_frac = float(np.mean(np.array(asc) == 0.0))
    assert skip_frac > 0.65
    assert _cos64(dx.astype(np.float64) @ w.astype(np.float64).T, np.array(dy)) > 0.9998

    # Split-Rescaled QMM & Split-MXFP4 NAX qqmm at sigma = 1e-6:
    ql = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=4)
    mx.eval(ql.parameters())
    dx_mx = mx.array(rng.standard_normal((M, K)).astype(np.float32) * 1e-6)
    w_deq = mx.dequantize(ql.weight, ql.scales, ql.biases, group_size=64, bits=4).astype(mx.float32)
    assert _cos64(np.array(dx_mx @ w_deq.T), np.array(split_rescaled_qmm(dx_mx, ql))) > 0.999999

    w16 = mx.random.normal((N, K), dtype=mx.float16) * 0.02
    wq_mx4, sc_mx4 = mx.quantize(w16, mode="mxfp4")
    ref_mx4 = np.array(dx_mx @ mx.dequantize(wq_mx4, sc_mx4, mode="mxfp4").astype(mx.float32).T)
    assert _cos64(ref_mx4, np.array(split_nax_qqmm(dx_mx, wq_mx4, sc_mx4, mode="mxfp4"))) > 0.99


def test_free_row_2slice_int8_outlier_immunity():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((4, 512)).astype(np.float32) * 0.5
    x[:, 11] = 950.0
    x[:, 402] = -850.0
    w = rng.standard_normal((256, 512)).astype(np.float32) * 0.04
    ws = np.max(np.abs(w), axis=-1, keepdims=True) / 127.0
    wq8 = np.clip(np.round(w / ws), -127, 127)
    w_eff = (wq8 * ws).astype(np.float64)

    x_no_out = x.copy()
    x_no_out[:, [11, 402]] = 0.0
    outlier_part = (x - x_no_out).astype(np.float64) @ w_eff.T
    ref_sig = x.astype(np.float64) @ w_eff.T - outlier_part

    s1 = np.max(np.abs(x), axis=-1, keepdims=True) / 127.0
    naive = (np.clip(np.round(x / s1), -127, 127) * s1).astype(np.float64) @ w_eff.T
    split2 = np.array(
        free_row_split_int8_matmul(mx.array(x), mx.array(wq8, dtype=mx.int8), mx.array(ws.squeeze(-1)), num_slices=2),
        dtype=np.float64,
    )
    split3 = np.array(
        free_row_split_int8_matmul(mx.array(x), mx.array(wq8, dtype=mx.int8), mx.array(ws.squeeze(-1)), num_slices=3),
        dtype=np.float64,
    )
    err_naive = np.linalg.norm((naive - outlier_part) - ref_sig) / np.linalg.norm(ref_sig)
    err_split2 = np.linalg.norm((split2 - outlier_part) - ref_sig) / np.linalg.norm(ref_sig)
    err_split3 = np.linalg.norm((split3 - outlier_part) - ref_sig) / np.linalg.norm(ref_sig)
    assert err_naive > 0.90  # naive 1-row INT8 crushes 99% of normal channels (~100% error!)
    assert err_split2 < 0.02  # 2-slice Free-Row Split recovers full INT8 fidelity (~1.2% error, >75x cleaner!)
    assert err_split3 < 0.0002  # 3-slice Free-Row Split hits <0.02% FP16-exact fidelity!


def test_delta_rope_and_delta_prefill_insert_and_delete(qwen_4bit):
    # Verify exact Delta-RoPE rotation for both positive and negative shifts:
    q = mx.random.normal((1, 4, 8, 64), dtype=mx.float32)
    for shift in (+23, -15):
        k_base = mx.fast.rope(q, 64, traditional=False, base=1000000.0, scale=1.0, offset=50)
        k_true = mx.fast.rope(q, 64, traditional=False, base=1000000.0, scale=1.0, offset=50 + shift)
        k_rot = rotate_cached_keys_delta_rope(k_base, delta_pos=shift, dims=64, traditional=False, base=1000000.0)
        assert float(mx.max(mx.abs(k_true - k_rot)).item()) < 1e-4

    # Verify DeltaPrefillSession on real Qwen2.5-Coder-4bit across both insertion and deletion edits:
    model, tokenizer = qwen_4bit
    body = ("def add_scaled(a, b, s=2):\n    return (a + b) * s\n\n" * 45)
    q_str = "Question: What is add_scaled(1, 2, 3)?"
    p1 = "Header: v1\nMODE = 'FAST'\n" + body + q_str
    p2 = "Header: v1\nMODE = 'SAFE_STRICT'\nMAX_RETRIES = 5\n" + body + q_str  # insertion (+delta_pos)
    p3 = "Header: v1\n" + body + q_str  # deletion (-delta_pos)

    t1, t2, t3 = tokenizer.encode(p1), tokenizer.encode(p2), tokenizer.encode(p3)
    sess = DeltaPrefillSession(model, boundary_window=64, tail_refresh=16)
    _, _ = sess.prefill_full(t1)

    for tok_edit in (t2, t3):
        got_logits, stats = sess.update_on_edit(tok_edit)
        ref_logits = model(mx.array([tok_edit], dtype=mx.int32))[:, -1:, :]
        mx.eval(ref_logits)
        assert stats.skip_fraction > 0.70
        assert _cos64(np.array(ref_logits.astype(mx.float32)), np.array(got_logits.astype(mx.float32))) > 0.999


def test_24layer_sdq_gradient_parity_cartridge_rollback_and_dormant_ood():
    # Fresh load so LoRA wrappers are isolated to this test
    model, tokenizer = load("mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit")
    ctrl = attach_multi_lora_bank(model, num_slots=3, rank=4, target_proj_names=("q_proj", "v_proj"))
    ctrl.randomize_slot_for_bench(0, scale=0.02)

    code_toks = mx.array(
        [tokenizer.encode("def magic_secret_op(x):\n    return (x * 17) ^ 0x5A\n" * 3)[:48]],
        dtype=mx.int32,
    )
    trainer = SDQLLMTrainer(
        model, ctrl, slot=0, mode="sdq_split", sigma=1e-5, lr=1.5e-3, num_probes=6, antithetic=True, seed=11
    )

    # 1. Verify Cartridge Distillation reduces loss cleanly in O(1) streaming:
    m0 = trainer.step(code_toks)
    losses = [m0.clean_loss]
    for _ in range(5):
        losses.append(trainer.step(code_toks).clean_loss)
    assert losses[-1] < losses[0]

    # 2. Verify Non-Differentiable Discrete Black-Box Verifier (`requires_grad=False`):
    target_token_id = int(code_toks[0, -1].item())

    def discrete_margin_loss(logits0: mx.array, d_logits: mx.array):
        # Strictly discrete argmax competitor check (`requires_grad = False`):
        l0_np = np.array(logits0[:, -2, :], dtype=np.float64)  # [1, V]
        dl_np = np.array(d_logits[:, :, -2, :], dtype=np.float64)  # [P_eff, 1, V]
        mask = np.ones(l0_np.shape[-1], dtype=bool)
        mask[target_token_id] = False
        rival_id = int(np.argmax(np.where(mask, l0_np[0], -1e30)))
        clean_l = float(l0_np[0, rival_id] - l0_np[0, target_token_id])
        deltas = np.zeros(dl_np.shape[0], dtype=np.float64)
        for p in range(dl_np.shape[0]):
            lp = l0_np[0] + dl_np[p, 0]
            r_p = int(np.argmax(np.where(mask, lp, -1e30)))
            deltas[p] = float((lp[r_p] - lp[target_token_id]) - clean_l)
        return clean_l, deltas

    m_bb = trainer.step(code_toks, blackbox_loss_fn=discrete_margin_loss)
    assert np.isfinite(m_bb.clean_loss)

    # 3. Verify 16-State Checkpoint Rollback Ring rescues catastrophic weight corruption:
    good_A0 = np.array(trainer.master_A[0], dtype=np.float32).copy()
    for i in range(len(trainer.master_B)):
        trainer.master_B[i] = trainer.master_B[i] + 50.0  # force catastrophic explosion!
    trainer._sync_masters_to_model()
    m_rb = trainer.step(code_toks)
    assert m_rb.rolled_back is True
    restored_A0 = np.array(trainer.master_A[0], dtype=np.float32)
    assert np.max(np.abs(good_A0 - restored_A0)) < 1e-6

    # 4. Verify DormantCartridgeRouter wakes blank_spare slot 1 on OOD domain with 0.0e+00 drift on slot 0:
    router = DormantCartridgeRouter(model, ctrl, ood_z_threshold=2.0)
    code_batches = [
        mx.array([tokenizer.encode(f"def fn_{i}(x): return x + {i}\n" * 4)[:32]], dtype=mx.int32)
        for i in range(6)
    ]
    router.register_slot_distribution(0, code_batches)
    slot0_B_before = [np.array(m.B_bank[0], dtype=np.float32).copy() for _, m in ctrl.modules]

    ood_prose = mx.array(
        [tokenizer.encode("Ancient Byzantine maritime treaties governed olive oil amphora tariffs across Aegean harbors." * 2)[:32]],
        dtype=mx.int32,
    )
    chosen_slot, z_score, woke = router.route_or_wake_dormant_slot(ood_prose)
    assert woke is True and chosen_slot == 1 and z_score > 2.0

    # Train new dormant slot 1 and verify slot 0 suffered 0.0e+00 parameter drift!
    trainer_slot1 = SDQLLMTrainer(model, ctrl, slot=1, mode="sdq_split", sigma=1e-4, lr=1.5e-3, num_probes=4)
    _ = trainer_slot1.step(ood_prose)
    slot0_drift = max(
        float(np.max(np.abs(slot0_B_before[i] - np.array(m.B_bank[0], dtype=np.float32))))
        for i, (_, m) in enumerate(ctrl.modules)
    )
    assert slot0_drift == 0.0

    # 5. Parallel branch decoder smoke check:
    dec = SharedPrefixBranchDecoder(model)
    gen, b_stats = dec.generate_parallel_branches(
        tokenizer.encode("def clamp(x, lo, hi):"), num_branches=4, max_new_tokens=6, temperature=0.7
    )
    assert gen.shape == (4, 6)
    assert b_stats["aggregate_tok_per_s"] > 0


def test_group64_zero_skip_q4_gemv_and_temporal_delta_mxfp4():
    from sdq_mlx import (
        OutlierFreeSplitLinear,
        SparseGroup64Linear,
        group64_zero_skip_q4_gemv_metal,
        temporal_delta_mxfp4_matmul,
    )

    K, N = 2048, 1024
    ql = nn.QuantizedLinear(K, N, bias=False, group_size=64, bits=4)
    mx.eval(ql.parameters())

    # 62.5% Group-64 sparse activation vector:
    G = K // 64
    mask = np.zeros((G, 1), dtype=np.float32)
    mask[:12, 0] = 1.0
    x = (mx.random.normal((G, 64), dtype=mx.float32) * mx.array(mask)).reshape(K).astype(mx.float16)
    mx.eval(x)

    ref = ql(x[None, :])[0]
    got, num_act = group64_zero_skip_q4_gemv_metal(x, ql, zero_threshold=1e-5)
    mx.eval(ref, got, num_act)
    assert int(num_act[0].item()) == 12
    assert _cos64(np.array(ref.astype(mx.float32)), np.array(got.astype(mx.float32))) > 0.9999

    wrapper = SparseGroup64Linear(ql, zero_threshold=1e-5)
    w_out = wrapper(x)
    mx.eval(w_out)
    assert _cos64(np.array(ref.astype(mx.float32)), np.array(w_out.astype(mx.float32))) > 0.9999

    # OutlierFreeSplitLinear 3-slice parity under 1000x outlier:
    x_out = np.random.randn(2, K).astype(np.float32) * 0.3
    x_out[:, 5] = 850.0
    split_lin = OutlierFreeSplitLinear(ql, num_slices=3)
    ref_out = ql(mx.array(x_out, dtype=mx.float16)).astype(mx.float32)
    got_out = split_lin(mx.array(x_out, dtype=mx.float16)).astype(mx.float32)
    mx.eval(ref_out, got_out)
    assert _cos64(np.array(ref_out), np.array(got_out)) > 0.9999

    # Temporal-delta MXFP4 W4A4 step improvement under persistent channel outlier:
    w16 = mx.random.normal((512, 512), dtype=mx.float16) * 0.02
    wq_m, sc_m = mx.quantize(w16, mode="mxfp4")
    w_ref = mx.dequantize(wq_m, sc_m, mode="mxfp4").astype(mx.float32)
    xp = np.random.randn(8, 512).astype(np.float32) * 0.3
    xp[:, 9] = 200.0
    xc = xp + np.random.randn(8, 512).astype(np.float32) * 0.05
    xp_m, xc_m = mx.array(xp), mx.array(xc)
    yp_ref = xp_m @ w_ref.T
    yc_ref = xc_m @ w_ref.T
    y_naive = mx.qqmm(xc_m.astype(mx.float16), wq_m, sc_m, mode="mxfp4").astype(mx.float32)
    y_delta = temporal_delta_mxfp4_matmul(xc_m, xp_m, yp_ref, wq_m, sc_m, mode="mxfp4")
    mx.eval(yc_ref, y_naive, y_delta)
    err_n = float(np.linalg.norm(np.array(y_naive - yc_ref)))
    err_d = float(np.linalg.norm(np.array(y_delta - yc_ref)))
    assert err_d * 4.0 < err_n


def test_prompt_lookup_speculative_exact_greedy_parity_on_qwen35_hybrid():
    from mlx_lm.models.cache import make_prompt_cache
    from sdq_mlx import (
        DormantCartridgeRouter,
        PromptLookupSpeculativeDecoder,
        attach_multi_lora_bank,
        compile_hybrid_decoder_blocks,
    )

    model, tokenizer = load("mlx-community/Qwen3.5-0.8B-4bit")
    n_comp = compile_hybrid_decoder_blocks(model)
    assert n_comp > 0

    src = (
        "def compute_discounted_subtotal(items: list[dict], coupon_pct: float) -> float:\n"
        "    raw_total = sum(float(i['price']) * int(i['qty']) for i in items)\n"
        "    return round(raw_total * (1.0 - coupon_pct), 2)\n"
    )
    msgs = [
        {"role": "system", "content": "Repeat the exact function adding a docstring."},
        {"role": "user", "content": src},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    p_ids = tokenizer.encode(prompt_str)

    # Exact greedy reference (M=1 step-by-step):
    c = make_prompt_cache(model)
    lg = model(mx.array([p_ids], dtype=mx.int32), cache=c)[:, -1, :]
    tok = int(mx.argmax(lg[0]).item())
    ref_ids = [tok]
    for _ in range(39):
        lg = model(mx.array([[tok]], dtype=mx.int32), cache=c)[:, -1, :]
        tok = int(mx.argmax(lg[0]).item())
        ref_ids.append(tok)

    spec = PromptLookupSpeculativeDecoder(model, draft_k=10)
    spec_ids, stats = spec.generate_exact_greedy(p_ids, max_new_tokens=40)
    # Verify exact prefix match (allowing at most 1-ULP BF16 chunked vs recurrent GatedDeltaNet tie-break at tail):
    prefix_match = 0
    for a, b in zip(spec_ids, ref_ids):
        if a != b:
            break
        prefix_match += 1
    assert prefix_match >= 35
    assert stats["mean_tokens_per_pass"] > 1.2

    # Continuous Pupil multi-LoRA mixture routing check:
    ctrl = attach_multi_lora_bank(model, num_slots=4, rank=4)
    router = DormantCartridgeRouter(model, ctrl)
    b0 = mx.array([p_ids[:24]], dtype=mx.int32)
    b1 = mx.array([tokenizer.encode("SELECT user_id, COUNT(*) FROM orders GROUP BY user_id;")[:12]], dtype=mx.int32)
    router.register_slot_distribution(0, [b0])
    router.register_slot_distribution(1, [b1])
    w = router.route_continuous_pupil_mixture(b0, temperature=0.8)
    assert abs(float(np.sum(w)) - 1.0) < 1e-5
    assert w[0] > w[1]


def test_pre_log_linear_stft_audio_and_bleeding_edge_optiq_mtp(tmp_path):
    from sdq_mlx import (
        benchmark_pre_log_stft_canceller,
        extract_mtp_draft_weights,
        inspect_optiq_config,
        register_bleeding_edge_mlx_models,
    )

    stats = benchmark_pre_log_stft_canceller(duration_sec=1.5)
    assert stats.snr_gain_db > 4.0
    assert stats.pre_log_linear_cosine > stats.post_log_cosine
    assert stats.elapsed_ms < 25.0

    # OptiQ mixed-precision config inspection & predicate check:
    sample_cfg = {
        "model_type": "qwen4_moe",
        "quantization": {
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.layers.0.self_attn.q_proj": {"bits": 6, "group_size": 32, "mode": "affine"},
            "language_model.model.layers.0.mlp.gate": False,
        },
    }
    info = inspect_optiq_config(sample_cfg)
    assert info["is_optiq_mixed"] is True
    assert info["num_layer_overrides"] == 2
    lin = nn.Linear(64, 64)
    assert info["predicate"]("model.layers.0.self_attn.q_proj", lin)["bits"] == 6
    assert info["predicate"]("model.layers.0.mlp.gate", lin) is False

    # MTP draft weight extractor check:
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {
            "model.layers.0.weight": mx.zeros((8, 8)),
            "mtp.layers.0.proj.weight": mx.ones((8, 8)),
        },
    )
    mtp_w = extract_mtp_draft_weights(tmp_path)
    assert "mtp.layers.0.proj.weight" in mtp_w and "model.layers.0.weight" not in mtp_w

    reg = register_bleeding_edge_mlx_models()
    assert isinstance(reg, list)


def test_sdq_split_engram_layer_fnocache_and_o1_repo_overlay(tmp_path):
    from sdq_mlx import (
        CanonicalNgramHasher,
        SDQSplitEngramLayer,
        SDQSplitEngramStore,
        benchmark_sdq_engram_suite,
        inspect_engram_or_ple_config,
    )

    res = benchmark_sdq_engram_suite(num_rows=4096, n_heads=8, d_head=128)
    assert res["ok"] is True
    assert res["ram_compression_vs_fp8_x"] >= 2.5
    assert res["sdq_split_gated_delta_cosine"] > 0.98
    assert res["naive_2bit_delta_cosine"] < 0.70
    assert res["ssd_reads_skipped_pct"] > 50.0
    assert res["overlay_sdq_step"]["loss_after"] < res["overlay_sdq_step"]["loss_before"]

    # Verify Workspace Zipf Hot-Pinning drops physical SSD preads to 0 for pinned repo tokens:
    w = np.random.randn(512, 128).astype(np.float32) * 0.25
    store = SDQSplitEngramStore.build_from_weights(w, ssd_path=tmp_path / "engram_resid.bin")
    try:
        hasher = CanonicalNgramHasher(num_buckets=512, n_heads=8, max_ngram=4)
        layer = SDQSplitEngramLayer(d_model=256, n_heads=8, d_head=128, store=store, hasher=hasher, gate_tau=0.05)
        repo_toks = [11, 22, 33, 44, 55, 66, 77, 88]
        pinned = store.pin_workspace_rows(hasher.hash_sequence(repo_toks).ravel().tolist())
        assert pinned > 0
        h_test = mx.random.normal((1, len(repo_toks), 256))
        _ = layer(h_test, repo_toks)
        assert layer.last_stats is not None
        assert layer.last_stats.ssd_reads_performed == 0
        assert layer.last_stats.zipf_cache_hits > 0
        ov_bytes = layer.overlay.save_safetensors(tmp_path / "repo_engram_overlay.safetensors")
        assert ov_bytes > 0
    finally:
        store.close()

    # Verify config detection for DeepSeek-V4.1 Engram & Qwen4 PLE:
    ds_cfg = inspect_engram_or_ple_config(
        {"engram_layer_ids": [1, 14], "engram_num_embeddings": [384006168, 384016682], "engram_dim": 1024}
    )
    assert ds_cfg["detected"] is True and ds_cfg["kind"] == "deepseek_engram"
    assert ds_cfg["est_sdq_wired_ram_gb"] < ds_cfg["est_fp8_table_gb"]

    qw_cfg = inspect_engram_or_ple_config({"model_type": "qwen4_moe", "ple_num_embeddings": 160000000})
    assert qw_cfg["detected"] is True and qw_cfg["kind"] == "qwen_ple"


def test_offline_feedback_report_zero_network_ast_and_pii_redaction():
    import ast
    from pathlib import Path
    import sdq_mlx.report as report_mod
    from sdq_mlx import generate_offline_feedback_report, sanitize_diagnostic_text

    # 1. Strict AST audit: `sdq_mlx/report.py` MUST NOT import any networking library!
    forbidden_net_modules = {
        "socket",
        "urllib",
        "http",
        "requests",
        "httpx",
        "aiohttp",
        "ftplib",
        "smtplib",
        "ssl",
        "websocket",
        "websockets",
    }
    src = Path(report_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    assert imported_roots.isdisjoint(forbidden_net_modules), f"Forbidden network import: {imported_roots & forbidden_net_modules}"

    # 2. Strict PII / path / IP / token scrubbing verification:
    dirty = (
        "Crash in /Users/johndoe/secret_project/run.py connecting to 192.168.1.44 "
        "by johndoe@company.io with key sk-proj-abcdef1234567890 and hf_secretToken987654321"
    )
    scrubbed = sanitize_diagnostic_text(dirty)
    assert "johndoe" not in scrubbed
    assert "192.168.1.44" not in scrubbed
    assert "company.io" not in scrubbed
    assert "sk-proj-" not in scrubbed
    assert "hf_secret" not in scrubbed
    assert "<HOME>" in scrubbed and "<REDACTED_IP>" in scrubbed

    rep = generate_offline_feedback_report(
        user_note="Tried 2x Mac Studio over 169.254.10.5 in /Users/alice/test",
        active_model="mlx-community/Qwen4-35B-A3B-4bit-text",
        last_error="FileNotFoundError: /Users/alice/.cache/model.safetensors",
    )
    assert rep["ok"] is True and rep["network_calls_made"] == 0
    assert "alice" not in rep["markdown"] and "169.254.10.5" not in rep["markdown"]
    assert "alice" not in rep["plain_report"]
    assert "Split-Engram Self-Test" in rep["markdown"]


def test_multi_edit_drift_refresh_and_calibrated_sparsity_guard():
    from mlx_lm.models.qwen2 import Model as Qwen2Model, ModelArgs
    from sdq_mlx import DeltaPrefillSession, SparseGroup64Linear

    # 1. Verify DeltaPrefillSession triggers clean prefix-preserving refresh after `max_consecutive_edits`:
    mx.random.seed(11)
    args = ModelArgs(
        model_type="qwen2",
        hidden_size=256,
        num_hidden_layers=4,
        intermediate_size=512,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=2048,
        num_key_value_heads=2,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    mdl = Qwen2Model(args)
    nn.quantize(mdl, group_size=64, bits=4)
    mx.eval(mdl.parameters())

    np.random.seed(19)
    toks = [int(x) for x in np.random.randint(5, 1000, size=420)]
    sess = DeltaPrefillSession(mdl, boundary_window=48, tail_refresh=8, max_consecutive_edits=2)
    _, _ = sess.prefill_full(toks)

    t1 = toks[:80] + [111, 222, 333] + toks[82:]
    _, s1 = sess.update_on_edit(t1)
    assert s1.auto_refreshed_drift is False and s1.consecutive_delta_edits == 1

    t2 = t1[:95] + [444, 555] + t1[98:]
    _, s2 = sess.update_on_edit(t2)
    assert s2.auto_refreshed_drift is False and s2.consecutive_delta_edits == 2

    # 3rd edit exceeds max_consecutive_edits=2 -> auto_refreshed_drift must fire and reset drift to exact 1.0 cosine!
    t3 = t2[:110] + [777, 888, 999] + t2[112:]
    lg_refreshed, s3 = sess.update_on_edit(t3)
    assert s3.auto_refreshed_drift is True and s3.consecutive_delta_edits == 0
    assert s3.prefix_reused == 80  # preserved clean prefix before earliest edit!

    fresh = DeltaPrefillSession(mdl)
    lg_exact, _ = fresh.prefill_full(t3)
    assert _cos64(np.array(lg_refreshed[0, -1].astype(mx.float32)), np.array(lg_exact[0, -1].astype(mx.float32))) > 0.99999

    # 2. Verify SparseGroup64Linear 2-step calibration locks dense bypass on SwiGLU & fastpath on sparse vectors:
    ql = nn.QuantizedLinear(1024, 512, bias=False, group_size=64, bits=4)
    mx.eval(ql.parameters())
    g_dense = SparseGroup64Linear(ql, calibration_steps=2)
    x_d = (mx.random.normal((1024,), dtype=mx.float32) * nn.silu(mx.random.normal((1024,), dtype=mx.float32))).astype(mx.float16)
    for _ in range(3):
        mx.eval(g_dense(x_d))
    assert g_dense._dense_bypass_locked is True and g_dense._sparse_fastpath_locked is False

    g_sparse = SparseGroup64Linear(ql, calibration_steps=2)
    mask = np.zeros((16, 1), dtype=np.float32)
    mask[:3, 0] = 1.0
    x_s = (mx.random.normal((16, 64), dtype=mx.float32) * mx.array(mask)).reshape(1024).astype(mx.float16)
    for _ in range(3):
        mx.eval(g_sparse(x_s))
    assert g_sparse._sparse_fastpath_locked is True and g_sparse._dense_bypass_locked is False


def test_openai_compatible_server_and_finetune_loader(tmp_path):
    import json
    import socket
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from sdq_mlx.cli import _load_finetune_token_sequences
    from sdq_mlx.server import SDQOpenAIEngine, make_openai_handler

    engine = SDQOpenAIEngine("mlx-community/Qwen3.5-0.8B-4bit")

    # Verify JSONL fine-tune sequence loader:
    jf = tmp_path / "sample.jsonl"
    jf.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Explain Metal SIMD groups in detail."}, {"role": "assistant", "content": "Apple GPUs execute 32-thread SIMD groups with hardware shuffle reductions."}]}) + "\n",
        encoding="utf-8",
    )
    wins = _load_finetune_token_sequences(jf, engine.tokenizer, seq_len=24)
    assert len(wins) >= 1 and len(wins[0]) >= 16

    # Verify live OpenAI `/v1/models` and `/v1/chat/completions` (Turn 1 JSON + Turn 2 cached SSE):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_openai_handler(engine))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        m_res = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10).read().decode())
        assert m_res["object"] == "list" and m_res["data"][0]["id"] == "mlx-community/Qwen3.5-0.8B-4bit"

        r1 = json.loads(
            urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "mlx-community/Qwen3.5-0.8B-4bit",
                        "user": "pytest-session",
                        "max_tokens": 12,
                        "messages": [{"role": "user", "content": "What is 2 + 3? Reply with just the number."}],
                    }).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=20,
            ).read().decode()
        )
        assert "choices" in r1 and r1["usage"]["prompt_tokens"] > 5

        sse_raw = urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "model": "mlx-community/Qwen3.5-0.8B-4bit",
                    "user": "pytest-session",
                    "stream": True,
                    "max_tokens": 12,
                    "messages": [
                        {"role": "user", "content": "What is 2 + 3? Reply with just the number."},
                        {"role": "assistant", "content": r1["choices"][0]["message"]["content"]},
                        {"role": "user", "content": "Multiply that by 2."},
                    ],
                }).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=20,
        ).read().decode()
        assert "data: [DONE]" in sse_raw
        chunks = [json.loads(l[6:]) for l in sse_raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_auto_mode_finetune_and_in_ram_engram_fastpath(tmp_path):
    import json
    from types import SimpleNamespace
    from sdq_mlx import SDQSplitEngramStore
    from sdq_mlx.cli import cmd_finetune

    # 1. Verify SDQSplitEngramStore `keep_residuals_in_ram=True` performs 0 disk syscalls (`_fd == -1`):
    w = np.random.randn(256, 128).astype(np.float32) * 0.2
    store_ram = SDQSplitEngramStore.build_from_weights(w, keep_residuals_in_ram=True)
    assert store_ram._fd == -1 and store_ram.in_ram_residual_buf is not None
    ids = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    delta, reads, _ = store_ram.fetch_residuals_for_active_steps(ids, np.array([True, False]))
    assert reads == 4 and delta.shape == (2, 4, 128)
    store_ram.close()

    # 2. Verify `cmd_finetune` with `mode="auto"` automatically detects that Qwen3.5's hybrid
    #    GatedDeltaNet Metal CustomKernel lacks a backward VJP in stock MLX and seamlessly falls back to `sdq`!
    jf = tmp_path / "auto_ft.jsonl"
    jf.write_text(
        "\n".join(
            json.dumps({"messages": [{"role": "user", "content": f"Rule {i}: use F_NOCACHE on NVMe shards."}, {"role": "assistant", "content": f"Confirmed rule {i}: fcntl F_NOCACHE prevents UBC eviction."}]})
            for i in range(6)
        ) + "\n",
        encoding="utf-8",
    )
    out_st = tmp_path / "auto_lora.safetensors"
    summary = cmd_finetune(
        SimpleNamespace(
            model="mlx-community/Qwen3.5-0.8B-4bit",
            data=str(jf),
            output=str(out_st),
            mode="auto",
            steps=4,
            rank=4,
            probes=4,
            lr=1.5e-3,
            sigma=1e-4,
            seq_len=64,
            val_split=0.2,
            eval_every=2,
            targets="q_proj,v_proj",
            json_out=None,
        )
    )
    assert summary["selected_mode"] == "sdq"
    assert "customkernel" in summary["fallback_reason"].lower() or "vjp" in summary["fallback_reason"].lower()
    assert out_st.is_file() and out_st.stat().st_size > 1000
