"""Hand review of KernelBench level-1 subset vs TritonGym tasks and legacy operators.

Each selected problem lists ``scan_patterns`` (applied by
``kernelbench.overlap_table`` to TritonGym task ids/reference symbols/legacy
sources and to legacy operator names plus the function names their PyTorch
references define) and a reviewed relation for every scan hit, plus any
non-hit that reading the PyTorch references showed to be related.

Relations:
* ``same_contract``: identical mathematics up to dtype, rank, shape, layout,
  or writing into an output buffer. Not independent transfer.
* ``close_variant``: same computation pattern with a small parametric change
  (combine operator, normalization statistic, scale, mask, direction, fused
  epilogue around the same main computation). Counted as overlapping.
* ``reviewed_distinct``: the name matched but the main computation differs.

``tritongym_family`` is the development-pack family with the same broad
operator class, or None. Family overlap is reported separately from contract
overlap; neither says anything about a model's pretraining data.
Reviewed 2026-12-01 against the PyTorch references in benchmark/taskpacks and
benchmark/data_*_v2 at the base commit of this branch.
"""

SAME, CLOSE, DISTINCT = "same_contract", "close_variant", "reviewed_distinct"


def _m(relation, note=""):
    return {"relation": relation, "note": note}


_MATMUL_FAMILY = {
    "pilot:matmul": _m(SAME, "A @ B with optional transposes; TritonGym output fp16, KernelBench fp32."),
    "development:matmul": _m(SAME, "Same as pilot matmul."),
    "performance:matmul": _m(SAME, "Same contract as development matmul at realistic sizes."),
    "legacy_data_v2:matmul": _m(SAME, "torch.matmul(a, b) with optional transposes, fp16 output."),
    "legacy_data_v2:iv_dependent_matmul": _m(SAME, "Canonicalised to development matmul."),
    "legacy_data_v2:matmul_persistent": _m(SAME, "torch.matmul(a, b) in input dtype."),
    "legacy_data_v2:matmul_tma": _m(SAME, "torch.matmul(a, b), fp32 or fp16 output."),
    "legacy_data_dsl_v2:gluon_gemm": _m(SAME, "A @ B (Gluon DSL track)."),
    "legacy_data_dsl_v2:tlx_gemm": _m(SAME, "torch.matmul(a, b) (TLX DSL track)."),
    "development:blocksparse_matmul": _m(CLOSE, "Matmul with block-sparse layout."),
    "legacy_data_ood_v2:blocksparse_matmul": _m(CLOSE, "Matmul with block-sparse layout."),
    "legacy_data_v2:matmul_leakyrelu": _m(CLOSE, "Matmul with a leaky-ReLU epilogue."),
    "legacy_data_v2:matmul_leakyrelu_fp8": _m(CLOSE, "FP8 matmul with a leaky-ReLU epilogue."),
    "legacy_data_v2:dequantize_matmul": _m(CLOSE, "Dequantize prologue then matmul."),
    "legacy_data_ood_v2:generative_affine_matmul": _m(CLOSE, "Matmul with an affine epilogue."),
    "legacy_data_ood_v2:matmul_max_reduce": _m(CLOSE, "Matmul followed by a max reduction."),
    "legacy_data_v2:matrix_vector_multip": _m(CLOSE, "torch.matmul(A, B) with B a vector (GEMV)."),
    "legacy_data_v2:batched_vecmat_mult": _m(CLOSE, "einsum('mk,mnk->mn'): batched vector-matrix product."),
    "legacy_data_v2:bmm_optimized": _m(CLOSE, "Batched matmul via per-batch torch.matmul."),
    "legacy_data_v2:bmm_chunk_fwd": _m(CLOSE, "Chunked batched matmul (SSM chunk scan)."),
    "legacy_data_v2:bmm_chunk_bwd": _m(DISTINCT, "Backward of a chunked batched matmul."),
    "legacy_data_v2:lora_expand_gemv": _m(DISTINCT, "LoRA indexed gather plus GEMV."),
    "legacy_data_v2:rms_matmul_rbe": _m(DISTINCT, "Fused RMSNorm + rotary + matmul."),
    "legacy_data_v2:rms_rbe_matmul": _m(DISTINCT, "Fused RMSNorm + rotary + matmul."),
}


def _matmul(overrides=None):
    matches = dict(_MATMUL_FAMILY)
    matches.update(overrides or {})
    return matches


_RELU_HITS = {
    "legacy_data_v2:relu": _m(SAME, "torch.clamp(x, min=0)."),
    "legacy_data_v2:relu_strided_buffer": _m(SAME, "clamp(min=0) written into a provided output buffer."),
    "legacy_data_v2:linear_activation": _m(DISTINCT, "Linear layer with a selectable activation epilogue."),
    "legacy_data_v2:matmul_leakyrelu": _m(DISTINCT, "Main computation is a matmul."),
    "legacy_data_v2:matmul_leakyrelu_fp8": _m(DISTINCT, "Main computation is an FP8 matmul."),
    "legacy_data_ood_v2:attn_relu": _m(DISTINCT, "Attention with ReLU in place of softmax."),
}

_SOFTMAX_HITS = {
    "legacy_data_v2:softmax": _m(SAME, "Row softmax over dim=1 of a 2-D input."),
    "legacy_data_v2:softmax_flaggems": _m(SAME, "torch.softmax over the last dim (dtype cast)."),
    "legacy_data_v2:softmax_optimize": _m(SAME, "torch.softmax(x, dim=-1)."),
    "pilot:log_softmax": _m(CLOSE, "Log-softmax over the last dim."),
    "development:log_softmax": _m(CLOSE, "Log-softmax over the last dim."),
    "performance:log_softmax": _m(CLOSE, "Log-softmax over the last dim at realistic sizes."),
    "legacy_data_v2:log_softmax": _m(CLOSE, "Log-softmax."),
    "pilot:masked_softmax": _m(CLOSE, "Softmax with a keep mask."),
    "development:masked_softmax": _m(CLOSE, "Softmax with a keep mask."),
    "legacy_data_v2:token_softmax_bloom": _m(CLOSE, "Softmax over variable-length token segments."),
    "legacy_data_v2:token_softmax_llama": _m(CLOSE, "Softmax over variable-length token segments."),
    "legacy_data_v2:softmax_reducev": _m(DISTINCT, "Attention probability x V reduction with paged indices."),
    "legacy_data_ood_v2:attn_without_softmax": _m(DISTINCT, "Attention without a softmax."),
}

_LOG_SOFTMAX_HITS = {
    "pilot:log_softmax": _m(SAME, "F.log_softmax over dim (TritonGym last dim; KernelBench dim=1 of 2-D)."),
    "development:log_softmax": _m(SAME, "Same as pilot log_softmax."),
    "performance:log_softmax": _m(SAME, "Same contract at realistic sizes."),
    "legacy_data_v2:log_softmax": _m(SAME, "F.log_softmax over dim."),
    "legacy_data_v2:logsumexp_fwd": _m(CLOSE, "Row logsumexp, the normaliser of log-softmax."),
    "development:cross_entropy_loss": _m(DISTINCT, "Per-row loss gathered at target indices."),
    "development:fast_ce_loss": _m(DISTINCT, "Per-row loss gathered at target indices."),
    "legacy_data_v2:cross_entropy_loss": _m(DISTINCT, "Per-row loss gathered at target indices."),
    "legacy_data_v2:cross_entropy_ops": _m(DISTINCT, "Cross-entropy forward/backward helpers."),
    "legacy_data_v2:fast_ce_loss": _m(DISTINCT, "Per-row loss gathered at target indices."),
}

_RMS_HITS = {
    "legacy_data_v2:rms_norm": _m(CLOSE, "x / rms * weight over trailing dims; KernelBench: over dim=1, no weight."),
    "legacy_data_v2:rmsnorm": _m(CLOSE, "Row RMSNorm with weight over the last dim."),
    "legacy_data_v2:rmsnorm_fused_llama": _m(CLOSE, "Row RMSNorm with weight."),
    "legacy_data_v2:fast_rms_layernorm": _m(CLOSE, "Row RMSNorm with weight."),
    "legacy_data_v2:rms_matmul_rbe": _m(DISTINCT, "Fused RMSNorm + rotary + matmul."),
    "legacy_data_v2:rms_rbe_matmul": _m(DISTINCT, "Fused RMSNorm + rotary + matmul."),
}

_NORM_NAME_HITS = {
    "legacy_data_v2:l2_norm_fwd": _m(CLOSE, "x / ||x||_2 per row; KernelBench 37 uses one global Frobenius norm."),
    "legacy_data_v2:l2_norm_bwd": _m(DISTINCT, "Backward of row L2 normalisation."),
    "legacy_data_v2:layer_norm": _m(DISTINCT, "Mean/variance normalisation."),
    "legacy_data_v2:rms_norm": _m(DISTINCT, "RMS statistic with weight."),
    "legacy_data_ood_v2:l4_norm": _m(CLOSE, "x / ||x||_4 * weight per row."),
    "legacy_data_ood_v2:bitwise_chaos_norm": _m(DISTINCT, "Synthetic mean/variance norm with bit-selected weights."),
    "legacy_data_ood_v2:quantum_fluctuation_norm": _m(DISTINCT, "Synthetic perturbed normalisation with tanh."),
    "legacy_data_ood_v2:wormhole_connect_norm": _m(DISTINCT, "Synthetic row-coupled normalisation."),
}

_REDUCTION_HITS = {
    "pilot:segmented_sum": _m(DISTINCT, "Sum over index-defined segments (indexed reduction)."),
    "development:segmented_sum": _m(DISTINCT, "Sum over index-defined segments (indexed reduction)."),
    "legacy_data_v2:max_reduction": _m(CLOSE, "torch.max over a dim returning values and indices."),
    "legacy_data_v2:mean_reduction": _m(CLOSE, "Mean over dims [1, 2] by default."),
    "legacy_data_v2:matrix_reduction": _m(CLOSE, "matrix.max(dim=1)[0] on a 2-D input."),
    "legacy_data_v2:spinning_lock_reduction": _m(DISTINCT, "Split-K style accumulation with locks."),
    "legacy_data_v2:chunk_cumsum_kernel": _m(DISTINCT, "Prefix sum, not a reduction."),
    "legacy_data_v2:chunk_cumsum_vector": _m(DISTINCT, "Prefix sum, not a reduction."),
    "legacy_data_v2:chunked_cumsum_fwd": _m(DISTINCT, "SSM dt chunk cumsum with softplus."),
    "legacy_data_v2:reversed_cumsum_scalar": _m(DISTINCT, "Reverse prefix sum, not a reduction."),
    "legacy_data_v2:softmax_flaggems": _m(DISTINCT, "Softmax."),
    "legacy_data_v2:softmax_optimize": _m(DISTINCT, "Softmax."),
    "legacy_data_v2:softmax_reducev": _m(DISTINCT, "Attention probability x V reduction."),
    "legacy_data_v2:token_attn_reduceV": _m(DISTINCT, "Attention probability x V reduction."),
    "legacy_data_v2:token_softmax_bloom": _m(DISTINCT, "Segmented softmax."),
    "legacy_data_v2:token_softmax_llama": _m(DISTINCT, "Segmented softmax."),
    "legacy_data_ood_v2:matmul_max_reduce": _m(DISTINCT, "Main computation is a matmul."),
    "legacy_data_ood_v2:mean_choice": _m(DISTINCT, "Row means and half-row sums select a scaled output."),
}


def _reduction(same_id=None, note=""):
    matches = dict(_REDUCTION_HITS)
    if same_id:
        matches[same_id] = _m(SAME, note)
    return matches


_SCAN_HITS = {
    "legacy_data_v2:chunk_cumsum_kernel": _m(SAME, "torch.cumsum along the last dim of (B, H, T)."),
    "legacy_data_v2:chunk_cumsum_vector": _m(SAME, "torch.cumsum along T of (B, H, T, S)."),
    "legacy_data_v2:reversed_cumsum": _m(CLOSE, "flip/cumsum/flip along dim -2."),
    "legacy_data_v2:reversed_cumsum_scalar": _m(CLOSE, "flip/cumsum/flip along the last dim."),
    "legacy_data_v2:chunked_cumsum_fwd": _m(DISTINCT, "SSM dt chunk cumsum with bias and softplus."),
}


def _scan(**changes):
    matches = dict(_SCAN_HITS)
    for key, value in changes.items():
        matches[key.replace("__", ":")] = value
    return matches


_ATTENTION_HITS = {
    "legacy_data_v2:attention_llama": _m(SAME, "softmax(QK^T / sqrt(d)) V, non-causal by default."),
    "legacy_data_v2:attention_forward": _m(CLOSE, "softmax(QK^T) V without the 1/sqrt(d) scale."),
    "legacy_data_v2:flash_attn": _m(CLOSE, "Scaled attention, causal by default, sm_scale parameter."),
    "legacy_data_v2:attn_fwd_causal": _m(CLOSE, "Causal attention with per-token scales."),
    "legacy_data_dsl_v2:tlx_attention": _m(CLOSE, "softmax(QK^T * sm_scale) V, fp16 output."),
    "legacy_data_v2:attention_kernel": _m(CLOSE, "Attention with relative-position bias."),
    "legacy_data_v2:attention_kernel_aligned": _m(CLOSE, "Attention with relative-position bias."),
    "legacy_data_v2:context_attn_llama": _m(CLOSE, "Prefill attention over packed variable-length sequences."),
    "legacy_data_v2:context_attn_bloom": _m(CLOSE, "Prefill attention over packed sequences (ALiBi model)."),
    "legacy_data_v2:block_sparse_attn": _m(CLOSE, "Block-sparse grouped-query attention."),
    "legacy_data_v2:mixed_sparse_attention": _m(CLOSE, "Block-sparse attention."),
    "legacy_data_v2:attention_score": _m(CLOSE, "Attention probabilities with optional sliding window."),
    "development:token_attn_llama2": _m(CLOSE, "Decode-time attention scores over a KV cache."),
    "legacy_data_v2:token_attn_llama2": _m(CLOSE, "Decode-time attention scores over a KV cache."),
    "legacy_data_v2:token_attn_mistral": _m(CLOSE, "Decode-time attention scores over a KV cache."),
    "development:flash_decode2": _m(CLOSE, "Split-KV decode attention reduction."),
    "legacy_data_v2:flash_decode2_llama": _m(CLOSE, "Split-KV decode attention reduction."),
    "legacy_data_v2:flash_decode2_phi": _m(CLOSE, "Split-KV decode attention reduction."),
    "legacy_data_v2:token_attn_reduceV": _m(DISTINCT, "Probability x V step only."),
    "legacy_data_v2:parallel_attention": _m(DISTINCT, "Squared-score causal linear-style attention."),
    "legacy_data_v2:parallel_retention_attention": _m(DISTINCT, "Retention (decayed linear attention)."),
    "legacy_data_v2:chunk_linear_attn": _m(DISTINCT, "Chunked linear attention."),
    "legacy_data_v2:lightning_attention": _m(DISTINCT, "Linear attention with decay."),
    "legacy_data_ood_v2:attn_gelu": _m(DISTINCT, "GELU in place of softmax."),
    "legacy_data_ood_v2:attn_relu": _m(DISTINCT, "ReLU in place of softmax."),
    "legacy_data_ood_v2:attn_without_softmax": _m(DISTINCT, "No softmax."),
    "legacy_data_dsl_v2:tlx_hstu_attention": _m(DISTINCT, "HSTU pointwise attention (SiLU, no softmax)."),
    "legacy_data_dsl_v2:tlx_simplicial_attention": _m(DISTINCT, "2-simplicial (trilinear) attention."),
    "legacy_data_dsl_v2:tlx_simplicial_attention_pingpong": _m(DISTINCT, "2-simplicial attention."),
    "legacy_data_dsl_v2:tlx_simplicial_attention_pipelined": _m(DISTINCT, "2-simplicial attention."),
}

_MM = r"matmul|gemm|gemv|bmm|matrix_vector|vecmat|\bmm\b"
_REDUCE = r"reduc|_sum\b|sum_|mean|_max\b|max_|amax"

REVIEW = {
    "1_Square_matrix_multiplication_.py": {
        "contract": "C = A @ B, square fp32 matrices", "tritongym_family": "matrix_multiplication",
        "scan_patterns": [_MM], "matches": _matmul()},
    "2_Standard_matrix_multiplication_.py": {
        "contract": "C = A @ B, (M, K) x (K, N) fp32", "tritongym_family": "matrix_multiplication",
        "scan_patterns": [_MM], "matches": _matmul()},
    "3_Batched_matrix_multiplication.py": {
        "contract": "C = torch.bmm(A, B), fp32", "tritongym_family": "matrix_multiplication",
        "scan_patterns": [_MM],
        "matches": _matmul({
            **{key: _m(CLOSE, "2-D matmul; KernelBench 3 is the batched (bmm) form.") for key, value in
               _MATMUL_FAMILY.items() if value["relation"] == SAME},
            "legacy_data_v2:bmm_optimized": _m(SAME, "Batched matmul via per-batch torch.matmul.")})},
    "19_ReLU.py": {
        "contract": "y = max(x, 0) elementwise", "tritongym_family": "activation",
        "scan_patterns": [r"relu"], "matches": dict(_RELU_HITS)},
    "20_LeakyReLU.py": {
        "contract": "y = x if x >= 0 else 0.01 x, elementwise", "tritongym_family": "activation",
        "scan_patterns": [r"leaky|relu"],
        "matches": {**_RELU_HITS,
                    "legacy_data_v2:relu": _m(CLOSE, "ReLU is LeakyReLU with slope 0."),
                    "legacy_data_v2:relu_strided_buffer": _m(CLOSE, "ReLU into an output buffer.")}},
    "21_Sigmoid.py": {
        "contract": "y = 1 / (1 + exp(-x)) elementwise", "tritongym_family": "activation",
        "scan_patterns": [r"sigmoid|silu|swish|swiglu"],
        "matches": {
            "legacy_data_v2:swiglu_fwd": _m(DISTINCT, "SwiGLU: silu(a) * b on split inputs."),
            "legacy_data_v2:swiglu_backward": _m(DISTINCT, "SwiGLU backward."),
            "legacy_data_v2:llama_ff": _m(DISTINCT, "LLaMA feed-forward block (matmuls + SiLU)."),
        }},
    "23_Softmax.py": {
        "contract": "softmax over dim=1 of a 2-D fp32 input", "tritongym_family": "normalization",
        "scan_patterns": [r"softmax"], "matches": dict(_SOFTMAX_HITS)},
    "24_LogSoftmax.py": {
        "contract": "log_softmax over dim=1 of a 2-D fp32 input", "tritongym_family": "normalization",
        "scan_patterns": [r"softmax", r"logsumexp|cross_entropy|ce_loss"],
        "matches": {**{k: v for k, v in _SOFTMAX_HITS.items() if k not in _LOG_SOFTMAX_HITS},
                    "legacy_data_v2:softmax": _m(CLOSE, "Softmax (exponent of log-softmax)."),
                    "legacy_data_v2:softmax_flaggems": _m(CLOSE, "Softmax."),
                    "legacy_data_v2:softmax_optimize": _m(CLOSE, "Softmax."),
                    **_LOG_SOFTMAX_HITS}},
    "36_RMSNorm_.py": {
        "contract": "x / sqrt(mean(x^2, dim=1) + eps), no weight, 4-D", "tritongym_family": "normalization",
        "scan_patterns": [r"rms"], "matches": dict(_RMS_HITS)},
    "37_FrobeniusNorm_.py": {
        "contract": "x / ||x||_F (one global norm)", "tritongym_family": "normalization",
        "scan_patterns": [r"frobenius|l2_norm|_norm\b|normalize"], "matches": dict(_NORM_NAME_HITS)},
    "38_L1Norm_.py": {
        "contract": "x / mean(|x|, dim=1)", "tritongym_family": "normalization",
        "scan_patterns": [r"l1|l2_norm|l4_norm|abs"],
        "matches": {"legacy_data_v2:l2_norm_fwd": _m(CLOSE, "Row normalisation by the L2 statistic."),
                    "legacy_data_v2:l2_norm_bwd": _m(DISTINCT, "Backward of row L2 normalisation."),
                    "legacy_data_ood_v2:l4_norm": _m(CLOSE, "Row normalisation by the L4 statistic, with weight.")}},
    "41_Max_Pooling_1D.py": {
        "contract": "MaxPool1d(k=8, s=1, p=4, d=3)", "tritongym_family": None,
        "scan_patterns": [r"pool|window"], "matches": {}},
    "42_Max_Pooling_2D.py": {
        "contract": "MaxPool2d(k=4, s=1, p=1, d=1)", "tritongym_family": None,
        "scan_patterns": [r"pool|window"], "matches": {}},
    "43_Max_Pooling_3D.py": {
        "contract": "MaxPool3d(k=3, s=2, p=1, d=3)", "tritongym_family": None,
        "scan_patterns": [r"pool|window"], "matches": {}},
    "47_Sum_reduction_over_a_dimension.py": {
        "contract": "sum over dim=1, keepdim=True, 3-D", "tritongym_family": None,
        "scan_patterns": [_REDUCE], "matches": _reduction()},
    "48_Mean_reduction_over_a_dimension.py": {
        "contract": "mean over dim=1, 3-D", "tritongym_family": None,
        "scan_patterns": [_REDUCE],
        "matches": _reduction("legacy_data_v2:mean_reduction", "x.mean(dim=...) with a dim argument.")},
    "49_Max_reduction_over_a_dimension.py": {
        "contract": "max values over dim=1, 3-D", "tritongym_family": None,
        "scan_patterns": [_REDUCE],
        "matches": _reduction("legacy_data_v2:matrix_reduction", "matrix.max(dim=1)[0] on 2-D input.")},
    "89_cumsum.py": {
        "contract": "inclusive cumsum over dim=1", "tritongym_family": None,
        "scan_patterns": [r"cum|scan|prefix"], "matches": _scan()},
    "90_cumprod.py": {
        "contract": "inclusive cumprod over dim=1", "tritongym_family": None,
        "scan_patterns": [r"cum|scan|prefix"],
        "matches": _scan(legacy_data_v2__chunk_cumsum_kernel=_m(CLOSE, "Prefix scan with + instead of *."),
                         legacy_data_v2__chunk_cumsum_vector=_m(CLOSE, "Prefix scan with + instead of *."),
                         legacy_data_v2__reversed_cumsum=_m(CLOSE, "Reverse prefix sum."),
                         legacy_data_v2__reversed_cumsum_scalar=_m(CLOSE, "Reverse prefix sum."))},
    "91_cumsum_reverse.py": {
        "contract": "reverse cumsum over dim=1 (flip, cumsum, flip)", "tritongym_family": None,
        "scan_patterns": [r"cum|scan|prefix"],
        "matches": _scan(legacy_data_v2__reversed_cumsum=_m(SAME, "flip/cumsum/flip along dim -2."),
                         legacy_data_v2__reversed_cumsum_scalar=_m(SAME, "flip/cumsum/flip along the last dim."),
                         legacy_data_v2__chunk_cumsum_kernel=_m(CLOSE, "Forward prefix sum."),
                         legacy_data_v2__chunk_cumsum_vector=_m(CLOSE, "Forward prefix sum."))},
    "97_ScaledDotProductAttention.py": {
        "contract": "softmax(Q K^T / sqrt(d)) V, non-causal, fp32, 4-D", "tritongym_family": "attention",
        "scan_patterns": [r"attn|attention|flash|sdpa|decode"], "matches": dict(_ATTENTION_HITS)},
}
