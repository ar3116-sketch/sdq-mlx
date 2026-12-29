"""
sdq-mlx: Split-Displacement Quantization & Outlier-Free Delta Inference/Training for Apple Silicon.
"""

from .audio import (
    PreLogAudioStats,
    PreLogLinearSTFTCanceller,
    benchmark_pre_log_stft_canceller,
)
from .bleeding_edge import (
    extract_mtp_draft_weights,
    inspect_optiq_config,
    register_bleeding_edge_mlx_models,
)
from .engram import (
    CanonicalNgramHasher,
    EngramStepStats,
    RepoEngramOverlayCartridge,
    SDQSplitEngramLayer,
    SDQSplitEngramStore,
    benchmark_sdq_engram_suite,
    inspect_engram_or_ple_config,
)
from .report import (
    generate_offline_feedback_report,
    sanitize_diagnostic_text,
)
from .server import (
    SDQOpenAIEngine,
    run_openai_server,
)
from .inference import (
    DeltaPrefillSession,
    DeltaPrefillStats,
    MultiLoRAController,
    OutlierFreeSplitLinear,
    PromptLookupSpeculativeDecoder,
    SharedPrefixBranchDecoder,
    SparseGroup64Linear,
    TokenDiff,
    ZeroTaxMultiLoRALinear,
    attach_multi_lora_bank,
    compile_hybrid_decoder_blocks,
    compute_token_diff,
)
from .kernels import (
    apply_rope_delta,
    free_row_split_int8_matmul,
    group64_sparse_int8_linear_delta,
    group64_zero_skip_q4_gemv_metal,
    lora_quadratic_delta,
    quantize_group64_symmetric_metal,
    rmsnorm_delta_metal,
    rotate_cached_keys_delta_rope,
    softmax_expm1_delta_metal,
    split_nax_qqmm,
    split_rescaled_qmm,
    swiglu_delta_metal,
    temporal_delta_mxfp4_matmul,
)
from .trainer import (
    DormantCartridgeRouter,
    SDQLLMTrainer,
    SDQStepMetrics,
    delta_cross_entropy_exact,
    generate_block_orthogonal_probes,
)

__version__ = "0.2.0"

__all__ = [
    "rmsnorm_delta_metal",
    "swiglu_delta_metal",
    "softmax_expm1_delta_metal",
    "quantize_group64_symmetric_metal",
    "group64_sparse_int8_linear_delta",
    "group64_zero_skip_q4_gemv_metal",
    "split_rescaled_qmm",
    "split_nax_qqmm",
    "temporal_delta_mxfp4_matmul",
    "free_row_split_int8_matmul",
    "lora_quadratic_delta",
    "apply_rope_delta",
    "rotate_cached_keys_delta_rope",
    "compute_token_diff",
    "TokenDiff",
    "DeltaPrefillSession",
    "DeltaPrefillStats",
    "ZeroTaxMultiLoRALinear",
    "MultiLoRAController",
    "attach_multi_lora_bank",
    "SharedPrefixBranchDecoder",
    "PromptLookupSpeculativeDecoder",
    "OutlierFreeSplitLinear",
    "SparseGroup64Linear",
    "compile_hybrid_decoder_blocks",
    "PreLogLinearSTFTCanceller",
    "PreLogAudioStats",
    "benchmark_pre_log_stft_canceller",
    "inspect_optiq_config",
    "extract_mtp_draft_weights",
    "register_bleeding_edge_mlx_models",
    "delta_cross_entropy_exact",
    "generate_block_orthogonal_probes",
    "SDQLLMTrainer",
    "SDQStepMetrics",
    "DormantCartridgeRouter",
    "SDQOpenAIEngine",
    "run_openai_server",
]
