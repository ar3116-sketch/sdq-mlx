# `sdq-mlx` — Split-Displacement Quantization, Delta-Prefill, Split-Engram SSD Store & DeepSeek Harness Plugin for Apple Silicon

`sdq-mlx` started out as an experiment trying to get forward-only activation perturbations (inspired by Q Labs' *Dust*) working on 4-bit quantized models on a **16 GB Apple M5 MacBook** without catastrophic FP16/INT4 rounding cancellation. Propagating perturbations as a separate dynamically rescaled stream (`(h0, dh)`) through the same 4-bit weights led to a set of MLX / Metal inference and memory optimizations, packaged both as a standalone Python/MLX library and as a drop-in Cordis plugin (`./dsh-plugin-sdq-mlx`) for unmodified **DeepSeek Harness (`@deepseek-ai/dsh`)**.

![Empirical 6-Panel Hardware Validation on 16 GB Apple M5](benchmarks/m5_validation_6panel.png)

![Running inside stock DeepSeek Harness](benchmarks/dsh_plugin_ui.png)

## What's Inside

- **`DeltaPrefillSession` (`sdq_mlx/inference.py`)**: Token-diff KV cache surgery + `O(1)` `rotate_cached_keys_delta_rope` suffix key rotation for mid-file edits (`23.9 ms -> 46.6 ms` flat TTFT from `1K -> 7.2K` tokens vs `123.2 ms -> 1,398.1 ms` full re-prefill, up to `29.99x` faster with `100%` top-1 token parity).
- **`SDQSplitEngramStore` & `SDQSplitEngramLayer` (`sdq_mlx/engram.py`)**: Split-residual N-gram / `ple_embedding` store for huge lookup tables (`Qwen4-35B-A3B`, `DeepSeek-V4.1`). Peels top outlier channels per row into a `~2.45-bit` wired-RAM base table (`0.981-0.993` gate cosine vs `0.52-0.60` naive 2-bit), evaluates the context gate in RAM first, and only performs `fcntl(fd, F_NOCACHE, 1)` `pread` on the 4-bit SSD residual file when the gate opens (skipping `~68%-83%` of SSD reads without ballooning macOS Unified Memory page cache).
- **Hybrid `ArraysCache` Zero-RAM Speculative Decoding (`sdq_mlx/bleeding_edge.py`)**: Snapshots/restores non-trimmable recurrent state (`GatedDeltaNet` / `Mamba` layers on `Qwen3.5`) before target verification (`229.0 tok/s` vs `177.7 tok/s` greedy decode, `0 MB` draft model RAM).
- **`SDQLLMTrainer` & Portable `.safetensors` Memory Cartridges (`sdq_mlx/trainer.py`)**: Flat `O(1)` depth activation memory (`+36.6 MB` growth from `L=4` to `L=64` vs `+2,469.7 MB` QLoRA backprop; crossover past `~11` layers) + live 4-bit loss convergence (`-0.156 nats` in 12 steps on `Qwen3.5-0.8B-4bit`).
- **Custom Apple Metal Kernels (`sdq_mlx/kernels.py`, `sdq_mlx/audio.py`)**: Cancellation-free `rmsnorm_delta_metal`, `swiglu_delta_metal`, `softmax_expm1_delta_metal`, Group-64 Zero-Skip 4-bit GEMV (`1.0x` break-even around `~45%` sparsity, `1.31x-2.09x` at `75%-95%`), 3-slice outlier-free INT8 split (`30,254x` lower normal-channel error under `1800x` outliers), and Pre-Log Linear-STFT audio split (`+4.69 dB` Mel SNR).
- **Drop-In DeepSeek Harness Plugin (`./dsh-plugin-sdq-mlx`)**: Uses 100% of DeepSeek Harness's stock Web UI, TUI, and CLI (`Apple Silicon (SDQ-MLX)` provider, `Guided` vs `Studio` RAM presets, `/sdq`, `/sdq-bench`, `/sdq-engram`, `/sdq-cartridge`, `/sdq-mesh`, `/sdq-report`).

## Quickstart

```bash
# 1. Run standalone M5 / Apple Silicon benchmarks (~20s)
uv run python -m sdq_mlx.cli bench-all
uv run python -m sdq_mlx.cli bench-engram

# 2. Run test suite (including zero-network AST check on sdq_mlx/report.py)
uv run pytest -v

# 3. Install as a drop-in plugin into DeepSeek Harness (@deepseek-ai/dsh)
dsh plugin --profile web add ./dsh-plugin-sdq-mlx
dsh --profile web
```

## Looking for Feedback on Larger Macs (`128 GB-512 GB` Mac Studio / Ultra & Multi-Mac Mini Setups)

Everything above was built and benchmarked on a single **16 GB Apple M5 MacBook**, so the large-table `F_NOCACHE` Engram / `ple_embedding` tiering (`20 GB-200 GB+` tables) and Bonjour / Thunderbolt `bridge0` multi-Mac pooling haven't been stress-tested on `128 GB+` Mac Studios or linked Mac Minis yet.

If you try it on a larger Mac and want to share numbers or a crash trace, `/sdq-report` inside `dsh` (or `uv run python -m sdq_mlx.cli report --note "what happened"`) generates a plain-text hardware + benchmark snippet right in your terminal. `sdq_mlx/report.py` contains **zero networking imports** (`socket`, `urllib`, `http`, `requests`, `ssl`, etc. are forbidden by an AST unit test in `tests/test_sdq_mlx.py`), scrubs usernames, home paths, tokens, and IPs, and never transmits anything automatically.

## License

MIT
