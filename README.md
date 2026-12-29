# `sdq-mlx` — Drop-In OpenAI Local Server, `46ms` Mid-File KV Edits, Engram SSD Split & `O(1)`-RAM 4-Bit LoRA for Apple Silicon

Use **`sdq-mlx`** directly from **Cursor, Cline, Roo Code, Continue, OpenWebUI, standard OpenAI Python/JS SDKs (`sdq-mlx serve <model>`)**, or pure **`mlx-lm` Python** — with an optional drop-in plugin (`./dsh-plugin-sdq-mlx`) if you use DeepSeek Harness.

![15-second side-by-side mid-file edit & memory comparison on 16 GB Apple M5](benchmarks/sdq_mlx_side_by_side_demo.gif)

---

## 30-Second Quickstart (Works with Any OpenAI Client / Editor)

```bash
git clone https://github.com/ar3116-sketch/sdq-mlx.git
cd sdq-mlx

# 1. Start the drop-in OpenAI-compatible server (http://127.0.0.1:8080/v1)
#    Point Cursor / Cline / Roo Code / OpenWebUI Base URL -> http://127.0.0.1:8080/v1
uv run sdq-mlx serve mlx-community/Qwen3.5-0.8B-4bit --port 8080

# 2. Fine-tune a 4-bit model in flat O(1)-depth memory without OOM / swap thrashing
uv run sdq-mlx finetune --model mlx-community/Qwen3.5-0.8B-4bit --data train.jsonl -o my_lora.safetensors
uv run sdq-mlx serve mlx-community/Qwen3.5-0.8B-4bit --adapter my_lora.safetensors --port 8080

# 3. Or run the reproducible M5 hardware benchmark suite (~20s)
uv run sdq-mlx bench-all
uv run sdq-mlx bench-engram
```

*(Full no-OOM fine-tuning walkthrough for 16GB/24GB MacBooks: **[`docs/TUTORIAL_FINETUNE_NO_OOM.md`](docs/TUTORIAL_FINETUNE_NO_OOM.md)** · Upstream `mlx-lm` patch guide: **[`docs/UPSTREAM_MLX_LM_PATCH.md`](docs/UPSTREAM_MLX_LM_PATCH.md)** · Optional DeepSeek Harness plugin: `dsh plugin --profile web add ./dsh-plugin-sdq-mlx`)*

---

## Mathematical Technical Notes (PDFs)

Each subsystem in `sdq-mlx` is documented with formal proofs, bit-level memory layouts, error bounds, and analytical hardware break-even equations in [`docs/papers/`](docs/papers/):

| Technical Note (PDF) | Code Module | What It Derives Mathematically |
| :--- | :--- | :--- |
| **[01 — Split-Displacement Quantization & Cancellation-Free Metal Kernels](docs/papers/01_sdq_cancellation_free_delta_kernels.pdf)** | [`sdq_mlx/kernels.py`](sdq_mlx/kernels.py) | Two-pass `FP16`/`BF16` cancellation blow-up $\mathcal{O}(\varepsilon_{\text{mach}}/\sigma)$, bias-cancelling `split_rescaled_qmm` (`1.0000` cosine down to $\sigma = 10^{-7}$), rationalized `RMSNorm`, two-branch `SwiGLU`, centered `Softmax`, and $254^S$ multi-slice `INT8` outlier split (`30,254x` lower normal-channel error). |
| **[02 — Delta-Prefill RoPE KV Surgery & Hybrid Speculative Decode](docs/papers/02_delta_prefill_and_hybrid_speculative_decode.pdf)** | [`sdq_mlx/inference.py`](sdq_mlx/inference.py), [`server.py`](sdq_mlx/server.py) | RoPE $\mathrm{SO}(2)$ group homomorphism $\mathcal{R}(\Delta_{\text{pos}})K_j^{\text{old}} = \mathcal{R}(j+\Delta_{\text{pos}})k_j$, 4-span causal KV surgery (`46.6 ms` vs `1,398.1 ms` = `29.99x` at `7.2K` tokens), 4-edit periodic partial refresh (`12/12` = `100%` exact top-1 match, $\max D_{\text{KL}} = 0.0041$), and non-invertible `GatedDeltaNet` `ArraysCache` snapshotting. |
| **[03 — Outlier-Peeled Split-Engram / PLE Store & `F_NOCACHE` NVMe Tiering](docs/papers/03_split_engram_ple_nocache_store.pdf)** | [`sdq_mlx/engram.py`](sdq_mlx/engram.py) | Why Pareto channel outliers collapse naive 2-bit gate dot products (`cos = 0.491`), exact `2.44–3.00 bit/dim` outlier-peeled Wired-RAM base (`2.67x–3.28x` smaller than `FP8`, `0.99942` gate correlation), and gate-filtered `fcntl(fd, F_NOCACHE, 1)` `pread` skipping `68.9%–83.1%` of SSD reads. |
| **[04 — `O(1)`-Depth 4-Bit Forward-Only LoRA & Free Hessian Safety Gates](docs/papers/04_o1_depth_streaming_lora_and_safety_gates.pdf)** | [`sdq_mlx/trainer.py`](sdq_mlx/trainer.py) | `O(1)` block-streaming + Attention/MLP sub-barriers & probe micro-tiling (`293.3 MB -> 329.9 MB` vs `662.9 MB -> 2,975.1 MB` QLoRA across `L=4 -> 64`, **`2.26x–9.02x` less RAM at every depth**), `--mode auto` memory planner, subtraction-free Cross-Entropy delta, and free Hessian-trace veto. |
| **[05 — Group-64 Zero-Skip 4-Bit GEMV Break-Even & Pre-Log Linear-STFT](docs/papers/05_zero_skip_gemv_and_prelog_linear_stft.pdf)** | [`sdq_mlx/kernels.py`](sdq_mlx/kernels.py), [`audio.py`](sdq_mlx/audio.py) | Analytical two-pass Metal GEMV break-even sparsity $p^\star \approx 45\%$, 2-step calibrated dense-`SwiGLU` auto-bypass (`1.003x` stock speed, zero accuracy loss; `1.33x–2.06x` on sparse `ReLU^2` FFN), and proof of the $\log(1 + \frac{a}{1+b})$ post-log Mel subtraction SNR trap (`+4.69 dB` to `+15.2 dB` gain in `0.40 ms`). |

---

## Empirical Validation & Honest Trade-Offs (16 GB Apple M5 · macOS 26.5.1 · MLX 0.33.0)

![Empirical 6-Panel Hardware Validation on 16 GB Apple M5](benchmarks/m5_validation_6panel.png)

| Optimization | Measured Gain on M5 | Honest Catch / Break-Even Regime |
| :--- | :--- | :--- |
| **Mid-File KV Edits (`DeltaPrefillSession`)** | **`29.99x` faster TTFT** at `7.2K` tokens (`1,398.1 ms -> 46.6 ms`); **`31.7x`** multi-turn HTTP SSE TTFT (`779 ms -> 24.6 ms`) | Auto-triggers a clean prefix-preserving refresh every `4` consecutive mid-file edits (or `>22%` cumulative rewrite) so suffix drift never accumulates (`12/12` = `100%` top-1 match, `KL <= 0.0041`). |
| **Split-Engram / PLE Store (`SDQSplitEngramStore`)** | **`2.67x–3.28x` smaller Wired RAM** than `FP8` + **`68.9%–83.1%` SSD reads skipped** (`0.995–0.988` cosine, `0` page-cache bloat) | `0%` speedup if your Mac already has enough spare RAM to hold the entire unquantized `20 GB–200 GB+` table in memory. Built for "borderline RAM" Macs where weights fit in RAM and the lookup table lives on NVMe. |
| **Hybrid `ArraysCache` Speculative Decode** | **`1.48x–1.66x` faster `tok/s`** on `Qwen3.5` (`GatedDeltaNet`), `0 MB` draft model RAM, `100%` lossless greedy output | Speedup comes from prompt/history n-gram overlap (code refactoring, JSON tool calls, RAG). On novel creative prose with no repeated phrases, adaptive backoff throttles speculation to `~1.0x` (zero regression). |
| **Group-64 Zero-Skip 4-Bit Metal GEMV** | **`1.33x–2.06x` faster `down_proj`** at `75%–95%` group sparsity (`ReLU^2` / gated-sparse FFN) | Unconditional zero-skipping is slower below `~45%` sparsity. `SparseGroup64Linear` auto-calibrates in 2 steps and locks direct stock MLX (`1.003x`, zero clipping) on dense `SwiGLU` models. |
| **`O(1)`-Depth 4-Bit LoRA (`sdq-mlx finetune`)** | **`2.26x–9.02x` lower step RAM across ALL depths** (`293.3 -> 329.9 MB` vs `662.9 -> 2,975.1 MB` QLoRA from `L=4 -> 64`) | Forward-only `SDQ` takes more steps than exact backprop when backprop fits in RAM, so `--mode auto` (default) runs native AdamW QLoRA when Unified Memory has headroom and switches to `O(1)` SDQ only when QLoRA would OOM/swap. |

---

## Optional DeepSeek Harness (`@deepseek-ai/dsh`) Plugin & Zero-Network `/sdq-report`

![Running inside stock DeepSeek Harness](benchmarks/dsh_plugin_ui.png)

```bash
dsh plugin --profile web add ./dsh-plugin-sdq-mlx
dsh --profile web
```

### Help Needed from `128 GB–512 GB` Mac Studio / Ultra & Multi-Mac Mini Owners

Everything above was built and tested on a single **16 GB Apple M5 MacBook**, so the full-scale `20 GB–200 GB+` `F_NOCACHE` Engram / `ple_embedding` tiering and Bonjour / Thunderbolt `bridge0` multi-Mac pooling need testing on larger Macs.

To share numbers or a crash trace safely, run:
```bash
uv run sdq-mlx report --note "Mac Studio 192GB / tested bench-engram + serve"
```
`sdq_mlx/report.py` has **zero networking imports** (`socket`, `urllib`, `http`, `requests`, `ssl`, etc. are forbidden by an AST unit test in [`tests/test_sdq_mlx.py`](tests/test_sdq_mlx.py)), scrubs usernames, paths, tokens, and IPs, and prints plain text to your terminal so you can inspect everything before pasting into a GitHub issue.

## License

MIT
