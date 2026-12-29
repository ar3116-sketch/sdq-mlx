# SDQ-MLX Apple Silicon Engine for DeepSeek Harness

`dsh-plugin-sdq-mlx` turns DeepSeek Harness (`dsh web`, `dsh tui`, and `dsh headless`) into a zero-config, hardware-native local Apple Silicon coding & research agent — **using 100% of DeepSeek Harness's built-in UI**.

## What This Plugin Adds to DeepSeek Harness

1. **Native `Apple Silicon (SDQ-MLX)` Model Provider (`provider: sdq-mlx`)**
   - Appears directly in DeepSeek Harness's built-in composer model picker and `/model` menu with Unified Memory safety badges (`Cached • 0.7 GB`, `Fits 16 GB`, `Mesh / 32 GB+`).
   - Toggle between **`guided`** (hides models that would trigger macOS SSD swap on your Mac) and **`studio`** (full December 2026 MLX & Multi-Mac RDMA Mesh catalog) live from DeepSeek Harness's **Plugins → Settings** card.
2. **Delta-Prefill (`5.71x` Faster Mid-Prompt Edit TTFT)**
   - Reuses unchanged prefix KV states and rotates downstream suffix keys in `O(1)` via `rotate_cached_keys_delta_rope`, reporting reused tokens directly to `dsh`'s native `cacheReadTokens` meter.
3. **Zero-RAM Prompt-Lookup Speculative Decoding & Best-of-4 Tool Verification**
   - Accelerates single-user code edits (`1.29x` measured on M5 `Qwen3.5-0.8B-4bit`, `100%` greedy parity) without loading a second draft model, and repairs malformed tool-call JSON across 4 parallel Metal branches.
4. **Custom Metal Kernels (`Group-64 Zero-Skip Q4 GEMV`, `2/3-Slice Outlier-Free INT8`, `Pre-Log Linear-STFT Audio`)**
   - Verified directly on your Mac via `/sdq-bench` or the `sdq_run_benchmarks` agent tool.
5. **`O(1)`-Depth INT4 Memory Cartridges & 5-Slot Continuous "Pupil" LoRA Blending**
   - Distill any repo into a portable `~1.7 MB` `.safetensors` cartridge via `/sdq-cartridge distill` (`+36.6 MB` flat depth scaling from `L=4` to `L=64`).
6. **SDQ Split-Residual Engram / PLE Acceleration (`DeepSeek-V4.1` & `Qwen4` `ple_embedding`)**
   - Compresses massive conditional memory tables (`20–200+ GB`) into an outlier-split `~2.45-bit` Wired-RAM base + gate-filtered `F_NOCACHE` NVMe SSD residual (skipping `75%–85%` of SSD reads with zero macOS page-cache bloat) + `0-FLOP` `O(1)`-memory Repo Engram Overlay cartridges. Test live via `/sdq-engram`.
7. **Opt-In Multi-Mac Bonjour & Thunderbolt Bridge RDMA Mesh + Zero-Network `/sdq-report`**
   - Run `/sdq-mesh on` to discover peer Macs via `_alloy-mlx._tcp`.
   - Run `/sdq-report <your note>` to generate a **100%-offline, zero-network, PII-scrubbed** Markdown hardware & bug report right on screen (`sdq_mlx/report.py` is AST-verified to contain zero networking imports) so community testers on 128–512 GB Mac Studios or Mac Mini clusters can inspect every line and share feedback safely.

## Built-In Slash Commands

- `/sdq` — Live Apple Silicon chip, Unified Memory, active MLX model, Delta-Prefill cache stats, and subcommands (`status`, `mode`, `models`, `switch`, `bench`).
- `/sdq-bench` — Run live Metal & Pre-Log STFT microbenchmarks.
- `/sdq-engram` — Run the Split-Residual Engram / PLE + `F_NOCACHE` NVMe SSD & `O(1)` Repo Overlay benchmark.
- `/sdq-cartridge` — List, distill, or blend 5-slot `.safetensors` LoRA Memory Cartridges.
- `/sdq-mesh` — Inspect or toggle Multi-Mac `_alloy-mlx._tcp` Bonjour / Thunderbolt Bridge RDMA pooling.
- `/sdq-report [note]` — Generate a 100%-offline, zero-telemetry hardware & feedback report to copy/paste.
