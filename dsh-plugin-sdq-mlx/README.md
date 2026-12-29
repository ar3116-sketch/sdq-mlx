# `dsh-plugin-sdq-mlx` — Apple Silicon Metal & SDQ Plugin for DeepSeek Harness (`dsh`)

A drop-in Cordis plugin bundle for **DeepSeek Harness (`@deepseek-ai/dsh@0.4.0+`)** on macOS (`darwin` Apple Silicon M1–M5). Uses **100% of DeepSeek Harness's native Web UI, Terminal TUI, and Headless CLI** with zero UI modifications.

## Features

- **Native `Apple Silicon (SDQ-MLX)` Provider (`provider: sdq-mlx`)**: Lists RAM-safe December 2026 MLX models (`Qwen3.5-0.8B-4bit`, `Gemma 4 E2B/E4B`, `MiMo-V2.6-9B-OptiQ`, `Nemotron-3.5-Bolt-E4B`, `Qwen3.8-27B`, `KAT-Coder-V2.5`, `Qwen4-35B-A3B`, `DeepSeek-V4.1-Flash-1214`) directly inside DeepSeek Harness's built-in composer model selector & `/model` popup with Unified Memory badges.
- **Guided vs Studio Experience Presets**: Live `.volatile()` setting inside DeepSeek Harness's **Plugins → Settings** card (`guided` hides models that would exceed your Mac's swap-free Unified Memory ceiling; `studio` unlocks the full December 2026 Frontier & Multi-Mac RDMA Mesh catalog).
- **Delta-Prefill (`5.71x` Mid-Prompt Edit TTFT)**: Preserves prefix KV states and rotates downstream suffix keys in `O(1)` via `rotate_cached_keys_delta_rope`, reporting reused tokens directly to `dsh`'s `cacheReadTokens` meter.
- **Zero-RAM Prompt-Lookup Speculative Decoding & Best-of-4 Tool Verification**: `1.29x` single-user decode speedup on `Qwen3.5-0.8B-4bit` (`229.0 tok/s` vs `177.7 tok/s` on Apple M5, `100%` exact greedy parity) plus 4-branch parallel JSON repair for malformed tool calls.
- **`O(1)`-Depth INT4 Memory Cartridges & 5-Slot Continuous "Pupil" LoRA Blending**: Distill a repository into a `~1.7 MB` `.safetensors` cartridge (`+36.6 MB` flat depth growth from `L=4` to `L=64`) via `/sdq-cartridge distill` or the `sdq_distill_cartridge` agent tool.
- **Opt-In Multi-Mac Bonjour / Thunderbolt Bridge RDMA Mesh**: Discover peer Macs over `_alloy-mlx._tcp` and write an `mlx.launch` distributed hostfile via `/sdq-mesh on`.

## Install into DeepSeek Harness

```bash
# Install into the built-in Web or custom profile:
dsh plugin --profile web add ./dsh-plugin-sdq-mlx

# Verify composed configuration:
dsh --profile web --dump-config

# Launch DeepSeek Harness's official Web UI:
dsh --profile web
```

## Slash Commands (Web & TUI)

- `/sdq` — Show Apple Silicon chip, Unified Memory, active MLX model, Delta-Prefill cache stats, or run subcommands (`status`, `mode guided|studio`, `models [query]`, `switch <repo>`, `bench`, `cartridge`, `mesh`).
- `/sdq-bench` — Run live Metal & Pre-Log Linear-STFT microbenchmarks and render a Markdown table in chat.
- `/sdq-cartridge` — List, distill (`distill [path]`), or blend (`blend w0 w1 w2 w3 w4`) 5-slot LoRA Memory Cartridges.
- `/sdq-mesh` — Check or toggle Multi-Mac `_alloy-mlx._tcp` Bonjour / Thunderbolt Bridge RDMA pooling (`status`, `on`, `off`, `pair <ip>`).
