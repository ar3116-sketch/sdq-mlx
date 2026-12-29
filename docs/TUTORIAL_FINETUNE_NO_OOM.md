# Tutorial: Fine-Tune a 4-Bit LLM on a 16GB / 24GB MacBook Without OOMing (and Serve It in Cursor / Cline)

When you fine-tune a 32-to-64 layer 4-bit LLM with standard QLoRA backpropagation on Apple Silicon, MLX has to hold every layer's intermediate forward activations in Unified Memory until the backward pass unwinds (`O(L)` activation memory). On a **16GB or 24GB MacBook**, as soon as the model weights take up 70%–80% of RAM (e.g. a 14B–24B 4-bit model on 16GB, or a 27B–32B 4-bit model on 24GB), that extra `2–6 GB` activation tape pushes macOS straight into SSD swap thrashing or an Out-Of-Memory crash.

`sdq-mlx finetune` uses **Split-Displacement Quantization (`SDQ`)** to stream clean + perturbed states `(h0, dh)` **one Transformer block at a time (`O(1)` depth memory)**, freeing layer `l`'s buffers before layer `l+1` runs (`+36.6 MB` total depth growth from `L=4` to `L=64` layers vs `+2,312.3 MB` for QLoRA).

> **Honest Reality Check (When to use `sdq-mlx finetune` vs QLoRA):**
> - If your model + QLoRA activation tape **already fits comfortably in RAM** with gigabytes to spare (e.g. a 0.8B–3B model on 16GB), use standard `mlx_lm.lora` backprop — exact gradients converge in fewer wall-clock seconds per epoch.
> - Use **`sdq-mlx finetune`** when backprop **doesn't fit in RAM without swapping** (e.g. adapting a 14B–24B 4-bit model on 16GB, a 32B 4-bit model on 24GB, or personalizing a live loaded model in-place with flat memory).

---

## Step 1: Install `sdq-mlx`

```bash
git clone https://github.com/ar3116-sketch/sdq-mlx.git
cd sdq-mlx
uv sync   # or: pip install -e .
```

---

## Step 2: Prepare Your Training Data (`.jsonl` or Plain Code/Docs)

`sdq-mlx finetune` accepts standard chat `.jsonl`, instruction `.jsonl`, or even a folder of `.py` / `.ts` / `.md` files:

```bash
cat > train.jsonl << 'EOF'
{"messages": [{"role": "system", "content": "You write concise Apple Silicon MLX code."}, {"role": "user", "content": "How do I open an NVMe shard without polluting macOS Unified Memory page cache?"}, {"role": "assistant", "content": "Open the file descriptor with os.open() and set fcntl.fcntl(fd, fcntl.F_NOCACHE, 1) before calling os.pread()."}]}
{"messages": [{"role": "system", "content": "You write concise Apple Silicon MLX code."}, {"role": "user", "content": "How do I shift cached RoPE keys after inserting delta_pos tokens upstream?"}, {"role": "assistant", "content": "Reshape keys from [B, H, L, D] to [B*H*L, 1, 1, D] and call mx.fast.rope(..., offset=delta_pos) once."}]}
EOF
```

---

## Step 3: Run Swap-Free `O(1)`-Depth Fine-Tuning

### Quick test on any 16GB Mac (`Qwen3.5-0.8B-4bit`, ~45 seconds):
```bash
uv run sdq-mlx finetune \
  --model mlx-community/Qwen3.5-0.8B-4bit \
  --data train.jsonl \
  --steps 40 \
  --rank 8 \
  --probes 8 \
  --seq-len 128 \
  -o my_adapter.safetensors
```

### Large-model recipe (e.g. `14B` on 16GB Mac or `32B` on 24GB Mac without OOM):
Drop `--probes` to `4` and `--seq-len` to `128–256` to keep step delta overhead under `~550 MB` across all 48–64 layers:

```bash
# Example for 24GB MacBook Pro (32B 4-bit weights = ~18 GB, leaving ~1.1 GB flat working room):
uv run sdq-mlx finetune \
  --model mlx-community/Qwen2.5-Coder-32B-Instruct-4bit \
  --data ./my_repo_docs_or_jsonl \
  --steps 120 \
  --rank 8 \
  --probes 4 \
  --seq-len 192 \
  --targets q_proj,v_proj \
  -o repo_32b_lora.safetensors
```

Built-in safety guards run automatically on every step:
- **Exact Cancellation-Free Cross-Entropy Delta** (Theorem 3.1 in [`docs/papers/04_o1_depth_streaming_lora_and_safety_gates.pdf`](papers/04_o1_depth_streaming_lora_and_safety_gates.pdf)) preserves small-perturbation signal in 4-bit where naive 16-bit MeZO diverges.
- **Free Antithetic Hessian-Trace Sharpness Gate + 16-State Rollback Ring** vetoes noisy steps before adapter collapse.

---

## Step 4: Serve Your Adapter Live in Cursor, Cline, Roo Code, or OpenWebUI

Start the drop-in OpenAI-compatible server with your new `.safetensors` cartridge attached:

```bash
uv run sdq-mlx serve mlx-community/Qwen3.5-0.8B-4bit \
  --adapter my_adapter.safetensors \
  --port 8080
```

Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1` (API key can be any placeholder string like `local`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mlx-community/Qwen3.5-0.8B-4bit",
    "user": "my-coding-session",
    "messages": [
      {"role": "user", "content": "How do I read an SSD shard on macOS without evicting LLM weights?"}
    ]
  }'
```

Every subsequent mid-file edit sent with the same `"user"` / `X-Session-Id` automatically uses **Delta-Prefill KV-cache surgery** (`~46 ms` TTFT at `7.2k` tokens, with automatic drift refresh every 8 edits) and **Zero-RAM Prompt-Lookup Speculative Decoding**.
