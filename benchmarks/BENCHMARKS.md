### Reproducible Benchmark Results — Apple M5 (16 GB, macOS 26.5.1, MLX 0.33.0)

| Benchmark (`uv run python -m sdq_mlx.cli bench-all`) | Baseline | `sdq-mlx` / `Alloy` | Result |
| :--- | :--- | :--- | :--- |
| **M5 Matrix Crossover (`4096x4096` INT4)** | `M=1` GEMV: `0.344 ms` | `M=4`: **`0.367 ms`** · `M=16`: **`0.405 ms`** | **4 branches faster than 1**; 16 tokens in `1.18x` step time |
| **Zero-RAM Prompt-Lookup Speculative (`Qwen3.5-0.8B-4bit`)** | `177.7 tok/s` (Eager `M=1`) | **`229.0 tok/s`** (`176.0` compiled `M=1`) | **`1.29x` single-user speedup**, `1.58` tok/pass, `100%` exact parity (`True`) |
| **Group-64 Zero-Skip `down_proj` (`14336->4096`, 75% sparse)** | `0.655 ms` (Dense QMM) | **`0.493 ms`** (`75.0%` W0 skipped) | **`1.33x` faster**, `1.000000` cosine |
| **Zero-Calibration Outlier-Free INT8 (`1,800x` outliers)** | `100.5%` normal-ch err | 2-slice: **`0.820%`** · 3-slice: **`0.00321%`** | **`122x` / `31296x` lower error** riding idle tile rows |
| **Temporal-Delta `4-bit x 4-bit` `MXFP4` (`W4A4`)** | `5.31%` rel error | **`0.138%` rel error** | **`38.5x` cleaner `W4A4`** without SVDQuant calibration |
| **Pre-Log Linear-STFT Voice Canceller (`+18 dB` HVAC)** | `+9.26 dB` (Post-log sub) | **`+13.96 dB`** (`0.27 ms`) | **`+4.69 dB` SNR gain** (`cos 0.939 -> 0.981`) |
| **5-Slot Continuous Pupil LoRA Mixture (`1` W0 Read)** | `176.0 tok/s` (0-LoRA) | **`141.3 tok/s`** (5 simultaneous LoRAs) | Blends 5 domain cartridges dynamically in 1 weight read |
| **`O(1)`-Depth INT4 Training (`L = 4 -> 64` blocks)** | `+2312.3 MB` (QLoRA `O(L)`) | **`+36.6 MB`** (`SDQ` streaming) | **`63.2x` flatter depth memory** + `1.0000000` small-sigma cosine |
