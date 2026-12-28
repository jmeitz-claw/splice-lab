# SpliceLab v1.0.0 — Real-World Open-Source Benchmark

Reproducible benchmark executed on real public HuggingFace `.safetensors` checkpoints using pure Python 3.13.5 stdlib (zero PyTorch/NumPy).

## 1. Real HuggingFace `.safetensors` Header Inspection (50-run timing)

| Public HuggingFace Model | File Size | Header | Tensors | Parameters | Layers | Mean Inspect | p95 Inspect |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hf-internal-testing/tiny-random-LlamaForCausalLM` | 4,131,280 B (4.0 MB) | 2,184 B | 21 | 1,032,272 | 2 (`model.layers.0..1`) | **0.1503 ms** | **0.2107 ms** |
| `hf-internal-testing/tiny-random-gpt2` | 453,864 B (444 KB) | 5,984 B | 64 | 111,968 | 5 (`transformer.h.0..4`) | **0.2993 ms** | **0.3081 ms** |

## 2. Clean Splice Suite (Zero False Positives)

All 9 clean splices across all 8 algorithm variants passed pre-flight and post-flight validation (**0/9 false positives**) and produced spec-compliant binary `.safetensors` files verified by strict re-parsing:

| Splice Variant | Passed | Tensors | Params | Layers | Max Norm Drift | Elapsed | Throughput |
|---|:---:|---:|---:|---:|---:|---:|---:|
| `linear` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | 0.4265 | 75.17 ms | 1.49M params/s |
| `slerp` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | **0.0000** | 89.74 ms | 1.25M params/s |
| `slerp` (`tiny-llama` 1.03M) | PASS | 21 | 1,032,272 | 2 | **0.0000** | 882.36 ms | 1.17M params/s |
| `task_arithmetic` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | 0.4435 | 87.58 ms | 1.28M params/s |
| `ties` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | 0.1958 | 209.06 ms | 535.6K params/s |
| `dare_linear` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | 0.3570 | 132.30 ms | 846.3K params/s |
| `dare_ties` (`tiny-gpt2`) | PASS | 64 | 111,968 | 5 | 0.4029 | 252.76 ms | 443.0K params/s |
| `passthrough` 5→8L (`tiny-gpt2`) | PASS | 100 | 150,080 | **8** | 0.1749 | 61.54 ms | **2.44M params/s** |
| `lora` TIES (rank-4) | PASS | 2 | 256 | 1 | 0.1597 | 1.83 ms | 140.2K params/s |

## 3. Labeled Compatibility & Safety Critic Suite (`SL001`–`SL008`, 24 Cases)

Evaluated 6 clean controls + 18 planted failure scenarios covering every rule `SL001`–`SL008` (including real cross-architecture `tiny-llama` vs `tiny-gpt2`, shape drift, missing keys, vocab drift, BF16/F16 dtype issues, NaN & Inf injection, L2 norm blowups, LoRA rank/module/alpha mismatches, invalid DARE drop rate, out-of-range layer slice, and symlink escape):

- **True Positives:** 18 / 18 | **False Positives:** 0 / 6 | **True Negatives:** 6 / 6 | **False Negatives:** 0
- **Precision:** **1.0000** | **Recall:** **1.0000** | **F1:** **1.0000**
- **Exact Rule-ID Matches:** **24 / 24**
- **Valid SARIF 2.1.0 Reports:** **24 / 24**
- **Mean Latency:** **22.50 ms**

## 4. Autonomous 4-Agent Pareto Optimization Loop (`tiny-gpt2`)

Ran `splice-lab optimize` across `slerp, linear, task_arithmetic, ties, dare_ties, dare_linear` with `--max-trials 12 --include-probe-invalids`:

- **Total Proposed:** 12
- **Blocked Pre-flight (Tensor Critic `SL008`):** 2
- **Caught Post-flight (Norm Critic `SL006`):** 1
- **Cleanly Evaluated:** 9
- **Winning Pareto Recipe:** `slerp (t=0.5)` — **quality `0.8353`**, **norm drift `0.0000`**
- **Total Wall Time:** **2,799.06 ms**
- **`mergekit` YAML Export:** Valid (`merge_method: slerp`, `base_model:` = t=0 donor, `t: 0.5`, `dtype: bfloat16`)

## Benchmark harness

These results were produced with a local benchmark harness (`run_benchmark.py`), which is not included in this release.

## 5. Post-Audit Hardening Checks (sharded checkpoints, streaming memory, receipts)

### 5a. Sharded HuggingFace-style checkpoints (derived by splitting the real HF models into `model-0000i-of-0000N.safetensors` + `model.safetensors.index.json`)

| Sharded checkpoint | Shards | Tensors | Params | Mean Inspect | p95 Inspect | Weights SHA-256 == single file |
|---|---:|---:|---:|---:|---:|:---:|
| `tiny-random-LlamaForCausalLM` (sharded) | 3 | 21 | 1,032,272 | **0.5668 ms** | **0.7407 ms** | yes |
| `tiny-random-gpt2` (sharded) | 2 | 64 | 111,968 | **0.7546 ms** | **0.8282 ms** | yes |

| Splice (tiny-gpt2 donors, sharded 2-way / 3-way; base sharded for TIES/DARE) | Single-file | Sharded | `output_weights_sha256` identical |
|---|:---:|:---:|:---:|
| `linear` | PASS (68.39 ms) | PASS (71.83 ms) | yes |
| `slerp` | PASS (99.90 ms) | PASS (127.96 ms) | yes |
| `ties` | PASS (270.41 ms) | PASS (228.51 ms) | yes |
| `dare_ties` | PASS (252.97 ms) | PASS (264.32 ms) | yes |

### 5b. Streaming memory (synthetic F32 pair: 2 x ~10.5 MB, 8 layers of 512x512 + 1024x512 embedding; linear merge)

| Build | Peak traced memory (`tracemalloc`) | Max RSS | Elapsed |
|---|---:|---:|---:|
| v1.0.0 (accumulates all output tensors) | 150.0 MB | 694.1 MB | 18,294.9 ms |
| v1.0.0 hardened (tensor-by-tensor streaming writer) | **78.0 MB** | **372.7 MB** | 16,862.6 ms |

Sharded and memory checks used local scripts (`shard_bench.py`, `mem.py`), which are not included in this release.
