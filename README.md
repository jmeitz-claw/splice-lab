# SpliceLab (`splice-lab`) v1.0.0

**Offline Multi-Agent Neural Splicing Workbench** — zero-dependency, pure Python 3.9+ stdlib toolkit and MCP server for inspecting, pre-flight validating, executing, and autonomously Pareto-optimizing offline weight, layer, and LoRA splices on binary `.safetensors` checkpoints.

## Why SpliceLab?

- **Zero dependencies (pure Python 3.9+ stdlib):** Inspect multi-GB `.safetensors` headers in sub-millisecond time and run small/medium splices without PyTorch or NumPy.
- **Exact binary `.safetensors` I/O:** Supports `F32`, `F16`, `BF16` (exact IEEE-754 round-to-nearest-even bit conversion), `I32`, `I64`, and `U8` with strict header/offset validation (exits `2` on truncated, overlapping, out-of-bounds, misaligned, or malformed files).
- **Pre-flight & Post-flight Compatibility Critic (`SL001`–`SL008`):** Catches shape mismatches, missing keys, vocab drift, dtype truncation, `NaN`/`Inf`, L2 norm blowups/collapses, LoRA rank/module mismatches, and recipe/path-traversal escapes before burning compute.
- **7 Splicing Algorithms:** `linear`, `slerp` (with collinear zero-NaN fallback), `task_arithmetic`, `ties`, `dare_linear`, `dare_ties` (deterministic per-tensor seeding), `passthrough` (Frankenmerge layer remapping), and `lora` adapter merging with alpha/rank scaling.
- **4-Agent Autonomous Optimization Loop:** Proposer → Tensor Critic → Splice Evaluator (built-in probe or external `--eval-cmd`) → Pareto Prioritizer, with recipe SHA-256 deduplication, cooldown, and budget caps.
- **Ready for CI & Coding Agents:** Exports `mergekit` YAML, starter Ollama `Modelfile`, idempotent PR comment Markdown (`<!-- splice-lab-gate -->`), valid SARIF 2.1.0, fork-safe GitHub Actions workflow, and a 6-tool stdio MCP server (`splice-lab-mcp`).

## Quick Start

```bash
# Install from source (GitHub clone or extracted release zip)
pip install --no-deps .

# Or install the wheel included in the release zip
pip install wheels/splice_lab-1.0.0-py3-none-any.whl

# Run the self-contained offline demo
splice-lab demo

# Fast header-only inspection of any .safetensors checkpoint
splice-lab inspect model.safetensors

# Pre-flight validate a splice recipe (emits JSON, PR Markdown, SARIF 2.1.0)
splice-lab validate splice-recipe.json --out-sarif splice-lab.sarif --out-md comment.md

# Execute a splice and verify post-flight norms & finiteness
splice-lab splice splice-recipe.json --output spliced.safetensors

# Dry-run: pre-flight + peak-RAM / output-size estimate, writes nothing
splice-lab splice splice-recipe.json --dry-run --json

# Refuse to write if the estimated peak RAM exceeds a budget; override the DARE seed
splice-lab splice splice-recipe.json --memory-budget-mb 4096 --seed 123

# Sharded HuggingFace checkpoints work directly (directory or index file)
splice-lab inspect ./llama-7b/
splice-lab inspect ./llama-7b/model.safetensors.index.json

# Run the 4-agent autonomous Pareto optimization loop
splice-lab optimize --donors donor_a.safetensors donor_b.safetensors --base base.safetensors --max-trials 10 --out-dir ./swarm_out

# Export winning recipe to mergekit YAML or Ollama Modelfile
splice-lab export-recipe ./swarm_out/best_recipe.json --format mergekit -o mergekit.yml
splice-lab export-recipe ./swarm_out/best_recipe.json --format ollama --model-name hybrid-coder -o Modelfile
```

## Sharded Checkpoints, Streaming & Receipts

- **Sharded inputs:** donors, `base_model`, and passthrough slice sources may be a single `.safetensors`, a `model.safetensors.index.json`, or a checkpoint directory. Shards are read header-only for inspection; shard paths that escape the checkpoint directory are rejected.
- **Streaming execution:** splices are computed and written one tensor at a time, so peak memory scales with the largest tensor, not the full model. Very large single tensors (e.g. huge embedding matrices) are still decoded as Python lists, so check `--dry-run` estimates first.
- **Receipts:** `splice --json` reports `output_sha256` and `output_weights_sha256` (payload-only, stable across runs and across single-file vs sharded inputs), plus `memory_estimate`.
- **LoRA:** donor `alpha` may be given in the recipe or is auto-detected from adapter `__metadata__` / `adapter_config.json`; scaling uses `alpha / r` folded into `lora_B`. Note that merging `lora_A` and `lora_B` separately is an approximation of merging the products `B @ A`.
- **SLERP antipodal pairs** (`cos -> -1`) fall back to linear interpolation, matching mergekit; at `t = 0.5` this cancels to zero.
- **Ollama:** SpliceLab writes `.safetensors`; convert to GGUF with llama.cpp before `ollama create` (the exported Modelfile spells out the steps).

## CLI Subcommands & Exit Codes

- `inspect`, `validate`, `splice`, `optimize`, `export-recipe`, `init`, `demo`, `mcp`
- Exit codes: `0` pass/success, `1` compatibility/quality gate failed (`SL001`–`SL008`), `2` CLI/config/malformed binary input error.

## MCP Server (`splice-lab-mcp`)

Drop `mcp-configs/cursor.mcp.json` or `mcp-configs/claude-code.mcp.json` into your editor to expose 6 tools directly to coding agents:
`splice_inspect`, `splice_validate`, `splice_execute`, `splice_optimize`, `splice_export_recipe`, `splice_explain_report`.

## Compatibility & Safety Rules (`SL001`–`SL008`)

| Rule | Meaning |
|---|---|
| `SL001` | Tensor shape mismatch between donors (including passthrough layer hidden-dim drift) |
| `SL002` | Missing or unaligned tensor keys / incompatible layer counts |
| `SL003` | Embedding / vocab size mismatch (`embed_tokens`, `lm_head`, `wte`) |
| `SL004` | Dtype incompatibility or unsafe precision truncation (`F32`/`BF16` → `F16`) |
| `SL005` | Non-finite values (`NaN` or `Inf`) in donor or spliced weights |
| `SL006` | L2 norm / RMS weight blowup or collapse outside donor envelope |
| `SL007` | LoRA rank, alpha, pair, or target-module incompatibility |
| `SL008` | Invalid recipe parameters, out-of-range layer slices, or path traversal / symlink escape |

See [BENCHMARK_OSS.md](BENCHMARK_OSS.md) for real-world HuggingFace `.safetensors` benchmark results.
