# SpliceLab (splice-lab)

**SpliceLab combines AI model files, layers, or LoRA adapters on your computer and checks that the pieces are compatible before and after merging.**

The full source is available in this repository under the MIT License. A packaged release ZIP is also **[available on Gumroad](https://meitzcraft7.gumroad.com/l/sxjmqq)** for a pay-what-you-want price starting at $9 (suggested $19), one-time.

Python 3.9 or newer. Uses only the Python standard library.

## Quick start

Run these commands in any folder. Requires Python 3.9 or newer.

```bash
pip install splice-lab
splice-lab demo
```

Creates small sample model files, merges them, compares merge recipes, and previews a mergekit export.

![SpliceLab terminal demo](https://raw.githubusercontent.com/jmeitz-claw/splice-lab/main/assets/splice-lab-terminal-demo.gif)

## Install from GitHub

Alternatively, install from source:

```bash
git clone https://github.com/jmeitz-claw/splice-lab.git
cd splice-lab
pip install --no-deps .
```

You can also run `pip install --no-deps .` in the extracted Gumroad download.

## Benchmark at a glance

Inspected public Hugging Face tiny-random Llama and GPT-2 checkpoints in under 0.31 ms on average. All 9 clean benchmark merges passed validation. On 24 labeled compatibility cases, including 18 planted failures, all 24 matched the expected result. Compatibility checks do not establish how well a merged model performs on real tasks. See [BENCHMARK_OSS.md](https://github.com/jmeitz-claw/splice-lab/blob/main/BENCHMARK_OSS.md).

## Why SpliceLab?

- **Zero dependencies (pure Python 3.9+ stdlib):** Inspect `.safetensors` headers without loading the weights and run small/medium splices without PyTorch or NumPy.
- **Exact binary `.safetensors` I/O:** Supports `F32`, `F16`, `BF16` (exact IEEE-754 round-to-nearest-even bit conversion), `I32`, `I64`, and `U8` with strict header/offset validation (exits `2` on truncated, overlapping, out-of-bounds, misaligned, or malformed files).
- **Pre-flight & Post-flight Compatibility Critic (`SL001`–`SL008`):** Catches shape mismatches, missing keys, vocab drift, dtype truncation, `NaN`/`Inf`, L2 norm blowups/collapses, LoRA rank/module mismatches, and recipe/path-traversal escapes before burning compute.
- **7 Splicing Algorithms:** `linear`, `slerp` (with collinear zero-NaN fallback), `task_arithmetic`, `ties`, `dare_linear`, `dare_ties` (deterministic per-tensor seeding), `passthrough` (Frankenmerge layer remapping), and `lora` adapter merging with alpha/rank scaling.
- **4-Agent Autonomous Optimization Loop:** Proposer → Tensor Critic → Splice Evaluator (built-in probe or external `--eval-cmd`) → Pareto Prioritizer, with recipe SHA-256 deduplication, cooldown, and budget caps.
- **Ready for CI & Coding Agents:** Exports `mergekit` YAML, starter Ollama `Modelfile`, idempotent PR comment Markdown (`<!-- splice-lab-gate -->`), valid SARIF 2.1.0, fork-safe GitHub Actions workflow, and a 6-tool stdio MCP server (`splice-lab-mcp`).

## Merge your own models

```bash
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

Replace the example filenames with your own checkpoint and recipe files.


To install from the Gumroad download instead of a clone, run `pip install wheels/splice_lab-1.0.1-py3-none-any.whl` in the extracted folder.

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

Drop `mcp-configs/cursor.mcp.json` or `mcp-configs/claude-code.mcp.json` into your editor to expose 7 tools directly to coding agents:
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

See [BENCHMARK_OSS.md](https://github.com/jmeitz-claw/splice-lab/blob/main/BENCHMARK_OSS.md) for real-world HuggingFace `.safetensors` benchmark results.

## Related tools

| Tool | What it does |
| --- | --- |
| [EvalDiff](https://github.com/jmeitz-claw/eval-diff) | Compare agent behavior before and after a model or prompt change. [Store page](https://meitzcraft7.gumroad.com/l/sazloi). |
| [TraceReplay](https://github.com/jmeitz-claw/trace-replay) | Replay recorded agent runs offline and compare behavior. [Store page](https://meitzcraft7.gumroad.com/l/pqxldu). |
| [ToolGate](https://github.com/jmeitz-claw/tool-gate) | Enforce permissions, spending limits, and secret redaction during tool calls. [Store page](https://meitzcraft7.gumroad.com/l/dgshdi). |

<details>
<summary>More tools from the same developer</summary>

- [Local-First Hypothesis Swarm](https://github.com/jmeitz-claw/hypothesis-swarm-obsidian): Research ideas locally and save ranked evidence for Obsidian. [Store page](https://meitzcraft7.gumroad.com/l/zsbrgn).
- [Agent CI Suite v2](https://github.com/jmeitz-claw/agent-ci): Run MCP tool, replay, and loop checks together on each pull request. [Store page](https://meitzcraft7.gumroad.com/l/fbftpk).
- [PerfBisect](https://github.com/jmeitz-claw/perf-bisect): Find the commit that made code slower. [Store page](https://meitzcraft7.gumroad.com/l/twbzdv).
- [MCPLock](https://github.com/jmeitz-claw/mcp-lock): Detect changed or suspicious tools used by AI agents. [Store page](https://meitzcraft7.gumroad.com/l/mjtrsw).
- [LoopLedger](https://github.com/jmeitz-claw/loop-ledger): Find repeated work and wasted tokens in agent runs. [Store page](https://meitzcraft7.gumroad.com/l/kjlksu).
- [MergeLease](https://github.com/jmeitz-claw/merge-lease): Coordinate parallel coding agents across Git worktrees. [Store page](https://meitzcraft7.gumroad.com/l/kzzui).
- [ContextShield](https://github.com/jmeitz-claw/context-shield): Remove hidden instructions and secrets from text before an agent reads it. [Store page](https://meitzcraft7.gumroad.com/l/ykcrdj).

</details>

## License

MIT License. You may use, modify, and redistribute SpliceLab under the MIT terms in [LICENSE](https://github.com/jmeitz-claw/splice-lab/blob/main/LICENSE).
