# SpliceLab (splice-lab)

**SpliceLab combines AI model files or layers on your computer and checks that the pieces are compatible before and after merging.**

**SpliceLab Lite** is the free edition, available here and on PyPI under the MIT License. **[SpliceLab Pro](https://meitzcraft7.gumroad.com/l/sxjmqq)** adds TIES, DARE and LoRA merging, `verify`, the optimization loop, the MCP server, and CI reports (PR Markdown, SARIF, step summaries). SpliceLab Pro is pay-what-you-want, starting at $9 (suggested $19), one-time.

Python 3.9 or newer. Uses only the Python standard library.

## Lite and Pro

| Feature | Lite (free, this repository) | Pro ([Gumroad](https://meitzcraft7.gumroad.com/l/sxjmqq)) |
| --- | --- | --- |
| `inspect` for single, sharded and directory checkpoints | Yes | Yes |
| `validate` and `splice` with `linear`, `slerp`, `task_arithmetic`, `passthrough` | Yes | Yes |
| Pre-flight and post-flight critic, dry-run, `--memory-budget-mb`, receipts | Yes | Yes |
| `--json`, `--out-json`, `export-recipe` (mergekit YAML, Ollama Modelfile), `init`, `demo` | Yes | Yes |
| `ties`, `dare_linear`, `dare_ties` and `lora` merging | Pro | Yes |
| `verify`: re-derive a merge and check the output matches the recipe | Pro | Yes |
| `optimize`: 4-agent Pareto optimization loop | Pro | Yes |
| MCP server (`splice-lab mcp`, `splice-lab-mcp`) | Pro | Yes |
| PR-comment Markdown, SARIF 2.1.0, GitHub step summary, CI template | Pro | Yes |

## Quick start

Run these commands in any folder. Requires Python 3.9 or newer.

```bash
pip install splice-lab
splice-lab demo
```

Creates small sample model files, merges them, compares merge recipes, and previews a mergekit export.

![SpliceLab terminal demo](assets/splice-lab-terminal-demo.gif)

## Install from GitHub

Alternatively, install from source:

```bash
git clone https://github.com/jmeitz-claw/splice-lab.git
cd splice-lab
pip install --no-deps .
```

You can also run `pip install --no-deps .` in the extracted Gumroad download.

## Benchmark at a glance

Inspected public Hugging Face tiny-random Llama and GPT-2 checkpoints in under 0.31 ms on average. All 9 clean benchmark merges passed validation. On 24 labeled compatibility cases, including 18 planted failures, all 24 matched the expected result. Compatibility checks do not establish how well a merged model performs on real tasks. See [BENCHMARK_OSS.md](BENCHMARK_OSS.md).

## Why SpliceLab?

- **Zero dependencies (pure Python 3.9+ stdlib):** Inspect `.safetensors` headers without loading the weights and run small/medium splices without PyTorch or NumPy.
- **Exact binary `.safetensors` I/O:** Supports `F32`, `F16`, `BF16` (exact IEEE-754 round-to-nearest-even bit conversion), `I32`, `I64`, and `U8` with strict header/offset validation (exits `2` on truncated, overlapping, out-of-bounds, misaligned, or malformed files).
- **Pre-flight & Post-flight Compatibility Critic (`SL001`–`SL008`):** Catches shape mismatches, missing keys, vocab drift, dtype truncation, `NaN`/`Inf`, L2 norm blowups/collapses, and recipe/path-traversal escapes before burning compute.
- **4 Splicing Algorithms in Lite:** `linear`, `slerp` (with collinear zero-NaN fallback), `task_arithmetic`, and `passthrough` (Frankenmerge layer remapping). `ties`, `dare_linear`, `dare_ties` and `lora` are part of SpliceLab Pro; a recipe using them fails pre-flight with a note and the Pro link.
- **Ready for scripts:** `--json` output, `--out-json` report files, and exit codes.
- **Pro adds:** the 4-agent optimization loop, `verify`, PR comment Markdown, SARIF 2.1.0, step summaries, the GitHub Actions template, and the stdio MCP server.

## Merge your own models

```bash
# Fast header-only inspection of any .safetensors checkpoint
splice-lab inspect model.safetensors

# Pre-flight validate a splice recipe (terminal summary, --json, or --out-json report)
splice-lab validate splice-recipe.json --out-json report.json

# Execute a splice and verify post-flight norms & finiteness
splice-lab splice splice-recipe.json --output spliced.safetensors

# Dry-run: pre-flight + peak-RAM / output-size estimate, writes nothing
splice-lab splice splice-recipe.json --dry-run --json

# Refuse to write if the estimated peak RAM exceeds a budget
splice-lab splice splice-recipe.json --memory-budget-mb 4096

# Sharded HuggingFace checkpoints work directly (directory or index file)
splice-lab inspect ./llama-7b/
splice-lab inspect ./llama-7b/model.safetensors.index.json

# Export a recipe to mergekit YAML or Ollama Modelfile
splice-lab export-recipe splice-recipe.json --format mergekit -o mergekit.yml
splice-lab export-recipe splice-recipe.json --format ollama --model-name hybrid-coder -o Modelfile
```

Replace the example filenames with your own checkpoint and recipe files.


To install from the Gumroad download instead of a clone, run `pip install wheels/splice_lab-<version>-py3-none-any.whl` in the extracted folder.

## Sharded Checkpoints, Streaming & Receipts

- **Sharded inputs:** donors, `base_model`, and passthrough slice sources may be a single `.safetensors`, a `model.safetensors.index.json`, or a checkpoint directory. Shards are read header-only for inspection; shard paths that escape the checkpoint directory are rejected.
- **Streaming execution:** splices are computed and written one tensor at a time, so peak memory scales with the largest tensor, not the full model. Very large single tensors (e.g. huge embedding matrices) are still decoded as Python lists, so check `--dry-run` estimates first.
- **Receipts:** `splice --json` reports `output_sha256` and `output_weights_sha256` (payload-only, stable across runs and across single-file vs sharded inputs), plus `memory_estimate`.
- **SLERP antipodal pairs** (`cos -> -1`) fall back to linear interpolation, matching mergekit; at `t = 0.5` this cancels to zero.
- **Ollama:** SpliceLab writes `.safetensors`; convert to GGUF with llama.cpp before `ollama create` (the exported Modelfile spells out the steps).

## CLI Subcommands & Exit Codes

- Lite: `inspect`, `validate`, `splice`, `export-recipe`, `init`, `demo`. Pro only: `verify`, `optimize`, `mcp` (Lite prints a note with the Pro link and exits 2).
- Exit codes: `0` pass/success, `1` compatibility/quality gate failed (`SL001`–`SL008`), `2` CLI/config/malformed binary input error.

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

MIT License. You may use, modify, and redistribute SpliceLab under the MIT terms in [LICENSE](LICENSE).
