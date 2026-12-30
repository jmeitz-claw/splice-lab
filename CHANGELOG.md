# Changelog

## [1.1.0] - 2026-12-30

### Changed
- **Lite edition.** From 1.1.0 the free release is SpliceLab Lite: `inspect`, `validate` and `splice` with `linear`, `slerp`, `task_arithmetic` and `passthrough`, dry-run, `--memory-budget-mb`, `--json`/`--out-json`, `export-recipe`, `init` (starter recipe) and `demo`.
- **Moved to SpliceLab Pro:** `ties`, `dare_linear`, `dare_ties` and `lora` merging, `verify`, `optimize`, the MCP server (`mcp`, `splice-lab-mcp`), and PR-comment Markdown, SARIF and step-summary output (`--out-md`, `--out-sarif`, `--write-step-summary`). Pro command names and options print a one-line note with the Pro link and exit 2. A recipe using a Pro method fails pre-flight (`SL008`) with the Pro link.
- `demo` runs inspection, a SLERP splice and a mergekit export preview; it no longer runs the optimization loop or creates LoRA adapter samples. `init` no longer writes `.cursor/mcp.json`.
- Version 1.0.1 remains available unchanged on PyPI and GitHub.

## 1.0.1 - robustness round 1 (unreleased)

- Stale staging cleanup: staging files carry the writer pid plus a process start-time marker; leftovers from killed writers are removed, live writers are never touched.
- Safetensors contiguity (SL009): holes between tensors and trailing bytes after the last tensor are rejected; zero-size tensors remain valid.
- Measured memory: splice results report measured peak memory for the splice itself (sampled RSS growth over the pre-splice baseline). The estimate carries a 2.5x safety margin, and memory_budget_mb is enforced against the measured value during the streaming write.
- verify re-derives LoRA merges, adds an independent plain-Python recomputation for linear and slerp, and the MCP server exposes splice_verify (7 tools).

## v1.0.1 — robustness pass 1 (2026-12-30)

- **Duplicate JSON keys rejected:** a safetensors header (or `__metadata__`) or a sharded index `weight_map` that declares the same key twice is now an input error. Previously `json.loads` silently kept the last entry, so a tensor declared twice with different shapes passed inspection and spliced.
- **Failed splices publish nothing:** the splice is written to a private staging file and moved onto the output path only after the post-flight critic passes. Previously a post-flight failure (e.g. NaN with `--no-scan-values`, or an SL006 norm blowup) left the bad output in place and overwrote a previous good output.
- **`splice-lab verify`:** re-derives every output tensor from the recipe and its inputs and compares it with the stored bytes; reports per-tensor mismatches and flags an output identical to one parent when the recipe declares a mixture. Also reports whether the recipe hash recorded in the output metadata matches.
- **Per-tensor content hashes:** `tensor_content_hashes()` returns a SHA-256 per tensor (name, dtype, shape, bytes), independent of header layout, metadata and sharding; `verify --json` includes them plus a manifest hash.

## v1.0.0 — skeptical ML-engineer audit hardening (2026-12-28)

- **Sharded HuggingFace checkpoints:** `inspect`, `validate`, `splice`, and `optimize` now accept a checkpoint directory (`model.safetensors.index.json` + `model-00001-of-0000N.safetensors`, or a directory holding a single `model.safetensors`) and a `*.safetensors.index.json` path directly. Header-only aggregation across shards; shard names that are absolute, contain `..`, or symlink outside the checkpoint directory are rejected, as are missing shards, tensors missing from shards, and tensors absent from the index. `inspect --json` adds `is_sharded`, `shard_count`, `shard_files`, `index_path`.
- **Streaming splices:** output is now written tensor-by-tensor via `StreamingSafetensorsWriter` (header planned from shapes up front), so peak RAM scales with the largest single tensor rather than the whole model. Output tensor bytes are unchanged versus the previous writer; passthrough copies raw tensor bytes verbatim (bit-exact).
- **Dry-run & memory budget:** `splice --dry-run` runs pre-flight plus a header-only peak-RAM/output-size estimate and writes nothing; `--memory-budget-mb` refuses (exit 2) before writing when the estimate exceeds the budget. Both are exposed on MCP `splice_execute` (`dry_run`, `memory_budget_mb`).
- **Deterministic receipts:** splice results now include `output_sha256` (whole file) and `output_weights_sha256` (tensor payloads in sorted-name order, independent of `created_at` metadata and identical for single-file vs sharded inputs).
- **DARE seed flag:** `splice --seed N` / MCP `splice_execute.seed` overrides `parameters.seed`.
- **TIES sign ties:** an exactly tied (zero) signed-sum now elects `+1`, matching mergekit's `(sign_weight >= 0)` rule, instead of dropping the update.
- **LoRA alpha/r:** donor alpha is auto-detected from checkpoint `__metadata__` or a sibling PEFT `adapter_config.json` when not given in the recipe, and scaling uses `alpha / r` (honoring `r` from adapter config and `parameters.output_rank`). Explicit recipe alphas with equal ranks behave as before.
- **mergekit export fidelity:** SLERP exports always include `base_model` (defaults to `donors[0]`, the t=0 endpoint) and note when a differing `base_model` would flip mergekit's endpoints; TIES/DARE-TIES export `int8_mask: false` to match SpliceLab numerics; LoRA exports carry a warning that mergekit has no LoRA-adapter merge.
- **Ollama export:** Modelfile now states clearly that Ollama cannot load raw `.safetensors`, lists the HF-directory -> `convert_hf_to_gguf.py` -> optional quantize -> `FROM model.gguf` steps, and warns if `--gguf-path` points at a safetensors file.
- Added `tests/test_splice_lab_hardening.py` regression coverage (22 tests).

## v1.0.0 (2026-12-28)

- Initial release of **SpliceLab (`splice-lab`)**, a zero-dependency pure Python 3.9+ stdlib offline multi-agent neural splicing workbench.
- Added strict binary `.safetensors` reader/writer (`F32`, `F16`, exact round-to-nearest-even `BF16`, `I32`, `I64`, `U8`) and sub-millisecond header-only inspector.
- Added pre-flight & post-flight Tensor & Architecture Compatibility Critic (`SL001`–`SL008`).
- Added 7 splicing algorithms: `linear`, `slerp`, `task_arithmetic`, `ties`, `dare_linear`, `dare_ties`, `passthrough` layer splicing, and `lora` adapter merging.
- Added 4-agent autonomous Pareto optimization loop (`ProposerAgent`, `TensorCriticAgent`, `SpliceEvaluatorAgent`, `ParetoPrioritizerAgent`) with recipe deduplication, cooldown, and budget controls.
- Added `mergekit` YAML & Ollama `Modelfile` exporters, idempotent PR comment Markdown, valid SARIF 2.1.0 output, fork-safe GitHub Actions workflow, CLI (`splice-lab`), and 6-tool dual-framing stdio MCP server (`splice-lab-mcp`).
