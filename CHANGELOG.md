# Changelog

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
