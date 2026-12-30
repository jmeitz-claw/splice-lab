"""Command-line interface for SpliceLab (splice-lab)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import SpliceLabGateError, SpliceLabInputError, __version__
from .critic import RULE_CATALOG, ValidationReport, validate_recipe_preflight
from .demo import run_demo
from .exporters import export_mergekit_yaml, export_ollama_modelfile
from .mcp_server import run_stdio_server
from .reports import write_outputs
from .safetensors_io import inspect_safetensors
from .splicer import execute_splice
from .verify import verify_splice
from .swarm import run_optimization_loop


def _load_json_file(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise SpliceLabInputError(f"File not found: '{p}'")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpliceLabInputError(f"Invalid JSON in '{p}': {exc}") from exc
    if not isinstance(data, dict):
        raise SpliceLabInputError(f"Expected JSON object in '{p}'.")
    return data


def _cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_safetensors(args.file)
    if args.json:
        print(json.dumps(info.to_dict(), indent=2))
    else:
        print(f"Checkpoint: {info.path}")
        print(f"  File size:    {info.file_size:,} bytes (header: {info.header_size:,} bytes)")
        print(f"  Tensors:      {len(info.tensors)} ({info.total_params:,} params)")
        print(f"  Dtypes:       {info.dtype_counts}")
        if info.layer_prefix:
            print(f"  Layers:       {len(info.layer_indices)} ({info.layer_prefix}.0..{max(info.layer_indices)})")
        if info.embedding_keys:
            print(f"  Embeddings:   {', '.join(info.embedding_keys)}")
        if info.is_lora:
            print(f"  LoRA ranks:   {info.lora_ranks}")
        if info.is_sharded:
            print(f"  Sharded:      yes ({len(info.shard_files)} shards{', index: ' + info.index_path if info.index_path else ', no index'})")
            for sf in info.shard_files:
                print(f"    - {sf}")
        if info.metadata:
            print(f"  Metadata:     {info.metadata}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    recipe_path = Path(args.recipe)
    recipe = _load_json_file(args.recipe)
    report = validate_recipe_preflight(
        recipe,
        base_dir=args.base_dir,
        recipe_dir=recipe_path.parent,
        scan_values=not args.no_scan_values,
    )
    payload = report.to_dict()
    write_outputs(
        payload,
        [report],
        out_json=args.out_json,
        out_md=args.out_md,
        out_sarif=args.out_sarif,
        write_step_summary=args.write_step_summary,
        extra_summary={"Method": report.method, "Stage": "preflight", "Checked Tensors": report.checked_tensors},
        default_artifact_uri=str(recipe_path),
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if report.passed else "FAIL"
        print(f"Pre-flight Critic [{status}] method={report.method} errors={report.error_count} warnings={report.warning_count}")
        for f in report.findings:
            print(f"  - [{f.rule_id}] ({f.severity}) {f.message}")
    return 0 if report.passed else 1


def _cmd_splice(args: argparse.Namespace) -> int:
    recipe_path = Path(args.recipe)
    recipe = _load_json_file(args.recipe)
    res = execute_splice(
        recipe,
        output_path=args.output,
        base_dir=args.base_dir,
        recipe_dir=recipe_path.parent,
        scan_values=not args.no_scan_values,
        raise_on_gate_fail=False,
        dry_run=bool(args.dry_run),
        memory_budget_mb=args.memory_budget_mb,
        seed=args.seed,
    )
    payload = res.to_dict()
    reports: List[ValidationReport] = [res.preflight]
    if res.preflight.passed and not res.dry_run:
        reports.append(res.postflight)
    write_outputs(
        payload,
        reports,
        out_json=args.out_json,
        out_md=args.out_md,
        out_sarif=args.out_sarif,
        write_step_summary=args.write_step_summary,
        extra_summary={
            "Method": res.method,
            "Recipe SHA-256": res.recipe_sha256[:12],
            "Params": res.total_params,
            "Max Norm Drift": round(res.max_norm_drift, 4),
            "Elapsed": f"{res.elapsed_ms:.1f} ms",
        },
        default_artifact_uri=str(recipe_path),
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "PASS" if res.passed else "FAIL"
        if res.dry_run:
            est = res.memory_estimate
            print(
                f"Splice dry-run [{status}] method={res.method} "
                f"est_peak_ram={est.get('estimated_peak_ram_mb', 0.0)} MiB "
                f"est_output={est.get('estimated_output_bytes', 0):,} bytes "
                f"sharded_inputs={est.get('sharded_inputs', 0)} (nothing written) -> {res.output_path}"
            )
        else:
            print(
                f"Splice [{status}] method={res.method} params={res.total_params:,} "
                f"max_norm_drift={res.max_norm_drift:.4f} elapsed={res.elapsed_ms:.1f}ms -> {res.output_path}"
            )
            if res.output_sha256:
                print(f"  output_sha256={res.output_sha256}")
                print(f"  output_weights_sha256={res.output_weights_sha256}")
        for w in res.warnings:
            print(f"  - (note) {w}")
        for rep in reports:
            for f in rep.findings:
                print(f"  - [{f.rule_id}] ({f.severity}) {f.message}")
    return 0 if res.passed else 1


def _cmd_optimize(args: argparse.Namespace) -> int:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()] if args.methods else None
    report = run_optimization_loop(
        args.donors,
        out_dir=args.out_dir,
        base_model=args.base,
        methods=methods,
        max_trials=args.max_trials,
        eval_cmd=args.eval_cmd,
        seed=args.seed,
        base_dir=args.base_dir,
        include_probe_invalids=args.include_probe_invalids,
    )
    payload = report.to_dict()
    gate_passed = report.best_trial is not None and report.evaluated_count > 0
    summary_rep = ValidationReport(
        stage="optimize",
        method="multi-agent-swarm",
        passed=gate_passed,
        checked_tensors=report.evaluated_count,
        donor_count=len(args.donors),
    )
    write_outputs(
        payload,
        [summary_rep],
        out_json=args.out_json,
        out_md=args.out_md,
        out_sarif=args.out_sarif,
        write_step_summary=args.write_step_summary,
        title="SpliceLab Multi-Agent Optimization Summary",
        extra_summary={
            "Evaluated": report.evaluated_count,
            "Blocked Pre-flight": report.blocked_preflight,
            "Pareto Frontier": len(report.pareto_frontier),
            "Winner": (f"{report.best_trial.method} (q={report.best_trial.quality:.4f})" if report.best_trial else "none"),
        },
        default_artifact_uri=report.ledger_path,
    )
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Optimization done: evaluated={report.evaluated_count} blocked_preflight={report.blocked_preflight} "
            f"pareto={len(report.pareto_frontier)} elapsed={report.elapsed_ms:.1f}ms"
        )
        if report.best_trial:
            bt = report.best_trial
            print(
                f"  Winner: trial #{bt.trial_id} method={bt.method} quality={bt.quality:.4f} "
                f"norm_drift={bt.norm_drift:.4f} -> {bt.output_path}"
            )
        print(f"  Harvest report: {report.harvest_report_path}")
    return 0 if gate_passed else 1


def _cmd_export_recipe(args: argparse.Namespace) -> int:
    recipe = _load_json_file(args.recipe)
    fmt = args.format.lower()
    if fmt == "mergekit":
        content = export_mergekit_yaml(recipe)
    elif fmt == "ollama":
        content = export_ollama_modelfile(recipe, model_name=args.model_name, gguf_path=args.gguf_path)
    else:
        raise SpliceLabInputError(f"Unsupported export format '{fmt}'. Use 'mergekit' or 'ollama'.")
    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        print(f"Exported {fmt} recipe to {p}")
    else:
        sys.stdout.write(content)
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.dir)
    target.mkdir(parents=True, exist_ok=True)
    files: Dict[Path, str] = {
        target / "splice-recipe.json": json.dumps(
            {
                "method": "slerp",
                "donors": [
                    {"path": "models/donor_a.safetensors", "weight": 0.5},
                    {"path": "models/donor_b.safetensors", "weight": 0.5},
                ],
                "parameters": {"t": 0.5, "seed": 42, "max_norm_ratio": 1.5, "min_norm_ratio": 0.5},
                "output": "out/spliced.safetensors",
            },
            indent=2,
        )
        + "\n",
        target / ".cursor" / "mcp.json": json.dumps(
            {"mcpServers": {"splice-lab": {"command": "splice-lab-mcp", "args": []}}},
            indent=2,
        )
        + "\n",
    }
    written: List[str] = []
    for path, text in files.items():
        if path.exists() and not args.force:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(str(path))
    print(f"Initialized SpliceLab starter files ({len(written)} written): {', '.join(written) if written else 'already present'}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    res = run_demo(out_dir=args.out_dir)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"SpliceLab Demo Workspace: {res['workspace']}")
        print(f"  Inspected base:  {res['inspected_base']}")
        print(f"  SLERP splice:    {res['slerp_splice']}")
        print(f"  Swarm optimize:  {res['optimization']}")
        print("  Mergekit YAML preview:")
        for line in res["mergekit_yaml_preview"]:
            print(f"    {line}")
    return 0


def _cmd_mcp(_args: argparse.Namespace) -> int:
    return run_stdio_server()


def _add_report_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-json", help="Write JSON report to path")
    p.add_argument("--out-md", help="Write idempotent PR comment Markdown to path")
    p.add_argument("--out-sarif", help="Write SARIF 2.1.0 report to path")
    p.add_argument("--write-step-summary", action="store_true", help="Append Markdown summary to $GITHUB_STEP_SUMMARY")
    p.add_argument("--json", action="store_true", help="Print structured JSON to stdout")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="splice-lab",
        description="SpliceLab: Offline Multi-Agent Neural Splicing Workbench for .safetensors checkpoints.",
    )
    parser.add_argument("--version", action="version", version=f"splice-lab {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ins = sub.add_parser("inspect", help="Fast header-only inspection of a .safetensors checkpoint")
    p_ins.add_argument("file", help="Path to .safetensors file, *.safetensors.index.json, or HF checkpoint directory")
    p_ins.add_argument("--json", action="store_true", help="Print JSON output")
    p_ins.set_defaults(func=_cmd_inspect)

    p_val = sub.add_parser("validate", help="Pre-flight compatibility & safety critic (SL001-SL008)")
    p_val.add_argument("recipe", help="Path to splice recipe JSON")
    p_val.add_argument("--base-dir", help="Optional root directory to enforce path/symlink containment")
    p_val.add_argument("--no-scan-values", action="store_true", help="Skip tensor value NaN/Inf scan")
    _add_report_flags(p_val)
    p_val.set_defaults(func=_cmd_validate)

    p_sp = sub.add_parser("splice", help="Validate, execute splice, write .safetensors, and run post-flight critic")
    p_sp.add_argument("recipe", help="Path to splice recipe JSON")
    p_sp.add_argument("--output", "-o", help="Override output .safetensors path")
    p_sp.add_argument("--base-dir", help="Optional root directory to enforce path/symlink containment")
    p_sp.add_argument("--no-scan-values", action="store_true", help="Skip pre-flight NaN/Inf scan")
    p_sp.add_argument("--dry-run", action="store_true", help="Pre-flight + memory/disk estimate only; write nothing")
    p_sp.add_argument("--memory-budget-mb", type=float, help="Refuse to splice if estimated peak RAM exceeds this budget (MiB)")
    p_sp.add_argument("--seed", type=int, help="Override parameters.seed for deterministic DARE splices")
    _add_report_flags(p_sp)
    p_sp.set_defaults(func=_cmd_splice)

    p_ver = sub.add_parser("verify", help="Re-derive the merge from its inputs and check the output really matches the recipe")
    p_ver.add_argument("recipe", help="Path to splice recipe JSON")
    p_ver.add_argument("--output", "-o", help="Output .safetensors to verify (default: recipe output)")
    p_ver.add_argument("--base-dir", help="Optional root directory to enforce path/symlink containment")
    p_ver.add_argument("--rtol", type=float, default=1e-5, help="Relative tolerance (default 1e-5)")
    p_ver.add_argument("--json", action="store_true", help="Print structured JSON to stdout")
    p_ver.set_defaults(func=_cmd_verify)

    p_opt = sub.add_parser("optimize", help="Run 4-agent autonomous Pareto splice optimization loop")
    p_opt.add_argument("--donors", nargs="+", required=True, help="Two or more donor .safetensors checkpoints")
    p_opt.add_argument("--base", help="Optional base .safetensors checkpoint for Task Arithmetic / TIES / DARE")
    p_opt.add_argument("--methods", help="Comma-separated methods (e.g. slerp,linear,ties,dare_ties)")
    p_opt.add_argument("--max-trials", type=int, default=8, help="Maximum trial budget (default: 8)")
    p_opt.add_argument("--out-dir", default="splice-lab-opt", help="Output directory for ledger & artifacts")
    p_opt.add_argument("--eval-cmd", help="External eval CLI command using {model_path} returning JSON metrics")
    p_opt.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_opt.add_argument("--base-dir", help="Optional root directory to enforce path/symlink containment")
    p_opt.add_argument("--include-probe-invalids", action="store_true", help="Include boundary-probe invalid recipes to verify critic blocking")
    _add_report_flags(p_opt)
    p_opt.set_defaults(func=_cmd_optimize)

    p_exp = sub.add_parser("export-recipe", help="Export recipe to mergekit YAML or Ollama Modelfile")
    p_exp.add_argument("recipe", help="Path to splice recipe JSON")
    p_exp.add_argument("--format", "-f", required=True, choices=["mergekit", "ollama"], help="Export format")
    p_exp.add_argument("--output", "-o", help="Output file path (default: stdout)")
    p_exp.add_argument("--model-name", default="spliced-model", help="Model name for Ollama Modelfile")
    p_exp.add_argument("--gguf-path", default="./model.gguf", help="GGUF path for Ollama Modelfile")
    p_exp.set_defaults(func=_cmd_export_recipe)

    p_init = sub.add_parser("init", help="Write starter splice-recipe.json and MCP config")
    p_init.add_argument("--dir", default=".", help="Target directory")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing files")
    p_init.set_defaults(func=_cmd_init)

    p_demo = sub.add_parser("demo", help="Run a self-contained offline demonstration")
    p_demo.add_argument("--out-dir", help="Optional output workspace directory")
    p_demo.add_argument("--json", action="store_true", help="Print JSON summary")
    p_demo.set_defaults(func=_cmd_demo)

    p_mcp = sub.add_parser("mcp", help="Launch local stdio MCP server (splice-lab-mcp)")
    p_mcp.set_defaults(func=_cmd_mcp)

    return parser



def _cmd_verify(args: argparse.Namespace) -> int:
    rp = Path(args.recipe)
    try:
        recipe = json.loads(rp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Error: cannot read recipe '{rp}': {exc}", file=sys.stderr)
        return 2
    try:
        res = verify_splice(recipe, args.output, base_dir=args.base_dir, recipe_dir=rp.parent, rtol=args.rtol)
    except SpliceLabInputError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2, sort_keys=True))
    else:
        print(f"Verify [{'PASS' if res['ok'] else 'FAIL'}] method={res['method']} tensors_checked={res['tensors_checked']} "
              f"mismatches={res['mismatch_count']} parent_copy={res['parent_copy_suspected']} -> {res['output']}")
        for m in res["mismatches"][:5]:
            print(f"  - {m}")
        if res["parent_copy_suspected"]:
            print(f"  - output is identical to parent(s) {res['identical_to_parent']} although the recipe mixes models")
        print(f"  manifest_sha256={res['output_tensor_manifest_sha256']}")
    return 0 if res["ok"] else 1

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        return int(args.func(args))
    except SpliceLabInputError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except SpliceLabGateError as exc:
        print(f"Gate failed: {exc}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        code = exc.code
        if isinstance(code, int):
            return code
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

