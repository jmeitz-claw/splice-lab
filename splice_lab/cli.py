"""Command-line interface for SpliceLab (splice-lab)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import SpliceLabGateError, SpliceLabInputError, __version__
from .critic import ValidationReport, validate_recipe_preflight
from .demo import run_demo
from .exporters import export_mergekit_yaml, export_ollama_modelfile
from .safetensors_io import inspect_safetensors
from .splicer import execute_splice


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
    if args.out_json:
        _lite_write_json(args.out_json, payload)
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
    if args.out_json:
        _lite_write_json(args.out_json, payload)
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
        print("  Mergekit YAML preview:")
        for line in res["mergekit_yaml_preview"]:
            print(f"    {line}")
    return 0




def _add_report_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out-json", help="Write JSON report to path")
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

    p_exp = sub.add_parser("export-recipe", help="Export recipe to mergekit YAML or Ollama Modelfile")
    p_exp.add_argument("recipe", help="Path to splice recipe JSON")
    p_exp.add_argument("--format", "-f", required=True, choices=["mergekit", "ollama"], help="Export format")
    p_exp.add_argument("--output", "-o", help="Output file path (default: stdout)")
    p_exp.add_argument("--model-name", default="spliced-model", help="Model name for Ollama Modelfile")
    p_exp.add_argument("--gguf-path", default="./model.gguf", help="GGUF path for Ollama Modelfile")
    p_exp.set_defaults(func=_cmd_export_recipe)

    p_init = sub.add_parser("init", help="Write starter splice-recipe.json")
    p_init.add_argument("--dir", default=".", help="Target directory")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing files")
    p_init.set_defaults(func=_cmd_init)

    p_demo = sub.add_parser("demo", help="Run a self-contained offline demonstration")
    p_demo.add_argument("--out-dir", help="Optional output workspace directory")
    p_demo.add_argument("--json", action="store_true", help="Print JSON summary")
    p_demo.set_defaults(func=_cmd_demo)

    return parser




LITE_PRO_COMMANDS = ("mcp", "verify", "optimize")
LITE_PRO_OPTIONS = ("--out-md", "--out-sarif", "--write-step-summary")
LITE_PRO_URL = "https://meitzcraft7.gumroad.com/l/sxjmqq"


def _lite_pro_refusal(argv):
    """Lite: paid commands/options are names only; explain and exit 2."""
    args = list(sys.argv[1:] if argv is None else argv)
    hit = None
    if args and args[0] in LITE_PRO_COMMANDS:
        hit = "'%s'" % args[0]
    elif args and args[0] in ("validate", "splice"):
        for a in args[1:]:
            if a.split("=", 1)[0] in LITE_PRO_OPTIONS:
                hit = "%s %s" % (args[0], a.split("=", 1)[0])
                break
    if hit is None:
        return None
    sys.stderr.write("splice-lab: %s is part of SpliceLab Pro: %s\n" % (hit, LITE_PRO_URL))
    return 2


def _lite_write_json(path: str, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    try:
        refusal = _lite_pro_refusal(argv)
        if refusal is not None:
            return refusal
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

