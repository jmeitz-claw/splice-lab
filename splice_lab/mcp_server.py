"""Pure Python stdlib stdio MCP JSON-RPC 2.0 server for SpliceLab (dual framing)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

from . import SpliceLabError, SpliceLabInputError, __version__
from .critic import RULE_CATALOG, validate_recipe_preflight
from .exporters import export_mergekit_yaml, export_ollama_modelfile
from .safetensors_io import inspect_safetensors
from .splicer import execute_splice
from .swarm import run_optimization_loop

PROTOCOL_VERSION = "2024-11-05"
MAX_MESSAGE_BYTES = 16 * 1024 * 1024  # 16 MiB
MAX_HEADER_LINES = 32

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "splice_inspect",
        "description": "Fast header-only inspection of a binary .safetensors checkpoint, sharded *.safetensors.index.json, or HF checkpoint directory (shapes, dtypes, layer count, LoRA ranks, shards).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to .safetensors file"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "splice_validate",
        "description": "Run pre-flight Tensor & Architecture Compatibility Critic (SL001-SL008) on a splice recipe.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "Splice recipe JSON object"},
                "base_dir": {"type": "string", "description": "Optional root directory for path/symlink containment"},
                "scan_values": {"type": "boolean", "description": "Scan donor weights for NaN/Inf (default true)"},
            },
            "required": ["recipe"],
        },
    },
    {
        "name": "splice_execute",
        "description": "Validate pre-flight, execute weight/layer/LoRA splice to .safetensors, and run post-flight norm/NaN critic.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "Splice recipe JSON object"},
                "output_path": {"type": "string", "description": "Optional override output .safetensors path"},
                "base_dir": {"type": "string", "description": "Optional root directory for path/symlink containment"},
                "dry_run": {"type": "boolean", "description": "Pre-flight + memory/disk estimate only; write nothing"},
                "memory_budget_mb": {"type": "number", "description": "Refuse if estimated peak RAM exceeds this MiB budget"},
                "seed": {"type": "integer", "description": "Override parameters.seed for deterministic DARE splices"},
            },
            "required": ["recipe"],
        },
    },
    {
        "name": "splice_verify",
        "description": "Re-derive a splice output from its recipe and inputs and check the stored bytes match (same result as the 'splice-lab verify' CLI). Also runs an independent plain-Python recomputation for linear and slerp.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "The splice recipe used to produce the output."},
                "output_path": {"type": "string", "description": "Output .safetensors to verify (default: recipe output)."},
                "base_dir": {"type": "string"},
                "rtol": {"type": "number", "description": "Relative tolerance (default 1e-5)."},
            },
            "required": ["recipe"],
        },
    },
    {
        "name": "splice_optimize",
        "description": "Run 4-agent autonomous Pareto splice optimization loop (Proposer -> Critic -> Evaluator -> Pareto).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "donors": {"type": "array", "items": {"type": "string"}, "description": "Donor .safetensors paths"},
                "out_dir": {"type": "string", "description": "Output directory for ledger, harvest report, and artifacts"},
                "base_model": {"type": "string", "description": "Optional base .safetensors path"},
                "methods": {"type": "array", "items": {"type": "string"}, "description": "Methods to sweep"},
                "max_trials": {"type": "integer", "description": "Maximum trial budget (default 8)"},
                "seed": {"type": "integer", "description": "Deterministic RNG seed (default 42)"},
                "base_dir": {"type": "string", "description": "Optional containment root"},
                "include_probe_invalids": {"type": "boolean", "description": "Include invalid boundary probes"},
            },
            "required": ["donors", "out_dir"],
        },
    },
    {
        "name": "splice_export_recipe",
        "description": "Export a SpliceLab recipe to mergekit-compatible YAML or a starter Ollama Modelfile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "recipe": {"type": "object", "description": "Splice recipe JSON object"},
                "format": {"type": "string", "enum": ["mergekit", "ollama"], "description": "Target export format"},
                "model_name": {"type": "string", "description": "Optional Ollama model name"},
                "gguf_path": {"type": "string", "description": "Optional GGUF path for Ollama Modelfile"},
            },
            "required": ["recipe", "format"],
        },
    },
    {
        "name": "splice_explain_report",
        "description": "Explain a SpliceLab validation/splice JSON report with rule remediation guidance for SL001-SL008.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "report": {"type": "object", "description": "ValidationReport or SpliceResult JSON object"},
            },
            "required": ["report"],
        },
    },
]


def _explain_report(report: Dict[str, Any]) -> Dict[str, Any]:
    findings: List[Dict[str, Any]] = []
    if isinstance(report.get("findings"), list):
        findings.extend(report["findings"])
    for stage_key in ("preflight", "postflight"):
        sub = report.get(stage_key)
        if isinstance(sub, dict) and isinstance(sub.get("findings"), list):
            findings.extend(sub["findings"])

    by_rule: Dict[str, List[Dict[str, Any]]] = {}
    for f in findings:
        rid = str(f.get("rule_id", "UNKNOWN"))
        by_rule.setdefault(rid, []).append(f)

    explanations = []
    for rid, items in sorted(by_rule.items()):
        meta = RULE_CATALOG.get(rid, {"name": rid, "short": "Unknown rule", "help": "Inspect finding details."})
        explanations.append(
            {
                "rule_id": rid,
                "name": meta["name"],
                "count": len(items),
                "summary": meta["short"],
                "remediation": meta["help"],
                "sample_messages": [str(it.get("message", "")) for it in items[:3]],
            }
        )

    passed = bool(report.get("passed", len(findings) == 0))
    return {
        "passed": passed,
        "total_findings": len(findings),
        "rule_breakdown": explanations,
        "verdict": "All compatibility and safety checks passed." if passed else f"Blocked by {len(findings)} finding(s) across {len(by_rule)} rule(s).",
    }


def dispatch_tool(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(arguments, dict):
        raise SpliceLabInputError("Tool arguments must be a JSON object.")

    if name == "splice_inspect":
        path = arguments.get("path")
        if not isinstance(path, str) or not path:
            raise SpliceLabInputError("splice_inspect requires string 'path'.")
        return inspect_safetensors(path).to_dict()

    if name == "splice_validate":
        recipe = arguments.get("recipe")
        if not isinstance(recipe, dict):
            raise SpliceLabInputError("splice_validate requires object 'recipe'.")
        return validate_recipe_preflight(
            recipe,
            base_dir=arguments.get("base_dir"),
            scan_values=bool(arguments.get("scan_values", True)),
        ).to_dict()

    if name == "splice_execute":
        recipe = arguments.get("recipe")
        if not isinstance(recipe, dict):
            raise SpliceLabInputError("splice_execute requires object 'recipe'.")
        seed = arguments.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise SpliceLabInputError("splice_execute 'seed' must be an integer.")
        budget = arguments.get("memory_budget_mb")
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, (int, float))):
            raise SpliceLabInputError("splice_execute 'memory_budget_mb' must be a number.")
        return execute_splice(
            recipe,
            output_path=arguments.get("output_path"),
            base_dir=arguments.get("base_dir"),
            raise_on_gate_fail=False,
            dry_run=bool(arguments.get("dry_run", False)),
            memory_budget_mb=budget,
            seed=seed,
        ).to_dict()

    if name == "splice_verify":
        recipe = arguments.get("recipe")
        if not isinstance(recipe, dict):
            raise SpliceLabInputError("splice_verify requires object 'recipe'.")
        rtol = arguments.get("rtol", 1e-5)
        if isinstance(rtol, bool) or not isinstance(rtol, (int, float)) or not rtol > 0:
            raise SpliceLabInputError("splice_verify 'rtol' must be a positive number.")
        from .verify import verify_splice
        return verify_splice(
            recipe,
            arguments.get("output_path"),
            base_dir=arguments.get("base_dir"),
            rtol=float(rtol),
        )

    if name == "splice_optimize":
        donors = arguments.get("donors")
        out_dir = arguments.get("out_dir")
        if not isinstance(donors, list) or not donors:
            raise SpliceLabInputError("splice_optimize requires non-empty list 'donors'.")
        if not isinstance(out_dir, str) or not out_dir:
            raise SpliceLabInputError("splice_optimize requires string 'out_dir'.")
        return run_optimization_loop(
            donors,
            out_dir=out_dir,
            base_model=arguments.get("base_model"),
            methods=arguments.get("methods"),
            max_trials=int(arguments.get("max_trials", 8)),
            seed=int(arguments.get("seed", 42)),
            base_dir=arguments.get("base_dir"),
            include_probe_invalids=bool(arguments.get("include_probe_invalids", False)),
        ).to_dict()

    if name == "splice_export_recipe":
        recipe = arguments.get("recipe")
        fmt = str(arguments.get("format", "")).lower()
        if not isinstance(recipe, dict):
            raise SpliceLabInputError("splice_export_recipe requires object 'recipe'.")
        if fmt == "mergekit":
            return {"format": "mergekit", "content": export_mergekit_yaml(recipe)}
        if fmt == "ollama":
            return {
                "format": "ollama",
                "content": export_ollama_modelfile(
                    recipe,
                    model_name=str(arguments.get("model_name", "spliced-model")),
                    gguf_path=str(arguments.get("gguf_path", "./model.gguf")),
                ),
            }
        raise SpliceLabInputError(f"Unsupported export format '{fmt}'.")

    if name == "splice_explain_report":
        report = arguments.get("report")
        if not isinstance(report, dict):
            raise SpliceLabInputError("splice_explain_report requires object 'report'.")
        return _explain_report(report)

    raise KeyError(f"Unknown tool '{name}'")


def handle_jsonrpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    req_id = msg.get("id")
    method = msg.get("method")
    params = msg.get("params") or {}

    if not isinstance(method, str):
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32600, "message": "Invalid Request: missing method"},
        }

    # Notifications (no id) require no response
    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "splice-lab-mcp", "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        if not isinstance(params, dict) or not isinstance(params.get("name"), str):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params: tools/call requires 'name'"},
            }
        tool_name = params["name"]
        tool_args = params.get("arguments") or {}
        try:
            result_obj = dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result_obj, indent=2)}],
                    "isError": False,
                },
            }
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": str(exc)},
            }
        except SpliceLabError as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                    "isError": True,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def read_framed_message(stream: BinaryIO) -> Tuple[Optional[Dict[str, Any]], str]:
    """Read one JSON-RPC message using either Content-Length or NDJSON framing.

    Returns (message_dict_or_None_on_EOF, framing_mode).
    Raises ValueError on malformed framing/headers.
    """
    while True:
        first_line = stream.readline()
        if not first_line:
            return None, "ndjson"
        stripped = first_line.strip()
        if not stripped:
            continue

        # NDJSON mode: starts with '{'
        if stripped.startswith(b"{"):
            if len(stripped) > MAX_MESSAGE_BYTES:
                raise ValueError("NDJSON message exceeds MAX_MESSAGE_BYTES")
            try:
                obj = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Malformed NDJSON message: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError("JSON-RPC message must be an object")
            return obj, "ndjson"

        # Content-Length header framing (headers can appear in any order, e.g. Content-Type before Content-Length)
        headers: Dict[str, str] = {}
        line = first_line
        header_count = 0
        while True:
            if line in (b"\r\n", b"\n"):
                break
            header_count += 1
            if header_count > MAX_HEADER_LINES:
                raise ValueError("Too many framing headers")
            try:
                decoded = line.decode("ascii").strip()
            except UnicodeDecodeError as exc:
                raise ValueError("Non-ASCII framing header") from exc
            if ":" not in decoded:
                raise ValueError(f"Malformed framing header: {decoded!r}")
            k, v = decoded.split(":", 1)
            headers[k.strip().lower()] = v.strip()
            line = stream.readline()
            if not line:
                raise ValueError("Unexpected EOF while reading framing headers")

        if "content-length" not in headers:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(headers["content-length"])
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length: {headers['content-length']!r}") from exc
        if length <= 0 or length > MAX_MESSAGE_BYTES:
            raise ValueError(f"Content-Length out of bounds: {length}")

        body = stream.read(length)
        if len(body) != length:
            raise ValueError(f"Truncated message body: got {len(body)}, expected {length}")
        try:
            obj = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON-RPC message must be an object")
        return obj, "content-length"


def write_framed_message(stream: BinaryIO, payload: Dict[str, Any], framing: str) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header)
        stream.write(encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def run_stdio_server(
    in_stream: Optional[BinaryIO] = None,
    out_stream: Optional[BinaryIO] = None,
) -> int:
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer

    while True:
        try:
            msg, framing = read_framed_message(inp)
        except ValueError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            write_framed_message(out, err, "ndjson")
            return 2

        if msg is None:
            return 0

        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            write_framed_message(out, resp, framing)


def main() -> int:
    return run_stdio_server()


if __name__ == "__main__":
    raise SystemExit(main())
