"""Exporters for mergekit YAML and starter Ollama Modelfile."""

from __future__ import annotations

from typing import Any, List, Mapping

from . import SpliceLabInputError
from .splicer import canonical_recipe_hash

_YAML_SPECIAL_CHARS = (":", "#", "{", "}", "[", "]", ",", "&", "*", "?", "|", ">", "'", '"', "%", "@", "`", "\n", "\r")


def _yaml_quote(val: str) -> str:
    if val == "" or any(ch in val for ch in _YAML_SPECIAL_CHARS) or val.strip() != val:
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return val


def export_mergekit_yaml(recipe: Mapping[str, Any]) -> str:
    """Export a SpliceLab recipe to mergekit-compatible YAML."""
    if not isinstance(recipe, Mapping):
        raise SpliceLabInputError("Recipe must be a mapping.")
    method = str(recipe.get("method", "")).strip().lower()
    params = recipe.get("parameters", {}) or {}
    dtype = str(recipe.get("output_dtype") or "bfloat16")
    dtype_map = {"BF16": "bfloat16", "F16": "float16", "F32": "float32"}
    mk_dtype = dtype_map.get(dtype.upper(), dtype)

    lines: List[str] = [
        f"# Exported by SpliceLab (recipe_sha256: {canonical_recipe_hash(recipe)[:16]})",
    ]

    if method == "passthrough":
        lines.append("merge_method: passthrough")
        lines.append("slices:")
        for sl in recipe.get("slices", []):
            lr = sl["layer_range"]
            lines.append("  - sources:")
            lines.append(f"      - model: {_yaml_quote(str(sl['source']))}")
            lines.append(f"        layer_range: [{int(lr[0])}, {int(lr[1])}]")
        lines.append(f"dtype: {mk_dtype}")
        return "\n".join(lines) + "\n"

    mk_method_map = {
        "linear": "linear",
        "slerp": "slerp",
        "task_arithmetic": "task_arithmetic",
        "ties": "ties",
        "dare_linear": "dare_linear",
        "dare_ties": "dare_ties",
        "lora": "linear",
    }
    if method not in mk_method_map:
        raise SpliceLabInputError(f"Cannot export unknown method '{method}' to mergekit YAML.")

    mk_method = mk_method_map[method]
    lines.append(f"merge_method: {mk_method}")
    donors_preview = recipe.get("donors", []) or []

    def _donor_path(d: Any) -> str:
        return d if isinstance(d, str) else str(d.get("path", ""))

    if method == "lora":
        lines.insert(
            1,
            "# WARNING: mergekit has no LoRA-adapter merge method. This linear config merges adapter tensors "
            "directly and does NOT apply alpha/r scaling; prefer 'splice-lab splice' for LoRA merges.",
        )
    if method == "slerp":
        # mergekit SLERP requires base_model and interpolates from base_model (t=0) toward the other input.
        # SpliceLab SLERP interpolates from donors[0] (t=0) to donors[1] (t=1).
        first = _donor_path(donors_preview[0]) if donors_preview else None
        base = recipe.get("base_model")
        if base is None and first is not None:
            lines.append(f"base_model: {_yaml_quote(first)}")
        elif base is not None:
            lines.append(f"base_model: {_yaml_quote(str(base))}")
            if first is not None and str(base) != first:
                lines.insert(
                    1,
                    "# NOTE: SpliceLab SLERP uses donors[0] as the t=0 endpoint; mergekit uses base_model as t=0.",
                )
    elif recipe.get("base_model"):
        lines.append(f"base_model: {_yaml_quote(str(recipe['base_model']))}")

    donors = recipe.get("donors", [])
    lines.append("models:")
    for d in donors:
        dpath = d if isinstance(d, str) else str(d.get("path", ""))
        dweight = 1.0 if isinstance(d, str) else float(d.get("weight", 1.0))
        lines.append(f"  - model: {_yaml_quote(dpath)}")
        if method in ("linear", "task_arithmetic", "ties", "dare_linear", "dare_ties", "lora"):
            lines.append("    parameters:")
            lines.append(f"      weight: {dweight}")
            if method == "ties":
                lines.append(f"      density: {float(params.get('density', 0.5))}")
            elif method in ("dare_linear", "dare_ties"):
                lines.append(f"      density: {round(1.0 - float(params.get('drop_rate', 0.2)), 6)}")

    if method == "slerp":
        lines.append("parameters:")
        lines.append(f"  t: {float(params.get('t', 0.5))}")
    elif method in ("ties", "dare_ties"):
        lines.append("parameters:")
        lines.append("  normalize: true")
        lines.append("  int8_mask: false")

    lines.append(f"dtype: {mk_dtype}")
    return "\n".join(lines) + "\n"


def export_ollama_modelfile(
    recipe: Mapping[str, Any],
    *,
    model_name: str = "spliced-model",
    gguf_path: str = "./model.gguf",
) -> str:
    """Export a starter Ollama Modelfile with splice provenance comments.

    Ollama cannot load raw ``.safetensors`` weights: the spliced checkpoint must first be
    converted to GGUF (together with the HuggingFace config/tokenizer files) and ``FROM``
    must point at that ``.gguf`` file.
    """
    method = str(recipe.get("method", "unknown")).strip().lower()
    r_hash = canonical_recipe_hash(recipe)
    donors = recipe.get("donors", [])
    donor_names = [d if isinstance(d, str) else str(d.get("path", "")) for d in donors]
    if method == "passthrough":
        donor_names = [str(sl.get("source", "")) for sl in recipe.get("slices", [])]

    lines = [
        f"# Ollama Modelfile generated by SpliceLab for '{model_name}'",
        f"# splice_method: {method}",
        f"# recipe_sha256: {r_hash}",
        f"# donors: {', '.join(donor_names)}",
        "#",
        "# WARNING: Ollama does NOT load raw .safetensors checkpoints. SpliceLab writes .safetensors only.",
        "# Required conversion before 'ollama create':",
        "#   1. Put the spliced .safetensors next to the base model's HuggingFace config.json,",
        "#      tokenizer files (tokenizer.json / tokenizer.model) and generation_config.json.",
        "#   2. Convert that directory to GGUF with llama.cpp:",
        "#        python convert_hf_to_gguf.py ./spliced_hf_dir --outfile model.gguf --outtype f16",
        "#   3. Optionally quantize: llama-quantize model.gguf model-q4_k_m.gguf Q4_K_M",
        "#   4. Point FROM below at the produced .gguf file, then run:",
        f"#        ollama create {model_name} -f Modelfile",
        "",
    ]
    if str(gguf_path).lower().endswith(".safetensors") or str(gguf_path).lower().endswith(".index.json"):
        lines.insert(
            len(lines) - 1,
            f"# WARNING: --gguf-path '{gguf_path}' looks like a safetensors file; Ollama needs a .gguf file.",
        )
    lines += [
        f"FROM {gguf_path}",
        "",
        "PARAMETER temperature 0.2",
        "PARAMETER top_p 0.9",
        "PARAMETER num_ctx 8192",
        "",
        f'SYSTEM "You are {model_name}, a locally spliced model built with SpliceLab ({method}, sha256:{r_hash[:12]})."',
        "",
    ]
    return "\n".join(lines)
