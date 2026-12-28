"""Tensor & Architecture Compatibility Critic (Rules SL001-SL008)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import SpliceLabInputError
from .safetensors_io import (
    CheckpointInfo,
    DTYPE_SIZES,
    FLOAT_DTYPES,
    count_non_finite,
    inspect_safetensors,
    is_embedding_key,
    read_tensor_values,
    tensor_l2_norm,
    tensor_rms,
)

VALID_METHODS = frozenset(
    {
        "linear",
        "slerp",
        "task_arithmetic",
        "ties",
        "dare_linear",
        "dare_ties",
        "passthrough",
        "lora",
    }
)

RULE_CATALOG: Dict[str, Dict[str, str]] = {
    "SL001": {
        "name": "TensorShapeMismatch",
        "severity": "error",
        "short": "Tensor shape mismatch between donor checkpoints.",
        "help": "Ensure all donors share identical tensor shapes for non-passthrough merges.",
    },
    "SL002": {
        "name": "UnalignedTensorKeys",
        "severity": "error",
        "short": "Missing or unaligned tensor keys / incompatible layer counts.",
        "help": "Align donor architectures and layer counts before merging, or use passthrough layer splicing.",
    },
    "SL003": {
        "name": "EmbeddingVocabMismatch",
        "severity": "error",
        "short": "Embedding or vocab dimension mismatch across donors.",
        "help": "Resize/align tokenizer embeddings (embed_tokens / lm_head / wte) before splicing.",
    },
    "SL004": {
        "name": "DtypeIncompatibility",
        "severity": "error",
        "short": "Dtype incompatibility or unsafe precision truncation.",
        "help": "Use matching floating-point dtypes across donors or set allow_dtype_cast / output_dtype safely.",
    },
    "SL005": {
        "name": "NonFiniteWeights",
        "severity": "error",
        "short": "Non-finite values (NaN or Inf) detected in weights.",
        "help": "Replace or re-export corrupted checkpoints and check merge scaling / F16 overflow.",
    },
    "SL006": {
        "name": "NormDriftViolation",
        "severity": "error",
        "short": "L2 norm or RMS weight blowup/collapse beyond donor envelope.",
        "help": "Reduce merge weights, adjust DARE drop_rate/TIES density, or widen norm ratio bounds.",
    },
    "SL007": {
        "name": "LoRAIncompatibility",
        "severity": "error",
        "short": "LoRA rank, alpha, pair, or target-module incompatibility.",
        "help": "Ensure LoRA adapters share compatible lora_A/lora_B ranks, target modules, and positive alpha.",
    },
    "SL008": {
        "name": "RecipeConfigViolation",
        "severity": "error",
        "short": "Invalid splice recipe configuration or unsafe path.",
        "help": "Fix recipe method, weights, slice ranges, DARE/TIES parameters, or remove path traversal/symlink escapes.",
    },
}


@dataclass(frozen=True)
class Finding:
    rule_id: str
    severity: str
    message: str
    tensor: Optional[str] = None
    path: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "rule_id": self.rule_id,
            "severity": self.severity,
            "message": self.message,
        }
        if self.tensor is not None:
            out["tensor"] = self.tensor
        if self.path is not None:
            out["path"] = self.path
        if self.details:
            out["details"] = dict(self.details)
        return out


@dataclass
class ValidationReport:
    stage: str  # "preflight" or "postflight"
    method: str
    passed: bool
    findings: List[Finding] = field(default_factory=list)
    checked_tensors: int = 0
    donor_count: int = 0
    norm_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warning")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "method": self.method,
            "passed": self.passed,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "checked_tensors": self.checked_tensors,
            "donor_count": self.donor_count,
            "findings": [f.to_dict() for f in self.findings],
            "norm_stats": dict(self.norm_stats),
        }


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _resolve_and_check_path(
    raw_path: Any,
    label: str,
    findings: List[Finding],
    base_dir: Optional[Path],
    recipe_dir: Optional[Path],
) -> Optional[Path]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        findings.append(
            Finding("SL008", "error", f"{label} must be a non-empty path string.")
        )
        return None
    if chr(0) in raw_path:
        findings.append(
            Finding("SL008", "error", f"{label} contains null byte.", path=raw_path)
        )
        return None

    p = Path(raw_path)
    anchor = base_dir if base_dir is not None else recipe_dir

    # Detect relative path traversal even when base_dir is not explicitly set
    if not p.is_absolute() and ".." in p.parts:
        candidate = (anchor / p) if anchor is not None else (Path.cwd() / p)
        resolved = candidate.resolve()
        root = (anchor if anchor is not None else Path.cwd()).resolve()
        if resolved != root and root not in resolved.parents:
            findings.append(
                Finding(
                    "SL008",
                    "error",
                    f"Path traversal detected for {label}: '{raw_path}' escapes '{root}'.",
                    path=raw_path,
                )
            )
            return None

    full = p if p.is_absolute() else ((anchor / p) if anchor is not None else p)
    resolved = full.resolve()

    if base_dir is not None:
        root = base_dir.resolve()
        if resolved != root and root not in resolved.parents:
            findings.append(
                Finding(
                    "SL008",
                    "error",
                    f"Path or symlink escape detected for {label}: '{raw_path}' resolves outside '{root}'.",
                    path=raw_path,
                )
            )
            return None

    return resolved


def _is_lora_key(name: str) -> bool:
    return (
        ".lora_A." in name
        or ".lora_B." in name
        or name.endswith(".lora_A.weight")
        or name.endswith(".lora_B.weight")
        or name.endswith("lora_A")
        or name.endswith("lora_B")
    )


def _extract_lora_pairs(info: CheckpointInfo) -> Tuple[Dict[str, Tuple[Optional[str], Optional[str]]], List[str]]:
    """Return mapping module -> (lora_A_key, lora_B_key) and list of non-LoRA keys."""
    pairs: Dict[str, List[Optional[str]]] = {}
    other: List[str] = []
    for name in info.tensors:
        if ".lora_A." in name or name.endswith("lora_A"):
            mod = name.split(".lora_A")[0]
            pairs.setdefault(mod, [None, None])[0] = name
        elif ".lora_B." in name or name.endswith("lora_B"):
            mod = name.split(".lora_B")[0]
            pairs.setdefault(mod, [None, None])[1] = name
        else:
            other.append(name)
    return {m: (ab[0], ab[1]) for m, ab in pairs.items()}, other


def _validate_lora_adapters(
    infos: Sequence[CheckpointInfo],
    donors_cfg: Sequence[Mapping[str, Any]],
    findings: List[Finding],
) -> None:
    if len(infos) < 2:
        findings.append(
            Finding("SL007", "error", "LoRA splicing requires at least 2 donor adapters.")
        )
        return

    for idx, dcfg in enumerate(donors_cfg):
        if "alpha" in dcfg:
            alpha = dcfg["alpha"]
            if not _is_finite_number(alpha) or float(alpha) <= 0.0:
                findings.append(
                    Finding(
                        "SL007",
                        "error",
                        f"Donor {idx} has invalid LoRA alpha {alpha!r}; must be > 0.",
                        path=str(dcfg.get("path", "")),
                    )
                )

    ref_pairs, _ = _extract_lora_pairs(infos[0])
    if not ref_pairs:
        findings.append(
            Finding(
                "SL007",
                "error",
                f"Donor 0 ('{infos[0].path}') contains no LoRA lora_A/lora_B tensors.",
                path=infos[0].path,
            )
        )
        return

    all_pairs: List[Dict[str, Tuple[Optional[str], Optional[str]]]] = []
    for idx, info in enumerate(infos):
        pairs, _ = _extract_lora_pairs(info)
        all_pairs.append(pairs)
        for mod, (ka, kb) in sorted(pairs.items()):
            if ka is None or kb is None:
                findings.append(
                    Finding(
                        "SL007",
                        "error",
                        f"Incomplete LoRA pair for module '{mod}' in donor {idx}: lora_A={ka}, lora_B={kb}.",
                        tensor=ka or kb,
                        path=info.path,
                    )
                )
                continue
            sa = info.tensors[ka].shape
            sb = info.tensors[kb].shape
            if len(sa) != 2 or len(sb) != 2 or sa[0] != sb[1]:
                findings.append(
                    Finding(
                        "SL007",
                        "error",
                        f"Inconsistent LoRA A/B rank in donor {idx} for '{mod}': lora_A={list(sa)}, lora_B={list(sb)}.",
                        tensor=ka,
                        path=info.path,
                    )
                )

    ref_mods = set(ref_pairs.keys())
    for idx in range(1, len(infos)):
        cur_pairs = all_pairs[idx]
        cur_mods = set(cur_pairs.keys())
        if cur_mods != ref_mods:
            missing = sorted(ref_mods - cur_mods)
            extra = sorted(cur_mods - ref_mods)
            findings.append(
                Finding(
                    "SL007",
                    "error",
                    f"LoRA target-module mismatch between donor 0 and donor {idx}: missing={missing}, extra={extra}.",
                    path=infos[idx].path,
                    details={"missing_modules": missing, "extra_modules": extra},
                )
            )
        for mod in sorted(ref_mods & cur_mods):
            ra_key, rb_key = ref_pairs[mod]
            ca_key, cb_key = cur_pairs[mod]
            if not (ra_key and rb_key and ca_key and cb_key):
                continue
            ref_a = infos[0].tensors[ra_key].shape
            cur_a = infos[idx].tensors[ca_key].shape
            ref_b = infos[0].tensors[rb_key].shape
            cur_b = infos[idx].tensors[cb_key].shape
            if ref_a != cur_a or ref_b != cur_b:
                findings.append(
                    Finding(
                        "SL007",
                        "error",
                        f"LoRA rank/shape mismatch on module '{mod}' between donor 0 "
                        f"(A={list(ref_a)}, B={list(ref_b)}) and donor {idx} (A={list(cur_a)}, B={list(cur_b)}).",
                        tensor=ca_key,
                        path=infos[idx].path,
                    )
                )


def _scan_non_finite_in_checkpoint(info: CheckpointInfo, findings: List[Finding]) -> int:
    checked = 0
    for name, spec in info.tensors.items():
        if spec.dtype not in FLOAT_DTYPES:
            continue
        checked += 1
        vals = read_tensor_values(info.path, name, info=info)
        nans, infs = count_non_finite(vals)
        if nans > 0 or infs > 0:
            findings.append(
                Finding(
                    "SL005",
                    "error",
                    f"Non-finite values in '{name}' ({nans} NaN, {infs} Inf).",
                    tensor=name,
                    path=info.path,
                    details={"nan_count": nans, "inf_count": infs},
                )
            )
    return checked


def validate_recipe_preflight(
    recipe: Mapping[str, Any],
    *,
    base_dir: Optional[Union[str, Path]] = None,
    recipe_dir: Optional[Union[str, Path]] = None,
    scan_values: bool = True,
) -> ValidationReport:
    """Validate a splice recipe and donor checkpoints before executing a merge."""
    if not isinstance(recipe, Mapping):
        raise SpliceLabInputError("Recipe must be a JSON object.")

    findings: List[Finding] = []
    method = str(recipe.get("method", "")).strip().lower()
    if method not in VALID_METHODS:
        findings.append(
            Finding(
                "SL008",
                "error",
                f"Unknown splice method '{method}'. Valid methods: {sorted(VALID_METHODS)}.",
            )
        )
        return ValidationReport(stage="preflight", method=method or "unknown", passed=False, findings=findings)

    base_dir_p = Path(base_dir) if base_dir is not None else None
    recipe_dir_p = Path(recipe_dir) if recipe_dir is not None else None

    params = recipe.get("parameters", {})
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        findings.append(Finding("SL008", "error", "Recipe 'parameters' must be an object."))
        params = {}

    if "output" in recipe and recipe["output"] is not None:
        _resolve_and_check_path(recipe["output"], "output", findings, base_dir_p, recipe_dir_p)

    if method == "slerp":
        t = params.get("t", 0.5)
        if not _is_finite_number(t) or not (0.0 <= float(t) <= 1.0):
            findings.append(Finding("SL008", "error", f"SLERP parameter 't' must be in [0, 1], got {t!r}."))

    if method in ("ties", "dare_ties"):
        density = params.get("density", 0.5)
        if not _is_finite_number(density) or not (0.0 < float(density) <= 1.0):
            findings.append(
                Finding("SL008", "error", f"TIES parameter 'density' must be in (0, 1], got {density!r}.")
            )

    if method in ("dare_linear", "dare_ties") or (
        method == "lora" and str(params.get("lora_method", "linear")).lower() in ("dare_linear", "dare_ties")
    ):
        drop_rate = params.get("drop_rate", 0.2)
        if not _is_finite_number(drop_rate) or not (0.0 <= float(drop_rate) < 1.0):
            findings.append(
                Finding("SL008", "error", f"DARE parameter 'drop_rate' must be in [0, 1), got {drop_rate!r}.")
            )

    output_dtype = recipe.get("output_dtype")
    if output_dtype is not None and output_dtype not in DTYPE_SIZES:
        findings.append(
            Finding("SL004", "error", f"Unsupported output_dtype '{output_dtype}'. Supported: {sorted(DTYPE_SIZES)}.")
        )

    allow_dtype_cast = bool(recipe.get("allow_dtype_cast", False))
    allow_precision_truncation = bool(recipe.get("allow_precision_truncation", False))

    if method == "passthrough":
        slices = recipe.get("slices")
        if not isinstance(slices, list) or len(slices) == 0:
            findings.append(Finding("SL008", "error", "Passthrough recipe requires a non-empty 'slices' list."))
            return ValidationReport(stage="preflight", method=method, passed=False, findings=findings)

        source_infos: Dict[Path, CheckpointInfo] = {}
        for idx, sl in enumerate(slices):
            if not isinstance(sl, Mapping):
                findings.append(Finding("SL008", "error", f"Slice {idx} must be an object."))
                continue
            src_path = _resolve_and_check_path(sl.get("source"), f"slices[{idx}].source", findings, base_dir_p, recipe_dir_p)
            layer_range = sl.get("layer_range")
            if (
                not isinstance(layer_range, list)
                or len(layer_range) != 2
                or any(not isinstance(x, int) or isinstance(x, bool) for x in layer_range)
                or layer_range[0] < 0
                or layer_range[1] <= layer_range[0]
            ):
                findings.append(
                    Finding(
                        "SL008",
                        "error",
                        f"Slice {idx} has invalid layer_range {layer_range!r}; expected [start, end] with 0 <= start < end.",
                    )
                )
                continue
            if src_path is None:
                continue
            if src_path not in source_infos:
                if not src_path.exists():
                    findings.append(Finding("SL008", "error", f"Slice source file not found: '{src_path}'.", path=str(src_path)))
                    continue
                source_infos[src_path] = inspect_safetensors(src_path)
            info = source_infos[src_path]
            if not info.layer_indices:
                findings.append(
                    Finding(
                        "SL002",
                        "error",
                        f"Slice {idx} source '{src_path}' has no detectable numbered transformer layers.",
                        path=str(src_path),
                    )
                )
                continue
            max_layer = max(info.layer_indices) + 1
            if layer_range[1] > max_layer or any(i not in info.layer_indices for i in range(layer_range[0], layer_range[1])):
                findings.append(
                    Finding(
                        "SL008",
                        "error",
                        f"Slice {idx} layer_range {layer_range} out of range for '{src_path}' (available layers: {info.layer_indices}).",
                        path=str(src_path),
                    )
                )

        unique_infos = list(source_infos.values())
        checked_tensors = 0
        if len(unique_infos) >= 2:
            ref = unique_infos[0]
            ref_layer0 = {
                k.split(f"{ref.layer_prefix}.{ref.layer_indices[0]}.", 1)[1]: v.shape
                for k, v in ref.tensors.items()
                if ref.layer_prefix and ref.layer_indices and k.startswith(f"{ref.layer_prefix}.{ref.layer_indices[0]}.")
            }
            for other in unique_infos[1:]:
                for ek in sorted(set(ref.embedding_keys) & set(other.embedding_keys)):
                    if ref.tensors[ek].shape != other.tensors[ek].shape:
                        findings.append(
                            Finding(
                                "SL003",
                                "error",
                                f"Embedding shape mismatch on '{ek}': {list(ref.tensors[ek].shape)} vs {list(other.tensors[ek].shape)}.",
                                tensor=ek,
                                path=other.path,
                            )
                        )
                if other.layer_prefix and other.layer_indices:
                    opfx = f"{other.layer_prefix}.{other.layer_indices[0]}."
                    for k, spec in sorted(other.tensors.items()):
                        if k.startswith(opfx):
                            suffix = k.split(opfx, 1)[1]
                            if suffix in ref_layer0 and ref_layer0[suffix] != spec.shape:
                                findings.append(
                                    Finding(
                                        "SL001",
                                        "error",
                                        f"Passthrough layer shape mismatch on '{suffix}': {list(ref_layer0[suffix])} vs {list(spec.shape)}.",
                                        tensor=k,
                                        path=other.path,
                                    )
                                )
        if scan_values:
            for info in unique_infos:
                checked_tensors += _scan_non_finite_in_checkpoint(info, findings)

        passed = not any(f.severity == "error" for f in findings)
        return ValidationReport(
            stage="preflight",
            method=method,
            passed=passed,
            findings=findings,
            checked_tensors=checked_tensors,
            donor_count=len(unique_infos),
        )

    donors_raw = recipe.get("donors")
    if not isinstance(donors_raw, list) or len(donors_raw) == 0:
        findings.append(Finding("SL008", "error", "Recipe requires a non-empty 'donors' list."))
        return ValidationReport(stage="preflight", method=method, passed=False, findings=findings)

    if method == "slerp" and len(donors_raw) != 2:
        findings.append(Finding("SL008", "error", f"SLERP requires exactly 2 donors, got {len(donors_raw)}."))
    elif method in ("linear", "lora") and len(donors_raw) < 2:
        findings.append(Finding("SL008", "error", f"Method '{method}' requires at least 2 donors, got {len(donors_raw)}."))

    needs_base = method in ("task_arithmetic", "ties", "dare_linear", "dare_ties")
    base_raw = recipe.get("base_model")
    base_path: Optional[Path] = None
    if needs_base:
        if not base_raw:
            findings.append(Finding("SL008", "error", f"Method '{method}' requires 'base_model'."))
        else:
            base_path = _resolve_and_check_path(base_raw, "base_model", findings, base_dir_p, recipe_dir_p)
    elif base_raw:
        base_path = _resolve_and_check_path(base_raw, "base_model", findings, base_dir_p, recipe_dir_p)

    donors_cfg: List[Dict[str, Any]] = []
    donor_paths: List[Path] = []
    for idx, d in enumerate(donors_raw):
        if isinstance(d, str):
            dcfg: Dict[str, Any] = {"path": d, "weight": 1.0}
        elif isinstance(d, Mapping):
            dcfg = dict(d)
        else:
            findings.append(Finding("SL008", "error", f"Donor {idx} must be a path string or object."))
            continue

        weight = dcfg.get("weight", 1.0)
        if not _is_finite_number(weight) or float(weight) < 0.0:
            findings.append(
                Finding("SL008", "error", f"Donor {idx} has invalid weight {weight!r}; must be finite and >= 0.")
            )
        dp = _resolve_and_check_path(dcfg.get("path"), f"donors[{idx}].path", findings, base_dir_p, recipe_dir_p)
        if dp is not None:
            donors_cfg.append(dcfg)
            donor_paths.append(dp)

    if method == "linear" and donors_cfg:
        total_w = sum(float(d.get("weight", 1.0)) for d in donors_cfg if _is_finite_number(d.get("weight", 1.0)))
        if total_w <= 0.0:
            findings.append(Finding("SL008", "error", "Linear merge weights must sum to > 0."))

    if any(f.rule_id == "SL008" for f in findings) and not donor_paths:
        return ValidationReport(stage="preflight", method=method, passed=False, findings=findings)

    donor_infos: List[CheckpointInfo] = []
    for dp in donor_paths:
        if not dp.exists():
            findings.append(Finding("SL008", "error", f"Donor checkpoint not found: '{dp}'.", path=str(dp)))
            continue
        donor_infos.append(inspect_safetensors(dp))

    base_info: Optional[CheckpointInfo] = None
    if base_path is not None:
        if not base_path.exists():
            findings.append(Finding("SL008", "error", f"Base checkpoint not found: '{base_path}'.", path=str(base_path)))
        else:
            base_info = inspect_safetensors(base_path)

    if not donor_infos:
        return ValidationReport(stage="preflight", method=method, passed=False, findings=findings)

    all_infos: List[CheckpointInfo] = ([base_info] if base_info is not None else []) + donor_infos

    if method == "lora":
        _validate_lora_adapters(donor_infos, donors_cfg, findings)
    else:
        ref = all_infos[0]
        ref_keys = set(ref.tensors.keys())
        for info in all_infos[1:]:
            cur_keys = set(info.tensors.keys())
            if cur_keys != ref_keys:
                missing = sorted(ref_keys - cur_keys)
                extra = sorted(cur_keys - ref_keys)
                findings.append(
                    Finding(
                        "SL002",
                        "error",
                        f"Tensor key mismatch between '{ref.path}' and '{info.path}': "
                        f"{len(missing)} missing, {len(extra)} extra.",
                        tensor=(missing[0] if missing else (extra[0] if extra else None)),
                        path=info.path,
                        details={
                            "missing_sample": missing[:5],
                            "extra_sample": extra[:5],
                            "ref_layers": len(ref.layer_indices),
                            "cur_layers": len(info.layer_indices),
                        },
                    )
                )

            for name in sorted(ref_keys & cur_keys):
                r_spec = ref.tensors[name]
                c_spec = info.tensors[name]
                if r_spec.shape != c_spec.shape:
                    if is_embedding_key(name):
                        findings.append(
                            Finding(
                                "SL003",
                                "error",
                                f"Embedding/vocab shape mismatch on '{name}': {list(r_spec.shape)} vs {list(c_spec.shape)}.",
                                tensor=name,
                                path=info.path,
                            )
                        )
                    elif _is_lora_key(name):
                        findings.append(
                            Finding(
                                "SL007",
                                "error",
                                f"LoRA shape/rank mismatch on '{name}': {list(r_spec.shape)} vs {list(c_spec.shape)}.",
                                tensor=name,
                                path=info.path,
                            )
                        )
                    else:
                        findings.append(
                            Finding(
                                "SL001",
                                "error",
                                f"Tensor shape mismatch on '{name}': {list(r_spec.shape)} vs {list(c_spec.shape)}.",
                                tensor=name,
                                path=info.path,
                            )
                        )

                if r_spec.dtype != c_spec.dtype and not allow_dtype_cast:
                    findings.append(
                        Finding(
                            "SL004",
                            "error",
                            f"Dtype mismatch on '{name}': {r_spec.dtype} vs {c_spec.dtype} (set allow_dtype_cast=true to cast).",
                            tensor=name,
                            path=info.path,
                        )
                    )

    for info in all_infos:
        for name, spec in info.tensors.items():
            if spec.dtype not in DTYPE_SIZES:
                findings.append(
                    Finding(
                        "SL004",
                        "error",
                        f"Unsupported dtype '{spec.dtype}' on tensor '{name}'.",
                        tensor=name,
                        path=info.path,
                    )
                )
            elif (
                output_dtype == "F16"
                and spec.dtype in ("F32", "BF16")
                and not allow_precision_truncation
            ):
                findings.append(
                    Finding(
                        "SL004",
                        "error",
                        f"Unsafe precision truncation on '{name}': {spec.dtype} -> F16 may overflow (set allow_precision_truncation=true to allow).",
                        tensor=name,
                        path=info.path,
                    )
                )
                break

    checked_tensors = 0
    if scan_values:
        seen_paths: set[str] = set()
        for info in all_infos:
            if info.path in seen_paths:
                continue
            seen_paths.add(info.path)
            checked_tensors += _scan_non_finite_in_checkpoint(info, findings)
    else:
        checked_tensors = sum(len(info.tensors) for info in all_infos)

    passed = not any(f.severity == "error" for f in findings)
    return ValidationReport(
        stage="preflight",
        method=method,
        passed=passed,
        findings=findings,
        checked_tensors=checked_tensors,
        donor_count=len(donor_infos),
    )


def validate_spliced_postflight(
    output_path: Union[str, Path],
    donor_paths: Sequence[Union[str, Path]],
    *,
    method: str = "unknown",
    max_norm_ratio: float = 1.5,
    min_norm_ratio: float = 0.5,
) -> ValidationReport:
    """Validate a spliced .safetensors output for NaN/Inf (SL005) and L2 norm drift (SL006)."""
    findings: List[Finding] = []
    out_info = inspect_safetensors(output_path)
    donor_infos = [inspect_safetensors(p) for p in donor_paths]

    norm_stats: Dict[str, Dict[str, float]] = {}
    checked = 0

    for name, spec in out_info.tensors.items():
        if spec.dtype not in FLOAT_DTYPES:
            continue
        checked += 1
        out_vals = read_tensor_values(out_info.path, name, info=out_info)
        nans, infs = count_non_finite(out_vals)
        if nans > 0 or infs > 0:
            findings.append(
                Finding(
                    "SL005",
                    "error",
                    f"Non-finite values in spliced tensor '{name}' ({nans} NaN, {infs} Inf).",
                    tensor=name,
                    path=out_info.path,
                    details={"nan_count": nans, "inf_count": infs},
                )
            )
            continue

        out_norm = tensor_l2_norm(out_vals)
        out_rms = tensor_rms(out_vals)

        donor_norms: List[float] = []
        for dinfo in donor_infos:
            if name in dinfo.tensors and dinfo.tensors[name].shape == spec.shape:
                dvals = read_tensor_values(dinfo.path, name, info=dinfo)
                donor_norms.append(tensor_l2_norm(dvals))

        if donor_norms:
            max_dn = max(donor_norms)
            min_dn = min(donor_norms)
            upper_ratio = (out_norm / max_dn) if max_dn > 1e-12 else (1.0 if out_norm <= 1e-12 else math.inf)
            lower_ratio = (out_norm / min_dn) if min_dn > 1e-12 else 1.0
            norm_stats[name] = {
                "output_l2": round(out_norm, 6),
                "output_rms": round(out_rms, 6),
                "donor_min_l2": round(min_dn, 6),
                "donor_max_l2": round(max_dn, 6),
                "upper_ratio": round(upper_ratio, 6) if math.isfinite(upper_ratio) else 999999.0,
                "lower_ratio": round(lower_ratio, 6) if math.isfinite(lower_ratio) else 999999.0,
            }
            if max_dn > 1e-8 and out_norm > max_dn * max_norm_ratio:
                findings.append(
                    Finding(
                        "SL006",
                        "error",
                        f"L2 norm blowup on '{name}': output norm {out_norm:.4f} exceeds {max_norm_ratio:.2f}x max donor norm ({max_dn:.4f}).",
                        tensor=name,
                        path=out_info.path,
                        details=norm_stats[name],
                    )
                )
            elif min_dn > 1e-8 and out_norm < min_dn * min_norm_ratio:
                findings.append(
                    Finding(
                        "SL006",
                        "error",
                        f"L2 norm collapse on '{name}': output norm {out_norm:.4f} is below {min_norm_ratio:.2f}x min donor norm ({min_dn:.4f}).",
                        tensor=name,
                        path=out_info.path,
                        details=norm_stats[name],
                    )
                )

    passed = not any(f.severity == "error" for f in findings)
    return ValidationReport(
        stage="postflight",
        method=method,
        passed=passed,
        findings=findings,
        checked_tensors=checked,
        donor_count=len(donor_infos),
        norm_stats=norm_stats,
    )
