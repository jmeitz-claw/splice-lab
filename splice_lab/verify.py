"""Post-hoc verification of a splice against its declared recipe.

Re-derives every output tensor from the input checkpoints and the recipe, then compares the
result with the bytes actually stored in the output. This measures what the merge *did*,
rather than trusting the recipe metadata written into the output header. It also flags an
output that is byte-identical to one parent when the recipe asked for a real mixture.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from . import SpliceLabInputError
from .safetensors_io import (
    FLOAT_DTYPES,
    encode_tensor_values,
    inspect_safetensors,
    read_tensor_raw_located,
    read_tensor_values,
    tensor_content_hashes,
)
from .splicer import (
    _out_dtype,
    _plan_passthrough,
    _resolve_path,
    canonical_recipe_hash,
    merge_dare,
    merge_linear,
    merge_slerp,
    merge_task_arithmetic,
    merge_ties,
    _merge_lora_tensor,
    _rank_from_adapter,
    _resolve_lora_alphas,
)


def _rel_close(a: Sequence[float], b: Sequence[float], rtol: float, atol: float) -> Optional[int]:
    """Return None if all close, else index of first mismatch."""
    for i, (x, y) in enumerate(zip(a, b)):
        fx, fy = float(x), float(y)
        if math.isnan(fx) or math.isnan(fy):
            if not (math.isnan(fx) and math.isnan(fy)):
                return i
            continue
        if fx == fy:
            continue
        if abs(fx - fy) > atol + rtol * max(abs(fx), abs(fy)):
            return i
    return None


def verify_splice(
    recipe: Mapping[str, Any],
    output_path: Optional[Union[str, Path]] = None,
    *,
    base_dir: Optional[Union[str, Path]] = None,
    recipe_dir: Optional[Union[str, Path]] = None,
    rtol: float = 1e-5,
    atol: float = 1e-7,
) -> Dict[str, Any]:
    base_dir_p = Path(base_dir) if base_dir is not None else None
    recipe_dir_p = Path(recipe_dir) if recipe_dir is not None else None
    method = str(recipe.get("method", "unknown")).strip().lower()
    params = dict(recipe.get("parameters", {}) or {})
    out_raw = output_path if output_path is not None else recipe.get("output")
    if not out_raw:
        raise SpliceLabInputError("No output path provided (set 'output' in recipe or pass --output).")
    out_p = _resolve_path(str(out_raw), base_dir_p, recipe_dir_p)
    if not out_p.exists():
        raise SpliceLabInputError(f"Output '{out_p}' does not exist (a failed splice publishes nothing).")
    out_info = inspect_safetensors(out_p)
    override = recipe.get("output_dtype")

    expected: Dict[str, bytes] = {}
    parents: List[Path] = []
    if method == "passthrough":
        plan, parents = _plan_passthrough(recipe, base_dir_p, recipe_dir_p)
        cache = {}
        for name in sorted(plan):
            dtype, _shape, src, src_name = plan[name]
            if src not in cache:
                cache[src] = inspect_safetensors(src)
            si = cache[src]
            if dtype == si.tensors[src_name].dtype:
                expected[name] = read_tensor_raw_located(si, src_name)
            else:
                expected[name] = encode_tensor_values(read_tensor_values(si.path, src_name, info=si), dtype)
    else:
        donors_cfg = [{"path": d, "weight": 1.0} if isinstance(d, str) else dict(d) for d in recipe["donors"]]
        parents = [_resolve_path(d["path"], base_dir_p, recipe_dir_p) for d in donors_cfg]
        infos = [inspect_safetensors(p) for p in parents]
        weights = [float(d.get("weight", 1.0)) for d in donors_cfg]
        base_info = None
        if recipe.get("base_model"):
            base_info = inspect_safetensors(_resolve_path(recipe["base_model"], base_dir_p, recipe_dir_p))
        ref = infos[0] if method == "lora" else (base_info or infos[0])
        lora_alphas: List[Optional[float]] = []
        lora_ranks: List[Optional[float]] = []
        if method == "lora":
            lora_alphas, _notes = _resolve_lora_alphas(parents, infos, donors_cfg)
            lora_ranks = [_rank_from_adapter(pp, ii) for pp, ii in zip(parents, infos)]
        seed_val = int(params.get("seed", 42))
        for name in sorted(ref.tensors):
            spec = ref.tensors[name]
            odtype = _out_dtype(spec.dtype, override)
            vecs = [read_tensor_values(di.path, name, info=di) for di in infos]
            if method == "lora":
                if spec.dtype not in FLOAT_DTYPES:
                    expected[name] = encode_tensor_values(vecs[0], odtype)
                else:
                    expected[name] = encode_tensor_values(_merge_lora_tensor(
                        name, vecs, recipe=recipe, weights=weights, alphas=lora_alphas, ranks=lora_ranks,
                        donor_infos=infos), odtype)
                continue
            if spec.dtype not in FLOAT_DTYPES:
                expected[name] = encode_tensor_values(vecs[0], odtype)
                continue
            if method == "linear":
                merged = merge_linear(vecs, weights, normalize=bool(params.get("normalize", True)))
            elif method == "slerp":
                merged = merge_slerp(vecs[0], vecs[1], t=float(params.get("t", 0.5)),
                                     dot_threshold=float(params.get("dot_threshold", 0.9995)))
            elif method == "task_arithmetic":
                merged = merge_task_arithmetic(read_tensor_values(base_info.path, name, info=base_info), vecs, weights)
            elif method == "ties":
                merged = merge_ties(read_tensor_values(base_info.path, name, info=base_info), vecs, weights,
                                    density=float(params.get("density", 0.5)))
            elif method in ("dare_linear", "dare_ties"):
                merged = merge_dare(read_tensor_values(base_info.path, name, info=base_info), vecs, weights,
                                    drop_rate=float(params.get("drop_rate", 0.2)), use_ties=(method == "dare_ties"),
                                    density=float(params.get("density", 0.5)), seed=seed_val, tensor_key=name)
            else:
                raise SpliceLabInputError(f"Unsupported method '{method}'")
            expected[name] = encode_tensor_values(merged, odtype)

    mismatches: List[Dict[str, Any]] = []
    missing = sorted(set(expected) - set(out_info.tensors))
    extra = sorted(set(out_info.tensors) - set(expected))
    checked = 0
    for name in sorted(expected):
        if name not in out_info.tensors or expected[name] is None:
            continue
        checked += 1
        got = read_tensor_raw_located(out_info, name)
        if got == expected[name]:
            continue
        spec = out_info.tensors[name]
        from .safetensors_io import decode_tensor_bytes
        if len(got) != len(expected[name]):
            mismatches.append({"tensor": name, "reason": "byte length differs"})
            continue
        gv = decode_tensor_bytes(got, spec.dtype, spec.numel)
        ev = decode_tensor_bytes(expected[name], spec.dtype, spec.numel)
        idx = _rel_close(gv, ev, rtol, atol) if spec.dtype in FLOAT_DTYPES else next(
            (i for i, (x, y) in enumerate(zip(gv, ev)) if x != y), None)
        if idx is not None:
            mismatches.append({"tensor": name, "index": idx, "expected": ev[idx], "actual": gv[idx]})

    independent = _independent_check(method, recipe, params, parents, base_info if method != "passthrough" else None,
                                     out_info, override, rtol, atol) if method in ("linear", "slerp") else {
        "performed": False, "reason": f"independent re-computation implemented for linear and slerp, not {method}"}

    # Parent-copy detection: is the output byte-identical (per tensor) to one input?
    out_hashes = tensor_content_hashes(out_p, out_info)
    identical_to: List[str] = []
    for p in parents:
        try:
            ph = tensor_content_hashes(p)
        except SpliceLabInputError:
            continue
        common = set(ph) & set(out_hashes)
        if common and all(ph[k] == out_hashes[k] for k in common) and len(common) == len(out_hashes):
            identical_to.append(str(p))
    parent_copy = False
    parents_differ = True
    if identical_to and len(parents) > 1:
        try:
            hs = [tensor_content_hashes(p) for p in parents]
            parents_differ = any(h != hs[0] for h in hs[1:])
        except SpliceLabInputError:
            parents_differ = True
    # Identical parents legitimately produce an output equal to the parent; only flag when parents differ.
    if identical_to and parents_differ and method in ("linear", "slerp", "task_arithmetic", "ties", "dare_linear", "dare_ties"):
        # Only suspicious when the recipe declares a genuine mixture.
        if method == "linear":
            w = [float((d if isinstance(d, dict) else {}).get("weight", 1.0)) for d in recipe["donors"]]
            parent_copy = sum(1 for x in w if x != 0) > 1
        elif method == "slerp":
            t = float(params.get("t", 0.5))
            parent_copy = 0.0 < t < 1.0
        else:
            parent_copy = True

    declared = out_info.metadata.get("recipe_sha256")
    actual_recipe = canonical_recipe_hash(recipe)
    manifest = hashlib.sha256(json.dumps(out_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    ok = (not mismatches and not missing and not extra and not parent_copy
          and not independent.get("mismatch_count"))
    return {
        "ok": ok,
        "method": method,
        "output": str(out_p),
        "tensors_checked": checked,
        "mismatches": mismatches[:20],
        "mismatch_count": len(mismatches),
        "missing_tensors": missing,
        "extra_tensors": extra,
        "identical_to_parent": identical_to,
        "parent_copy_suspected": parent_copy,
        "recipe_sha256": actual_recipe,
        "declared_recipe_sha256": declared,
        "declared_recipe_matches": (declared == actual_recipe) if declared is not None else None,
        "output_tensor_manifest_sha256": manifest,
        "output_tensor_hashes": out_hashes,
        "independent_check": independent,
    }


def _ind_linear(vectors, weights, normalize):
    """Plain-Python linear merge written independently of splicer.merge_linear."""
    ws = [float(w) for w in weights]
    if normalize:
        tot = math.fsum(ws)
        ws = [w / tot for w in ws]
    n = len(vectors[0])
    return [math.fsum(ws[k] * float(vectors[k][i]) for k in range(len(ws))) for i in range(n)]


def _ind_slerp(a, b, t, dot_threshold):
    """Plain-Python slerp written independently of splicer.merge_slerp."""
    fa = [float(x) for x in a]
    fb = [float(x) for x in b]
    na = math.sqrt(math.fsum(x * x for x in fa))
    nb = math.sqrt(math.fsum(x * x for x in fb))
    if not fa or na < 1e-12 or nb < 1e-12:
        return [(1.0 - t) * x + t * y for x, y in zip(fa, fb)]
    dot = math.fsum(x * y for x, y in zip(fa, fb)) / (na * nb)
    dot = max(-1.0, min(1.0, dot))
    if abs(dot) > dot_threshold:
        return [(1.0 - t) * x + t * y for x, y in zip(fa, fb)]
    omega = math.acos(dot)
    so = math.sin(omega)
    s0 = math.sin((1.0 - t) * omega) / so
    s1 = math.sin(t * omega) / so
    # SpliceLab's slerp interpolates on the unit sphere and rescales to the linearly interpolated norm.
    target = (1.0 - t) * na + t * nb
    return [target * (s0 * x / na + s1 * y / nb) for x, y in zip(fa, fb)]


def _independent_check(method, recipe, params, parents, base_info, out_info, override, rtol, atol,
                       max_tensors=8, max_elements=2_000_000):
    """Recompute linear/slerp with code that does not call SpliceLab's merge functions, over a sample of tensors."""
    from .safetensors_io import decode_tensor_bytes
    infos = [inspect_safetensors(pp) for pp in parents]
    donors_cfg = [{"path": dd, "weight": 1.0} if isinstance(dd, str) else dict(dd) for dd in recipe["donors"]]
    weights = [float(dd.get("weight", 1.0)) for dd in donors_cfg]
    names = [n for n in sorted(out_info.tensors) if out_info.tensors[n].dtype in FLOAT_DTYPES
             and all(n in di.tensors for di in infos)]
    if len(names) > max_tensors:
        step = len(names) / float(max_tensors)
        names = [names[int(k * step)] for k in range(max_tensors)]
    checked = 0
    bad = []
    for n in names:
        spec = out_info.tensors[n]
        if spec.numel > max_elements:
            continue
        vecs = [read_tensor_values(di.path, n, info=di) for di in infos]
        if method == "linear":
            exp = _ind_linear(vecs, weights, bool(params.get("normalize", True)))
        else:
            if len(vecs) < 2:
                break
            exp = _ind_slerp(vecs[0], vecs[1], float(params.get("t", 0.5)), float(params.get("dot_threshold", 0.9995)))
        odtype = _out_dtype(infos[0].tensors[n].dtype, override)
        exp = decode_tensor_bytes(encode_tensor_values(exp, odtype), odtype, len(exp))
        got = decode_tensor_bytes(read_tensor_raw_located(out_info, n), spec.dtype, spec.numel)
        checked += 1
        if len(got) != len(exp):
            bad.append({"tensor": n, "reason": "length differs"})
            continue
        idx = _rel_close(got, exp, rtol, atol)
        if idx is not None:
            bad.append({"tensor": n, "index": idx, "independent_expected": exp[idx], "actual": got[idx]})
    return {"performed": True, "implementation": "independent plain-Python " + method,
            "tensors_checked": checked, "sampled_tensors": names[:checked] if checked else [],
            "mismatch_count": len(bad), "mismatches": bad[:20]}
