"""Pure Python stdlib neural splicing & model merging algorithms."""

from __future__ import annotations

import array
import hashlib
import os
import sys
import uuid
import json
import math
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import SpliceLabGateError, SpliceLabInputError, __version__
from .critic import (
    ValidationReport,
    validate_recipe_preflight,
    validate_spliced_postflight,
)
from .safetensors_io import (
    TensorValues,
    CheckpointInfo,
    DTYPE_SIZES,
    FLOAT_DTYPES,
    StreamingSafetensorsWriter,
    encode_tensor_values,
    tensor_location,
    checkpoint_weights_sha256,
    decode_tensor_bytes,
    inspect_safetensors,
    read_tensor_raw_located,
    read_tensor_values,
    sha256_file,
    tensor_l2_norm,
)


@dataclass
class SpliceResult:
    output_path: str
    method: str
    recipe_sha256: str
    tensor_count: int
    total_params: int
    elapsed_ms: float
    max_norm_drift: float
    preflight: ValidationReport
    postflight: ValidationReport
    metadata: Dict[str, str] = field(default_factory=dict)
    output_sha256: Optional[str] = None
    output_weights_sha256: Optional[str] = None
    dry_run: bool = False
    memory_estimate: Dict[str, Any] = field(default_factory=dict)
    memory_measured: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    streaming: bool = True

    @property
    def passed(self) -> bool:
        return self.preflight.passed and self.postflight.passed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "output_path": self.output_path,
            "dry_run": self.dry_run,
            "output_sha256": self.output_sha256,
            "output_weights_sha256": self.output_weights_sha256,
            "memory_estimate": dict(self.memory_estimate),
            "memory_measured": dict(self.memory_measured),
            "warnings": list(self.warnings),
            "streaming": self.streaming,
            "method": self.method,
            "recipe_sha256": self.recipe_sha256,
            "tensor_count": self.tensor_count,
            "total_params": self.total_params,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "max_norm_drift": round(self.max_norm_drift, 6),
            "passed": self.passed,
            "metadata": dict(self.metadata),
            "preflight": self.preflight.to_dict(),
            "postflight": self.postflight.to_dict(),
        }


def canonical_recipe_hash(recipe: Mapping[str, Any]) -> str:
    payload = json.dumps(recipe, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_path(raw: str, base_dir: Optional[Path], recipe_dir: Optional[Path]) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    anchor = base_dir if base_dir is not None else recipe_dir
    return (anchor / p) if anchor is not None else p


def merge_linear(vectors: Sequence[Sequence[float]], weights: Sequence[float], normalize: bool = True) -> List[float]:
    n = len(vectors[0])
    total_w = sum(weights) if normalize else 1.0
    if total_w <= 0.0:
        raise SpliceLabInputError("Linear merge weights must sum to > 0.")
    norm_w = [w / total_w for w in weights]
    # Accumulate in a Python float (float64, same operations and order as before) and round to
    # float32 once, exactly as encoding the float64 result to F32 did. Storing float32 halves the
    # output buffer versus float64.
    out = TensorValues("f", bytes(4 * n))
    for i in range(n):
        acc = 0.0
        for vec, w in zip(vectors, norm_w):
            acc += w * float(vec[i])
        out[i] = acc
    return out


def merge_slerp(
    v0: Sequence[float],
    v1: Sequence[float],
    t: float,
    dot_threshold: float = 0.9995,
) -> List[float]:
    """Spherical Linear Interpolation with safe collinear/zero-norm fallback."""
    n = len(v0)
    if n == 0:
        return []
    n0 = tensor_l2_norm(v0)
    n1 = tensor_l2_norm(v1)
    if n0 < 1e-12 or n1 < 1e-12:
        return TensorValues("d", ((1.0 - t) * float(v0[i]) + t * float(v1[i]) for i in range(n)))

    dot = sum(float(v0[i]) * float(v1[i]) for i in range(n))
    cos_theta = max(-1.0, min(1.0, dot / (n0 * n1)))

    if abs(cos_theta) > dot_threshold:
        return TensorValues("d", ((1.0 - t) * float(v0[i]) + t * float(v1[i]) for i in range(n)))

    theta = math.acos(cos_theta)
    sin_theta = math.sin(theta)
    if abs(sin_theta) < 1e-12:
        return TensorValues("d", ((1.0 - t) * float(v0[i]) + t * float(v1[i]) for i in range(n)))

    s0 = math.sin((1.0 - t) * theta) / sin_theta
    s1 = math.sin(t * theta) / sin_theta
    target_norm = (1.0 - t) * n0 + t * n1
    inv_n0 = 1.0 / n0
    inv_n1 = 1.0 / n1
    return TensorValues("d", (
        target_norm * (s0 * float(v0[i]) * inv_n0 + s1 * float(v1[i]) * inv_n1)
        for i in range(n)
    ))


def merge_task_arithmetic(
    base: Sequence[float],
    donors: Sequence[Sequence[float]],
    weights: Sequence[float],
) -> List[float]:
    n = len(base)
    out = TensorValues("d", (float(base[i]) for i in range(n)))
    for donor, w in zip(donors, weights):
        fw = float(w)
        for i in range(n):
            out[i] += fw * (float(donor[i]) - float(base[i]))
    return out


def _trim_delta(delta: Sequence[float], density: float) -> List[float]:
    n = len(delta)
    if n == 0 or density >= 1.0:
        return TensorValues("d", (float(x) for x in delta))
    k = max(1, int(math.ceil(n * density)))
    mags = sorted((abs(float(x)) for x in delta), reverse=True)
    threshold = mags[min(k - 1, n - 1)]
    return TensorValues("d", (float(x) if abs(float(x)) >= threshold else 0.0 for x in delta))


def merge_ties(
    base: Sequence[float],
    donors: Sequence[Sequence[float]],
    weights: Sequence[float],
    density: float = 0.5,
) -> List[float]:
    """TIES-Merging: Trim top-k% magnitude deltas, Elect majority sign, Disjoint mean."""
    n = len(base)
    trimmed: List[List[float]] = []
    for donor in donors:
        delta = TensorValues("d", (float(donor[i]) - float(base[i]) for i in range(n)))
        trimmed.append(_trim_delta(delta, density))

    out = TensorValues("d", (float(base[i]) for i in range(n)))
    for i in range(n):
        signed_sum = 0.0
        for tvec, w in zip(trimmed, weights):
            signed_sum += float(w) * tvec[i]
        # Sign election matches mergekit: a zero (tied) signed sum elects +1.
        elected = 1.0 if signed_sum >= 0.0 else -1.0
        agg = 0.0
        w_sum = 0.0
        for tvec, w in zip(trimmed, weights):
            val = tvec[i]
            if val != 0.0 and ((val > 0.0 and elected > 0.0) or (val < 0.0 and elected < 0.0)):
                agg += float(w) * val
                w_sum += float(w)
        if w_sum > 0.0:
            out[i] += agg / w_sum
    return out


def _dare_drop_and_rescale(delta: Sequence[float], drop_rate: float, rng: random.Random) -> List[float]:
    if drop_rate <= 0.0:
        return TensorValues("d", (float(x) for x in delta))
    scale = 1.0 / (1.0 - drop_rate)
    return TensorValues("d", (0.0 if rng.random() < drop_rate else float(x) * scale for x in delta))


def merge_dare(
    base: Sequence[float],
    donors: Sequence[Sequence[float]],
    weights: Sequence[float],
    *,
    drop_rate: float = 0.2,
    use_ties: bool = False,
    density: float = 0.5,
    seed: int = 42,
    tensor_key: str = "",
) -> List[float]:
    """DARE-Linear or DARE-TIES with deterministic per-tensor seeded RNG."""
    n = len(base)
    key_hash = int(hashlib.sha256(f"{seed}:{tensor_key}".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(key_hash)

    rescaled_donors: List[List[float]] = []
    for donor in donors:
        delta = TensorValues("d", (float(donor[i]) - float(base[i]) for i in range(n)))
        dropped = _dare_drop_and_rescale(delta, drop_rate, rng)
        rescaled_donors.append(TensorValues("d", (float(base[i]) + dropped[i] for i in range(n))))

    if use_ties:
        return merge_ties(base, rescaled_donors, weights, density=density)
    return merge_task_arithmetic(base, rescaled_donors, weights)


def _out_dtype(spec_dtype: str, override: Optional[str]) -> str:
    return override if (override and spec_dtype in FLOAT_DTYPES) else spec_dtype


def _plan_passthrough(
    recipe: Mapping[str, Any],
    base_dir: Optional[Path],
    recipe_dir: Optional[Path],
) -> Tuple[Dict[str, Tuple[str, Tuple[int, ...], Path, str]], List[Path]]:
    """Plan passthrough output: out_name -> (dtype, shape, source_path, source_tensor_name)."""
    slices = recipe["slices"]
    output_dtype_override = recipe.get("output_dtype")

    source_cache: Dict[Path, CheckpointInfo] = {}
    ordered_sources: List[Path] = []
    for sl in slices:
        sp = _resolve_path(sl["source"], base_dir, recipe_dir)
        if sp not in source_cache:
            source_cache[sp] = inspect_safetensors(sp)
            ordered_sources.append(sp)

    embed_src = (
        _resolve_path(recipe["embed_source"], base_dir, recipe_dir)
        if recipe.get("embed_source")
        else ordered_sources[0]
    )
    head_src = (
        _resolve_path(recipe["head_source"], base_dir, recipe_dir)
        if recipe.get("head_source")
        else ordered_sources[-1]
    )
    for extra in (embed_src, head_src):
        if extra not in source_cache:
            source_cache[extra] = inspect_safetensors(extra)
            ordered_sources.append(extra)

    plan: Dict[str, Tuple[str, Tuple[int, ...], Path, str]] = {}

    embed_info = source_cache[embed_src]
    embed_prefix = embed_info.layer_prefix
    layer_pat_embed = re.compile(rf"^{re.escape(embed_prefix)}\.(\d+)\.") if embed_prefix else None

    for name, spec in embed_info.tensors.items():
        if layer_pat_embed and layer_pat_embed.match(name):
            continue
        plan[name] = (_out_dtype(spec.dtype, output_dtype_override), spec.shape, embed_src, name)

    if head_src != embed_src:
        head_info = source_cache[head_src]
        head_prefix = head_info.layer_prefix
        layer_pat_head = re.compile(rf"^{re.escape(head_prefix)}\.(\d+)\.") if head_prefix else None
        for name, spec in head_info.tensors.items():
            if layer_pat_head and layer_pat_head.match(name):
                continue
            if any(kw in name.lower() for kw in ("lm_head", "norm", "ln_f", "output")):
                plan[name] = (_out_dtype(spec.dtype, output_dtype_override), spec.shape, head_src, name)

    dst_layer_idx = 0
    target_prefix = embed_prefix or source_cache[ordered_sources[0]].layer_prefix or "model.layers"
    for sl in slices:
        sp = _resolve_path(sl["source"], base_dir, recipe_dir)
        sinfo = source_cache[sp]
        sprefix = sinfo.layer_prefix or target_prefix
        start_l, end_l = int(sl["layer_range"][0]), int(sl["layer_range"][1])
        pat = re.compile(rf"^{re.escape(sprefix)}\.(\d+)\.(.+)$")
        by_layer: Dict[int, List[Tuple[str, str]]] = {}
        for name in sinfo.tensors:
            m = pat.match(name)
            if m:
                by_layer.setdefault(int(m.group(1)), []).append((name, m.group(2)))
        for src_l in range(start_l, end_l):
            for orig_name, suffix in sorted(by_layer.get(src_l, [])):
                spec = sinfo.tensors[orig_name]
                new_name = f"{target_prefix}.{dst_layer_idx}.{suffix}"
                plan[new_name] = (_out_dtype(spec.dtype, output_dtype_override), spec.shape, sp, orig_name)
            dst_layer_idx += 1

    return plan, ordered_sources


_LORA_ALPHA_KEYS = ("lora_alpha", "alpha")


def _alpha_from_adapter(path: Path, info: CheckpointInfo) -> Optional[float]:
    """Discover LoRA alpha from checkpoint __metadata__ or a sibling PEFT adapter_config.json."""
    for key in _LORA_ALPHA_KEYS:
        raw = info.metadata.get(key)
        if raw is not None:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if math.isfinite(val) and val > 0:
                return val
    cfg = (path / "adapter_config.json") if path.is_dir() else (path.parent / "adapter_config.json")
    if cfg.is_file():
        try:
            obj = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            obj = None
        if isinstance(obj, dict) and "lora_alpha" in obj:
            try:
                val = float(obj["lora_alpha"])
            except (TypeError, ValueError):
                val = float("nan")
            if math.isfinite(val) and val > 0:
                return val
    return None


def _rank_from_adapter(path: Path, info: CheckpointInfo) -> Optional[float]:
    raw = info.metadata.get("r", info.metadata.get("lora_rank"))
    if raw is not None:
        try:
            val = float(raw)
            if math.isfinite(val) and val > 0:
                return val
        except (TypeError, ValueError):
            pass
    cfg = (path / "adapter_config.json") if path.is_dir() else (path.parent / "adapter_config.json")
    if cfg.is_file():
        try:
            obj = json.loads(cfg.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if isinstance(obj, dict) and isinstance(obj.get("r"), (int, float)) and not isinstance(obj.get("r"), bool):
            val = float(obj["r"])
            if math.isfinite(val) and val > 0:
                return val
    return None


def _resolve_lora_alphas(
    donor_paths: Sequence[Path],
    donor_infos: Sequence[CheckpointInfo],
    donors_cfg: Sequence[Mapping[str, Any]],
) -> Tuple[List[Optional[float]], List[str]]:
    alphas: List[Optional[float]] = []
    notes: List[str] = []
    for p, info, cfg in zip(donor_paths, donor_infos, donors_cfg):
        if "alpha" in cfg and cfg["alpha"] is not None:
            alphas.append(float(cfg["alpha"]))
            continue
        found = _alpha_from_adapter(p, info)
        if found is not None:
            notes.append(f"LoRA alpha {found:g} for '{p.name}' auto-detected from adapter metadata/config.")
        alphas.append(found)
    return alphas, notes


def _lora_rank_for(name: str, donor_infos: Sequence[CheckpointInfo]) -> float:
    marker = ".lora_B" if ".lora_B" in name else ".lora_A"
    mod = name.split(marker)[0]
    for di in donor_infos:
        r = di.lora_ranks.get(mod)
        if r:
            return float(r)
    return 1.0


def _merge_lora_tensor(
    name: str,
    donor_vecs: Sequence[Sequence[Union[float, int]]],
    *,
    recipe: Mapping[str, Any],
    weights: Sequence[float],
    alphas: Sequence[Optional[float]],
    ranks: Sequence[Optional[float]],
    donor_infos: Sequence[CheckpointInfo],
) -> List[float]:
    params = recipe.get("parameters", {}) or {}
    sub_method = str(params.get("lora_method", "linear")).lower()
    density = float(params.get("density", 0.5))
    drop_rate = float(params.get("drop_rate", 0.2))
    seed = int(params.get("seed", 42))
    output_alpha = params.get("output_alpha")

    eff_weights = [float(w) for w in weights]
    is_b = ".lora_B." in name or name.endswith("lora_B")
    if is_b and any(a is not None for a in alphas):
        # Effective LoRA scale is alpha / r (PEFT). Fold the full scale into lora_B so the merged
        # product B @ A carries each donor's alpha/r, including when ranks differ across adapters.
        tensor_rank = _lora_rank_for(name, donor_infos)
        scales: List[float] = []
        for i in range(len(weights)):
            r_i = float(ranks[i]) if ranks[i] else tensor_rank
            a_i = alphas[i]
            scales.append((float(a_i) / r_i) if (a_i is not None and r_i > 0) else 1.0)
        if output_alpha is not None:
            out_r = float(params.get("output_rank") or tensor_rank or 1.0)
            out_scale = float(output_alpha) / out_r if out_r > 0 else 1.0
        else:
            out_scale = next(s for s, a in zip(scales, alphas) if a is not None)
        if out_scale > 0:
            for i in range(len(eff_weights)):
                eff_weights[i] = float(weights[i]) * (scales[i] / out_scale)

    zero_base = TensorValues("d", bytes(8 * len(donor_vecs[0])))
    if sub_method == "ties":
        return merge_ties(zero_base, donor_vecs, eff_weights, density=density)
    if sub_method == "dare_linear":
        return merge_dare(
            zero_base, donor_vecs, eff_weights, drop_rate=drop_rate, use_ties=False, seed=seed, tensor_key=name
        )
    if sub_method == "dare_ties":
        return merge_dare(
            zero_base,
            donor_vecs,
            eff_weights,
            drop_rate=drop_rate,
            use_ties=True,
            density=density,
            seed=seed,
            tensor_key=name,
        )
    return merge_linear(donor_vecs, eff_weights, normalize=bool(params.get("normalize", True)))


# Approximate CPython memory cost of one boxed float plus its list slot.
_PY_ELEM_BYTES = 40
# Measured on tiny-llama, tiny-gpt2 and a 208 MB synthetic model: the raw model under-predicted the
# real peak (decode builds an unpack tuple plus a list; encode builds argument tuples and bytes),
# by up to ~1.9x. The margin keeps the pre-flight estimate at or above the measured peak.
_ESTIMATE_SAFETY = 1.0
# Fixed working-set allowance for the chunked design (interpreter growth, chunk buffers, headers).
_CHUNKED_BASE_BYTES = 4 * 1024 * 1024
_SMALL_BASE_BYTES = 2 * 1024 * 1024
# Only run tracemalloc when the raw estimate is below this (its overhead grows with allocation count).
_TRACE_LIMIT_BYTES = 0  # tracemalloc disabled: its per-allocation bookkeeping inflated RSS up to 4x and OOM-killed a 208 MB probe
_DECODED_COPIES = {
    "linear": 1,
    "slerp": 1,
    "task_arithmetic": 2,
    "ties": 3,
    "dare_linear": 3,
    "dare_ties": 4,
    "lora": 3,
    "passthrough": 0,
}


# ---------------------------------------------------------------------------
# Stale staging cleanup. Staging files are named
#   .<output>.staging.<pid>.<proc-start-marker>.<nonce>
# The start marker (Linux: field 22 of /proc/<pid>/stat; macOS: ps lstart) tells a
# live writer apart from an unrelated process that later reused the same pid.
# ---------------------------------------------------------------------------
_STAGING_RE = re.compile(
    r"^\.(?P<out>.+)\.staging\.(?P<pid>\d+)(?:\.(?P<start>[A-Za-z0-9_-]+))?\.[0-9a-f]{8}(?:\.tmp\.\d+)?$"
)


def process_start_marker(pid: int) -> Optional[str]:
    """Opaque token identifying this particular incarnation of ``pid`` (None if unknown)."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fp:
            data = fp.read().decode("utf-8", "replace")
        tail = data[data.rfind(")") + 2:].split()
        return "L" + tail[19]  # field 22 (starttime); tail[0] is field 3
    except (OSError, IndexError):
        pass
    if sys.platform == "darwin":
        try:
            import subprocess
            out = subprocess.run(
                ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if out:
                return "M" + hashlib.sha1(out.encode()).hexdigest()[:12]
        except Exception:
            pass
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return True  # e.g. PermissionError: exists but not ours -> assume alive


def staging_writer_alive(pid: int, start: Optional[str]) -> bool:
    """True if the process that created a staging file may still be writing it (conservative)."""
    if not _pid_alive(pid):
        return False
    if start is None or start == "unknown":
        return True  # no usable start marker: a live pid is assumed to be the writer
    cur = process_start_marker(pid)
    if cur is None:
        return True  # cannot tell: never touch
    return cur == start


def cleanup_stale_staging(output_path: Union[str, Path]) -> List[str]:
    """Remove ``.<output>.staging.*`` leftovers whose writer process is gone. Live writers are never touched."""
    out_p = Path(output_path)
    removed: List[str] = []
    prefix = f".{out_p.name}.staging."
    try:
        entries = list(out_p.parent.iterdir())
    except OSError:
        return removed
    for f in entries:
        if not f.name.startswith(prefix):
            continue
        m = _STAGING_RE.match(f.name)
        if not m or m.group("out") != out_p.name:
            continue
        try:
            if f.is_symlink() or not f.is_file():
                continue
        except OSError:
            continue
        if staging_writer_alive(int(m.group("pid")), m.group("start")):
            continue
        try:
            f.unlink()
            removed.append(str(f))
        except OSError:
            pass
    return removed


# Test hook: when set, a callable returning the current RSS in bytes replaces the OS sampler.
_RSS_SAMPLER_OVERRIDE: Optional[Any] = None


def _current_rss_bytes() -> Optional[int]:
    if _RSS_SAMPLER_OVERRIDE is not None:
        return _RSS_SAMPLER_OVERRIDE()
    try:
        with open("/proc/self/status", "r") as fp:
            for line in fp:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform == "darwin":
        # ru_maxrss is a high-water mark, so growth between two reads can be 0 even when the splice
        # allocated; ps reports the current resident size.
        try:
            import subprocess
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True, timeout=5).stdout.strip()
            if out:
                return int(out) * 1024
        except Exception:
            pass
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/statm", "r") as fp:
                return int(fp.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, IndexError):
            pass
    try:
        import resource
        ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(ru if sys.platform == "darwin" else ru * 1024)
    except Exception:
        return None


class _MemoryMeter:
    """Memory used by the splice itself, excluding the interpreter baseline.

    Combines sampled RSS growth over the pre-splice baseline with tracemalloc's peak of traced
    Python allocations. The reported figure is the larger of the two, so allocator reuse (freed
    pages kept by pymalloc) cannot hide real allocations.
    """

    def __init__(self, expected_bytes: int = 0) -> None:
        import tracemalloc
        self._expected_bytes = int(expected_bytes or 0)
        self._tm = tracemalloc
        self.baseline_rss = _current_rss_bytes()
        self.peak_rss = self.baseline_rss
        # tracemalloc records every allocation; on multi-GB splices that bookkeeping itself costs
        # gigabytes (it OOM-killed a 208 MB probe). Only trace small splices, where RSS sampling is
        # too coarse and allocator reuse hides growth; larger ones rely on sampled RSS.
        self._started_here = False
        self._traced = False
        if not tracemalloc.is_tracing() and self._expected_bytes <= _TRACE_LIMIT_BYTES:
            tracemalloc.start()
            self._started_here = True
            self._traced = True
        elif tracemalloc.is_tracing():
            tracemalloc.reset_peak()
            self._traced = True
        self._stop_evt = None
        self._thread = None
        try:
            import threading
            self._stop_evt = threading.Event()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        except Exception:
            self._thread = None

    def _loop(self) -> None:
        while not self._stop_evt.wait(0.005):
            cur = _current_rss_bytes()
            if cur is not None:
                self.peak_rss = max(self.peak_rss or 0, cur)

    def sample(self) -> int:
        cur = _current_rss_bytes()
        if cur is not None:
            self.peak_rss = max(self.peak_rss or 0, cur)
        return self.measured()

    def _parts(self) -> Tuple[int, int]:
        rss_delta = 0
        if self.peak_rss is not None and self.baseline_rss is not None:
            rss_delta = max(0, self.peak_rss - self.baseline_rss)
        try:
            traced = int(self._tm.get_traced_memory()[1]) if self._traced else 0
        except Exception:
            traced = 0
        return rss_delta, traced

    def measured(self) -> int:
        return max(self._parts())

    def report(self, estimate: Mapping[str, Any]) -> Dict[str, Any]:
        rss_delta, traced = self._parts()
        m = max(rss_delta, traced)
        est = int(estimate.get("estimated_peak_ram_bytes", 0) or 0)
        return {
            "baseline_rss_bytes": self.baseline_rss,
            "peak_rss_bytes": self.peak_rss,
            "rss_growth_bytes": rss_delta,
            "traced_peak_bytes": traced,
            "measured_peak_bytes": m,
            "measured_peak_mb": round(m / (1024 * 1024), 3),
            "estimate_to_measured_ratio": round(est / m, 3) if m > 0 else None,
            "estimate_covers_measured": (est >= m) if m > 0 else None,
            "method": "max(sampled RSS growth over pre-splice baseline, tracemalloc peak)",
        }

    def stop(self) -> None:
        if self._thread is not None:
            self._stop_evt.set()
            self._thread.join(timeout=1.0)
            self._thread = None
        self.sample()
        if self._started_here:
            try:
                self._tm.stop()
            except Exception:
                pass


class _MeteredWriter:
    """Wraps the streaming writer: samples memory after every tensor and enforces the budget
    against the measured value while the output is still only a staging file."""

    def __init__(self, writer: Any, meter: _MemoryMeter, budget_bytes: Optional[float]) -> None:
        self._w = writer
        self._meter = meter
        self._budget = budget_bytes

    def _check(self) -> None:
        m = self._meter.sample()
        if self._budget is not None and m > self._budget:
            raise SpliceLabInputError(
                f"Measured peak memory {m / (1024 * 1024):.1f} MiB exceeded memory budget "
                f"{self._budget / (1024 * 1024):.1f} MiB during the streaming write; output not published."
            )

    def write_tensor(self, name: str, values: Sequence[Union[float, int]]) -> None:
        self._w.write_tensor(name, values)
        self._check()

    def write_raw(self, name: str, raw: bytes) -> None:
        self._w.write_raw(name, raw)
        self._check()

    def write_chunks(self, name: str, chunks, dtype: str) -> None:
        self._w.begin_tensor(name)
        for ch in chunks:
            self._w.write_chunk_bytes(encode_tensor_values(ch, dtype) if len(ch) else b"")
            self._check()
        self._w.end_tensor()
        self._check()

    def close(self) -> Any:
        return self._w.close()

    def abort(self) -> None:
        self._w.abort()



# ---------------------------------------------------------------------------
# Chunked streaming merges for large float tensors.
#
# linear / slerp / ties are evaluated in element chunks straight from the input
# files and written chunk by chunk, so peak memory does not grow with tensor size.
# Every per-element operation and its order is the same as the whole-tensor merge
# functions, and reductions (slerp norms and dot) are fed to the builtin sum() as a
# generator in the same element order, so outputs are byte-identical.
# ---------------------------------------------------------------------------
_CHUNK_MIN_ELEMS = 1 << 18
_CHUNK_ELEMS = 1 << 15


def _iter_raw_chunks(ci: CheckpointInfo, name: str, chunk: int = _CHUNK_ELEMS):
    spec = ci.tensors[name]
    file_path, header_size = tensor_location(ci, name)
    start, end = spec.data_offsets
    width = DTYPE_SIZES[spec.dtype]
    with open(file_path, "rb") as fp:
        fp.seek(8 + header_size + start)
        remaining = end - start
        while remaining > 0:
            want = min(remaining, chunk * width)
            raw = fp.read(want)
            if len(raw) != want:
                raise SpliceLabInputError(f"Short read for tensor '{name}' in '{file_path}'")
            remaining -= want
            yield decode_tensor_bytes(raw, spec.dtype, want // width)


def _iter_elements(ci: CheckpointInfo, name: str):
    for ch in _iter_raw_chunks(ci, name):
        for v in ch:
            yield v


def _chunked_supported(infos: Sequence[CheckpointInfo], name: str, odtype: str) -> bool:
    if odtype not in DTYPE_SIZES:
        return False
    for ci in infos:
        spec = ci.tensors.get(name)
        if spec is None or spec.dtype not in FLOAT_DTYPES or spec.dtype not in DTYPE_SIZES:
            return False
    return True


def _slerp_stream(infos, name, t, dot_threshold):
    a, b = infos[0], infos[1]
    n = a.tensors[name].numel
    if n == 0:
        return
    n0 = math.sqrt(sum(float(v) * float(v) for v in _iter_elements(a, name)))
    n1 = math.sqrt(sum(float(v) * float(v) for v in _iter_elements(b, name)))
    lerp = n0 < 1e-12 or n1 < 1e-12
    if not lerp:
        dot = sum(float(x) * float(y) for x, y in zip(_iter_elements(a, name), _iter_elements(b, name)))
        cos_theta = max(-1.0, min(1.0, dot / (n0 * n1)))
        if abs(cos_theta) > dot_threshold:
            lerp = True
        else:
            theta = math.acos(cos_theta)
            sin_theta = math.sin(theta)
            if abs(sin_theta) < 1e-12:
                lerp = True
    if not lerp:
        s0 = math.sin((1.0 - t) * theta) / sin_theta
        s1 = math.sin(t * theta) / sin_theta
        target_norm = (1.0 - t) * n0 + t * n1
        inv_n0 = 1.0 / n0
        inv_n1 = 1.0 / n1
    for ca, cb in zip(_iter_raw_chunks(a, name), _iter_raw_chunks(b, name)):
        if lerp:
            yield [(1.0 - t) * float(ca[i]) + t * float(cb[i]) for i in range(len(ca))]
        else:
            yield [target_norm * (s0 * float(ca[i]) * inv_n0 + s1 * float(cb[i]) * inv_n1) for i in range(len(ca))]


def _linear_stream(infos, name, weights, normalize):
    total_w = sum(weights) if normalize else 1.0
    if total_w <= 0.0:
        raise SpliceLabInputError("Linear merge weights must sum to > 0.")
    norm_w = [w / total_w for w in weights]
    for chunks in zip(*[_iter_raw_chunks(ci, name) for ci in infos]):
        m = len(chunks[0])
        out = []
        for i in range(m):
            acc = 0.0
            for vec, w in zip(chunks, norm_w):
                acc += w * float(vec[i])
            out.append(acc)
        yield out


def _kth_largest_abs_threshold(base_ci, donor_ci, name, density):
    """Same threshold as _trim_delta: sorted(abs(delta), reverse=True)[min(k-1, n-1)], using an
    in-place selection on a compact float64 array of magnitudes (8 bytes/element)."""
    n = base_ci.tensors[name].numel
    k = max(1, int(math.ceil(n * density)))
    mags = array.array("d")
    for cb, cd in zip(_iter_raw_chunks(base_ci, name), _iter_raw_chunks(donor_ci, name)):
        mags.extend([abs(float(cd[i]) - float(cb[i])) for i in range(len(cb))])
    # rank from the top: index min(k-1, n-1) in descending order == index n-1-min(k-1, n-1) ascending
    target = n - 1 - min(k - 1, n - 1)
    lo, hi = 0, n - 1
    while lo < hi:
        pivot = mags[(lo + hi) // 2]
        i, j = lo, hi
        while i <= j:
            while mags[i] < pivot:
                i += 1
            while mags[j] > pivot:
                j -= 1
            if i <= j:
                mags[i], mags[j] = mags[j], mags[i]
                i += 1
                j -= 1
        if target <= j:
            hi = j
        elif target >= i:
            lo = i
        else:
            break
    return mags[target]


def _ties_stream(base_ci, infos, name, weights, density):
    n = base_ci.tensors[name].numel
    if n == 0:
        return
    thresholds = []
    for ci in infos:
        if density >= 1.0:
            thresholds.append(None)
        else:
            thresholds.append(_kth_largest_abs_threshold(base_ci, ci, name, density))
    streams = [_iter_raw_chunks(base_ci, name)] + [_iter_raw_chunks(ci, name) for ci in infos]
    for chunks in zip(*streams):
        cb = chunks[0]
        cds = chunks[1:]
        out = []
        for i in range(len(cb)):
            b = float(cb[i])
            tv = []
            for cd, thr in zip(cds, thresholds):
                d = float(cd[i]) - b
                tv.append(d if (thr is None or abs(d) >= thr) else 0.0)
            signed_sum = 0.0
            for t_, w in zip(tv, weights):
                signed_sum += float(w) * t_
            elected = 1.0 if signed_sum >= 0.0 else -1.0
            agg = 0.0
            w_sum = 0.0
            for t_, w in zip(tv, weights):
                if t_ != 0.0 and ((t_ > 0.0 and elected > 0.0) or (t_ < 0.0 and elected < 0.0)):
                    agg += float(w) * t_
                    w_sum += float(w)
            o = b
            if w_sum > 0.0:
                o += agg / w_sum
            out.append(o)
        yield out

def estimate_splice_memory(
    recipe: Mapping[str, Any],
    *,
    base_dir: Optional[Union[str, Path]] = None,
    recipe_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Header-only estimate of output size and peak RAM for a splice (no tensor payloads read)."""
    base_dir_p = Path(base_dir) if base_dir is not None else None
    recipe_dir_p = Path(recipe_dir) if recipe_dir is not None else None
    method = str(recipe.get("method", "unknown")).strip().lower()
    inputs: List[Path] = []
    if method == "passthrough":
        for sl in recipe.get("slices", []) or []:
            if isinstance(sl, Mapping) and isinstance(sl.get("source"), str):
                inputs.append(_resolve_path(sl["source"], base_dir_p, recipe_dir_p))
    else:
        for d in recipe.get("donors", []) or []:
            raw = d if isinstance(d, str) else (d.get("path") if isinstance(d, Mapping) else None)
            if isinstance(raw, str):
                inputs.append(_resolve_path(raw, base_dir_p, recipe_dir_p))
        if isinstance(recipe.get("base_model"), str):
            inputs.append(_resolve_path(recipe["base_model"], base_dir_p, recipe_dir_p))

    infos: List[CheckpointInfo] = []
    seen: set = set()
    for p in inputs:
        if p.exists() and str(p) not in seen:
            seen.add(str(p))
            infos.append(inspect_safetensors(p))
    largest_elems = 0
    largest_name = None
    input_bytes = 0
    sharded_inputs = 0
    for info in infos:
        input_bytes += info.file_size
        if info.is_sharded:
            sharded_inputs += 1
        for name, spec in info.tensors.items():
            if spec.numel > largest_elems:
                largest_elems = spec.numel
                largest_name = name
    copies = _DECODED_COPIES.get(method, 2)
    simultaneous = len(infos) + copies
    # Chunked design: large linear/slerp/ties tensors and the pre/post scans are processed in small
    # chunks, so peak memory is a roughly fixed working set plus about one largest-tensor's worth of
    # transient buffers; ties (density < 1) additionally holds one float64 magnitude array (8
    # bytes/element) for its trim threshold. Smaller tensors and other methods still decode whole
    # tensors into compact arrays.
    density = float((recipe.get("parameters", {}) or {}).get("density", 0.5) or 0.5)
    chunked = method in ("linear", "slerp", "ties") and largest_elems >= _CHUNK_MIN_ELEMS
    if chunked:
        peak = _CHUNKED_BASE_BYTES + largest_elems * 4 * 1.0
        if method == "ties" and density < 1.0:
            peak += largest_elems * 8
    else:
        per_elem = 4 * len(infos) + 4 * copies + 8
        peak = _SMALL_BASE_BYTES + largest_elems * per_elem
    peak *= _ESTIMATE_SAFETY
    ref = infos[0] if infos else None
    out_bytes = 0
    if ref is not None and method != "passthrough":
        out_dtype = recipe.get("output_dtype")
        widths = {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1}
        for spec in ref.tensors.values():
            dt = _out_dtype(spec.dtype, out_dtype) if isinstance(out_dtype, str) else spec.dtype
            out_bytes += spec.numel * widths.get(dt, 4)
    elif ref is not None:
        out_bytes = ref.total_payload_bytes
    return {
        "method": method,
        "input_count": len(infos),
        "sharded_inputs": sharded_inputs,
        "input_bytes": input_bytes,
        "largest_tensor": largest_name,
        "largest_tensor_elements": largest_elems,
        "estimated_peak_ram_bytes": int(peak),
        "estimated_peak_ram_mb": round(peak / (1024 * 1024), 3),
        "estimated_output_bytes": int(out_bytes),
        "streaming": True,
        "note": (
            "Streaming tensor-by-tensor splice: peak RAM scales with the largest single tensor, "
            "not the full model size. Estimate models the chunked streaming design: a fixed working set plus buffers proportional to the largest tensor."
        ),
    }


def _check_memory_budget(estimate: Mapping[str, Any], memory_budget_mb: Optional[float]) -> None:
    if memory_budget_mb is None:
        return
    if (
        not isinstance(memory_budget_mb, (int, float))
        or isinstance(memory_budget_mb, bool)
        or not math.isfinite(float(memory_budget_mb))
        or float(memory_budget_mb) <= 0
    ):
        raise SpliceLabInputError(f"memory_budget_mb must be a positive finite number, got {memory_budget_mb!r}")
    est = float(estimate.get("estimated_peak_ram_mb", 0.0))
    if est > float(memory_budget_mb):
        raise SpliceLabInputError(
            f"Estimated peak RAM {est:.1f} MiB exceeds memory budget {float(memory_budget_mb):.1f} MiB; "
            "refusing to write output."
        )


def execute_splice(
    recipe: Mapping[str, Any],
    *,
    output_path: Optional[Union[str, Path]] = None,
    base_dir: Optional[Union[str, Path]] = None,
    recipe_dir: Optional[Union[str, Path]] = None,
    scan_values: bool = True,
    raise_on_gate_fail: bool = False,
    dry_run: bool = False,
    memory_budget_mb: Optional[float] = None,
    seed: Optional[int] = None,
) -> SpliceResult:
    """Validate pre-flight, execute the splice tensor-by-tensor, write .safetensors, validate post-flight.

    `dry_run=True` runs pre-flight plus memory/disk estimation and writes nothing.
    `seed` overrides `parameters.seed` (DARE determinism) before hashing the recipe.
    """
    t0 = time.perf_counter()
    base_dir_p = Path(base_dir) if base_dir is not None else None
    recipe_dir_p = Path(recipe_dir) if recipe_dir is not None else None

    effective_recipe = dict(recipe)
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SpliceLabInputError(f"seed must be an integer, got {seed!r}")
        params_copy = dict(effective_recipe.get("parameters", {}) or {})
        params_copy["seed"] = int(seed)
        effective_recipe["parameters"] = params_copy
    recipe = effective_recipe
    if output_path is not None:
        effective_recipe["output"] = str(output_path)
    preflight = validate_recipe_preflight(
        effective_recipe, base_dir=base_dir_p, recipe_dir=recipe_dir_p, scan_values=scan_values
    )
    method = str(recipe.get("method", "unknown")).strip().lower()
    r_hash = canonical_recipe_hash(recipe)

    out_raw = output_path if output_path is not None else recipe.get("output")
    if not out_raw:
        raise SpliceLabInputError("No output path provided (set 'output' in recipe or pass --output).")
    out_p = _resolve_path(str(out_raw), base_dir_p, recipe_dir_p)

    warnings: List[str] = []
    estimate: Dict[str, Any] = {}
    if preflight.passed:
        estimate = estimate_splice_memory(recipe, base_dir=base_dir_p, recipe_dir=recipe_dir_p)
        _check_memory_budget(estimate, memory_budget_mb)

    if not preflight.passed or dry_run:
        empty_post = ValidationReport(stage="postflight", method=method, passed=bool(dry_run and preflight.passed))
        res = SpliceResult(
            output_path=str(out_p),
            method=method,
            recipe_sha256=r_hash,
            tensor_count=0,
            total_params=0,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            max_norm_drift=0.0,
            preflight=preflight,
            postflight=empty_post,
            dry_run=bool(dry_run),
            memory_estimate=estimate,
        memory_measured={},
            warnings=warnings,
        )
        if raise_on_gate_fail and not preflight.passed:
            raise SpliceLabGateError(f"Pre-flight compatibility critic failed with {preflight.error_count} error(s).")
        return res

    params = recipe.get("parameters", {}) or {}
    seed_val = int(params.get("seed", 42))
    output_dtype_override = recipe.get("output_dtype")

    metadata = {
        "splice_lab_version": __version__,
        "splice_method": method,
        "recipe_sha256": r_hash,
        "seed": str(seed_val),
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    writer: Optional[StreamingSafetensorsWriter] = None
    # Write to a private staging file; the real output is replaced only after post-flight passes,
    # so a failed splice never publishes bad weights or destroys a previous good output.
    stale_removed = cleanup_stale_staging(out_p)
    if stale_removed:
        warnings.append(f"Removed {len(stale_removed)} stale staging file(s) left by splices that were killed.")
    _marker = process_start_marker(os.getpid()) or "unknown"
    stage_p = out_p.with_name(f".{out_p.name}.staging.{os.getpid()}.{_marker}.{uuid.uuid4().hex[:8]}")
    meter = _MemoryMeter(int(estimate.get("estimated_peak_ram_bytes", 0) or 0))
    budget_bytes = float(memory_budget_mb) * 1024 * 1024 if memory_budget_mb is not None else None
    try:
        if method == "passthrough":
            plan, donor_paths = _plan_passthrough(recipe, base_dir_p, recipe_dir_p)
            metadata["donors"] = json.dumps([p.name for p in donor_paths])
            writer = _MeteredWriter(StreamingSafetensorsWriter(
                stage_p, {n: (v[0], v[1]) for n, v in plan.items()}, metadata=metadata
            ), meter, budget_bytes)
            info_cache: Dict[Path, CheckpointInfo] = {}
            for name in sorted(plan.keys()):
                dtype, _shape, src, src_name = plan[name]
                if src not in info_cache:
                    info_cache[src] = inspect_safetensors(src)
                sinfo = info_cache[src]
                src_dtype = sinfo.tensors[src_name].dtype
                if dtype == src_dtype:
                    writer.write_raw(name, read_tensor_raw_located(sinfo, src_name))
                else:
                    writer.write_tensor(name, read_tensor_values(sinfo.path, src_name, info=sinfo))
        else:
            donors_raw = recipe["donors"]
            donors_cfg: List[Dict[str, Any]] = [
                ({"path": d, "weight": 1.0} if isinstance(d, str) else dict(d)) for d in donors_raw
            ]
            donor_paths = [_resolve_path(d["path"], base_dir_p, recipe_dir_p) for d in donors_cfg]
            donor_infos = [inspect_safetensors(p) for p in donor_paths]
            metadata["donors"] = json.dumps([p.name for p in donor_paths])

            if method == "lora":
                weights = [float(d.get("weight", 1.0)) for d in donors_cfg]
                alphas, notes = _resolve_lora_alphas(donor_paths, donor_infos, donors_cfg)
                warnings.extend(notes)
                ranks = [_rank_from_adapter(p, info) for p, info in zip(donor_paths, donor_infos)]
                ref = donor_infos[0]
                specs = {
                    name: (_out_dtype(spec.dtype, output_dtype_override), spec.shape)
                    for name, spec in ref.tensors.items()
                }
                writer = _MeteredWriter(StreamingSafetensorsWriter(stage_p, specs, metadata=metadata), meter, budget_bytes)
                for name in sorted(ref.tensors.keys()):
                    spec = ref.tensors[name]
                    donor_vecs = [read_tensor_values(di.path, name, info=di) for di in donor_infos]
                    if spec.dtype not in FLOAT_DTYPES:
                        writer.write_tensor(name, donor_vecs[0])
                        continue
                    merged = _merge_lora_tensor(
                        name,
                        donor_vecs,
                        recipe=recipe,
                        weights=weights,
                        alphas=alphas,
                        ranks=ranks,
                        donor_infos=donor_infos,
                    )
                    writer.write_tensor(name, merged)
            else:
                base_info = (
                    inspect_safetensors(_resolve_path(recipe["base_model"], base_dir_p, recipe_dir_p))
                    if recipe.get("base_model")
                    else None
                )
                weights = [float(d.get("weight", 1.0)) for d in donors_cfg]
                ref = base_info or donor_infos[0]
                specs = {
                    name: (_out_dtype(spec.dtype, output_dtype_override), spec.shape)
                    for name, spec in ref.tensors.items()
                }
                writer = _MeteredWriter(StreamingSafetensorsWriter(stage_p, specs, metadata=metadata), meter, budget_bytes)
                for name in sorted(ref.tensors.keys()):
                    spec = ref.tensors[name]
                    if (
                        method in ("linear", "slerp", "ties")
                        and spec.dtype in FLOAT_DTYPES
                        and spec.numel >= _CHUNK_MIN_ELEMS
                        and (method != "slerp" or len(donor_infos) >= 2)
                        and _chunked_supported(([base_info] if (method == "ties" and base_info is not None) else []) + list(donor_infos), name,
                                               _out_dtype(spec.dtype, output_dtype_override))
                    ):
                        odt = _out_dtype(spec.dtype, output_dtype_override)
                        if method == "linear":
                            stream = _linear_stream(donor_infos, name, weights, bool(params.get("normalize", True)))
                        elif method == "slerp":
                            stream = _slerp_stream(donor_infos, name, float(params.get("t", 0.5)),
                                                   float(params.get("dot_threshold", 0.9995)))
                        else:
                            assert base_info is not None
                            stream = _ties_stream(base_info, donor_infos, name, weights, float(params.get("density", 0.5)))
                        writer.write_chunks(name, stream, odt)
                        continue
                    donor_vecs = [read_tensor_values(di.path, name, info=di) for di in donor_infos]

                    if spec.dtype not in FLOAT_DTYPES:
                        writer.write_tensor(name, donor_vecs[0])
                        continue

                    if method == "linear":
                        merged = merge_linear(donor_vecs, weights, normalize=bool(params.get("normalize", True)))
                    elif method == "slerp":
                        merged = merge_slerp(
                            donor_vecs[0],
                            donor_vecs[1],
                            t=float(params.get("t", 0.5)),
                            dot_threshold=float(params.get("dot_threshold", 0.9995)),
                        )
                    elif method == "task_arithmetic":
                        assert base_info is not None
                        base_vec = read_tensor_values(base_info.path, name, info=base_info)
                        merged = merge_task_arithmetic(base_vec, donor_vecs, weights)
                    elif method == "ties":
                        assert base_info is not None
                        base_vec = read_tensor_values(base_info.path, name, info=base_info)
                        merged = merge_ties(base_vec, donor_vecs, weights, density=float(params.get("density", 0.5)))
                    elif method in ("dare_linear", "dare_ties"):
                        assert base_info is not None
                        base_vec = read_tensor_values(base_info.path, name, info=base_info)
                        merged = merge_dare(
                            base_vec,
                            donor_vecs,
                            weights,
                            drop_rate=float(params.get("drop_rate", 0.2)),
                            use_ties=(method == "dare_ties"),
                            density=float(params.get("density", 0.5)),
                            seed=seed_val,
                            tensor_key=name,
                        )
                    else:
                        raise SpliceLabInputError(f"Unsupported method '{method}'")

                    writer.write_tensor(name, merged)
        out_info = writer.close()
        writer = None
    except BaseException:
        if writer is not None:
            writer.abort()
        raise

    max_norm_ratio = float(params.get("max_norm_ratio", 1.5))
    min_norm_ratio = float(params.get("min_norm_ratio", 0.5))
    try:
        postflight = validate_spliced_postflight(
            stage_p,
        donor_paths,
        method=method,
        max_norm_ratio=max_norm_ratio,
        min_norm_ratio=min_norm_ratio,
    )

        published = bool(postflight.passed)
        if published:
            os.replace(stage_p, out_p)
    finally:
        if stage_p.exists():
            try:
                stage_p.unlink()
            except OSError:
                pass
    hash_src = out_p if published else stage_p
    meter.sample()
    measured_mem = meter.report(estimate)
    meter.stop()

    max_drift = 0.0
    for st in postflight.norm_stats.values():
        envelope_drift = max(0.0, st.get("upper_ratio", 1.0) - 1.0, 1.0 - st.get("lower_ratio", 1.0))
        if envelope_drift > max_drift:
            max_drift = envelope_drift

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    result = SpliceResult(
        output_path=str(out_p),
        method=method,
        recipe_sha256=r_hash,
        tensor_count=len(out_info.tensors),
        total_params=out_info.total_params,
        elapsed_ms=elapsed_ms,
        max_norm_drift=max_drift,
        preflight=preflight,
        postflight=postflight,
        metadata=metadata,
        output_sha256=sha256_file(hash_src) if hash_src.exists() else None,
        output_weights_sha256=checkpoint_weights_sha256(hash_src) if hash_src.exists() else None,
        memory_estimate=estimate,
        memory_measured=measured_mem,
        warnings=warnings,
    )
    if raise_on_gate_fail and not result.passed:
        raise SpliceLabGateError(f"Post-flight critic failed with {postflight.error_count} error(s).")
    return result
