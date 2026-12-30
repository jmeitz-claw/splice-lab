"""Pure Python stdlib binary .safetensors reader, validator, and writer."""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from . import SpliceLabInputError

MAX_HEADER_SIZE = 100 * 1024 * 1024  # 100 MiB safety cap

# Supported dtypes and byte widths per official HuggingFace safetensors spec
DTYPE_SIZES: Dict[str, int] = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "I64": 8,
    "U8": 1,
}

# All spec-recognized dtypes (for header inspection even if unsupported for arithmetic)
ALL_SPEC_DTYPE_SIZES: Dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})


class TensorValues(array.array):
    """Compact decoded tensor: float64 for float dtypes (exact, since every stored float value is
    exactly representable as a float64), int64/uint8 for integer dtypes. About 8 bytes per element
    instead of ~40 for a list of boxed Python numbers. Compares equal to a plain list so existing
    callers and tests that compare against lists keep working."""

    def __eq__(self, other):  # type: ignore[override]
        if isinstance(other, (list, tuple)):
            return list(self) == list(other)
        return array.array.__eq__(self, other)

    def __ne__(self, other):  # type: ignore[override]
        eq = self.__eq__(other)
        return eq if eq is NotImplemented else not eq

    __hash__ = None  # type: ignore[assignment]

    def __getitem__(self, idx):  # type: ignore[override]
        got = array.array.__getitem__(self, idx)
        if isinstance(idx, slice):
            return TensorValues(self.typecode, got)
        return got


def _le_array(code: str, raw: bytes) -> "array.array":
    a = array.array(code)
    a.frombytes(raw)
    if sys.byteorder != "little":
        a.byteswap()
    return a

_LAYER_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^(model\.layers)\.(\d+)\."),
    re.compile(r"^(transformer\.h)\.(\d+)\."),
    re.compile(r"^(gpt_neox\.layers)\.(\d+)\."),
    re.compile(r"^(encoder\.layer)\.(\d+)\."),
    re.compile(r"^(decoder\.layers)\.(\d+)\."),
    re.compile(r"^(layers)\.(\d+)\."),
    re.compile(r"^(h)\.(\d+)\."),
)

_EMBEDDING_KEYWORDS = (
    "embed_tokens",
    "lm_head",
    "wte",
    "word_embeddings",
    "tok_embeddings",
    "shared.weight",
)


@dataclass(frozen=True)
class TensorSpec:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    data_offsets: Tuple[int, int]

    @property
    def numel(self) -> int:
        n = 1
        for dim in self.shape:
            n *= dim
        return n

    @property
    def nbytes(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "numel": self.numel,
            "nbytes": self.nbytes,
            "data_offsets": [self.data_offsets[0], self.data_offsets[1]],
        }


@dataclass
class CheckpointInfo:
    path: str
    file_size: int
    header_size: int
    metadata: Dict[str, str]
    tensors: Dict[str, TensorSpec]
    total_params: int
    total_payload_bytes: int
    dtype_counts: Dict[str, int]
    layer_prefix: Optional[str] = None
    layer_indices: List[int] = field(default_factory=list)
    embedding_keys: List[str] = field(default_factory=list)
    is_lora: bool = False
    lora_ranks: Dict[str, int] = field(default_factory=dict)
    is_sharded: bool = False
    shard_files: List[str] = field(default_factory=list)
    tensor_shards: Dict[str, str] = field(default_factory=dict)
    shard_header_sizes: Dict[str, int] = field(default_factory=dict)
    index_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "file_size": self.file_size,
            "header_size": self.header_size,
            "tensor_count": len(self.tensors),
            "total_params": self.total_params,
            "total_payload_bytes": self.total_payload_bytes,
            "dtype_counts": dict(self.dtype_counts),
            "layer_prefix": self.layer_prefix,
            "layer_count": len(self.layer_indices),
            "layer_indices": list(self.layer_indices),
            "embedding_keys": list(self.embedding_keys),
            "is_lora": self.is_lora,
            "lora_ranks": dict(self.lora_ranks),
            "is_sharded": self.is_sharded,
            "shard_count": len(self.shard_files) if self.is_sharded else 1,
            "shard_files": list(self.shard_files),
            "index_path": self.index_path,
            "metadata": dict(self.metadata),
            "tensors": [spec.to_dict() for spec in self.tensors.values()],
        }


def _prod(shape: Sequence[int]) -> int:
    total = 1
    for dim in shape:
        total *= dim
    return total


def detect_layer_info(tensor_names: Iterable[str]) -> Tuple[Optional[str], List[int]]:
    prefix_layers: Dict[str, set[int]] = {}
    for name in tensor_names:
        for pat in _LAYER_PATTERNS:
            m = pat.match(name)
            if m:
                prefix, idx_s = m.group(1), m.group(2)
                prefix_layers.setdefault(prefix, set()).add(int(idx_s))
                break
    if not prefix_layers:
        return None, []
    best_prefix = max(prefix_layers.keys(), key=lambda p: len(prefix_layers[p]))
    return best_prefix, sorted(prefix_layers[best_prefix])


def is_embedding_key(name: str) -> bool:
    lower = name.lower()
    return any(kw in lower for kw in _EMBEDDING_KEYWORDS)


def detect_lora_info(tensors: Mapping[str, TensorSpec]) -> Tuple[bool, Dict[str, int]]:
    ranks: Dict[str, int] = {}
    for name, spec in tensors.items():
        if ".lora_A." in name or name.endswith(".lora_A.weight") or name.endswith("lora_A"):
            if len(spec.shape) == 2:
                module = name.split(".lora_A")[0]
                ranks[module] = spec.shape[0]
        elif ".lora_B." in name or name.endswith(".lora_B.weight") or name.endswith("lora_B"):
            if len(spec.shape) == 2:
                module = name.split(".lora_B")[0]
                ranks.setdefault(module, spec.shape[1])
    return (len(ranks) > 0), ranks


def _reject_duplicate_keys(path_str: str, kind: str = "safetensors header"):
    """json object_pairs_hook that refuses duplicate keys.

    ``json.loads`` silently keeps the last duplicate, so a hostile header could declare a
    tensor twice (e.g. with two different shapes) and only the last entry would be checked.
    """
    def hook(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise SpliceLabInputError(f"Duplicate key '{k}' in {kind} of '{path_str}'")
            obj[k] = v
        return obj
    return hook


def _parse_header_from_fp(fp: BinaryIO, file_size: int, path_str: str) -> CheckpointInfo:
    if file_size < 8:
        raise SpliceLabInputError(
            f"Truncated safetensors file '{path_str}': size {file_size} < 8-byte header length"
        )
    fp.seek(0)
    raw_len = fp.read(8)
    if len(raw_len) != 8:
        raise SpliceLabInputError(f"Unable to read 8-byte header length from '{path_str}'")
    (header_len,) = struct.unpack("<Q", raw_len)
    if header_len == 0:
        raise SpliceLabInputError(f"Invalid safetensors header length 0 in '{path_str}'")
    if header_len > MAX_HEADER_SIZE:
        raise SpliceLabInputError(
            f"Oversized safetensors header ({header_len} bytes > {MAX_HEADER_SIZE}) in '{path_str}'"
        )
    if 8 + header_len > file_size:
        raise SpliceLabInputError(
            f"Truncated safetensors header in '{path_str}': header ends at {8 + header_len}, file size is {file_size}"
        )

    raw_header = fp.read(header_len)
    if len(raw_header) != header_len:
        raise SpliceLabInputError(f"Short read on safetensors header in '{path_str}'")

    try:
        header_text = raw_header.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SpliceLabInputError(f"Invalid UTF-8 in safetensors header of '{path_str}': {exc}") from exc

    try:
        header_obj = json.loads(header_text, object_pairs_hook=_reject_duplicate_keys(path_str))
    except json.JSONDecodeError as exc:
        raise SpliceLabInputError(f"Malformed JSON in safetensors header of '{path_str}': {exc}") from exc

    if not isinstance(header_obj, dict):
        raise SpliceLabInputError(f"Safetensors header in '{path_str}' must be a JSON object")

    payload_size = file_size - 8 - header_len
    metadata: Dict[str, str] = {}
    tensors: Dict[str, TensorSpec] = {}
    intervals: List[Tuple[int, int, str]] = []
    dtype_counts: Dict[str, int] = {}
    total_params = 0
    total_payload_bytes = 0

    for key, val in header_obj.items():
        if not isinstance(key, str):
            raise SpliceLabInputError(f"Non-string key in safetensors header of '{path_str}'")
        if key == "__metadata__":
            if not isinstance(val, dict):
                raise SpliceLabInputError(f"__metadata__ in '{path_str}' must be an object")
            for mk, mv in val.items():
                if not isinstance(mk, str) or not isinstance(mv, str):
                    raise SpliceLabInputError(
                        f"__metadata__ entries in '{path_str}' must map string -> string"
                    )
                metadata[mk] = mv
            continue

        if not isinstance(val, dict):
            raise SpliceLabInputError(f"Tensor entry '{key}' in '{path_str}' must be an object")

        dtype = val.get("dtype")
        shape = val.get("shape")
        offsets = val.get("data_offsets")

        if not isinstance(dtype, str) or dtype not in ALL_SPEC_DTYPE_SIZES:
            raise SpliceLabInputError(f"Unsupported or invalid dtype {dtype!r} for tensor '{key}' in '{path_str}'")

        if not isinstance(shape, list) or any(
            (not isinstance(d, int) or isinstance(d, bool) or d < 0) for d in shape
        ):
            raise SpliceLabInputError(f"Invalid shape {shape!r} for tensor '{key}' in '{path_str}'")

        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(o, int) or isinstance(o, bool) for o in offsets)
        ):
            raise SpliceLabInputError(
                f"Invalid data_offsets {offsets!r} for tensor '{key}' in '{path_str}'"
            )

        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > payload_size:
            raise SpliceLabInputError(
                f"Out-of-bounds data_offsets [{start}, {end}] for tensor '{key}' "
                f"(payload size {payload_size}) in '{path_str}'"
            )

        expected_bytes = _prod(shape) * ALL_SPEC_DTYPE_SIZES[dtype]
        actual_bytes = end - start
        if actual_bytes != expected_bytes:
            raise SpliceLabInputError(
                f"Misaligned byte length for tensor '{key}' in '{path_str}': "
                f"offsets span {actual_bytes} bytes, shape {shape} x {dtype} requires {expected_bytes} bytes"
            )

        spec = TensorSpec(name=key, dtype=dtype, shape=tuple(shape), data_offsets=(start, end))
        tensors[key] = spec
        intervals.append((start, end, key))
        dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
        total_params += spec.numel
        total_payload_bytes += actual_bytes

    # Check overlapping intervals
    intervals.sort(key=lambda item: (item[0], item[1]))
    prev_end = 0
    prev_key = ""
    for start, end, key in intervals:
        if start < prev_end:
            raise SpliceLabInputError(
                f"Overlapping data_offsets in '{path_str}': tensor '{key}' starts at {start} "
                f"before tensor '{prev_key}' ends at {prev_end}"
            )
        if start > prev_end:
            raise SpliceLabInputError(
                f"[SL009] Non-contiguous data_offsets in '{path_str}': {start - prev_end}-byte hole before tensor "
                f"'{key}' (starts at {start}, previous tensor '{prev_key}' ends at {prev_end}); the safetensors "
                f"spec requires tensors to be stored back to back"
            )
        prev_end = end
        prev_key = key
    if prev_end != payload_size:
        raise SpliceLabInputError(
            f"[SL009] Non-contiguous data_offsets in '{path_str}': {payload_size - prev_end} trailing byte(s) after "
            f"the last tensor (tensors end at {prev_end}, data section is {payload_size} bytes)"
        )

    layer_prefix, layer_indices = detect_layer_info(tensors.keys())
    embedding_keys = sorted(k for k in tensors.keys() if is_embedding_key(k))
    is_lora, lora_ranks = detect_lora_info(tensors)

    return CheckpointInfo(
        path=path_str,
        file_size=file_size,
        header_size=header_len,
        metadata=metadata,
        tensors=tensors,
        total_params=total_params,
        total_payload_bytes=total_payload_bytes,
        dtype_counts=dtype_counts,
        layer_prefix=layer_prefix,
        layer_indices=layer_indices,
        embedding_keys=embedding_keys,
        is_lora=is_lora,
        lora_ranks=lora_ranks,
    )


def _inspect_single_file(p: Path) -> CheckpointInfo:
    if not p.is_file():
        raise SpliceLabInputError(f"Not a regular file: '{p}'")
    file_size = p.stat().st_size
    with p.open("rb") as fp:
        return _parse_header_from_fp(fp, file_size, str(p))


def _safe_shard_name(shard_name: Any, root: Path, index_path: Path) -> Path:
    if not isinstance(shard_name, str) or not shard_name.strip():
        raise SpliceLabInputError(f"Invalid shard filename {shard_name!r} in index '{index_path}'")
    if chr(0) in shard_name:
        raise SpliceLabInputError(f"Shard filename contains null byte in index '{index_path}'")
    sp = Path(shard_name)
    if sp.is_absolute() or ".." in sp.parts:
        raise SpliceLabInputError(
            f"Shard path '{shard_name}' in index '{index_path}' is absolute or escapes the checkpoint directory"
        )
    resolved = (root / sp).resolve()
    root_r = root.resolve()
    if resolved != root_r and root_r not in resolved.parents:
        raise SpliceLabInputError(
            f"Shard path '{shard_name}' in index '{index_path}' resolves outside '{root_r}' (symlink escape)"
        )
    return root / sp


def _inspect_sharded(root: Path, index_path: Optional[Path], shard_paths: Optional[List[Path]] = None) -> CheckpointInfo:
    """Header-only inspection of a sharded HuggingFace checkpoint (never loads tensor payloads)."""
    weight_map: Optional[Dict[str, str]] = None
    if index_path is not None:
        try:
            idx_obj = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys(str(index_path), kind="sharded index"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SpliceLabInputError(f"Malformed sharded index '{index_path}': {exc}") from exc
        if not isinstance(idx_obj, dict) or not isinstance(idx_obj.get("weight_map"), dict):
            raise SpliceLabInputError(f"Sharded index '{index_path}' must contain a 'weight_map' object")
        weight_map = idx_obj["weight_map"]
        names = sorted(set(weight_map.values()), key=str)
        shard_paths = [_safe_shard_name(n, root, index_path) for n in names]
    assert shard_paths is not None
    if not shard_paths:
        raise SpliceLabInputError(f"No .safetensors shards found for '{root}'")

    tensors: Dict[str, TensorSpec] = {}
    tensor_shards: Dict[str, str] = {}
    shard_header_sizes: Dict[str, int] = {}
    metadata: Dict[str, str] = {}
    dtype_counts: Dict[str, int] = {}
    total_params = 0
    total_payload_bytes = 0
    total_file_size = 0
    total_header = 0
    shard_infos: Dict[str, CheckpointInfo] = {}
    for sp in shard_paths:
        if not sp.exists():
            raise SpliceLabInputError(f"Shard file '{sp}' listed for '{root}' is missing")
        info = _inspect_single_file(sp)
        shard_infos[sp.name] = info
        shard_header_sizes[str(sp)] = info.header_size
        total_file_size += info.file_size
        total_header += info.header_size
        for mk, mv in info.metadata.items():
            metadata.setdefault(mk, mv)
        for name, spec in info.tensors.items():
            if weight_map is not None:
                mapped = weight_map.get(name)
                if mapped is None:
                    raise SpliceLabInputError(
                        f"Tensor '{name}' in shard '{sp.name}' is not listed in index '{index_path}'"
                    )
                if Path(str(mapped)).name != sp.name and str(mapped) != sp.name:
                    raise SpliceLabInputError(
                        f"Index '{index_path}' maps tensor '{name}' to shard '{mapped}', but it was found in '{sp.name}'"
                    )
            if name in tensors:
                raise SpliceLabInputError(
                    f"Duplicate tensor '{name}' across shards '{tensor_shards[name]}' and '{sp}' in '{root}'"
                )
            tensors[name] = spec
            tensor_shards[name] = str(sp)
            dtype_counts[spec.dtype] = dtype_counts.get(spec.dtype, 0) + 1
            total_params += spec.numel
            total_payload_bytes += spec.nbytes

    if weight_map is not None:
        missing = sorted(k for k in weight_map if k not in tensors)
        if missing:
            raise SpliceLabInputError(
                f"Index '{index_path}' lists {len(missing)} tensor(s) missing from shards, e.g. {missing[:3]}"
            )

    layer_prefix, layer_indices = detect_layer_info(tensors.keys())
    embedding_keys = sorted(k for k in tensors.keys() if is_embedding_key(k))
    is_lora, lora_ranks = detect_lora_info(tensors)
    label = str(index_path) if (index_path is not None and index_path.parent == root and False) else str(root)
    return CheckpointInfo(
        path=label,
        file_size=total_file_size,
        header_size=total_header,
        metadata=metadata,
        tensors=tensors,
        total_params=total_params,
        total_payload_bytes=total_payload_bytes,
        dtype_counts=dtype_counts,
        layer_prefix=layer_prefix,
        layer_indices=layer_indices,
        embedding_keys=embedding_keys,
        is_lora=is_lora,
        lora_ranks=lora_ranks,
        is_sharded=True,
        shard_files=[str(sp) for sp in shard_paths],
        tensor_shards=tensor_shards,
        shard_header_sizes=shard_header_sizes,
        index_path=str(index_path) if index_path is not None else None,
    )


def resolve_checkpoint_kind(path: Union[str, Path]) -> str:
    """Return 'file', 'index', 'sharded_dir', or 'single_dir' for an existing checkpoint path."""
    p = Path(path)
    if p.is_dir():
        if (p / "model.safetensors.index.json").is_file():
            return "sharded_dir"
        return "single_dir"
    if p.name.endswith(".safetensors.index.json") or (p.suffix == ".json" and p.is_file()):
        return "index"
    return "file"


def inspect_safetensors(path: Union[str, Path]) -> CheckpointInfo:
    """Fast header-only inspection of a .safetensors file, sharded index, or checkpoint directory.

    Accepts:
    - a single ``*.safetensors`` file,
    - a ``*.safetensors.index.json`` shard index,
    - a HuggingFace checkpoint directory containing ``model.safetensors.index.json``,
      ``model.safetensors``, or ``model-00001-of-0000N.safetensors`` shards.
    """
    p = Path(path)
    if not p.exists():
        raise SpliceLabInputError(f"Safetensors file not found: '{p}'")
    if p.is_dir():
        index = p / "model.safetensors.index.json"
        if index.is_file():
            return _inspect_sharded(p, index)
        single = p / "model.safetensors"
        if single.is_file():
            return _inspect_single_file(single)
        shards = sorted(p.glob("*.safetensors"))
        if len(shards) == 1:
            return _inspect_single_file(shards[0])
        if len(shards) > 1:
            return _inspect_sharded(p, None, shards)
        raise SpliceLabInputError(
            f"Directory '{p}' contains no .safetensors checkpoint or model.safetensors.index.json"
        )
    if not p.is_file():
        raise SpliceLabInputError(f"Not a regular file: '{p}'")
    if p.name.endswith(".index.json"):
        return _inspect_sharded(p.parent, p)
    return _inspect_single_file(p)


def bf16_bytes_to_floats(raw: bytes) -> List[float]:
    """Exact BF16 (little-endian uint16) -> Python float (IEEE-754 F32) conversion."""
    if len(raw) % 2 != 0:
        raise SpliceLabInputError(f"BF16 byte buffer length {len(raw)} is not divisible by 2")
    n = len(raw) // 2
    if n == 0:
        return []
    h_arr = array.array("H")
    h_arr.frombytes(raw)
    if sys.byteorder != "little":
        h_arr.byteswap()
    i_arr = array.array("I", (v << 16 for v in h_arr))
    return TensorValues("f", _le_array("f", i_arr.tobytes()))


def floats_to_bf16_bytes(values: Sequence[float]) -> bytes:
    """Exact Python float (IEEE-754 F32) -> BF16 (round-to-nearest-even) conversion."""
    n = len(values)
    if n == 0:
        return b""
    f_arr = _to_f32_array(values)
    i_arr = array.array("I")
    i_arr.frombytes(f_arr.tobytes())
    if sys.byteorder != "little":
        i_arr.byteswap()
    out = array.array("H")
    for u in i_arr:
        if (u & 0x7FFFFFFF) > 0x7F800000:
            # Preserve quiet NaN
            out.append(((u >> 16) | 0x0040) & 0xFFFF)
        else:
            rounding_bias = 0x7FFF + ((u >> 16) & 1)
            out.append(((u + rounding_bias) >> 16) & 0xFFFF)
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


def decode_tensor_bytes(raw: bytes, dtype: str, numel: int) -> "TensorValues":
    if dtype not in DTYPE_SIZES:
        raise SpliceLabInputError(f"Dtype '{dtype}' is not supported for tensor decoding")
    expected = numel * DTYPE_SIZES[dtype]
    if len(raw) != expected:
        raise SpliceLabInputError(
            f"Byte length mismatch decoding {dtype}: got {len(raw)}, expected {expected}"
        )
    if numel == 0:
        return TensorValues("f")
    if dtype == "F32":
        # Keep float32 storage (4 bytes/element); every value widens exactly to a Python float on access.
        return TensorValues("f", _le_array("f", raw))
    if dtype == "F16":
        # struct has no array typecode for float16; unpack in chunks so the temporary tuple stays small.
        out = TensorValues("d")
        step = 65536
        for off in range(0, numel, step):
            cnt = min(step, numel - off)
            out.extend(struct.unpack_from(f"<{cnt}e", raw, off * 2))
        return TensorValues("f", out)
    if dtype == "BF16":
        return bf16_bytes_to_floats(raw)
    if dtype == "I32":
        return TensorValues("q", _le_array("i", raw))
    if dtype == "I64":
        return TensorValues("q", _le_array("q", raw))
    if dtype == "U8":
        return TensorValues("q", array.array("B", raw))
    raise SpliceLabInputError(f"Unsupported dtype '{dtype}'")


_F32_MAX = 3.4028234663852886e38


def _to_f32_array(values: Sequence[Union[float, int]]) -> "array.array":
    """float64/Python values -> little-endian float32 array, same rounding and errors as struct.pack('<f')."""
    try:
        a = array.array("f", values)
    except OverflowError:
        raise
    except (TypeError, ValueError):
        a = array.array("f", [float(v) for v in values])
    # array silently turns out-of-range values into infinities; struct.pack raises OverflowError.
    for v in values:
        fv = float(v)
        if (fv > _F32_MAX or fv < -_F32_MAX) and math.isfinite(fv):
            raise OverflowError("float too large to pack with f format")
    if sys.byteorder != "little":
        a.byteswap()
    return a


def encode_tensor_values(values: Sequence[Union[float, int]], dtype: str) -> bytes:
    if dtype not in DTYPE_SIZES:
        raise SpliceLabInputError(f"Dtype '{dtype}' is not supported for tensor encoding")
    n = len(values)
    if n == 0:
        return b""
    if dtype == "F32":
        return _to_f32_array(values).tobytes()
    if dtype == "F16":
        safe_vals: List[float] = []
        for v in values:
            fv = float(v)
            if math.isfinite(fv) and abs(fv) > 65504.0:
                safe_vals.append(math.copysign(math.inf, fv))
            else:
                safe_vals.append(fv)
        return struct.pack(f"<{n}e", *safe_vals)
    if dtype == "BF16":
        return floats_to_bf16_bytes(values)
    if dtype in ("I32", "I64"):
        code = "i" if dtype == "I32" else "q"
        a = array.array(code, [int(round(v)) for v in values])
        if sys.byteorder != "little":
            a.byteswap()
        return a.tobytes()
    if dtype == "U8":
        return bytes(max(0, min(255, int(round(v)))) for v in values)
    raise SpliceLabInputError(f"Unsupported dtype '{dtype}'")


def read_tensor_raw(fp: BinaryIO, info: CheckpointInfo, name: str) -> bytes:
    spec = info.tensors[name]
    start, end = spec.data_offsets
    fp.seek(8 + info.header_size + start)
    raw = fp.read(end - start)
    if len(raw) != (end - start):
        raise SpliceLabInputError(f"Short read for tensor '{name}' in '{info.path}'")
    return raw


def tensor_location(ci: CheckpointInfo, name: str) -> Tuple[str, int]:
    """Return (file_path, header_size) of the file physically holding tensor ``name``."""
    if ci.is_sharded:
        shard = ci.tensor_shards[name]
        return shard, ci.shard_header_sizes[shard]
    return ci.path, ci.header_size


def read_tensor_raw_located(ci: CheckpointInfo, name: str) -> bytes:
    spec = ci.tensors[name]
    file_path, header_size = tensor_location(ci, name)
    start, end = spec.data_offsets
    with open(file_path, "rb") as fp:
        fp.seek(8 + header_size + start)
        raw = fp.read(end - start)
    if len(raw) != (end - start):
        raise SpliceLabInputError(f"Short read for tensor '{name}' in '{file_path}'")
    return raw


def read_tensor_values(
    path: Union[str, Path],
    name: str,
    info: Optional[CheckpointInfo] = None,
) -> List[Union[float, int]]:
    ci = info or inspect_safetensors(path)
    if name not in ci.tensors:
        raise SpliceLabInputError(f"Tensor '{name}' not found in '{ci.path}'")
    spec = ci.tensors[name]
    raw = read_tensor_raw_located(ci, name)
    return decode_tensor_bytes(raw, spec.dtype, spec.numel)


def read_all_tensors(
    path: Union[str, Path],
) -> Tuple[CheckpointInfo, Dict[str, List[Union[float, int]]]]:
    ci = inspect_safetensors(path)
    data: Dict[str, List[Union[float, int]]] = {}
    for name, spec in ci.tensors.items():
        raw = read_tensor_raw_located(ci, name)
        data[name] = decode_tensor_bytes(raw, spec.dtype, spec.numel)
    return ci, data


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def checkpoint_weights_sha256(path: Union[str, Path], info: Optional[CheckpointInfo] = None) -> str:
    """Deterministic SHA-256 over tensor payloads in sorted-name order (ignores header/metadata).

    Works identically for single-file and sharded checkpoints, so receipts are stable
    even when provenance metadata (e.g. created_at) differs between runs.
    """
    ci = info or inspect_safetensors(path)
    h = hashlib.sha256()
    for name in sorted(ci.tensors):
        spec = ci.tensors[name]
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(spec.dtype.encode("ascii"))
        h.update(b"\0")
        h.update(json.dumps(list(spec.shape), separators=(",", ":")).encode("ascii"))
        h.update(b"\0")
        h.update(read_tensor_raw_located(ci, name))
    return h.hexdigest()


class StreamingSafetensorsWriter:
    """Write a .safetensors file one tensor at a time in sorted-name order.

    The header (including offsets) is planned up front from (dtype, shape) specs, so only
    one encoded tensor is held in memory at any moment. Output is byte-identical to
    ``write_safetensors`` given the same tensors and metadata.
    """

    def __init__(
        self,
        path: Union[str, Path],
        specs: Mapping[str, Tuple[str, Sequence[int]]],
        metadata: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        header: Dict[str, Any] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
        self.order: List[str] = sorted(specs.keys())
        self.specs: Dict[str, Tuple[str, List[int]]] = {}
        cursor = 0
        for name in self.order:
            dtype, shape = specs[name]
            if dtype not in DTYPE_SIZES:
                raise SpliceLabInputError(f"Unsupported output dtype '{dtype}' for tensor '{name}'")
            shape_list = [int(d) for d in shape]
            if any(d < 0 for d in shape_list):
                raise SpliceLabInputError(f"Negative dimension in shape {shape_list} for tensor '{name}'")
            nbytes = _prod(shape_list) * DTYPE_SIZES[dtype]
            header[name] = {"dtype": dtype, "shape": shape_list, "data_offsets": [cursor, cursor + nbytes]}
            self.specs[name] = (dtype, shape_list)
            cursor += nbytes
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(header_bytes) > MAX_HEADER_SIZE:
            raise SpliceLabInputError(f"Generated header exceeds max size ({len(header_bytes)} bytes)")
        self.tmp_path = self.path.with_suffix(self.path.suffix + f".tmp.{os.getpid()}")
        self._fp = self.tmp_path.open("wb")
        self._fp.write(struct.pack("<Q", len(header_bytes)))
        self._fp.write(header_bytes)
        self._next = 0
        self._closed = False

    def write_tensor(self, name: str, values: Sequence[Union[float, int]]) -> None:
        if self._next >= len(self.order) or self.order[self._next] != name:
            raise SpliceLabInputError(
                f"Streaming writer expected tensor '{self.order[self._next] if self._next < len(self.order) else None}', got '{name}'"
            )
        dtype, shape = self.specs[name]
        if len(values) != _prod(shape):
            raise SpliceLabInputError(
                f"Value count {len(values)} does not match shape {shape} ({_prod(shape)}) for '{name}'"
            )
        self._fp.write(encode_tensor_values(values, dtype))
        self._next += 1

    def write_raw(self, name: str, raw: bytes) -> None:
        """Copy already-encoded tensor bytes verbatim (bit-exact passthrough)."""
        if self._next >= len(self.order) or self.order[self._next] != name:
            raise SpliceLabInputError(
                f"Streaming writer expected tensor '{self.order[self._next] if self._next < len(self.order) else None}', got '{name}'"
            )
        dtype, shape = self.specs[name]
        if len(raw) != _prod(shape) * DTYPE_SIZES[dtype]:
            raise SpliceLabInputError(f"Raw byte length mismatch for tensor '{name}'")
        self._fp.write(raw)
        self._next += 1

    def begin_tensor(self, name: str) -> None:
        """Start writing one tensor in pieces (chunked streaming)."""
        if self._next >= len(self.order) or self.order[self._next] != name:
            raise SpliceLabInputError(
                f"Streaming writer expected tensor '{self.order[self._next] if self._next < len(self.order) else None}', got '{name}'"
            )
        dtype, shape = self.specs[name]
        self._chunk_expected = _prod(shape) * DTYPE_SIZES[dtype]
        self._chunk_written = 0
        self._in_chunks = True

    def write_chunk_bytes(self, raw: bytes) -> None:
        if not getattr(self, "_in_chunks", False):
            raise SpliceLabInputError("write_chunk_bytes called outside begin_tensor/end_tensor")
        if self._chunk_written + len(raw) > self._chunk_expected:
            raise SpliceLabInputError("Chunked write exceeds planned tensor size")
        self._fp.write(raw)
        self._chunk_written += len(raw)

    def end_tensor(self) -> None:
        if not getattr(self, "_in_chunks", False):
            raise SpliceLabInputError("end_tensor called without begin_tensor")
        self._in_chunks = False
        if self._chunk_written != self._chunk_expected:
            raise SpliceLabInputError(
                f"Chunked write size mismatch for tensor '{self.order[self._next]}': {self._chunk_written} != {self._chunk_expected}"
            )
        self._next += 1

    def close(self) -> CheckpointInfo:
        if self._closed:
            raise SpliceLabInputError("Streaming writer already closed")
        self._closed = True
        try:
            if self._next != len(self.order):
                raise SpliceLabInputError(
                    f"Streaming writer closed after {self._next}/{len(self.order)} tensors"
                )
            self._fp.close()
            os.replace(self.tmp_path, self.path)
        finally:
            if not self._fp.closed:
                self._fp.close()
            if self.tmp_path.exists():
                try:
                    self.tmp_path.unlink()
                except OSError:
                    pass
        return inspect_safetensors(self.path)

    def abort(self) -> None:
        self._closed = True
        try:
            self._fp.close()
        finally:
            if self.tmp_path.exists():
                try:
                    self.tmp_path.unlink()
                except OSError:
                    pass


def write_safetensors(
    path: Union[str, Path],
    tensors: Mapping[str, Tuple[str, Sequence[int], Sequence[Union[float, int]]]],
    metadata: Optional[Mapping[str, str]] = None,
) -> CheckpointInfo:
    """Write tensors as a spec-compliant binary .safetensors file.

    tensors maps tensor_name -> (dtype, shape, flat_values).
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    payload_chunks: List[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        dtype, shape, values = tensors[name]
        if dtype not in DTYPE_SIZES:
            raise SpliceLabInputError(f"Unsupported output dtype '{dtype}' for tensor '{name}'")
        shape_list = [int(d) for d in shape]
        if any(d < 0 for d in shape_list):
            raise SpliceLabInputError(f"Negative dimension in shape {shape_list} for tensor '{name}'")
        expected_numel = _prod(shape_list)
        if len(values) != expected_numel:
            raise SpliceLabInputError(
                f"Value count {len(values)} does not match shape {shape_list} ({expected_numel}) for '{name}'"
            )
        encoded = encode_tensor_values(values, dtype)
        start = cursor
        end = cursor + len(encoded)
        header[name] = {
            "dtype": dtype,
            "shape": shape_list,
            "data_offsets": [start, end],
        }
        payload_chunks.append(encoded)
        cursor = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_SIZE:
        raise SpliceLabInputError(f"Generated header exceeds max size ({len(header_bytes)} bytes)")

    tmp_path = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fp:
            fp.write(struct.pack("<Q", len(header_bytes)))
            fp.write(header_bytes)
            for chunk in payload_chunks:
                fp.write(chunk)
        os.replace(tmp_path, p)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return inspect_safetensors(p)


def tensor_l2_norm(values: Sequence[Union[float, int]]) -> float:
    return math.sqrt(sum(float(v) * float(v) for v in values))


def tensor_rms(values: Sequence[Union[float, int]]) -> float:
    if not values:
        return 0.0
    return math.sqrt(sum(float(v) * float(v) for v in values) / len(values))


def count_non_finite(values: Sequence[Union[float, int]]) -> Tuple[int, int]:
    """Return (nan_count, inf_count)."""
    nans = 0
    infs = 0
    for v in values:
        fv = float(v)
        if math.isnan(fv):
            nans += 1
        elif math.isinf(fv):
            infs += 1
    return nans, infs


def tensor_content_hashes(path: Union[str, Path], info: Optional[CheckpointInfo] = None) -> Dict[str, str]:
    """SHA-256 per tensor over (name, dtype, shape, raw bytes), for single-file and sharded checkpoints.

    Independent of header layout, metadata and shard boundaries, so two checkpoints with the
    same weights give the same per-tensor hashes and a splice can be reproduced tensor by tensor.
    """
    ci = info or inspect_safetensors(path)
    out: Dict[str, str] = {}
    for name in sorted(ci.tensors):
        spec = ci.tensors[name]
        h = hashlib.sha256()
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(spec.dtype.encode("ascii"))
        h.update(b"\0")
        h.update(json.dumps(list(spec.shape), separators=(",", ":")).encode("ascii"))
        h.update(b"\0")
        h.update(read_tensor_raw_located(ci, name))
        out[name] = h.hexdigest()
    return out


_SCAN_CHUNK_ELEMS = 1 << 15


def _iter_value_chunks(ci: "CheckpointInfo", name: str, chunk: int = _SCAN_CHUNK_ELEMS):
    """Yield decoded chunks of one tensor (compact arrays), reading straight from the file."""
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


def _iter_tensor_floats(ci: "CheckpointInfo", name: str):
    for ch in _iter_value_chunks(ci, name):
        for v in ch:
            yield v


def streamed_non_finite(ci: "CheckpointInfo", name: str) -> Tuple[int, int]:
    nans = infs = 0
    for ch in _iter_value_chunks(ci, name):
        a, b = count_non_finite(ch)
        nans += a
        infs += b
    return nans, infs


def streamed_l2_norm(ci: "CheckpointInfo", name: str) -> float:
    """tensor_l2_norm computed chunk by chunk; same element order, so the same builtin sum."""
    return math.sqrt(sum(float(v) * float(v) for v in _iter_tensor_floats(ci, name)))


def streamed_rms(ci: "CheckpointInfo", name: str) -> float:
    n = ci.tensors[name].numel
    if n == 0:
        return 0.0
    return math.sqrt(sum(float(v) * float(v) for v in _iter_tensor_floats(ci, name)) / n)
