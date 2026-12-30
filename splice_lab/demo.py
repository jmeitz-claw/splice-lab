"""Self-contained offline demo for SpliceLab."""

from __future__ import annotations

import math
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .exporters import export_mergekit_yaml
from .safetensors_io import inspect_safetensors, write_safetensors
from .splicer import execute_splice


def _make_vec(rng: random.Random, n: int, scale: float = 0.2) -> List[float]:
    return [rng.uniform(-scale, scale) for _ in range(n)]


def create_demo_checkpoints(root: Union[str, Path], seed: int = 42) -> Dict[str, str]:
    """Create tiny real .safetensors base, 2 donors, and 2 LoRA adapters."""
    root_p = Path(root)
    root_p.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    shapes: Dict[str, Tuple[int, ...]] = {
        "model.embed_tokens.weight": (32, 16),
        "model.layers.0.self_attn.q_proj.weight": (16, 16),
        "model.layers.0.mlp.up_proj.weight": (24, 16),
        "model.layers.1.self_attn.q_proj.weight": (16, 16),
        "model.layers.1.mlp.up_proj.weight": (24, 16),
        "model.norm.weight": (16,),
        "lm_head.weight": (32, 16),
    }

    base_vals: Dict[str, List[float]] = {}
    base_tensors = {}
    for name, shape in shapes.items():
        n = math.prod(shape)
        vals = [1.0] * n if "norm" in name else _make_vec(rng, n, 0.25)
        base_vals[name] = vals
        base_tensors[name] = ("F32", shape, vals)

    base_path = root_p / "base.safetensors"
    write_safetensors(base_path, base_tensors, metadata={"role": "base"})

    donor_paths = []
    for idx, tag in enumerate(("coder", "reasoner")):
        d_tensors = {}
        drng = random.Random(seed + 100 + idx)
        for name, shape in shapes.items():
            b = base_vals[name]
            delta = _make_vec(drng, len(b), 0.05)
            d_tensors[name] = ("F32", shape, [x + d for x, d in zip(b, delta)])
        dp = root_p / f"donor_{tag}.safetensors"
        write_safetensors(dp, d_tensors, metadata={"role": f"donor_{tag}"})
        donor_paths.append(dp)

    return {
        "base": str(base_path),
        "donor_a": str(donor_paths[0]),
        "donor_b": str(donor_paths[1]),
    }


def run_demo(out_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run an end-to-end offline SpliceLab demonstration."""
    if out_dir is None:
        tmp = tempfile.mkdtemp(prefix="splice_lab_demo_")
        work = Path(tmp)
    else:
        work = Path(out_dir)
        work.mkdir(parents=True, exist_ok=True)

    ckpts = create_demo_checkpoints(work / "checkpoints")
    info = inspect_safetensors(ckpts["base"])

    slerp_recipe = {
        "method": "slerp",
        "donors": [{"path": ckpts["donor_a"]}, {"path": ckpts["donor_b"]}],
        "parameters": {"t": 0.5, "seed": 42},
        "output": str(work / "spliced_slerp.safetensors"),
    }
    slerp_res = execute_splice(slerp_recipe, base_dir=work)

    mk_yaml = export_mergekit_yaml(slerp_recipe)
    return {
        "workspace": str(work),
        "inspected_base": {
            "tensor_count": len(info.tensors),
            "total_params": info.total_params,
            "layer_count": len(info.layer_indices),
        },
        "slerp_splice": {
            "passed": slerp_res.passed,
            "output_path": slerp_res.output_path,
            "max_norm_drift": round(slerp_res.max_norm_drift, 6),
        },
        "mergekit_yaml_preview": mk_yaml.splitlines()[:8],
    }
