"""Multi-Agent Autonomous Splice Optimization Loop (Proposer -> Critic -> Evaluator -> Pareto)."""

from __future__ import annotations

import json
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import SpliceLabInputError
from .critic import ValidationReport, validate_recipe_preflight
from .exporters import export_mergekit_yaml
from .safetensors_io import (
    FLOAT_DTYPES,
    inspect_safetensors,
    read_tensor_values,
    tensor_l2_norm,
)
from .splicer import SpliceResult, canonical_recipe_hash, execute_splice


@dataclass
class TrialRecord:
    trial_id: int
    recipe_sha256: str
    method: str
    recipe: Dict[str, Any]
    status: str  # "evaluated", "blocked_preflight", "failed_postflight", "eval_error"
    proposer_note: str
    critic_passed: bool
    critic_rules: List[str] = field(default_factory=list)
    output_path: Optional[str] = None
    quality: float = 0.0
    norm_drift: float = 999.0
    param_count: int = 0
    latency_ms: float = 0.0
    eval_diff_regressions: int = 0
    extra_metrics: Dict[str, Any] = field(default_factory=dict)
    pareto_optimal: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "recipe_sha256": self.recipe_sha256,
            "method": self.method,
            "status": self.status,
            "proposer_note": self.proposer_note,
            "critic_passed": self.critic_passed,
            "critic_rules": list(self.critic_rules),
            "output_path": self.output_path,
            "quality": round(self.quality, 6),
            "norm_drift": round(self.norm_drift, 6),
            "param_count": self.param_count,
            "latency_ms": round(self.latency_ms, 3),
            "eval_diff_regressions": self.eval_diff_regressions,
            "extra_metrics": dict(self.extra_metrics),
            "pareto_optimal": self.pareto_optimal,
            "recipe": self.recipe,
        }


@dataclass
class OptimizationReport:
    out_dir: str
    total_proposed: int
    deduped_skipped: int
    cooldown_skipped: int
    blocked_preflight: int
    failed_postflight: int
    evaluated_count: int
    pareto_frontier: List[TrialRecord]
    best_trial: Optional[TrialRecord]
    trials: List[TrialRecord]
    ledger_path: str
    harvest_report_path: str
    best_recipe_path: Optional[str]
    best_mergekit_path: Optional[str]
    elapsed_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "out_dir": self.out_dir,
            "total_proposed": self.total_proposed,
            "deduped_skipped": self.deduped_skipped,
            "cooldown_skipped": self.cooldown_skipped,
            "blocked_preflight": self.blocked_preflight,
            "failed_postflight": self.failed_postflight,
            "evaluated_count": self.evaluated_count,
            "pareto_count": len(self.pareto_frontier),
            "best_trial": self.best_trial.to_dict() if self.best_trial else None,
            "pareto_frontier": [t.to_dict() for t in self.pareto_frontier],
            "trials": [t.to_dict() for t in self.trials],
            "ledger_path": self.ledger_path,
            "harvest_report_path": self.harvest_report_path,
            "best_recipe_path": self.best_recipe_path,
            "best_mergekit_path": self.best_mergekit_path,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    na = tensor_l2_norm(a)
    nb = tensor_l2_norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 1.0 if (na < 1e-12 and nb < 1e-12) else 0.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    return max(-1.0, min(1.0, dot / (na * nb)))


class ProposerAgent:
    """Deterministic Proposer that sweeps methods/hyperparameters and refines around top trials."""

    def __init__(
        self,
        donor_paths: Sequence[str],
        *,
        base_model: Optional[str] = None,
        methods: Optional[Sequence[str]] = None,
        seed: int = 42,
        include_probe_invalids: bool = False,
    ) -> None:
        self.donor_paths = [str(p) for p in donor_paths]
        self.base_model = str(base_model) if base_model else None
        self.seed = seed
        self.include_probe_invalids = include_probe_invalids

        if methods:
            self.methods = [m.strip().lower() for m in methods]
        else:
            default_methods = ["slerp", "linear"]
            if self.base_model:
                default_methods.extend(["task_arithmetic", "ties", "dare_ties", "dare_linear"])
            self.methods = default_methods

    def generate_initial_queue(self) -> List[Tuple[Dict[str, Any], str]]:
        queue: List[Tuple[Dict[str, Any], str]] = []
        d0 = self.donor_paths[0]
        d1 = self.donor_paths[1] if len(self.donor_paths) > 1 else self.donor_paths[0]

        if self.include_probe_invalids:
            queue.append(
                (
                    {
                        "method": "slerp",
                        "donors": [{"path": d0}, {"path": d1}],
                        "parameters": {"t": 1.5, "seed": self.seed},
                    },
                    "boundary-probe: slerp t=1.5 (expected SL008 block)",
                )
            )
            queue.append(
                (
                    {
                        "method": "dare_ties",
                        "base_model": self.base_model or d0,
                        "donors": [{"path": d0, "weight": 0.5}, {"path": d1, "weight": 0.5}],
                        "parameters": {"drop_rate": 1.0, "density": 0.5, "seed": self.seed},
                    },
                    "boundary-probe: dare_ties drop_rate=1.0 (expected SL008 block)",
                )
            )

        for method in self.methods:
            if method == "slerp" and len(self.donor_paths) == 2:
                for t in (0.3, 0.5, 0.7):
                    queue.append(
                        (
                            {
                                "method": "slerp",
                                "donors": [{"path": d0}, {"path": d1}],
                                "parameters": {"t": t, "seed": self.seed},
                            },
                            f"sweep: slerp t={t}",
                        )
                    )
            elif method == "linear":
                for w0 in (0.35, 0.5, 0.65):
                    w1 = round(1.0 - w0, 4)
                    donors = [
                        {"path": p, "weight": (w0 if i == 0 else w1 / max(1, len(self.donor_paths) - 1))}
                        for i, p in enumerate(self.donor_paths)
                    ]
                    queue.append(
                        (
                            {
                                "method": "linear",
                                "donors": donors,
                                "parameters": {"normalize": True, "seed": self.seed},
                            },
                            f"sweep: linear w0={w0}",
                        )
                    )
            elif method == "task_arithmetic" and self.base_model:
                for scale in (0.4, 0.6):
                    donors = [{"path": p, "weight": scale} for p in self.donor_paths]
                    queue.append(
                        (
                            {
                                "method": "task_arithmetic",
                                "base_model": self.base_model,
                                "donors": donors,
                                "parameters": {"seed": self.seed},
                            },
                            f"sweep: task_arithmetic scale={scale}",
                        )
                    )
            elif method == "ties" and self.base_model:
                for density in (0.4, 0.6, 0.8):
                    donors = [{"path": p, "weight": 0.6} for p in self.donor_paths]
                    queue.append(
                        (
                            {
                                "method": "ties",
                                "base_model": self.base_model,
                                "donors": donors,
                                "parameters": {"density": density, "seed": self.seed},
                            },
                            f"sweep: ties density={density}",
                        )
                    )
            elif method == "dare_ties" and self.base_model:
                for drop_rate, density in ((0.15, 0.6), (0.3, 0.5)):
                    donors = [{"path": p, "weight": 0.6} for p in self.donor_paths]
                    queue.append(
                        (
                            {
                                "method": "dare_ties",
                                "base_model": self.base_model,
                                "donors": donors,
                                "parameters": {"drop_rate": drop_rate, "density": density, "seed": self.seed},
                            },
                            f"sweep: dare_ties drop={drop_rate} density={density}",
                        )
                    )
            elif method == "dare_linear" and self.base_model:
                for drop_rate in (0.15, 0.3):
                    donors = [{"path": p, "weight": 0.5} for p in self.donor_paths]
                    queue.append(
                        (
                            {
                                "method": "dare_linear",
                                "base_model": self.base_model,
                                "donors": donors,
                                "parameters": {"drop_rate": drop_rate, "seed": self.seed},
                            },
                            f"sweep: dare_linear drop={drop_rate}",
                        )
                    )
            elif method == "lora":
                for sub in ("linear", "ties"):
                    donors = [{"path": p, "weight": 0.5} for p in self.donor_paths]
                    queue.append(
                        (
                            {
                                "method": "lora",
                                "donors": donors,
                                "parameters": {"lora_method": sub, "density": 0.6, "seed": self.seed},
                            },
                            f"sweep: lora sub={sub}",
                        )
                    )
        return queue

    def propose_refinements(self, best: TrialRecord) -> List[Tuple[Dict[str, Any], str]]:
        """Local neighborhood refinement around the current best trial."""
        out: List[Tuple[Dict[str, Any], str]] = []
        m = best.method
        params = dict(best.recipe.get("parameters", {}) or {})
        if m == "slerp":
            t0 = float(params.get("t", 0.5))
            for delta in (-0.1, 0.1):
                nt = round(max(0.05, min(0.95, t0 + delta)), 4)
                rec = json.loads(json.dumps(best.recipe))
                rec["parameters"]["t"] = nt
                out.append((rec, f"refine: slerp t={nt} around trial #{best.trial_id}"))
        elif m == "ties":
            d0 = float(params.get("density", 0.5))
            for delta in (-0.1, 0.1):
                nd = round(max(0.1, min(1.0, d0 + delta)), 4)
                rec = json.loads(json.dumps(best.recipe))
                rec["parameters"]["density"] = nd
                out.append((rec, f"refine: ties density={nd} around trial #{best.trial_id}"))
        elif m in ("dare_ties", "dare_linear"):
            p0 = float(params.get("drop_rate", 0.2))
            for delta in (-0.05, 0.05):
                np_ = round(max(0.05, min(0.8, p0 + delta)), 4)
                rec = json.loads(json.dumps(best.recipe))
                rec["parameters"]["drop_rate"] = np_
                out.append((rec, f"refine: {m} drop_rate={np_} around trial #{best.trial_id}"))
        return out


class TensorCriticAgent:
    """Pre-flight critic that blocks invalid recipes before burning merge/eval compute."""

    def __init__(self, base_dir: Optional[Path] = None, scan_values: bool = True) -> None:
        self.base_dir = base_dir
        self.scan_values = scan_values

    def review(self, recipe: Mapping[str, Any]) -> ValidationReport:
        return validate_recipe_preflight(recipe, base_dir=self.base_dir, scan_values=self.scan_values)


class SpliceEvaluatorAgent:
    """Executes approved splices and scores them via built-in probe or external CLI eval hook."""

    def __init__(
        self,
        donor_paths: Sequence[str],
        *,
        base_model: Optional[str] = None,
        eval_cmd: Optional[str] = None,
        base_dir: Optional[Path] = None,
    ) -> None:
        self.donor_paths = [Path(p) for p in donor_paths]
        self.base_model = Path(base_model) if base_model else None
        self.eval_cmd = eval_cmd
        self.base_dir = base_dir
        self._donor_infos = [inspect_safetensors(p) for p in self.donor_paths]
        self._base_info = inspect_safetensors(self.base_model) if self.base_model else None

    def _builtin_probe_eval(self, splice_res: SpliceResult) -> Dict[str, Any]:
        """Deterministic multi-objective weight-space probe evaluator (no GPU/PyTorch needed)."""
        out_info = inspect_safetensors(splice_res.output_path)
        cos_scores: List[float] = []
        delta_alignments: List[float] = []
        var_preservation: List[float] = []

        for name, spec in out_info.tensors.items():
            if spec.dtype not in FLOAT_DTYPES:
                continue
            out_vals = read_tensor_values(out_info.path, name, info=out_info)
            out_norm = tensor_l2_norm(out_vals)

            donor_cos: List[float] = []
            donor_norms: List[float] = []
            for di in self._donor_infos:
                if name in di.tensors and di.tensors[name].shape == spec.shape:
                    dvals = read_tensor_values(di.path, name, info=di)
                    donor_cos.append(_cosine_sim(out_vals, dvals))
                    donor_norms.append(tensor_l2_norm(dvals))

            if donor_cos:
                min_c = min(donor_cos)
                mean_c = sum(donor_cos) / len(donor_cos)
                cos_scores.append(0.5 * mean_c + 0.5 * min_c)

            if donor_norms:
                avg_dn = sum(donor_norms) / len(donor_norms)
                if avg_dn > 1e-12:
                    var_preservation.append(max(0.0, 1.0 - abs(out_norm - avg_dn) / avg_dn))

            if self._base_info and name in self._base_info.tensors and self._base_info.tensors[name].shape == spec.shape:
                bvals = read_tensor_values(self._base_info.path, name, info=self._base_info)
                out_delta = [float(o) - float(b) for o, b in zip(out_vals, bvals)]
                if tensor_l2_norm(out_delta) > 1e-12:
                    d_align: List[float] = []
                    for di in self._donor_infos:
                        if name in di.tensors and di.tensors[name].shape == spec.shape:
                            dvals = read_tensor_values(di.path, name, info=di)
                            ddelta = [float(d) - float(b) for d, b in zip(dvals, bvals)]
                            if tensor_l2_norm(ddelta) > 1e-12:
                                d_align.append(_cosine_sim(out_delta, ddelta))
                    if d_align:
                        delta_alignments.append(sum(d_align) / len(d_align))

        avg_cos = (sum(cos_scores) / len(cos_scores)) if cos_scores else 0.0
        avg_var = (sum(var_preservation) / len(var_preservation)) if var_preservation else 0.0
        avg_delta = (sum(delta_alignments) / len(delta_alignments)) if delta_alignments else avg_cos

        quality = max(0.0, min(1.0, 0.45 * avg_cos + 0.35 * max(0.0, avg_delta) + 0.20 * avg_var))
        return {
            "quality": round(quality, 6),
            "norm_drift": round(splice_res.max_norm_drift, 6),
            "latency_ms": round(splice_res.elapsed_ms, 3),
            "eval_diff_regressions": 0,
            "cosine_balance": round(avg_cos, 6),
            "task_delta_alignment": round(avg_delta, 6),
            "variance_preservation": round(avg_var, 6),
        }

    def _external_eval(self, output_path: str) -> Dict[str, Any]:
        assert self.eval_cmd is not None
        cmd_str = self.eval_cmd.replace("{model_path}", output_path)
        argv = shlex.split(cmd_str)
        t0 = time.perf_counter()
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=120, check=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Eval command exited {proc.returncode}: {proc.stderr.strip()}")
        try:
            data = json.loads(proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Eval command did not emit valid JSON: {exc}") from exc
        if not isinstance(data, dict) or "quality" not in data:
            raise RuntimeError("Eval JSON output must be an object containing numeric 'quality'.")
        data.setdefault("latency_ms", round(elapsed, 3))
        data.setdefault("eval_diff_regressions", 0)
        return data

    def evaluate(self, recipe: Mapping[str, Any], output_path: Path) -> Tuple[SpliceResult, Dict[str, Any]]:
        splice_res = execute_splice(
            recipe,
            output_path=output_path,
            base_dir=self.base_dir,
            scan_values=True,
            raise_on_gate_fail=False,
        )
        if not splice_res.passed:
            return splice_res, {}
        metrics = self._external_eval(splice_res.output_path) if self.eval_cmd else self._builtin_probe_eval(splice_res)
        metrics.setdefault("norm_drift", round(splice_res.max_norm_drift, 6))
        return splice_res, metrics


class ParetoPrioritizerAgent:
    """Computes exact non-dominated Pareto frontier (maximize quality, minimize norm_drift & param_count)."""

    @staticmethod
    def _dominates(a: TrialRecord, b: TrialRecord) -> bool:
        better_or_eq = (
            a.quality >= b.quality
            and a.norm_drift <= b.norm_drift
            and a.param_count <= b.param_count
            and a.eval_diff_regressions <= b.eval_diff_regressions
        )
        strictly_better = (
            a.quality > b.quality
            or a.norm_drift < b.norm_drift
            or a.param_count < b.param_count
            or a.eval_diff_regressions < b.eval_diff_regressions
        )
        return better_or_eq and strictly_better

    def compute_frontier(self, trials: Sequence[TrialRecord]) -> Tuple[List[TrialRecord], Optional[TrialRecord]]:
        eligible = [t for t in trials if t.status == "evaluated" and t.eval_diff_regressions == 0]
        if not eligible:
            eligible = [t for t in trials if t.status == "evaluated"]
        frontier: List[TrialRecord] = []
        for cand in eligible:
            dominated = any(self._dominates(other, cand) for other in eligible if other.trial_id != cand.trial_id)
            cand.pareto_optimal = not dominated
            if cand.pareto_optimal:
                frontier.append(cand)
        frontier.sort(key=lambda t: (-t.quality, t.norm_drift, t.param_count, t.trial_id))
        best = frontier[0] if frontier else None
        return frontier, best


def _render_harvest_markdown(report: OptimizationReport) -> str:
    lines = [
        "# SpliceLab Multi-Agent Optimization Harvest Report",
        "",
        f"- **Workspace:** `{report.out_dir}`",
        f"- **Trials proposed:** {report.total_proposed} (evaluated: {report.evaluated_count}, blocked pre-flight: {report.blocked_preflight}, failed post-flight: {report.failed_postflight}, deduped: {report.deduped_skipped}, cooldown-skipped: {report.cooldown_skipped})",
        f"- **Pareto frontier size:** {len(report.pareto_frontier)}",
        f"- **Elapsed:** {report.elapsed_ms:.1f} ms",
        "",
    ]
    if report.best_trial:
        bt = report.best_trial
        lines.extend(
            [
                "## Winning Pareto Recipe",
                "",
                f"- **Trial #{bt.trial_id}** (`{bt.method}`, sha256 `{bt.recipe_sha256[:12]}`)",
                f"- **Quality:** `{bt.quality:.4f}` | **Max Norm Drift:** `{bt.norm_drift:.4f}` | **Params:** `{bt.param_count}` | **Latency:** `{bt.latency_ms:.1f} ms`",
                f"- **Output:** `{bt.output_path}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Trial Ledger",
            "",
            "| # | Method | Status | Quality | Norm Drift | Params | Pareto | Note |",
            "|---:|---|---|---:|---:|---:|:---:|---|",
        ]
    )
    for t in report.trials:
        star = "YES" if t.pareto_optimal else ""
        q = f"{t.quality:.4f}" if t.status == "evaluated" else "-"
        nd = f"{t.norm_drift:.4f}" if t.status == "evaluated" else "-"
        note = t.proposer_note.replace("|", "\\|")
        lines.append(f"| {t.trial_id} | `{t.method}` | `{t.status}` | {q} | {nd} | {t.param_count} | {star} | {note} |")

    lines.append("")
    return "\n".join(lines)


def run_optimization_loop(
    donor_paths: Sequence[Union[str, Path]],
    *,
    out_dir: Union[str, Path],
    base_model: Optional[Union[str, Path]] = None,
    methods: Optional[Sequence[str]] = None,
    max_trials: int = 8,
    eval_cmd: Optional[str] = None,
    seed: int = 42,
    base_dir: Optional[Union[str, Path]] = None,
    include_probe_invalids: bool = False,
    cooldown_threshold: int = 2,
) -> OptimizationReport:
    """Run the 4-agent autonomous splice optimization loop with anti-thrash controls."""
    if max_trials < 1:
        raise SpliceLabInputError("max_trials must be >= 1.")
    if not donor_paths:
        raise SpliceLabInputError("At least one donor checkpoint is required.")

    t0 = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    artifacts_dir = out_p / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    base_dir_p = Path(base_dir) if base_dir is not None else None
    proposer = ProposerAgent(
        [str(p) for p in donor_paths],
        base_model=str(base_model) if base_model else None,
        methods=methods,
        seed=seed,
        include_probe_invalids=include_probe_invalids,
    )
    critic = TensorCriticAgent(base_dir=base_dir_p, scan_values=True)
    evaluator = SpliceEvaluatorAgent(
        [str(p) for p in donor_paths],
        base_model=str(base_model) if base_model else None,
        eval_cmd=eval_cmd,
        base_dir=base_dir_p,
    )
    prioritizer = ParetoPrioritizerAgent()

    queue = proposer.generate_initial_queue()
    seen_hashes: set[str] = set()
    method_consecutive_fails: Dict[str, int] = {}

    trials: List[TrialRecord] = []
    deduped = 0
    cooldown_skipped = 0
    blocked_preflight = 0
    failed_postflight = 0
    evaluated_count = 0
    total_proposed = 0
    refined_once = False

    idx = 0
    while idx < len(queue) and len(trials) < max_trials:
        recipe, note = queue[idx]
        idx += 1
        total_proposed += 1
        method = str(recipe.get("method", "unknown")).lower()

        r_hash = canonical_recipe_hash(recipe)
        if r_hash in seen_hashes:
            deduped += 1
            continue
        seen_hashes.add(r_hash)

        if method_consecutive_fails.get(method, 0) >= cooldown_threshold:
            cooldown_skipped += 1
            continue

        trial_id = len(trials) + 1
        pre_report = critic.review(recipe)
        if not pre_report.passed:
            blocked_preflight += 1
            method_consecutive_fails[method] = method_consecutive_fails.get(method, 0) + 1
            trials.append(
                TrialRecord(
                    trial_id=trial_id,
                    recipe_sha256=r_hash,
                    method=method,
                    recipe=recipe,
                    status="blocked_preflight",
                    proposer_note=note,
                    critic_passed=False,
                    critic_rules=sorted({f.rule_id for f in pre_report.findings}),
                )
            )
            continue

        out_file = artifacts_dir / f"trial_{trial_id:03d}_{method}_{r_hash[:8]}.safetensors"
        try:
            splice_res, metrics = evaluator.evaluate(recipe, out_file)
        except Exception as exc:
            method_consecutive_fails[method] = method_consecutive_fails.get(method, 0) + 1
            trials.append(
                TrialRecord(
                    trial_id=trial_id,
                    recipe_sha256=r_hash,
                    method=method,
                    recipe=recipe,
                    status="eval_error",
                    proposer_note=f"{note} (error: {exc})",
                    critic_passed=True,
                )
            )
            continue

        if not splice_res.postflight.passed:
            failed_postflight += 1
            method_consecutive_fails[method] = method_consecutive_fails.get(method, 0) + 1
            trials.append(
                TrialRecord(
                    trial_id=trial_id,
                    recipe_sha256=r_hash,
                    method=method,
                    recipe=recipe,
                    status="failed_postflight",
                    proposer_note=note,
                    critic_passed=False,
                    critic_rules=sorted({f.rule_id for f in splice_res.postflight.findings}),
                    output_path=splice_res.output_path,
                    norm_drift=splice_res.max_norm_drift,
                    param_count=splice_res.total_params,
                    latency_ms=splice_res.elapsed_ms,
                )
            )
            continue

        method_consecutive_fails[method] = 0
        evaluated_count += 1
        rec = TrialRecord(
            trial_id=trial_id,
            recipe_sha256=r_hash,
            method=method,
            recipe=recipe,
            status="evaluated",
            proposer_note=note,
            critic_passed=True,
            output_path=splice_res.output_path,
            quality=float(metrics.get("quality", 0.0)),
            norm_drift=float(metrics.get("norm_drift", splice_res.max_norm_drift)),
            param_count=splice_res.total_params,
            latency_ms=float(metrics.get("latency_ms", splice_res.elapsed_ms)),
            eval_diff_regressions=int(metrics.get("eval_diff_regressions", 0)),
            extra_metrics={
                k: v for k, v in metrics.items() if k not in ("quality", "norm_drift", "latency_ms", "eval_diff_regressions")
            },
        )
        trials.append(rec)

        if not refined_once and idx >= len(queue) and len(trials) < max_trials:
            _, cur_best = prioritizer.compute_frontier(trials)
            if cur_best is not None:
                queue.extend(proposer.propose_refinements(cur_best))
                refined_once = True

    frontier, best = prioritizer.compute_frontier(trials)

    ledger_path = out_p / "ledger.json"
    harvest_path = out_p / "HARVEST_REPORT.md"
    best_recipe_path: Optional[Path] = None
    best_mergekit_path: Optional[Path] = None

    if best is not None:
        best_recipe_path = out_p / "best_recipe.json"
        best_recipe_path.write_text(json.dumps(best.recipe, indent=2) + "\n", encoding="utf-8")
        best_mergekit_path = out_p / "best_mergekit.yml"
        best_mergekit_path.write_text(export_mergekit_yaml(best.recipe), encoding="utf-8")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    report = OptimizationReport(
        out_dir=str(out_p),
        total_proposed=total_proposed,
        deduped_skipped=deduped,
        cooldown_skipped=cooldown_skipped,
        blocked_preflight=blocked_preflight,
        failed_postflight=failed_postflight,
        evaluated_count=evaluated_count,
        pareto_frontier=frontier,
        best_trial=best,
        trials=trials,
        ledger_path=str(ledger_path),
        harvest_report_path=str(harvest_path),
        best_recipe_path=str(best_recipe_path) if best_recipe_path else None,
        best_mergekit_path=str(best_mergekit_path) if best_mergekit_path else None,
        elapsed_ms=elapsed_ms,
    )

    ledger_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    harvest_path.write_text(_render_harvest_markdown(report), encoding="utf-8")
    return report
