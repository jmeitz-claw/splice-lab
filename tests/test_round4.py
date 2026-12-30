"""Targeted behavior tests for surviving pinned mutants, shared by paid and Lite."""
import contextlib
import hashlib
import inspect
import io
import json
import shlex
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from splice_lab import SpliceLabInputError
from splice_lab import cli, critic, exporters, mcp_server, reports, safetensors_io as st, splicer, swarm


class TargetedBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(self.d), True)
        self.a = self.d / "a.safetensors"
        self.b = self.d / "b.safetensors"
        st.write_safetensors(self.a, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.0])})
        st.write_safetensors(self.b, {"w": ("F32", [4], [2.0, 4.0, 6.0, 8.0])})

    def recipe(self, method="linear", params=None, weights=(0.5, 0.5)):
        return {"method": method,
                "donors": [{"path": str(self.a), "weight": weights[0]}, {"path": str(self.b), "weight": weights[1]}],
                "parameters": dict(params or {}), "output": str(self.d / "out.safetensors")}

    def raw(self, name, dtype, shape, payload):
        p = self.d / name
        h = json.dumps({"w": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(payload)]}}).encode()
        p.write_bytes(struct.pack("<Q", len(h)) + h + payload)
        return p

    def test_scalar_and_vector_linear_merge(self):
        self.assertEqual(list(splicer.merge_linear([[3.5], [1.5]], [0.5, 0.5])), [2.5])
        self.assertEqual(list(splicer.merge_linear([[2.0, 4.0], [6.0, 8.0]], [1.0, 3.0])), [5.0, 7.0])

    def test_encoding_integer_types_and_u8_clamping(self):
        self.assertEqual(st.encode_tensor_values([-5, 0.4, 10.6, 300], "U8"), bytes([0, 0, 11, 255]))
        self.assertEqual(st.encode_tensor_values([-1, 70000], "I32"), struct.pack("<2i", -1, 70000))
        self.assertEqual(st.encode_tensor_values([-1, 2 ** 40], "I64"), struct.pack("<2q", -1, 2 ** 40))
        with self.assertRaises(SpliceLabInputError):
            st.encode_tensor_values([1], "UNKNOWN")

    def test_fractional_lora_alpha_and_rank_are_accepted(self):
        p = self.d / "lora.safetensors"
        for value in ("0.5", "1", "1.5", "8"):
            info = st.write_safetensors(p, {"x.lora_A.weight": ("F32", [1], [1.0])}, metadata={"lora_alpha": value, "r": value})
            self.assertEqual(splicer._alpha_from_adapter(p, info), float(value))
            self.assertEqual(splicer._rank_from_adapter(p, info), float(value))
        for bad in ("0", "-1", "nan", "inf"):
            info = st.write_safetensors(p, {"x.lora_A.weight": ("F32", [1], [1.0])}, metadata={"lora_alpha": bad, "r": bad})
            self.assertIsNone(splicer._alpha_from_adapter(p, info))
            self.assertIsNone(splicer._rank_from_adapter(p, info))

    def test_lora_config_rank_requires_numeric_positive_value(self):
        info = st.inspect_safetensors(self.a)
        cfg = self.d / "adapter_config.json"
        for value, expected in [(0.5, 0.5), (1, 1.0), (16, 16.0), (0, None), (-2, None), (True, None), ("8", None), ([], None)]:
            cfg.write_text(json.dumps({"r": value}))
            self.assertEqual(splicer._rank_from_adapter(self.a, info), expected, value)

    def lora(self, name, complete=True, rank=2):
        p = self.d / name
        tensors = {"blk.attn.lora_A.weight": ("F32", [rank, 2], [0.1] * (rank * 2)),
                   "step": ("I32", [2], [7, 9])}
        if complete:
            tensors["blk.attn.lora_B.weight"] = ("F32", [3, rank], [0.2] * (3 * rank))
        st.write_safetensors(p, tensors)
        return p

    def test_lora_merge_preserves_defaults_and_integer_metadata(self):
        infos = [st.inspect_safetensors(self.a), st.inspect_safetensors(self.b)]
        got = splicer._merge_lora_tensor("blk.attn.lora_A.weight", [[2.0, 4.0], [4.0, 8.0]],
                                         recipe={"method": "lora", "parameters": None},
                                         weights=[0.5, 0.5], alphas=[None, None], ranks=[None, None], donor_infos=infos)
        self.assertEqual(list(got), [3.0, 6.0])
        first = self.lora("l1.safetensors")
        second = self.d / "l2.safetensors"
        st.write_safetensors(second, {
            "blk.attn.lora_A.weight": ("F32", [2, 2], [0.3] * 4),
            "blk.attn.lora_B.weight": ("F32", [3, 2], [0.4] * 6),
            "step": ("I32", [2], [11, 13])})
        out = self.d / "lora_out.safetensors"
        res = splicer.execute_splice({"method": "lora", "donors": [str(first), str(second)], "output": str(out)})
        self.assertTrue(res.passed, res)
        _, got = st.read_all_tensors(out)
        self.assertEqual(list(got["step"]), [7, 9])

    def test_incomplete_lora_reports_missing_pair_without_crashing(self):
        good = self.lora("good.safetensors")
        bad = self.lora("bad.safetensors", complete=False)
        for donors in ([good, bad], [bad, good], [bad, self.lora("bad2.safetensors", complete=False)]):
            rep = critic.validate_recipe_preflight({"method": "lora", "donors": [str(p) for p in donors],
                                                    "output": str(self.d / "o.safetensors")})
            self.assertFalse(rep.passed)
            msgs = [f.message for f in rep.findings]
            self.assertTrue(any("Incomplete LoRA pair" in m for m in msgs), msgs)
            self.assertFalse(any("rank/shape mismatch" in m for m in msgs), msgs)
        other = self.lora("other.safetensors", rank=3)
        rep = critic.validate_recipe_preflight({"method": "lora", "donors": [str(good), str(other)],
                                                "output": str(self.d / "o.safetensors")})
        self.assertTrue(any("rank/shape mismatch" in f.message for f in rep.findings))

    def test_memory_estimate_accounts_for_each_method_and_dtype(self):
        mib = 1024 * 1024
        for method, copies in [("linear", 1), ("slerp", 1), ("task_arithmetic", 2), ("ties", 3),
                               ("dare_linear", 3), ("dare_ties", 4), ("lora", 3)]:
            est = splicer.estimate_splice_memory(self.recipe(method))
            self.assertEqual(est["estimated_peak_ram_bytes"], 2 * mib + 4 * (4 * 2 + 4 * copies + 8), method)
            self.assertEqual(est["estimated_output_bytes"], 16)
            self.assertEqual(est["estimated_peak_ram_mb"], round(est["estimated_peak_ram_bytes"] / mib, 3))
        p = self.d / "mixed.safetensors"
        st.write_safetensors(p, {
            "a": ("F32", [3], [1, 2, 3]), "b": ("I32", [5], [1, 2, 3, 4, 5]),
            "c": ("I64", [2], [1, 2]), "d": ("U8", [7], [1] * 7), "e": ("F16", [3], [1, 2, 3])})
        rec = {"method": "linear", "donors": [str(p)], "output": str(self.d / "o.safetensors")}
        self.assertEqual(splicer.estimate_splice_memory(rec)["estimated_output_bytes"], 12 + 20 + 16 + 7 + 6)
        rec["output_dtype"] = "BF16"
        self.assertEqual(splicer.estimate_splice_memory(rec)["estimated_output_bytes"], 6 + 20 + 16 + 7 + 6)

    def test_output_dtype_override_only_changes_float_tensors(self):
        for dtype in ("F32", "F16", "BF16"):
            self.assertEqual(splicer._out_dtype(dtype, "BF16"), "BF16")
            self.assertEqual(splicer._out_dtype(dtype, None), dtype)
        for dtype in ("I32", "I64", "U8"):
            self.assertEqual(splicer._out_dtype(dtype, "F16"), dtype)

    def test_exporter_preserves_parameters_and_defaults(self):
        rec = {"method": "ties", "donors": ["a.safetensors", "b.safetensors"], "parameters": {"density": 0.3}}
        self.assertEqual(exporters.export_mergekit_yaml(rec).count("density: 0.3"), 2)
        for params in ({}, None):
            rec["parameters"] = params
            self.assertEqual(exporters.export_mergekit_yaml(rec).count("density: 0.5"), 2)
        del rec["parameters"]
        self.assertEqual(exporters.export_mergekit_yaml(rec).count("density: 0.5"), 2)
        text = exporters.export_ollama_modelfile(rec, model_name="demo")
        digest = next(line.split(": ", 1)[1] for line in text.splitlines() if line.startswith("# recipe_sha256: "))
        system = next(line for line in text.splitlines() if line.startswith("SYSTEM "))
        self.assertIn("sha256:" + digest[:12] + ")", system)

    def test_external_evaluator_defaults_and_preserves_metrics(self):
        def evaluate(payload):
            code = "import sys; sys.stdout.write(" + repr(json.dumps(payload)) + ")"
            cmd = shlex.quote(sys.executable) + " -c " + shlex.quote(code)
            return swarm.SpliceEvaluatorAgent([str(self.a), str(self.b)], eval_cmd=cmd)._external_eval(str(self.a))
        data = evaluate({"quality": 0.8})
        self.assertEqual(data["quality"], 0.8)
        self.assertEqual(data["eval_diff_regressions"], 0)
        self.assertGreaterEqual(data["latency_ms"], 0)
        data = evaluate({"quality": 0.7, "latency_ms": 4.5, "eval_diff_regressions": 3})
        self.assertEqual(data["eval_diff_regressions"], 3)
        self.assertEqual(data["latency_ms"], 4.5)

    def test_optimization_trials_are_numbered_and_failures_cool_down(self):
        queue = [(self.recipe(params={"seed": i}), "proposal") for i in range(4)]
        failed = critic.ValidationReport(stage="postflight", method="linear", passed=False,
                                         findings=[critic.Finding("SL005", "error", "bad values")])
        post_fail = SimpleNamespace(postflight=failed, output_path=None, max_norm_drift=0.0, total_params=4, elapsed_ms=1.0)
        for mode, expected in [("pre", "blocked_preflight"), ("error", "eval_error"), ("post", "failed_postflight")]:
            with self.subTest(mode=mode):
                pre = critic.ValidationReport(stage="preflight", method="linear", passed=mode != "pre")

                def evaluate(recipe, out_file, mode=mode):
                    if mode == "error":
                        raise RuntimeError("evaluation failed")
                    return post_fail, {}

                with contextlib.ExitStack() as stack:
                    stack.enter_context(mock.patch.object(swarm.ProposerAgent, "generate_initial_queue", return_value=list(queue)))
                    stack.enter_context(mock.patch.object(swarm.TensorCriticAgent, "review", return_value=pre))
                    stack.enter_context(mock.patch.object(swarm.SpliceEvaluatorAgent, "evaluate", side_effect=evaluate))
                    rep = swarm.run_optimization_loop([self.a, self.b], out_dir=self.d / mode, max_trials=4, cooldown_threshold=2)
                self.assertEqual([t.trial_id for t in rep.trials], [1, 2])
                self.assertEqual([t.status for t in rep.trials], [expected, expected])

    def test_optimizer_default_seed_is_reproducible(self):
        self.assertEqual(inspect.signature(swarm.run_optimization_loop).parameters["seed"].default, 42)
        a = swarm.run_optimization_loop([self.a, self.b], out_dir=self.d / "o1", max_trials=2)
        b = swarm.run_optimization_loop([self.a, self.b], out_dir=self.d / "o2", max_trials=2, seed=42)
        self.assertEqual([t.recipe_sha256 for t in a.trials], [t.recipe_sha256 for t in b.trials])
        captured = []

        def fake(donors, **kw):
            captured.append(kw)
            return SimpleNamespace(to_dict=lambda: {"ok": True})

        with mock.patch.object(mcp_server, "run_optimization_loop", side_effect=fake):
            mcp_server.dispatch_tool("splice_optimize", {"donors": [str(self.a)], "out_dir": str(self.d / "mcp")})
            mcp_server.dispatch_tool("splice_optimize", {"donors": [str(self.a)], "out_dir": str(self.d / "mcp"), "seed": 7})
        self.assertEqual([c["seed"] for c in captured], [42, 7])

    def test_preflight_rejects_zero_weights_and_missing_donors(self):
        rep = critic.validate_recipe_preflight(self.recipe(weights=(0.0, 0.0)))
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.rule_id == "SL008" for f in rep.findings))
        empty = critic.validate_recipe_preflight({"method": "linear", "donors": [], "output": str(self.d / "o.safetensors")})
        self.assertFalse(empty.passed)
        self.assertEqual(empty.donor_count, 0)
        invalid = critic.validate_recipe_preflight({"method": "linear", "donors": [""], "output": str(self.d / "o.safetensors")})
        self.assertFalse(invalid.passed)
        good = critic.validate_recipe_preflight(self.recipe())
        self.assertTrue(good.passed)
        self.assertEqual(good.donor_count, 2)

    def test_preflight_density_and_empty_passthrough(self):
        for method in ("ties", "dare_ties"):
            rec = self.recipe(method, {"density": 0})
            rec["base_model"] = str(self.a)
            rep = critic.validate_recipe_preflight(rec)
            self.assertFalse(rep.passed)
            self.assertTrue(any("density" in f.message for f in rep.findings))
        rep = critic.validate_recipe_preflight(self.recipe("linear", {"density": 0}))
        self.assertFalse(any("density" in f.message for f in rep.findings))
        for slices in ([], None, "w", {}):
            rep = critic.validate_recipe_preflight({"method": "passthrough", "slices": slices})
            self.assertFalse(rep.passed)
            self.assertEqual([f.message for f in rep.findings], ["Passthrough recipe requires a non-empty 'slices' list."])

    def test_report_defaults_and_error_counts(self):
        rep = critic.ValidationReport(stage="preflight", method="linear", passed=False)
        self.assertEqual((rep.checked_tensors, rep.donor_count, rep.error_count, rep.warning_count), (0, 0, 0, 0))
        rep.findings.extend([critic.Finding("SL001", "error", "one"), critic.Finding("SL002", "error", "two"),
                             critic.Finding("SL003", "warning", "three")])
        self.assertEqual((rep.error_count, rep.warning_count), (2, 1))

    def test_pr_comment_counts_errors_and_warnings_separately(self):
        warning = critic.Finding("SL003", "warning", "watch")
        error = critic.Finding("SL001", "error", "stop")
        ok = critic.ValidationReport(stage="preflight", method="linear", passed=True, findings=[warning, warning])
        text = reports.build_pr_comment_markdown([ok])
        self.assertIn("**PASS**", text)
        self.assertIn('`0` error(s), `2` warning(s)', text)
        bad = critic.ValidationReport(stage="preflight", method="linear", passed=True, findings=[error, warning])
        text = reports.build_pr_comment_markdown([bad])
        self.assertIn("**FAIL**", text)
        self.assertIn('`1` error(s), `1` warning(s)', text)
        long = critic.Finding("R" * 30, "S" * 30, "message")
        text = reports.build_pr_comment_markdown([critic.ValidationReport(stage="preflight", method="linear", passed=True, findings=[long])])
        tick = chr(96)
        self.assertIn(tick + "R" * 13 + "..." + tick, text)
        self.assertIn("**" + "S" * 13 + "...**", text)

    def test_single_file_metadata_and_one_byte_dtypes(self):
        info = st.inspect_safetensors(self.a).to_dict()
        self.assertFalse(info["is_sharded"])
        self.assertEqual(info["shard_count"], 1)
        for dtype in ("BOOL", "U8", "I8"):
            info = st.inspect_safetensors(self.raw(dtype + ".safetensors", dtype, [3], bytes([0, 1, 1])))
            self.assertEqual(info.tensors["w"].nbytes, 3)
        for dtype in ([], {}, 3, None, "NOPE"):
            p = self.raw("bad.safetensors", dtype, [1], bytes([0]))
            with self.assertRaises(SpliceLabInputError):
                st.inspect_safetensors(p)

    def test_shard_names_stay_inside_checkpoint_directory(self):
        index = self.d / "model.safetensors.index.json"
        self.assertEqual(st._safe_shard_name("a.safetensors", self.d, index), self.a)
        self.assertEqual(st._safe_shard_name(".", self.d, index), self.d / ".")
        outside_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, str(outside_dir), True)
        shutil.copyfile(str(self.a), str(outside_dir / "x.safetensors"))
        (self.d / "link.safetensors").symlink_to(outside_dir / "x.safetensors")
        with self.assertRaises(SpliceLabInputError):
            st._safe_shard_name("link.safetensors", self.d, index)

    def test_relative_paths_prefer_explicit_base_directory(self):
        base = self.d / "base"
        recipe_dir = self.d / "recipes"
        base.mkdir()
        recipe_dir.mkdir()
        (base / "sub").mkdir()
        findings = []
        self.assertEqual(critic._resolve_and_check_path("a.safetensors", "donor", findings, base, recipe_dir),
                         (base / "a.safetensors").resolve())
        self.assertEqual(critic._resolve_and_check_path("a.safetensors", "donor", findings, None, recipe_dir),
                         (recipe_dir / "a.safetensors").resolve())
        self.assertEqual(critic._resolve_and_check_path("sub/../a.safetensors", "donor", findings, base, recipe_dir),
                         (base / "a.safetensors").resolve())
        self.assertEqual(findings, [])
        self.assertIsNone(critic._resolve_and_check_path("../a.safetensors", "donor", findings, None, recipe_dir))
        self.assertEqual([f.rule_id for f in findings], ["SL008"])

    def test_cli_json_output_is_formatted_and_parseable(self):
        rp = self.d / "recipe.json"
        rp.write_text(json.dumps(self.recipe()))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli.main(["splice", str(rp), "--json"])
        out = buf.getvalue()
        self.assertEqual(rc, 0, out)
        data = json.loads(out)
        self.assertTrue(data["passed"])
        self.assertEqual(out, json.dumps(data, indent=2) + "\n")

    def test_cli_optimize_exit_code_matches_success(self):
        parsed = cli.build_parser().parse_args(["optimize", "--donors", str(self.a), str(self.b), "--out-dir", str(self.d / "opt"),
                                                "--max-trials", "1", "--json"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli._cmd_optimize(parsed), 0)
        self.assertIsNotNone(json.loads(buf.getvalue()).get("best_trial"))
        parsed.out_dir = str(self.d / "optfail")
        blocked = critic.ValidationReport(stage="preflight", method="linear", passed=False)
        with mock.patch.object(swarm.TensorCriticAgent, "review", return_value=blocked), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli._cmd_optimize(parsed), 1)

    def test_dare_variants_use_their_respective_merge_modes(self):
        src = self.d / "dare.safetensors"
        st.write_safetensors(src, {"w": ("F32", [8], [3.0, -2.0, 5.0, 1.0, 0.5, 7.0, -1.0, 2.0])})
        for method in ("dare_linear", "dare_ties"):
            out = self.d / (method + ".safetensors")
            rec = {"method": method, "base_model": str(self.a), "donors": [{"path": str(src), "weight": 1.0}],
                   "parameters": {"drop_rate": 0.2, "density": 0.5, "max_norm_ratio": 100.0, "min_norm_ratio": 0.0},
                   "output": str(out)}
            st.write_safetensors(self.a, {"w": ("F32", [8], [1.0] * 8)})
            with mock.patch.object(splicer, "merge_dare", wraps=splicer.merge_dare) as md:
                res = splicer.execute_splice(rec)
            self.assertTrue(res.passed, res)
            self.assertEqual(md.call_count, 1)
            self.assertIs(md.call_args[1]["use_ties"], method == "dare_ties")

    def test_file_hash_matches_sha256(self):
        self.assertEqual(st.sha256_file(self.a), hashlib.sha256(self.a.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
