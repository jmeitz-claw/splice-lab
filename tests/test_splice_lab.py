"""Comprehensive unit and adversarial hardening tests for SpliceLab v1.0.0."""

from __future__ import annotations

import io
import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError, __version__
from splice_lab.cli import main as cli_main
from splice_lab.critic import (
    RULE_CATALOG,
    Finding,
    ValidationReport,
    validate_recipe_preflight,
)
from splice_lab.demo import create_demo_checkpoints
from splice_lab.exporters import export_mergekit_yaml, export_ollama_modelfile
from splice_lab.mcp_server import (
    handle_jsonrpc_message,
    read_framed_message,
    run_stdio_server,
)
from splice_lab.reports import PR_COMMENT_MARKER, build_pr_comment_markdown, build_sarif
from splice_lab.safetensors_io import (
    MAX_HEADER_SIZE,
    bf16_bytes_to_floats,
    floats_to_bf16_bytes,
    inspect_safetensors,
    read_all_tensors,
    write_safetensors,
)
from splice_lab.splicer import (
    execute_splice,
    merge_dare,
    merge_slerp,
)
from splice_lab.swarm import ParetoPrioritizerAgent, TrialRecord, run_optimization_loop


class TestSafetensorsIO(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_roundtrip_all_dtypes_and_bf16_f16_accuracy(self) -> None:
        vals_f32 = [-3.5, -0.125, 0.0, 0.25, 1.5, 42.0]
        vals_bf16 = [-2.0, -0.5, 0.0, 0.125, 1.0, 3.5]
        vals_f16 = [-1.5, -0.25, 0.0, 0.5, 2.0, 16.0]
        p = self.root / "all_dtypes.safetensors"
        write_safetensors(
            p,
            {
                "t_f32": ("F32", (2, 3), vals_f32),
                "t_bf16": ("BF16", (2, 3), vals_bf16),
                "t_f16": ("F16", (2, 3), vals_f16),
                "t_i32": ("I32", (3,), [-10, 0, 10]),
                "t_i64": ("I64", (2,), [-100000, 100000]),
                "t_u8": ("U8", (4,), [0, 1, 128, 255]),
            },
            metadata={"format": "pt", "author": "splice-lab"},
        )
        info, data = read_all_tensors(p)
        self.assertEqual(len(info.tensors), 6)
        self.assertEqual(info.metadata["author"], "splice-lab")
        for a, b in zip(data["t_f32"], vals_f32):
            self.assertAlmostEqual(a, b, places=6)
        for a, b in zip(data["t_bf16"], vals_bf16):
            self.assertAlmostEqual(a, b, places=3)
        for a, b in zip(data["t_f16"], vals_f16):
            self.assertAlmostEqual(a, b, places=3)
        self.assertEqual(data["t_i32"], [-10, 0, 10])
        self.assertEqual(data["t_i64"], [-100000, 100000])
        self.assertEqual(data["t_u8"], [0, 1, 128, 255])

    def test_bf16_round_to_nearest_even(self) -> None:
        raw = floats_to_bf16_bytes([1.0, -1.0, 0.0, 3.14159265, float("nan"), float("inf")])
        dec = bf16_bytes_to_floats(raw)
        self.assertEqual(dec[0], 1.0)
        self.assertEqual(dec[1], -1.0)
        self.assertEqual(dec[2], 0.0)
        self.assertAlmostEqual(dec[3], 3.140625, places=6)
        self.assertTrue(math.isnan(dec[4]))
        self.assertTrue(math.isinf(dec[5]))

    def test_malformed_binary_safetensors_rejected(self) -> None:
        p0 = self.root / "zero.safetensors"
        p0.write_bytes(b"")
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p0)
        self.assertEqual(cli_main(["inspect", str(p0)]), 2)

        p1 = self.root / "short.safetensors"
        p1.write_bytes(b"\x01\x02\x03")
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p1)

        p2 = self.root / "trunc_hdr.safetensors"
        p2.write_bytes(struct.pack("<Q", 500) + b"{}")
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p2)

        p3 = self.root / "huge_hdr.safetensors"
        p3.write_bytes(struct.pack("<Q", MAX_HEADER_SIZE + 16) + b"{}")
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p3)

        p4 = self.root / "bad_utf8.safetensors"
        bad = b"\xff\xfe\xfd"
        p4.write_bytes(struct.pack("<Q", len(bad)) + bad)
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p4)

        p5 = self.root / "bad_json.safetensors"
        bj = b"{not-json"
        p5.write_bytes(struct.pack("<Q", len(bj)) + bj)
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p5)

        p6 = self.root / "overlap.safetensors"
        hdr = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
            }
        ).encode("utf-8")
        p6.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p6)

        p7 = self.root / "oob.safetensors"
        hdr = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode("utf-8")
        p7.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 4)
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p7)

        p8 = self.root / "misaligned.safetensors"
        hdr = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
        p8.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 8)
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(p8)


class TestAlgorithmsAndSplicing(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpts = create_demo_checkpoints(self.root / "ckpts")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_slerp_collinear_and_zero_no_nan(self) -> None:
        v = [1.0, 2.0, 3.0, -4.0]
        res_same = merge_slerp(v, v, 0.5)
        self.assertTrue(all(math.isfinite(x) for x in res_same))
        for a, b in zip(res_same, v):
            self.assertAlmostEqual(a, b, places=6)

        v_almost = [x * 1.0000001 for x in v]
        res_almost = merge_slerp(v, v_almost, 0.5)
        self.assertTrue(all(math.isfinite(x) for x in res_almost))

        res_zero = merge_slerp([0.0, 0.0], [1.0, 2.0], 0.5)
        self.assertEqual(res_zero, [0.5, 1.0])

    def test_dare_deterministic_seeding(self) -> None:
        base = [0.0] * 32
        d0 = [0.5] * 32
        d1 = [-0.25] * 32
        r1 = merge_dare(base, [d0, d1], [0.5, 0.5], drop_rate=0.4, use_ties=True, density=0.6, seed=123, tensor_key="k")
        r2 = merge_dare(base, [d0, d1], [0.5, 0.5], drop_rate=0.4, use_ties=True, density=0.6, seed=123, tensor_key="k")
        r3 = merge_dare(base, [d0, d1], [0.5, 0.5], drop_rate=0.4, use_ties=True, density=0.6, seed=999, tensor_key="k")
        self.assertEqual(r1, r2)
        self.assertNotEqual(r1, r3)

    def test_all_seven_splice_methods_execute_cleanly(self) -> None:
        recipes = [
            (
                "linear",
                {
                    "method": "linear",
                    "donors": [{"path": self.ckpts["donor_a"], "weight": 0.4}, {"path": self.ckpts["donor_b"], "weight": 0.6}],
                    "output": str(self.root / "out_linear.safetensors"),
                },
            ),
            (
                "slerp",
                {
                    "method": "slerp",
                    "donors": [{"path": self.ckpts["donor_a"]}, {"path": self.ckpts["donor_b"]}],
                    "parameters": {"t": 0.5},
                    "output": str(self.root / "out_slerp.safetensors"),
                },
            ),
            (
                "task_arithmetic",
                {
                    "method": "task_arithmetic",
                    "base_model": self.ckpts["base"],
                    "donors": [{"path": self.ckpts["donor_a"], "weight": 0.5}, {"path": self.ckpts["donor_b"], "weight": 0.5}],
                    "output": str(self.root / "out_ta.safetensors"),
                },
            ),
            (
                "ties",
                {
                    "method": "ties",
                    "base_model": self.ckpts["base"],
                    "donors": [{"path": self.ckpts["donor_a"], "weight": 0.6}, {"path": self.ckpts["donor_b"], "weight": 0.6}],
                    "parameters": {"density": 0.6},
                    "output": str(self.root / "out_ties.safetensors"),
                },
            ),
            (
                "dare_linear",
                {
                    "method": "dare_linear",
                    "base_model": self.ckpts["base"],
                    "donors": [{"path": self.ckpts["donor_a"], "weight": 0.5}, {"path": self.ckpts["donor_b"], "weight": 0.5}],
                    "parameters": {"drop_rate": 0.2, "seed": 7},
                    "output": str(self.root / "out_dare_l.safetensors"),
                },
            ),
            (
                "dare_ties",
                {
                    "method": "dare_ties",
                    "base_model": self.ckpts["base"],
                    "donors": [{"path": self.ckpts["donor_a"], "weight": 0.6}, {"path": self.ckpts["donor_b"], "weight": 0.6}],
                    "parameters": {"drop_rate": 0.2, "density": 0.6, "seed": 7},
                    "output": str(self.root / "out_dare_t.safetensors"),
                },
            ),
            (
                "passthrough",
                {
                    "method": "passthrough",
                    "slices": [
                        {"source": self.ckpts["donor_a"], "layer_range": [0, 2]},
                        {"source": self.ckpts["donor_b"], "layer_range": [0, 2]},
                    ],
                    "output": str(self.root / "out_pass.safetensors"),
                },
            ),
            (
                "lora",
                {
                    "method": "lora",
                    "donors": [
                        {"path": self.ckpts["lora_a"], "weight": 0.5, "alpha": 16},
                        {"path": self.ckpts["lora_b"], "weight": 0.5, "alpha": 16},
                    ],
                    "parameters": {"lora_method": "ties", "density": 0.6, "output_alpha": 16},
                    "output": str(self.root / "out_lora.safetensors"),
                },
            ),
        ]

        for name, rec in recipes:
            res = execute_splice(rec, base_dir=self.root)
            self.assertTrue(res.passed, f"Method {name} failed: {res.preflight.findings} {res.postflight.findings}")
            info = inspect_safetensors(res.output_path)
            self.assertEqual(info.metadata["splice_method"], rec["method"])
            self.assertEqual(info.metadata["recipe_sha256"], res.recipe_sha256)
            if name == "passthrough":
                self.assertEqual(info.layer_indices, [0, 1, 2, 3])


class TestCriticRulesSL001ToSL008(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpts = create_demo_checkpoints(self.root / "ckpts")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_sl001_shape_mismatch(self) -> None:
        bad = self.root / "bad_shape.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, v) for k, v in data.items()}
        tensors["model.layers.0.self_attn.q_proj.weight"] = ("F32", (8, 16), [0.1] * 128)
        write_safetensors(bad, tensors)
        rep = validate_recipe_preflight({"method": "slerp", "donors": [self.ckpts["donor_a"], str(bad)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL001", {f.rule_id for f in rep.findings})

    def test_sl002_missing_key(self) -> None:
        bad = self.root / "missing_key.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, v) for k, v in data.items() if k != "model.norm.weight"}
        write_safetensors(bad, tensors)
        rep = validate_recipe_preflight({"method": "linear", "donors": [self.ckpts["donor_a"], str(bad)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL002", {f.rule_id for f in rep.findings})

    def test_sl003_vocab_mismatch(self) -> None:
        bad = self.root / "bad_vocab.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, v) for k, v in data.items()}
        tensors["model.embed_tokens.weight"] = ("F32", (40, 16), [0.1] * 640)
        write_safetensors(bad, tensors)
        rep = validate_recipe_preflight({"method": "slerp", "donors": [self.ckpts["donor_a"], str(bad)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL003", {f.rule_id for f in rep.findings})

    def test_sl004_dtype_and_precision_truncation(self) -> None:
        bf16_ckpt = self.root / "bf16.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: ("BF16", info.tensors[k].shape, v) for k, v in data.items()}
        write_safetensors(bf16_ckpt, tensors)
        rep1 = validate_recipe_preflight({"method": "slerp", "donors": [self.ckpts["donor_a"], str(bf16_ckpt)]})
        self.assertFalse(rep1.passed)
        self.assertIn("SL004", {f.rule_id for f in rep1.findings})

        rep2 = validate_recipe_preflight(
            {"method": "slerp", "donors": [self.ckpts["donor_a"], self.ckpts["donor_b"]], "output_dtype": "F16"}
        )
        self.assertFalse(rep2.passed)
        self.assertIn("SL004", {f.rule_id for f in rep2.findings})

    def test_sl005_nan_and_inf_detection(self) -> None:
        bad = self.root / "nan_ckpt.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, list(v)) for k, v in data.items()}
        tensors["model.norm.weight"][2][0] = float("nan")
        write_safetensors(bad, tensors)
        rep = validate_recipe_preflight({"method": "slerp", "donors": [self.ckpts["donor_a"], str(bad)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL005", {f.rule_id for f in rep.findings})

    def test_sl006_norm_blowup_postflight(self) -> None:
        res = execute_splice(
            {
                "method": "task_arithmetic",
                "base_model": self.ckpts["base"],
                "donors": [{"path": self.ckpts["donor_a"], "weight": 20.0}, {"path": self.ckpts["donor_b"], "weight": 20.0}],
                "output": str(self.root / "blowup.safetensors"),
            },
            base_dir=self.root,
        )
        self.assertTrue(res.preflight.passed)
        self.assertFalse(res.postflight.passed)
        self.assertIn("SL006", {f.rule_id for f in res.postflight.findings})

    def test_sl007_lora_rank_mismatch(self) -> None:
        bad_lora = self.root / "lora_r8.safetensors"
        write_safetensors(
            bad_lora,
            {
                "model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", (8, 16), [0.1] * 128),
                "model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", (16, 8), [0.1] * 128),
            },
        )
        rep = validate_recipe_preflight({"method": "lora", "donors": [self.ckpts["lora_a"], str(bad_lora)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL007", {f.rule_id for f in rep.findings})

    def test_sl008_invalid_params_and_symlink_escape(self) -> None:
        rep_trav = validate_recipe_preflight(
            {"method": "slerp", "donors": ["../../etc/passwd", self.ckpts["donor_b"]]},
            base_dir=self.root,
        )
        self.assertFalse(rep_trav.passed)
        self.assertIn("SL008", {f.rule_id for f in rep_trav.findings})

        outside_dir = tempfile.TemporaryDirectory()
        try:
            outside_file = Path(outside_dir.name) / "secret.safetensors"
            write_safetensors(outside_file, {"w": ("F32", (2,), [1.0, 2.0])})
            sym = self.root / "escape_link.safetensors"
            os.symlink(outside_file, sym)
            rep_sym = validate_recipe_preflight(
                {"method": "slerp", "donors": [str(sym), self.ckpts["donor_b"]]},
                base_dir=self.root,
            )
            self.assertFalse(rep_sym.passed)
            self.assertIn("SL008", {f.rule_id for f in rep_sym.findings})
        finally:
            outside_dir.cleanup()

        rep_slice = validate_recipe_preflight(
            {"method": "passthrough", "slices": [{"source": self.ckpts["donor_a"], "layer_range": [0, 99]}]}
        )
        self.assertFalse(rep_slice.passed)
        self.assertIn("SL008", {f.rule_id for f in rep_slice.findings})


class TestSwarmReportsExportersCLIAndMCP(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpts = create_demo_checkpoints(self.root / "ckpts")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_swarm_optimization_and_pareto_frontier(self) -> None:
        rep = run_optimization_loop(
            [self.ckpts["donor_a"], self.ckpts["donor_b"]],
            base_model=self.ckpts["base"],
            out_dir=self.root / "opt",
            methods=["slerp", "ties", "dare_ties"],
            max_trials=7,
            seed=42,
            base_dir=self.root,
            include_probe_invalids=True,
        )
        self.assertGreaterEqual(rep.blocked_preflight, 2)
        self.assertGreaterEqual(rep.evaluated_count, 4)
        self.assertIsNotNone(rep.best_trial)
        self.assertGreaterEqual(len(rep.pareto_frontier), 1)
        self.assertTrue(Path(rep.ledger_path).exists())
        self.assertTrue(Path(rep.harvest_report_path).exists())
        self.assertTrue(rep.best_mergekit_path and Path(rep.best_mergekit_path).exists())

    def test_pareto_dominance_exact(self) -> None:
        p = ParetoPrioritizerAgent()
        t1 = TrialRecord(1, "h1", "slerp", {}, "evaluated", "", True, quality=0.9, norm_drift=0.05, param_count=100)
        t2 = TrialRecord(2, "h2", "linear", {}, "evaluated", "", True, quality=0.8, norm_drift=0.10, param_count=100)
        t3 = TrialRecord(3, "h3", "ties", {}, "evaluated", "", True, quality=0.85, norm_drift=0.01, param_count=100)
        frontier, best = p.compute_frontier([t1, t2, t3])
        self.assertEqual([t.trial_id for t in frontier], [1, 3])
        self.assertEqual(best.trial_id if best else None, 1)

    def test_exporters_and_sarif_and_pr_comment_sanitization(self) -> None:
        rec = {
            "method": "dare_ties",
            "base_model": self.ckpts["base"],
            "donors": [{"path": self.ckpts["donor_a"], "weight": 0.5}],
            "parameters": {"drop_rate": 0.2, "density": 0.6},
            "output_dtype": "BF16",
        }
        yml = export_mergekit_yaml(rec)
        self.assertIn("merge_method: dare_ties", yml)
        self.assertIn("density: 0.8", yml)
        mf = export_ollama_modelfile(rec, model_name="hybrid-coder")
        self.assertIn("FROM ./model.gguf", mf)
        self.assertIn("hybrid-coder", mf)

        rep = ValidationReport(
            stage="preflight",
            method="slerp",
            passed=False,
            findings=[
                Finding(
                    "SL001",
                    "error",
                    "Bad <script>alert(1)</script> | shape\nnewline",
                    tensor="w`injected`|x",
                    path="models/a.safetensors",
                )
            ],
        )
        md = build_pr_comment_markdown([rep])
        self.assertTrue(md.startswith(PR_COMMENT_MARKER))
        self.assertNotIn("<script>", md)
        self.assertIn("&lt;script&gt;", md)

        sarif = build_sarif([rep])
        self.assertEqual(sarif["version"], "2.1.0")
        driver = sarif["runs"][0]["tool"]["driver"]
        self.assertEqual(len(driver["rules"]), len(RULE_CATALOG))
        self.assertEqual(len(sarif["runs"][0]["results"]), 1)
        self.assertEqual(sarif["runs"][0]["results"][0]["ruleId"], "SL001")

    def test_cli_exit_codes_and_demo_and_step_summary(self) -> None:
        demo_dir = self.root / "demo_out"
        self.assertEqual(cli_main(["demo", "--out-dir", str(demo_dir), "--json"]), 0)
        self.assertEqual(cli_main(["init", "--dir", str(self.root / "starter")]), 0)

        bad_rec = self.root / "bad_recipe.json"
        bad_rec.write_text(json.dumps({"method": "slerp", "donors": [self.ckpts["donor_a"]]}), encoding="utf-8")
        summary_file = self.root / "step_summary.md"
        old_env = os.environ.get("GITHUB_STEP_SUMMARY")
        os.environ["GITHUB_STEP_SUMMARY"] = str(summary_file)
        try:
            code = cli_main(
                [
                    "validate",
                    str(bad_rec),
                    "--out-sarif",
                    str(self.root / "out.sarif"),
                    "--out-md",
                    str(self.root / "out.md"),
                    "--write-step-summary",
                ]
            )
            self.assertEqual(code, 1)
            self.assertTrue(summary_file.exists())
            self.assertIn(PR_COMMENT_MARKER, summary_file.read_text(encoding="utf-8"))
        finally:
            if old_env is None:
                os.environ.pop("GITHUB_STEP_SUMMARY", None)
            else:
                os.environ["GITHUB_STEP_SUMMARY"] = old_env

    def test_mcp_dual_framing_header_order_and_all_6_tools(self) -> None:
        init_req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode("utf-8")
        list_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}).encode("utf-8")
        framed_in = (
            b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
            + f"Content-Length: {len(init_req)}\r\n\r\n".encode("ascii")
            + init_req
            + f"Content-Length: {len(list_req)}\r\n\r\n".encode("ascii")
            + list_req
        )
        out_buf = io.BytesIO()
        rc = run_stdio_server(io.BytesIO(framed_in), out_buf)
        self.assertEqual(rc, 0)
        out_buf.seek(0)
        resp1, mode1 = read_framed_message(out_buf)
        resp2, mode2 = read_framed_message(out_buf)
        self.assertEqual(mode1, "content-length")
        self.assertEqual(mode2, "content-length")
        assert resp1 and resp2
        self.assertEqual(resp1["result"]["serverInfo"]["version"], __version__)
        self.assertEqual(len(resp2["result"]["tools"]), 6)

        nd_in = io.BytesIO(b'{"jsonrpc":"2.0","id":3,"method":"ping"}\n')
        nd_out = io.BytesIO()
        self.assertEqual(run_stdio_server(nd_in, nd_out), 0)
        nd_out.seek(0)
        resp3, mode3 = read_framed_message(nd_out)
        self.assertEqual(mode3, "ndjson")
        assert resp3
        self.assertEqual(resp3["id"], 3)

        bad_stream = io.BytesIO(b"Content-Length: -5\r\n\r\n{}")
        with self.assertRaises(ValueError):
            read_framed_message(bad_stream)

        recipe = {
            "method": "slerp",
            "donors": [{"path": self.ckpts["donor_a"]}, {"path": self.ckpts["donor_b"]}],
            "parameters": {"t": 0.5},
            "output": str(self.root / "mcp_slerp.safetensors"),
        }
        calls = [
            ("splice_inspect", {"path": self.ckpts["base"]}),
            ("splice_validate", {"recipe": recipe, "base_dir": str(self.root)}),
            ("splice_execute", {"recipe": recipe, "base_dir": str(self.root)}),
            (
                "splice_optimize",
                {
                    "donors": [self.ckpts["donor_a"], self.ckpts["donor_b"]],
                    "base_model": self.ckpts["base"],
                    "out_dir": str(self.root / "mcp_opt"),
                    "methods": ["slerp"],
                    "max_trials": 2,
                    "base_dir": str(self.root),
                },
            ),
            ("splice_export_recipe", {"recipe": recipe, "format": "mergekit"}),
            ("splice_explain_report", {"report": {"passed": False, "findings": [{"rule_id": "SL005", "message": "NaN"}]}}),
        ]
        for idx, (tname, targs) in enumerate(calls, start=10):
            r = handle_jsonrpc_message(
                {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": {"name": tname, "arguments": targs}}
            )
            assert r is not None
            self.assertFalse(r["result"]["isError"], f"Tool {tname} errored: {r}")




class TestAdditionalHardening(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpts = create_demo_checkpoints(self.root / "ckpts")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_output_override_traversal_blocked_by_sl008(self) -> None:
        res = execute_splice(
            {"method": "slerp", "donors": [self.ckpts["donor_a"], self.ckpts["donor_b"]]},
            output_path="../../escape_out.safetensors",
            base_dir=self.root,
        )
        self.assertFalse(res.passed)
        self.assertIn("SL008", {f.rule_id for f in res.preflight.findings})

    def test_passthrough_hidden_dim_mismatch_caught_by_sl001(self) -> None:
        bad = self.root / "wide_donor.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_b"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, v) for k, v in data.items()}
        tensors["model.layers.0.self_attn.q_proj.weight"] = ("F32", (32, 32), [0.1] * 1024)
        write_safetensors(bad, tensors)
        rep = validate_recipe_preflight(
            {
                "method": "passthrough",
                "slices": [
                    {"source": self.ckpts["donor_a"], "layer_range": [0, 1]},
                    {"source": str(bad), "layer_range": [0, 1]},
                ],
            }
        )
        self.assertFalse(rep.passed)
        self.assertIn("SL001", {f.rule_id for f in rep.findings})

    def test_corrupt_binary_donor_in_validate_exits_2(self) -> None:
        corrupt = self.root / "corrupt.safetensors"
        corrupt.write_bytes(b"not-a-safetensors-file")
        rec = self.root / "rec.json"
        rec.write_text(json.dumps({"method": "slerp", "donors": [self.ckpts["donor_a"], str(corrupt)]}), encoding="utf-8")
        self.assertEqual(cli_main(["validate", str(rec)]), 2)

    def test_sl005_inf_detection_and_sl006_norm_collapse(self) -> None:
        inf_ckpt = self.root / "inf.safetensors"
        info, data = read_all_tensors(self.ckpts["donor_a"])
        tensors = {k: (info.tensors[k].dtype, info.tensors[k].shape, list(v)) for k, v in data.items()}
        tensors["model.norm.weight"][2][0] = float("inf")
        write_safetensors(inf_ckpt, tensors)
        rep = validate_recipe_preflight({"method": "slerp", "donors": [self.ckpts["donor_a"], str(inf_ckpt)]})
        self.assertIn("SL005", {f.rule_id for f in rep.findings})

        # Norm collapse: opposite-sign donors cancel out under linear 0.5/0.5
        pos = self.root / "pos.safetensors"
        neg = self.root / "neg.safetensors"
        write_safetensors(pos, {"w": ("F32", (4,), [1.0, 1.0, 1.0, 1.0])})
        write_safetensors(neg, {"w": ("F32", (4,), [-1.0, -1.0, -1.0, -1.0])})
        res = execute_splice(
            {"method": "linear", "donors": [str(pos), str(neg)], "output": str(self.root / "collapsed.safetensors")},
            base_dir=self.root,
        )
        self.assertFalse(res.postflight.passed)
        self.assertIn("SL006", {f.rule_id for f in res.postflight.findings})

    def test_sl007_lora_target_module_mismatch_and_invalid_alpha(self) -> None:
        mod_b = self.root / "lora_vproj.safetensors"
        write_safetensors(
            mod_b,
            {
                "model.layers.0.self_attn.v_proj.lora_A.weight": ("F32", (4, 16), [0.1] * 64),
                "model.layers.0.self_attn.v_proj.lora_B.weight": ("F32", (16, 4), [0.1] * 64),
            },
        )
        rep = validate_recipe_preflight(
            {
                "method": "lora",
                "donors": [
                    {"path": self.ckpts["lora_a"], "alpha": -4},
                    {"path": str(mod_b), "alpha": 16},
                ],
            }
        )
        self.assertFalse(rep.passed)
        self.assertIn("SL007", {f.rule_id for f in rep.findings})

    def test_external_eval_cmd_hook_in_swarm(self) -> None:
        eval_script = self.root / "eval_hook.py"
        eval_script.write_text(
            'import json, sys; print(json.dumps({"quality": 0.9123, "perplexity": 4.2, "eval_diff_regressions": 0}))\n',
            encoding="utf-8",
        )
        import sys as _sys
        rep = run_optimization_loop(
            [self.ckpts["donor_a"], self.ckpts["donor_b"]],
            out_dir=self.root / "ext_opt",
            methods=["slerp"],
            max_trials=2,
            eval_cmd=f"{_sys.executable} {eval_script} {{model_path}}",
            base_dir=self.root,
        )
        self.assertEqual(rep.evaluated_count, 2)
        assert rep.best_trial is not None
        self.assertAlmostEqual(rep.best_trial.quality, 0.9123, places=4)


if __name__ == "__main__":
    unittest.main()
