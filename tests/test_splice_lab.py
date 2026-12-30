"""Comprehensive unit and adversarial hardening tests for SpliceLab v1.0.0."""

from __future__ import annotations

import json
import math
import os
import struct
import tempfile
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError
from splice_lab.cli import main as cli_main
from splice_lab.critic import validate_recipe_preflight
from splice_lab.demo import create_demo_checkpoints
from splice_lab.safetensors_io import (
    MAX_HEADER_SIZE,
    bf16_bytes_to_floats,
    floats_to_bf16_bytes,
    inspect_safetensors,
    read_all_tensors,
    write_safetensors,
)
from splice_lab.splicer import execute_splice, merge_slerp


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




if __name__ == "__main__":
    unittest.main()
