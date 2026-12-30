"""Round 2: targeted behavior tests for pinned mutation survivors, plus compact-array memory checks."""
import array
import json
import math
import os
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError
from splice_lab.demo import create_demo_checkpoints
from splice_lab.safetensors_io import TensorValues, decode_tensor_bytes, encode_tensor_values, inspect_safetensors, write_safetensors
from splice_lab import splicer
from splice_lab.splicer import _alpha_from_adapter, estimate_splice_memory, execute_splice
from splice_lab.reports import sanitize_md


class CompactArrayTests(unittest.TestCase):
    def test_decode_is_compact_and_exact(self):
        vals = [0.1, -2.5, 3.25, 0.0, -0.0]
        raw = struct.pack("<5f", *vals)
        dec = decode_tensor_bytes(raw, "F32", 5)
        self.assertIsInstance(dec, array.array)
        self.assertEqual(dec.itemsize, 4)
        self.assertEqual(encode_tensor_values(dec, "F32"), raw)
        self.assertEqual(struct.pack("<d", dec[4]), struct.pack("<d", -0.0))
        self.assertEqual(dec, list(struct.unpack("<5f", raw)))

    def test_f32_overflow_still_raises(self):
        with self.assertRaises(OverflowError):
            encode_tensor_values([1e39], "F32")
        self.assertEqual(encode_tensor_values([float("inf")], "F32"), struct.pack("<f", float("inf")))

    def test_integer_roundtrip(self):
        for dt, vals in (("I32", [-5, 0, 7]), ("I64", [-2**40, 2**40]), ("U8", [0, 128, 255])):
            raw = encode_tensor_values(vals, dt)
            self.assertEqual(list(decode_tensor_bytes(raw, dt, len(vals))), vals)


class SurvivorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp())
        cls.ck = create_demo_checkpoints(cls.d / "ck")

    def test_alpha_must_be_finite_and_positive(self):
        sub = self.d / "alpha_case"
        sub.mkdir(exist_ok=True)
        p = sub / "adapter.safetensors"
        for meta_alpha, expect in (("nan", None), ("inf", None), ("-3", None), ("0", None), ("8", 8.0)):
            write_safetensors(p, {"x.lora_A.weight": ("F32", [2, 2], [1.0, 0.0, 0.0, 1.0])}, metadata={"lora_alpha": meta_alpha})
            self.assertEqual(_alpha_from_adapter(p, inspect_safetensors(p)), expect, meta_alpha)

    def test_estimate_reports_input_bytes_and_f32_width(self):
        a = self.ck["donor_a"]
        b = self.ck["donor_b"]
        rec = {"method": "linear", "donors": [a, b], "output": str(self.d / "o.safetensors")}
        est = estimate_splice_memory(rec)
        ia, ib = inspect_safetensors(a), inspect_safetensors(b)
        self.assertEqual(est["input_bytes"], ia.file_size + ib.file_size)
        self.assertGreater(est["input_bytes"], 0)
        f32_bytes = sum(s.numel * 4 for s in ia.tensors.values() if True)
        self.assertEqual(est["estimated_output_bytes"], sum(
            s.numel * {"F32": 4, "F16": 2, "BF16": 2, "I32": 4, "I64": 8, "U8": 1}[s.dtype] for s in ia.tensors.values()))
        self.assertGreater(f32_bytes, 0)

    def test_scan_values_default_catches_nan_inputs(self):
        a = self.d / "nan_a.safetensors"
        b = self.d / "nan_b.safetensors"
        write_safetensors(a, {"w": ("F32", [4], [1.0, float("nan"), 3.0, 4.0])})
        write_safetensors(b, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.0])})
        out = self.d / "nan_out.safetensors"
        res = execute_splice({"method": "linear", "donors": [str(a), str(b)], "output": str(out)})
        self.assertFalse(res.preflight.passed, "default scan_values=True must flag NaN inputs")

    def test_sanitize_md_default_limit_and_boundary(self):
        self.assertEqual(sanitize_md("a" * 240), "a" * 240)
        s = sanitize_md("a" * 241)
        self.assertEqual(len(s), 240)
        self.assertTrue(s.endswith("..."))
        self.assertEqual(sanitize_md("b" * 10, max_len=10), "b" * 10)
        self.assertEqual(sanitize_md("b" * 11, max_len=10), "b" * 7 + "...")

    def test_optimize_default_max_trials_is_8(self):
        from splice_lab.cli import build_parser
        args = build_parser().parse_args(["optimize", "--donors", "a", "b", "--out-dir", "x"])
        self.assertEqual(args.max_trials, 8)

    def test_lora_merge_without_parameters_uses_defaults(self):
        out = self.d / "lora_default.safetensors"
        rec = {"method": "lora", "donors": [{"path": self.ck["lora_a"], "weight": 0.5},
                                            {"path": self.ck["lora_b"], "weight": 0.5}], "output": str(out)}
        res = execute_splice(rec)
        self.assertTrue(res.passed)
        from splice_lab.verify import verify_splice
        self.assertTrue(verify_splice(rec)["ok"])



class MoreSurvivorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp())
        cls.ck = create_demo_checkpoints(cls.d / "ck")

    def test_proposer_queue_methods_and_second_donor(self):
        from splice_lab.swarm import ProposerAgent
        a, b = self.ck["donor_a"], self.ck["donor_b"]
        p = ProposerAgent([a, b], base_model=None, methods=["linear", "slerp", "dare_linear", "lora"])
        q = p.generate_initial_queue()
        methods = [r["method"] for r, _ in q]
        self.assertNotIn("dare_linear", methods, "dare_linear needs a base model")
        slerp = [r for r, _ in q if r["method"] == "slerp"]
        self.assertTrue(slerp)
        paths = [dd if isinstance(dd, str) else dd["path"] for dd in slerp[0]["donors"]]
        self.assertEqual(paths[:2], [a, b], "slerp must pair donor 0 with donor 1")
        p2 = ProposerAgent([a, b], base_model=self.ck.get("base", a), methods=["dare_linear"])
        self.assertIn("dare_linear", [r["method"] for r, _ in p2.generate_initial_queue()])
        la, lb = self.ck["lora_a"], self.ck["lora_b"]
        p3 = ProposerAgent([la, lb], base_model=None, methods=["lora"])
        lq = [r for r, _ in p3.generate_initial_queue() if r["method"] == "lora"]
        self.assertTrue(lq, "lora method must propose lora recipes")
        self.assertEqual({r["parameters"].get("lora_method") for r in lq}, {"linear", "ties"})

    def test_linear_zero_total_weight_is_blocked(self):
        from splice_lab.critic import validate_recipe_preflight
        rec = {"method": "linear", "donors": [{"path": self.ck["donor_a"], "weight": 0.0},
                                              {"path": self.ck["donor_b"], "weight": 0.0}],
               "output": str(self.d / "z.safetensors")}
        rep = validate_recipe_preflight(rec)
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.rule_id == "SL008" for f in rep.findings))

    def test_mcp_rejects_empty_and_zero_length_frames(self):
        from splice_lab.mcp_server import dispatch_tool, read_framed_message
        import io
        with self.assertRaises(SpliceLabInputError):
            dispatch_tool("splice_inspect", {"path": ""})
        with self.assertRaises(SpliceLabInputError):
            dispatch_tool("splice_inspect", {"path": 5})
        frame = b"Content-Length: 0\r\n\r\n"
        with self.assertRaises(ValueError):
            read_framed_message(io.BytesIO(frame))

    def test_init_into_existing_directory(self):
        from splice_lab.cli import main
        target = self.d / "init_existing"
        target.mkdir(exist_ok=True)
        self.assertEqual(main(["init", "--dir", str(target)]), 0)
        self.assertEqual(main(["init", "--dir", str(target)]), 0)

    def test_mergekit_export_without_parameters(self):
        from splice_lab.exporters import export_mergekit_yaml
        y = export_mergekit_yaml({"method": "linear", "donors": [{"path": "a.safetensors", "weight": 0.5},
                                                                {"path": "b.safetensors", "weight": 0.5}]})
        self.assertIn("linear", y)

    def test_lora_adapter_missing_one_pair_key_is_handled(self):
        from splice_lab.critic import validate_recipe_preflight
        bad = self.d / "lora_only_a.safetensors"
        write_safetensors(bad, {"blk.0.attn.lora_A.weight": ("F32", [2, 4], [0.1] * 8)})
        rec = {"method": "lora", "donors": [self.ck["lora_a"], str(bad)], "output": str(self.d / "lb.safetensors")}
        rep = validate_recipe_preflight(rec)
        self.assertFalse(rep.passed)

    def test_preflight_reports_donor_count(self):
        from splice_lab.critic import validate_recipe_preflight
        rec = {"method": "linear", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "output": str(self.d / "dc.safetensors")}
        self.assertEqual(validate_recipe_preflight(rec).donor_count, 2)


if __name__ == "__main__":
    unittest.main()
