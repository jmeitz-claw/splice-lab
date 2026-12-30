"""Round 2: targeted behavior tests for pinned mutation survivors, plus compact-array memory checks."""
import array
import struct
import tempfile
import unittest
from pathlib import Path

from splice_lab.demo import create_demo_checkpoints
from splice_lab.safetensors_io import decode_tensor_bytes, encode_tensor_values, inspect_safetensors, write_safetensors
from splice_lab.splicer import estimate_splice_memory, execute_splice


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






class MoreSurvivorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = Path(tempfile.mkdtemp())
        cls.ck = create_demo_checkpoints(cls.d / "ck")


    def test_linear_zero_total_weight_is_blocked(self):
        from splice_lab.critic import validate_recipe_preflight
        rec = {"method": "linear", "donors": [{"path": self.ck["donor_a"], "weight": 0.0},
                                              {"path": self.ck["donor_b"], "weight": 0.0}],
               "output": str(self.d / "z.safetensors")}
        rep = validate_recipe_preflight(rec)
        self.assertFalse(rep.passed)
        self.assertTrue(any(f.rule_id == "SL008" for f in rep.findings))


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


    def test_preflight_reports_donor_count(self):
        from splice_lab.critic import validate_recipe_preflight
        rec = {"method": "linear", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "output": str(self.d / "dc.safetensors")}
        self.assertEqual(validate_recipe_preflight(rec).donor_count, 2)


if __name__ == "__main__":
    unittest.main()
