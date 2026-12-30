"""Targeted behavior tests for surviving pinned mutants, shared by paid and Lite."""
import contextlib
import hashlib
import io
import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError
from splice_lab import cli, critic, safetensors_io as st, splicer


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







    def test_output_dtype_override_only_changes_float_tensors(self):
        for dtype in ("F32", "F16", "BF16"):
            self.assertEqual(splicer._out_dtype(dtype, "BF16"), "BF16")
            self.assertEqual(splicer._out_dtype(dtype, None), dtype)
        for dtype in ("I32", "I64", "U8"):
            self.assertEqual(splicer._out_dtype(dtype, "F16"), dtype)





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


    def test_report_defaults_and_error_counts(self):
        rep = critic.ValidationReport(stage="preflight", method="linear", passed=False)
        self.assertEqual((rep.checked_tensors, rep.donor_count, rep.error_count, rep.warning_count), (0, 0, 0, 0))
        rep.findings.extend([critic.Finding("SL001", "error", "one"), critic.Finding("SL002", "error", "two"),
                             critic.Finding("SL003", "warning", "three")])
        self.assertEqual((rep.error_count, rep.warning_count), (2, 1))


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



    def test_file_hash_matches_sha256(self):
        self.assertEqual(st.sha256_file(self.a), hashlib.sha256(self.a.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
