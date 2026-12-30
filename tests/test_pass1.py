"""Pass 1 regression tests: hostile headers, atomic publish on post-flight failure, verify, per-tensor hashes."""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from splice_lab.safetensors_io import (
    inspect_safetensors,
    read_all_tensors,
    tensor_content_hashes,
    write_safetensors,
)
from splice_lab.splicer import execute_splice
from splice_lab.verify import verify_splice

ROOT = Path(__file__).resolve().parents[1]


def _raw(path, header_text, payload):
    h = header_text.encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + payload)


def _cli(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "splice_lab.cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.a = self.d / "a.safetensors"
        self.b = self.d / "b.safetensors"
        write_safetensors(self.a, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.0]), "v": ("F32", [2], [0.5, -0.5])})
        write_safetensors(self.b, {"w": ("F32", [4], [2.0, 4.0, 6.0, 8.0]), "v": ("F32", [2], [1.5, 0.5])})

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def recipe(self, donors, out, weights=(0.5, 0.5), method="linear"):
        return {"method": method, "donors": [{"path": str(p), "weight": w} for p, w in zip(donors, weights)],
                "parameters": {}, "output": str(out)}


class HostileHeaderTests(Fixture):
    def test_duplicate_tensor_name_in_header_rejected(self):
        p = self.d / "dup.safetensors"
        _raw(p, '{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
                '"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}', b"\0" * 8)
        with self.assertRaises(Exception) as cm:
            inspect_safetensors(p)
        self.assertIn("Duplicate key 'w'", str(cm.exception))
        r = _cli("inspect", p)
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)

    def test_duplicate_metadata_key_rejected(self):
        p = self.d / "dupmeta.safetensors"
        _raw(p, '{"__metadata__":{"format":"pt","format":"xx"},'
                '"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', b"\0" * 4)
        with self.assertRaises(Exception) as cm:
            inspect_safetensors(p)
        self.assertIn("Duplicate key", str(cm.exception))

    def test_duplicate_key_in_shard_index_rejected(self):
        sd = self.d / "sh"
        sd.mkdir()
        shutil.copy(self.a, sd / "model-00001-of-00001.safetensors")
        (sd / "model.safetensors.index.json").write_text(
            '{"weight_map":{"w":"model-00001-of-00001.safetensors","w":"model-00001-of-00001.safetensors",'
            '"v":"model-00001-of-00001.safetensors"}}')
        with self.assertRaises(Exception) as cm:
            inspect_safetensors(sd)
        self.assertIn("Duplicate key 'w'", str(cm.exception))

    def test_valid_file_still_inspects(self):
        self.assertEqual(set(inspect_safetensors(self.a).tensors), {"w", "v"})


class AtomicPublishTests(Fixture):
    def _nan_donor(self):
        p = self.d / "nan.safetensors"
        write_safetensors(p, {"w": ("F32", [4], [float("nan"), 4.0, 6.0, 8.0]), "v": ("F32", [2], [1.5, 0.5])})
        return p

    def test_postflight_failure_publishes_nothing(self):
        out = self.d / "out.safetensors"
        res = execute_splice(self.recipe([self.a, self._nan_donor()], out), scan_values=False)
        self.assertFalse(res.passed)
        self.assertFalse(out.exists())
        self.assertEqual([p.name for p in self.d.iterdir() if "staging" in p.name], [])

    def test_postflight_failure_keeps_previous_good_output(self):
        out = self.d / "keep.safetensors"
        self.assertTrue(execute_splice(self.recipe([self.a, self.b], out)).passed)
        before = out.read_bytes()
        res = execute_splice(self.recipe([self.a, self._nan_donor()], out), scan_values=False)
        self.assertFalse(res.passed)
        self.assertEqual(out.read_bytes(), before)
        _, vals = read_all_tensors(out)
        self.assertFalse(any(math.isnan(float(x)) for x in vals["w"]))

    def test_success_still_publishes_and_reports_hash(self):
        out = self.d / "ok.safetensors"
        res = execute_splice(self.recipe([self.a, self.b], out))
        self.assertTrue(res.passed)
        self.assertTrue(out.exists())
        self.assertTrue(res.output_sha256)
        _, vals = read_all_tensors(out)
        for got, exp in zip(vals["w"], [1.5, 3.0, 4.5, 6.0]):
            self.assertAlmostEqual(float(got), exp, places=5)


class VerifyTests(Fixture):
    def test_linear_merge_verifies(self):
        out = self.d / "m.safetensors"
        rec = self.recipe([self.a, self.b], out, weights=(0.3, 0.7))
        self.assertTrue(execute_splice(rec).passed)
        v = verify_splice(rec)
        self.assertTrue(v["ok"], v)
        self.assertEqual(v["tensors_checked"], 2)
        self.assertTrue(v["declared_recipe_matches"])

    def test_parent_copy_is_caught(self):
        out = self.d / "m.safetensors"
        rec = self.recipe([self.a, self.b], out)
        self.assertTrue(execute_splice(rec).passed)
        shutil.copy(self.a, out)  # a "merge" that silently produced one parent
        v = verify_splice(rec)
        self.assertFalse(v["ok"])
        self.assertTrue(v["parent_copy_suspected"])
        self.assertEqual(v["mismatch_count"], 2)
        rp = self.d / "r.json"
        rp.write_text(json.dumps(rec))
        r = _cli("verify", rp, "--json")
        self.assertEqual(r.returncode, 1)

    def test_tampered_single_value_is_caught(self):
        out = self.d / "m.safetensors"
        rec = self.recipe([self.a, self.b], out)
        execute_splice(rec)
        info, vals = read_all_tensors(out)
        vals["w"][2] = float(vals["w"][2]) + 0.25
        write_safetensors(out, {k: (info.tensors[k].dtype, info.tensors[k].shape, vals[k]) for k in vals},
                          metadata=info.metadata)
        v = verify_splice(rec)
        self.assertFalse(v["ok"])
        self.assertEqual(v["mismatches"][0]["tensor"], "w")

    def test_identical_parents_not_flagged_as_parent_copy(self):
        out = self.d / "same.safetensors"
        rec = self.recipe([self.a, self.a], out)
        self.assertTrue(execute_splice(rec).passed)
        v = verify_splice(rec)
        self.assertTrue(v["ok"], v)
        self.assertFalse(v["parent_copy_suspected"])

    def test_missing_output_is_input_error(self):
        rec = self.recipe([self.a, self.b], self.d / "nope.safetensors")
        with self.assertRaises(Exception):
            verify_splice(rec)


class TensorHashTests(Fixture):
    def test_hashes_ignore_metadata_and_detect_change(self):
        h1 = tensor_content_hashes(self.a)
        c = self.d / "c.safetensors"
        write_safetensors(c, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.0]), "v": ("F32", [2], [0.5, -0.5])},
                          metadata={"note": "different header"})
        self.assertEqual(tensor_content_hashes(c), h1)
        write_safetensors(c, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.5]), "v": ("F32", [2], [0.5, -0.5])})
        h2 = tensor_content_hashes(c)
        self.assertNotEqual(h2["w"], h1["w"])
        self.assertEqual(h2["v"], h1["v"])


if __name__ == "__main__":
    unittest.main()
