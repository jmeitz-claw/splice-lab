"""Regression tests for the skeptical ML-engineer audit hardening of SpliceLab."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError
from splice_lab.cli import main as cli_main
from splice_lab.critic import validate_recipe_preflight
from splice_lab.demo import create_demo_checkpoints
from splice_lab.exporters import export_mergekit_yaml, export_ollama_modelfile
from splice_lab.safetensors_io import StreamingSafetensorsWriter, checkpoint_weights_sha256, inspect_safetensors, read_all_tensors, write_safetensors
from splice_lab.splicer import execute_splice


def _shard_checkpoint(src: Path, dst: Path, n: int = 2) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    info, data = read_all_tensors(src)
    names = sorted(data)
    weight_map = {}
    for i in range(n):
        part = names[i::n]
        fn = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        write_safetensors(dst / fn, {k: (info.tensors[k].dtype, info.tensors[k].shape, data[k]) for k in part})
        for k in part:
            weight_map[k] = fn
    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": info.total_payload_bytes}, "weight_map": weight_map}),
        encoding="utf-8",
    )
    return dst


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ck = create_demo_checkpoints(self.root / "ckpts")

    def tearDown(self) -> None:
        self._tmp.cleanup()


class TestShardedCheckpoints(_Base):
    def test_inspect_sharded_dir_and_index(self) -> None:
        sd = _shard_checkpoint(Path(self.ck["donor_a"]), self.root / "sa", 2)
        single = inspect_safetensors(self.ck["donor_a"])
        for target in (sd, sd / "model.safetensors.index.json"):
            info = inspect_safetensors(target)
            self.assertTrue(info.is_sharded)
            self.assertEqual(len(info.shard_files), 2)
            self.assertEqual(set(info.tensors), set(single.tensors))
            self.assertEqual(info.total_params, single.total_params)
            self.assertEqual(info.layer_indices, single.layer_indices)
            self.assertEqual(info.to_dict()["shard_count"], 2)
        self.assertEqual(checkpoint_weights_sha256(sd), checkpoint_weights_sha256(self.ck["donor_a"]))
        _, a = read_all_tensors(sd)
        _, b = read_all_tensors(self.ck["donor_a"])
        self.assertEqual(a, b)

    def test_directory_with_single_model_file(self) -> None:
        sd = self.root / "single_dir"
        sd.mkdir()
        shutil.copy(self.ck["base"], sd / "model.safetensors")
        info = inspect_safetensors(sd)
        self.assertFalse(info.is_sharded)
        self.assertEqual(len(info.tensors), len(inspect_safetensors(self.ck["base"]).tensors))


    def test_sharded_index_rejects_escape_missing_and_duplicates(self) -> None:
        sa = _shard_checkpoint(Path(self.ck["donor_a"]), self.root / "sa", 2)
        idx = json.loads((sa / "model.safetensors.index.json").read_text())
        key = sorted(idx["weight_map"])[0]

        bad = json.loads(json.dumps(idx))
        bad["weight_map"][key] = "../ckpts/donor_coder.safetensors"
        (sa / "escape.safetensors.index.json").write_text(json.dumps(bad))
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(sa / "escape.safetensors.index.json")

        bad = json.loads(json.dumps(idx))
        bad["weight_map"]["ghost.weight"] = bad["weight_map"][key]
        (sa / "missing.safetensors.index.json").write_text(json.dumps(bad))
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(sa / "missing.safetensors.index.json")

        bad = json.loads(json.dumps(idx))
        del bad["weight_map"][key]
        (sa / "unlisted.safetensors.index.json").write_text(json.dumps(bad))
        with self.assertRaises(SpliceLabInputError):
            inspect_safetensors(sa / "unlisted.safetensors.index.json")

        with self.assertRaises(SpliceLabInputError):
            validate_recipe_preflight(
                {"method": "linear", "donors": [str(sa / "escape.safetensors.index.json"), self.ck["donor_b"]]}
            )

    def test_cli_inspect_sharded_json(self) -> None:
        sa = _shard_checkpoint(Path(self.ck["donor_a"]), self.root / "sa", 2)
        buf = io.StringIO()
        import contextlib

        with contextlib.redirect_stdout(buf):
            code = cli_main(["inspect", str(sa), "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["is_sharded"])
        self.assertEqual(payload["shard_count"], 2)


class TestStreamingWriterAndReceipts(_Base):
    def test_streaming_writer_matches_write_safetensors_bytes(self) -> None:
        tensors = {
            "b.weight": ("BF16", (2, 3), [0.1, -0.2, 0.3, 1.5, -3.25, 0.0]),
            "a.weight": ("F16", (3,), [1.0, 2.0, 3.0]),
            "c": ("F32", (2,), [0.5, 0.25]),
        }
        p1 = self.root / "w1.safetensors"
        p2 = self.root / "w2.safetensors"
        write_safetensors(p1, tensors, metadata={"k": "v"})
        w = StreamingSafetensorsWriter(p2, {k: (v[0], v[1]) for k, v in tensors.items()}, metadata={"k": "v"})
        for name in sorted(tensors):
            w.write_tensor(name, tensors[name][2])
        w.close()
        self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_streaming_writer_rejects_out_of_order_and_cleans_tmp(self) -> None:
        p = self.root / "bad.safetensors"
        w = StreamingSafetensorsWriter(p, {"a": ("F32", (1,)), "b": ("F32", (1,))})
        with self.assertRaises(SpliceLabInputError):
            w.write_tensor("b", [1.0])
        w.abort()
        self.assertFalse(p.exists())
        self.assertEqual(list(self.root.glob("bad.safetensors.tmp.*")), [])





class TestDryRunAndMemoryBudget(_Base):

    def test_memory_budget_refuses_before_writing(self) -> None:
        out = self.root / "budget.safetensors"
        with self.assertRaises(SpliceLabInputError):
            execute_splice(
                {"method": "linear", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "output": str(out)},
                memory_budget_mb=1e-9,
            )
        self.assertFalse(out.exists())
        with self.assertRaises(SpliceLabInputError):
            execute_splice(
                {"method": "linear", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "output": str(out)},
                memory_budget_mb=-1,
            )









class TestExportFidelity(unittest.TestCase):
    def test_slerp_export_always_has_base_model(self) -> None:
        y = export_mergekit_yaml({"method": "slerp", "donors": ["a", "b"], "parameters": {"t": 0.3}})
        self.assertIn("merge_method: slerp\nbase_model: a\n", y)
        y2 = export_mergekit_yaml({"method": "slerp", "donors": ["a", "b"], "base_model": "b"})
        self.assertIn("base_model: b", y2)
        self.assertIn("donors[0] as the t=0 endpoint", y2)



    def test_ollama_export_warns_about_gguf_conversion(self) -> None:
        m = export_ollama_modelfile({"method": "slerp", "donors": ["a", "b"]})
        self.assertIn("Ollama does NOT load raw .safetensors", m)
        self.assertIn("convert_hf_to_gguf.py", m)
        self.assertIn("FROM ./model.gguf", m)
        m2 = export_ollama_modelfile({"method": "slerp", "donors": ["a", "b"]}, gguf_path="./spliced.safetensors")
        self.assertIn("looks like a safetensors file", m2)


if __name__ == "__main__":
    unittest.main()
