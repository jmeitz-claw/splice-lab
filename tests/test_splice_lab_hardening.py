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
from splice_lab.mcp_server import handle_jsonrpc_message, run_stdio_server
from splice_lab.safetensors_io import (
    StreamingSafetensorsWriter,
    checkpoint_weights_sha256,
    inspect_safetensors,
    read_all_tensors,
    sha256_file,
    write_safetensors,
)
from splice_lab.splicer import execute_splice, merge_ties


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

    def test_sharded_splice_matches_single_file_for_all_methods(self) -> None:
        sa = _shard_checkpoint(Path(self.ck["donor_a"]), self.root / "sa", 2)
        sb = _shard_checkpoint(Path(self.ck["donor_b"]), self.root / "sb", 3)
        sbase = _shard_checkpoint(Path(self.ck["base"]), self.root / "sbase", 2)
        for method in ("linear", "slerp", "task_arithmetic", "ties", "dare_linear", "dare_ties"):
            r1 = execute_splice(
                {"method": method, "donors": [self.ck["donor_a"], self.ck["donor_b"]], "base_model": self.ck["base"],
                 "output": str(self.root / f"one_{method}.safetensors")}
            )
            r2 = execute_splice(
                {"method": method, "donors": [str(sa), str(sb / "model.safetensors.index.json")],
                 "base_model": str(sbase), "output": str(self.root / f"shard_{method}.safetensors")}
            )
            self.assertTrue(r1.passed, method)
            self.assertTrue(r2.passed, f"{method}: {r2.preflight.findings} {r2.postflight.findings}")
            self.assertEqual(r1.output_weights_sha256, r2.output_weights_sha256, method)
        rp1 = execute_splice(
            {"method": "passthrough", "slices": [{"source": self.ck["donor_a"], "layer_range": [0, 2]},
                                              {"source": self.ck["donor_b"], "layer_range": [0, 1]}],
             "output": str(self.root / "pt1.safetensors")}
        )
        rp2 = execute_splice(
            {"method": "passthrough", "slices": [{"source": str(sa), "layer_range": [0, 2]},
                                              {"source": str(sb), "layer_range": [0, 1]}],
             "output": str(self.root / "pt2.safetensors")}
        )
        self.assertTrue(rp1.passed and rp2.passed)
        self.assertEqual(rp1.output_weights_sha256, rp2.output_weights_sha256)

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

    def test_receipt_hashes_present_and_weights_hash_deterministic(self) -> None:
        rec = {"method": "dare_ties", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "base_model": self.ck["base"],
               "parameters": {"drop_rate": 0.3, "seed": 5}}
        r1 = execute_splice(dict(rec, output=str(self.root / "d1.safetensors")))
        r2 = execute_splice(dict(rec, output=str(self.root / "d2.safetensors")))
        self.assertEqual(r1.output_sha256, sha256_file(r1.output_path))
        self.assertEqual(len(r1.output_weights_sha256 or ""), 64)
        self.assertEqual(r1.output_weights_sha256, r2.output_weights_sha256)
        d = r1.to_dict()
        for key in ("output_sha256", "output_weights_sha256", "memory_estimate", "dry_run", "warnings"):
            self.assertIn(key, d)
        self.assertTrue(d["memory_estimate"]["streaming"])

    def test_seed_override_changes_dare_output_deterministically(self) -> None:
        rec = {"method": "dare_linear", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "base_model": self.ck["base"],
               "parameters": {"drop_rate": 0.5}}
        a = execute_splice(dict(rec, output=str(self.root / "s1.safetensors")), seed=1)
        b = execute_splice(dict(rec, output=str(self.root / "s2.safetensors")), seed=1)
        c = execute_splice(dict(rec, output=str(self.root / "s3.safetensors")), seed=2)
        self.assertEqual(a.output_weights_sha256, b.output_weights_sha256)
        self.assertNotEqual(a.output_weights_sha256, c.output_weights_sha256)
        self.assertEqual(a.metadata["seed"], "1")
        with self.assertRaises(SpliceLabInputError):
            execute_splice(dict(rec, output=str(self.root / "s4.safetensors")), seed=True)  # type: ignore[arg-type]

    def test_cli_seed_flag(self) -> None:
        rp = self.root / "recipe.json"
        rp.write_text(json.dumps({"method": "dare_ties", "donors": [self.ck["donor_a"], self.ck["donor_b"]],
                                  "base_model": self.ck["base"], "parameters": {"drop_rate": 0.5},
                                  "output": str(self.root / "cli_seed.safetensors")}))
        import contextlib

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["splice", str(rp), "--seed", "9", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["metadata"]["seed"], "9")


class TestDryRunAndMemoryBudget(_Base):
    def test_dry_run_writes_nothing_and_estimates(self) -> None:
        out = self.root / "dry.safetensors"
        res = execute_splice(
            {"method": "ties", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "base_model": self.ck["base"],
             "output": str(out)},
            dry_run=True,
        )
        self.assertTrue(res.dry_run)
        self.assertTrue(res.passed)
        self.assertFalse(out.exists())
        self.assertGreater(res.memory_estimate["estimated_peak_ram_bytes"], 0)
        self.assertGreater(res.memory_estimate["estimated_output_bytes"], 0)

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

    def test_cli_dry_run_and_mcp_dry_run(self) -> None:
        out = self.root / "cli_dry.safetensors"
        rp = self.root / "recipe.json"
        rp.write_text(json.dumps({"method": "slerp", "donors": [self.ck["donor_a"], self.ck["donor_b"]], "output": str(out)}))
        import contextlib

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["splice", str(rp), "--dry-run", "--json"])
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(buf.getvalue())["dry_run"])
        self.assertFalse(out.exists())

        resp = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "splice_execute", "arguments": {
                "recipe": {"method": "slerp", "donors": [self.ck["donor_a"], self.ck["donor_b"]],
                           "output": str(self.root / "mcp_dry.safetensors")},
                "dry_run": True}}}
        )
        assert resp is not None
        text = resp["result"]["content"][0]["text"]
        self.assertTrue(json.loads(text)["dry_run"])
        self.assertFalse((self.root / "mcp_dry.safetensors").exists())

        resp = handle_jsonrpc_message(
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "splice_execute", "arguments": {
                "recipe": {"method": "slerp", "donors": [self.ck["donor_a"], self.ck["donor_b"]],
                           "output": str(self.root / "mcp_budget.safetensors")},
                "memory_budget_mb": 1e-9}}}
        )
        assert resp is not None
        self.assertTrue(resp["result"].get("isError"))
        self.assertFalse((self.root / "mcp_budget.safetensors").exists())

    def test_mcp_dual_framing_still_works(self) -> None:
        req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode()
        stream = io.BytesIO(req + b"\n" + f"Content-Length: {len(req)}\r\n\r\n".encode() + req)
        out = io.BytesIO()
        self.assertEqual(run_stdio_server(stream, out), 0)
        data = out.getvalue()
        self.assertTrue(data.startswith(b"{"))
        self.assertIn(b"Content-Length:", data)


class TestNumericalFidelity(_Base):
    def test_ties_zero_sign_tie_elects_positive_like_mergekit(self) -> None:
        out = merge_ties([0.0, 0.0], [[1.0, -2.0], [-1.0, 2.0]], [1.0, 1.0], density=1.0)
        self.assertEqual(out[:2], [1.0, 2.0])
        tied_zero = merge_ties([0.0], [[1.0], [-1.0]], [1.0, 1.0], density=1.0)
        self.assertEqual(tied_zero, [1.0])
        # Non-tied signs unchanged.
        out2 = merge_ties([0.0], [[-1.0], [-3.0]], [1.0, 1.0], density=1.0)
        self.assertEqual(out2, [-2.0])

    def test_lora_alpha_over_r_autodetected_from_adapter_config(self) -> None:
        for tag, alpha, val in (("a", 16, 1.0), ("b", 64, 3.0)):
            ad = self.root / f"adapter_{tag}"
            ad.mkdir()
            write_safetensors(
                ad / "adapter_model.safetensors",
                {"m.lora_A.weight": ("F32", (2, 3), [val] * 6), "m.lora_B.weight": ("F32", (3, 2), [val] * 6)},
            )
            (ad / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": alpha}))
        res = execute_splice(
            {"method": "lora", "donors": [str(self.root / "adapter_a"), str(self.root / "adapter_b")],
             "output": str(self.root / "lora_auto.safetensors")}
        )
        self.assertTrue(res.passed, res.preflight.findings)
        self.assertEqual(len(res.warnings), 2)
        _, t = read_all_tensors(self.root / "lora_auto.safetensors")
        # B scaled by alpha/r relative to donor a: weights 1 and (64/16)=4 -> (1*1 + 4*3) / 5 = 2.6
        for v in t["m.lora_B.weight"]:
            self.assertAlmostEqual(v, 2.6, places=5)
        for v in t["m.lora_A.weight"]:
            self.assertAlmostEqual(v, 2.0, places=5)

    def test_lora_explicit_alpha_same_rank_unchanged_semantics(self) -> None:
        la = self.root / "la.safetensors"
        lb = self.root / "lb.safetensors"
        write_safetensors(la, {"m.lora_A.weight": ("F32", (2, 3), [1.0] * 6), "m.lora_B.weight": ("F32", (3, 2), [1.0] * 6)})
        write_safetensors(lb, {"m.lora_A.weight": ("F32", (2, 3), [2.0] * 6), "m.lora_B.weight": ("F32", (3, 2), [2.0] * 6)})
        res = execute_splice(
            {"method": "lora",
             "donors": [{"path": str(la), "alpha": 16}, {"path": str(lb), "alpha": 32}],
             "output": str(self.root / "lora_exp.safetensors")}
        )
        self.assertTrue(res.passed)
        _, t = read_all_tensors(self.root / "lora_exp.safetensors")
        for v in t["m.lora_B.weight"]:
            self.assertAlmostEqual(v, 5.0 / 3.0, places=5)

    def test_lora_rank_mismatch_still_flagged_sl007(self) -> None:
        la = self.root / "la.safetensors"
        lb = self.root / "lb.safetensors"
        write_safetensors(la, {"m.lora_A.weight": ("F32", (2, 3), [1.0] * 6), "m.lora_B.weight": ("F32", (3, 2), [1.0] * 6)})
        write_safetensors(lb, {"m.lora_A.weight": ("F32", (4, 3), [1.0] * 12), "m.lora_B.weight": ("F32", (3, 4), [1.0] * 12)})
        rep = validate_recipe_preflight({"method": "lora", "donors": [str(la), str(lb)]})
        self.assertFalse(rep.passed)
        self.assertIn("SL007", {f.rule_id for f in rep.findings})


class TestExportFidelity(unittest.TestCase):
    def test_slerp_export_always_has_base_model(self) -> None:
        y = export_mergekit_yaml({"method": "slerp", "donors": ["a", "b"], "parameters": {"t": 0.3}})
        self.assertIn("merge_method: slerp\nbase_model: a\n", y)
        y2 = export_mergekit_yaml({"method": "slerp", "donors": ["a", "b"], "base_model": "b"})
        self.assertIn("base_model: b", y2)
        self.assertIn("donors[0] as the t=0 endpoint", y2)

    def test_ties_export_disables_int8_mask_for_fidelity(self) -> None:
        for m in ("ties", "dare_ties"):
            y = export_mergekit_yaml({"method": m, "donors": ["a", "b"], "base_model": "base"})
            self.assertIn("int8_mask: false", y)
            self.assertIn("normalize: true", y)

    def test_lora_export_warns(self) -> None:
        y = export_mergekit_yaml({"method": "lora", "donors": ["la", "lb"]})
        self.assertIn("no LoRA-adapter merge method", y)

    def test_ollama_export_warns_about_gguf_conversion(self) -> None:
        m = export_ollama_modelfile({"method": "slerp", "donors": ["a", "b"]})
        self.assertIn("Ollama does NOT load raw .safetensors", m)
        self.assertIn("convert_hf_to_gguf.py", m)
        self.assertIn("FROM ./model.gguf", m)
        m2 = export_ollama_modelfile({"method": "slerp", "donors": ["a", "b"]}, gguf_path="./spliced.safetensors")
        self.assertIn("looks like a safetensors file", m2)


if __name__ == "__main__":
    unittest.main()
