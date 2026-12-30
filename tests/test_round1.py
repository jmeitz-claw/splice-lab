"""Round 1 regression tests: stale staging cleanup, SL009 contiguity, measured memory, verify extensions."""
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from splice_lab import SpliceLabInputError
from splice_lab.demo import create_demo_checkpoints
from splice_lab.mcp_server import dispatch_tool, handle_jsonrpc_message
from splice_lab.safetensors_io import inspect_safetensors, read_all_tensors, write_safetensors
from splice_lab.splicer import cleanup_stale_staging, execute_splice, process_start_marker
from splice_lab.verify import verify_splice

ROOT = Path(__file__).resolve().parents[1]
D = None  # Synthetic fixtures created by VerifyExtensionTests.setUpClass


def _cli(*args):
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "splice_lab.cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


def _raw(path, header, payload):
    h = json.dumps(header, separators=(",", ":")).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + payload)


class StagingCleanupTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.out = self.d / "model.safetensors"

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def _spawn_writer(self, kill):
        marker = self.d / ("ready_%d" % kill)
        code = (
            "import os,sys,time\n"
            "sys.path.insert(0, %r)\n"
            "from splice_lab.splicer import process_start_marker\n"
            "m = process_start_marker(os.getpid())\n"
            "p = os.path.join(%r, '.model.safetensors.staging.%%d.%%s.deadbeef' %% (os.getpid(), m))\n"
            "open(p, 'wb').write(b'partial')\n"
            "open(%r, 'w').write(p)\n"
            "time.sleep(120)\n"
        ) % (str(ROOT), str(self.d), str(marker))
        proc = subprocess.Popen([sys.executable, "-c", code])
        for _ in range(500):
            if marker.exists() and marker.read_text():
                break
            time.sleep(0.02)
        staged = Path(marker.read_text())
        if kill:
            proc.send_signal(signal.SIGKILL)
            proc.wait()
        return proc, staged

    def test_killed_writer_staging_is_removed(self):
        proc, staged = self._spawn_writer(kill=True)
        self.assertTrue(staged.exists())
        removed = cleanup_stale_staging(self.out)
        self.assertIn(str(staged), removed)
        self.assertFalse(staged.exists())

    def test_live_writer_staging_is_kept_and_splice_succeeds(self):
        proc, staged = self._spawn_writer(kill=False)
        try:
            dead_proc, dead = self._spawn_writer(kill=True)
            a = self.d / "a.safetensors"
            b = self.d / "b.safetensors"
            write_safetensors(a, {"w": ("F32", [4], [1.0, 2.0, 3.0, 4.0])})
            write_safetensors(b, {"w": ("F32", [4], [2.0, 3.0, 4.0, 5.0])})
            res = execute_splice({"method": "linear", "donors": [str(a), str(b)], "output": str(self.out)})
            self.assertTrue(res.passed)
            self.assertTrue(staged.exists(), "live writer's staging file must not be touched")
            self.assertFalse(dead.exists(), "killed writer's staging file should be cleaned by the splice")
            self.assertTrue(any("stale staging" in w for w in res.warnings))
        finally:
            proc.kill()
            proc.wait()

    def test_reused_pid_with_different_start_marker_is_stale(self):
        me = os.getpid()
        mine = process_start_marker(me)
        self.assertIsNotNone(mine)
        reused = self.d / (".model.safetensors.staging.%d.L1.0123abcd" % me)
        live = self.d / (".model.safetensors.staging.%d.%s.0123abcd" % (me, mine))
        legacy = self.d / (".model.safetensors.staging.%d.0123abcd" % me)
        other_output = self.d / ".other.safetensors.staging.999999.L1.0123abcd"
        for f in (reused, live, legacy, other_output):
            f.write_bytes(b"x")
        cleanup_stale_staging(self.out)
        self.assertFalse(reused.exists())
        self.assertTrue(live.exists())
        self.assertTrue(legacy.exists(), "legacy name with a live pid is assumed live")
        self.assertTrue(other_output.exists(), "staging files of other outputs are not ours to judge here")


class ContiguityTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_hole_between_tensors_rejected(self):
        p = self.d / "hole.safetensors"
        _raw(p, {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                 "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}, b"\0" * 12)
        with self.assertRaises(SpliceLabInputError) as cm:
            inspect_safetensors(p)
        self.assertIn("SL009", str(cm.exception))
        self.assertIn("hole", str(cm.exception))

    def test_trailing_bytes_rejected(self):
        p = self.d / "trail.safetensors"
        _raw(p, {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}, b"\0" * 9)
        with self.assertRaises(SpliceLabInputError) as cm:
            inspect_safetensors(p)
        self.assertIn("SL009", str(cm.exception))
        self.assertIn("trailing", str(cm.exception))
        r = _cli("inspect", p)
        self.assertNotEqual(r.returncode, 0)

    def test_zero_size_tensors_accepted(self):
        p = self.d / "zero.safetensors"
        _raw(p, {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
                 "empty": {"dtype": "F32", "shape": [0, 3], "data_offsets": [4, 4]},
                 "z": {"dtype": "U8", "shape": [0], "data_offsets": [4, 4]},
                 "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}, b"\0" * 12)
        info = inspect_safetensors(p)
        self.assertEqual(info.tensors["empty"].numel, 0)
        p2 = self.d / "only_empty.safetensors"
        _raw(p2, {"e": {"dtype": "F16", "shape": [0], "data_offsets": [0, 0]}}, b"")
        self.assertEqual(inspect_safetensors(p2).tensors["e"].numel, 0)


class MeasuredMemoryTests(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.a = self.d / "a.safetensors"
        self.b = self.d / "b.safetensors"
        n = 200_000
        write_safetensors(self.a, {"w": ("F32", [n], [0.5 + (i % 7) * 0.01 for i in range(n)])})
        write_safetensors(self.b, {"w": ("F32", [n], [0.6 + (i % 5) * 0.01 for i in range(n)])})

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_measured_reported_and_estimate_covers_it(self):
        out = self.d / "o.safetensors"
        res = execute_splice({"method": "linear", "donors": [str(self.a), str(self.b)], "output": str(out)})
        self.assertTrue(res.passed)
        m = res.to_dict()["memory_measured"]
        self.assertGreater(m["measured_peak_bytes"], 0)
        self.assertGreaterEqual(res.memory_estimate["estimated_peak_ram_bytes"], m["measured_peak_bytes"])

    def test_budget_enforced_against_measured_during_write(self):
        # Deterministic: inject a fake current-RSS sampler. It reports a 10 MiB baseline until the
        # first tensor has been written, then 60 MiB, so the measured growth is exactly 50 MiB.
        import splice_lab.splicer as sp
        out = self.d / "o.safetensors"
        write_safetensors(out, {"w": ("F32", [1], [9.0])})
        good = out.read_bytes()
        state = {"calls": 0}

        def fake_rss():
            state["calls"] += 1
            return (10 if state["calls"] <= 1 else 60) * 1024 * 1024

        orig_est = sp.estimate_splice_memory
        orig_sampler = sp._RSS_SAMPLER_OVERRIDE
        sp.estimate_splice_memory = lambda *a, **k: dict(orig_est(*a, **k), estimated_peak_ram_mb=0.001)
        try:
            sp._RSS_SAMPLER_OVERRIDE = fake_rss
            with self.assertRaises(SpliceLabInputError) as cm:
                execute_splice({"method": "linear", "donors": [str(self.a), str(self.b)], "output": str(out)},
                               memory_budget_mb=20.0)
            self.assertIn("Measured peak memory", str(cm.exception))
            self.assertEqual(out.read_bytes(), good, "previous output must survive a budget abort")
            self.assertFalse(list(self.d.glob(".o.safetensors.staging.*")))
            # Same fake growth under a budget above 50 MiB passes and publishes.
            state["calls"] = 0
            ok = execute_splice({"method": "linear", "donors": [str(self.a), str(self.b)], "output": str(out)},
                                memory_budget_mb=80.0)
            self.assertTrue(ok.passed)
            self.assertNotEqual(out.read_bytes(), good)
        finally:
            sp._RSS_SAMPLER_OVERRIDE = orig_sampler
            sp.estimate_splice_memory = orig_est

class VerifyExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global D
        cls.d = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, str(cls.d), True)
        cls.ck = create_demo_checkpoints(cls.d / "ck")
        D = cls.d / "derived"
        D.mkdir()
        write_safetensors(D / "gpt2_coder.safetensors", {
            "w": ("F32", [4], [1.0, 2.0, 3.0, 4.0]),
            "b": ("F32", [2], [0.5, -1.0]),
        })
        write_safetensors(D / "gpt2_reasoner.safetensors", {
            "w": ("F32", [4], [2.0, 1.5, 4.0, 3.0]),
            "b": ("F32", [2], [1.0, -0.5]),
        })

    def test_lora_merge_is_rederived(self):
        out = self.d / "lora_out.safetensors"
        rec = {"method": "lora", "donors": [{"path": self.ck["lora_a"], "weight": 0.5, "alpha": 16},
                                            {"path": self.ck["lora_b"], "weight": 0.5, "alpha": 16}],
               "parameters": {"lora_method": "ties", "density": 0.6, "output_alpha": 16}, "output": str(out)}
        self.assertTrue(execute_splice(rec).passed)
        v = verify_splice(rec)
        self.assertTrue(v["ok"], v)
        self.assertGreater(v["tensors_checked"], 0)
        info, data = read_all_tensors(out)
        name = sorted(n for n in data if "lora_B" in n)[0]
        vals = list(data[name])
        vals[0] += 0.25
        write_safetensors(out, {k: (info.tensors[k].dtype, list(info.tensors[k].shape), (vals if k == name else list(data[k]))) for k in data})
        v2 = verify_splice(rec)
        self.assertFalse(v2["ok"])
        self.assertGreaterEqual(v2["mismatch_count"], 1)

    def _pair(self, method):
        out = self.d / (method + ".safetensors")
        rec = {"method": method, "donors": [{"path": str(D / "gpt2_coder.safetensors"), "weight": 0.4},
                                           {"path": str(D / "gpt2_reasoner.safetensors"), "weight": 0.6}],
               "output": str(out)}
        if method == "slerp":
            rec["donors"] = [str(D / "gpt2_coder.safetensors"), str(D / "gpt2_reasoner.safetensors")]
            rec["parameters"] = {"t": 0.3}
        return rec, out

    def test_independent_check_linear_and_slerp(self):
        for method in ("linear", "slerp"):
            rec, out = self._pair(method)
            self.assertTrue(execute_splice(rec).passed)
            v = verify_splice(rec)
            self.assertTrue(v["ok"], v)
            ic = v["independent_check"]
            self.assertTrue(ic["performed"])
            self.assertGreater(ic["tensors_checked"], 0)
            self.assertEqual(ic["mismatch_count"], 0)

    def test_independent_check_catches_wrong_merge_even_if_shared_code_agrees(self):
        rec, out = self._pair("linear")
        self.assertTrue(execute_splice(rec).passed)
        # Replace output with the 50/50 merge: differs from the declared 0.4/0.6 recipe.
        other = dict(rec, donors=[{"path": str(D / "gpt2_coder.safetensors"), "weight": 0.5},
                                  {"path": str(D / "gpt2_reasoner.safetensors"), "weight": 0.5}])
        self.assertTrue(execute_splice(other, output_path=out).passed)
        v = verify_splice(rec)
        self.assertFalse(v["ok"])
        self.assertGreater(v["independent_check"]["mismatch_count"], 0)

    def test_mcp_verify_matches_cli(self):
        rec, out = self._pair("slerp")
        self.assertTrue(execute_splice(rec).passed)
        rp = self.d / "r.json"
        rp.write_text(json.dumps(rec))
        cli = _cli("verify", rp, "--json")
        mcp = dispatch_tool("splice_verify", {"recipe": rec})
        self.assertEqual(cli.returncode, 0)
        self.assertEqual(json.loads(cli.stdout)["ok"], mcp["ok"])
        self.assertEqual(json.loads(cli.stdout)["output_tensor_manifest_sha256"], mcp["output_tensor_manifest_sha256"])
        listed = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertIn("splice_verify", [t["name"] for t in listed["result"]["tools"]])
        shutil.copy(D / "gpt2_coder.safetensors", out)
        self.assertFalse(dispatch_tool("splice_verify", {"recipe": rec})["ok"])
        with self.assertRaises(Exception):
            dispatch_tool("splice_verify", {"recipe": "nope"})


if __name__ == "__main__":
    unittest.main()
