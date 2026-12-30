"""Lite-edition tests: core CLI still works, Pro-only methods and commands are refused, demo runs."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import splice_lab
from splice_lab.cli import main as cli_main
from splice_lab.demo import create_demo_checkpoints
from splice_lab.safetensors_io import read_all_tensors

PRO_URL = "https://meitzcraft7.gumroad.com/l/sxjmqq"


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli_main(argv)
    return code, out.getvalue(), err.getvalue()


class TestLiteEdition(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ckpts = create_demo_checkpoints(self.root / "ck")

    def tearDown(self):
        self._tmp.cleanup()

    def recipe(self, method, name, **extra):
        out = self.root / (name + ".safetensors")
        rec = {"method": method, "donors": [self.ckpts["donor_a"], self.ckpts["donor_b"]],
               "output": str(out)}
        if method in ("linear", "task_arithmetic"):
            rec["base_model"] = self.ckpts["base"] if method == "task_arithmetic" else None
            if rec["base_model"] is None:
                del rec["base_model"]
        rec.update(extra)
        p = self.root / (name + ".json")
        p.write_text(json.dumps(rec), encoding="utf-8")
        return p, out

    def test_version_is_1_1_0(self):
        self.assertEqual(splice_lab.__version__, "1.1.0")

    def test_lite_methods_splice_and_match_each_other_deterministically(self):
        for method in ("linear", "slerp", "task_arithmetic"):
            p, out = self.recipe(method, method)
            code, _, err = run(["splice", str(p)])
            self.assertEqual(code, 0, (method, err))
            self.assertTrue(out.is_file(), method)
            first = out.read_bytes()
            code, _, err = run(["splice", str(p)])
            self.assertEqual(code, 0, (method, err))
            self.assertEqual(first, out.read_bytes(), method)

    def test_linear_average_is_the_mean_of_donors(self):
        p, out = self.recipe("linear", "avg", weights=[0.5, 0.5])
        code, _, err = run(["splice", str(p)])
        self.assertEqual(code, 0, err)
        _, a = read_all_tensors(self.ckpts["donor_a"])
        _, b = read_all_tensors(self.ckpts["donor_b"])
        _, m = read_all_tensors(out)
        key = "model.layers.0.self_attn.q_proj.weight"
        for x, y, z in zip(a[key], b[key], m[key]):
            self.assertAlmostEqual((x + y) / 2.0, z, places=5)

    def test_dry_run_writes_nothing_and_budget_refuses(self):
        p, out = self.recipe("slerp", "dry")
        code, _, err = run(["splice", str(p), "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertFalse(out.exists())
        code, _, _ = run(["splice", str(p), "--memory-budget-mb", "0.000001"])
        self.assertNotEqual(code, 0)
        self.assertFalse(out.exists())

    def test_pro_methods_fail_preflight_with_pro_link(self):
        for method in ("ties", "dare_linear", "dare_ties", "lora"):
            p, out = self.recipe(method, "pro_" + method)
            code, out_s, err = run(["validate", str(p), "--json"])
            self.assertNotEqual(code, 0, method)
            self.assertIn("SL008", out_s + err, method)
            self.assertIn(PRO_URL, out_s + err, method)
            code, _, _ = run(["splice", str(p)])
            self.assertNotEqual(code, 0, method)
            self.assertFalse(out.exists(), method)

    def test_pro_commands_and_report_options_are_refused(self):
        p, _ = self.recipe("linear", "opts")
        for argv in (["mcp"], ["verify", str(p)], ["optimize"],
                     ["validate", str(p), "--out-sarif", "x.sarif"],
                     ["validate", str(p), "--out-md=x.md"],
                     ["splice", str(p), "--write-step-summary"]):
            code, _, err = run(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("SpliceLab Pro", err)
            self.assertIn(PRO_URL, err)

    def test_init_writes_only_starter_recipe(self):
        d = self.root / "init"
        code, _, err = run(["init", "--dir", str(d)])
        self.assertEqual(code, 0, err)
        files = sorted(str(x.relative_to(d)) for x in d.rglob("*") if x.is_file())
        self.assertEqual(files, ["splice-recipe.json"])

    def test_demo_runs(self):
        code, out, err = run(["demo", "--out-dir", str(self.root / "demo"), "--json"])
        self.assertEqual(code, 0, err)
        json.loads(out)

    def test_export_recipe_mergekit(self):
        p, _ = self.recipe("slerp", "exp")
        code, out, err = run(["export-recipe", str(p), "--format", "mergekit"])
        self.assertEqual(code, 0, err)
        self.assertIn("slerp", out)

    def test_paid_modules_are_absent(self):
        for mod in ("splice_lab.mcp_server", "splice_lab.reports", "splice_lab.swarm", "splice_lab.verify"):
            self.assertIsNone(importlib.util.find_spec(mod), mod)


if __name__ == "__main__":
    unittest.main()
