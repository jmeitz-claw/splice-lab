"""Round 3: checkpoint kind detection and deterministic memory sampling."""
import tempfile
import unittest
from pathlib import Path

from splice_lab.safetensors_io import resolve_checkpoint_kind, write_safetensors


class CheckpointKindTests(unittest.TestCase):
    def test_plain_safetensors_file_is_file_kind(self):
        d = Path(tempfile.mkdtemp())
        p = d / "model.safetensors"
        write_safetensors(p, {"w": ("F32", [2], [1.0, 2.0])})
        self.assertEqual(resolve_checkpoint_kind(p), "file")
        idx = d / "model.safetensors.index.json"
        idx.write_text("{}")
        self.assertEqual(resolve_checkpoint_kind(idx), "index")
        other = d / "weights.json"
        other.write_text("{}")
        self.assertEqual(resolve_checkpoint_kind(other), "index")
        self.assertEqual(resolve_checkpoint_kind(d), "sharded_dir")
        (d / "model.safetensors.index.json").unlink()
        self.assertEqual(resolve_checkpoint_kind(d), "single_dir")


if __name__ == "__main__":
    unittest.main()
