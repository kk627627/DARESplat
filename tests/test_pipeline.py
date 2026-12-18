"""Isolated CUDA round trip with generated COLMAP input and no network access."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / name), *map(str, args)], check=True)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for end-to-end training")
class PipelineTests(unittest.TestCase):
    def test_train_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "toy"
            model = Path(tmp) / "model"
            run_script("scripts/make_toy_scene.py", data)
            run_script("train.py", "-s", data, "-m", model, "--smoke", "--quiet")
            self.assertFalse((data / "sparse/0/points3D.ply").exists())
            self.assertTrue((model / "point_cloud/iteration_96/point_cloud.ply").is_file())
            log = json.loads((model / "training.json").read_text())
            self.assertEqual(log["counts"]["statistics_updates"], 19)
            self.assertEqual(log["counts"]["backwards"], 96)
            self.assertEqual(log["counts"]["attribute_backwards"], 3)
            self.assertEqual([w["end"] for w in log["windows"]], [32, 64, 96])
            renamed = Path(tmp) / "moved-data"
            data.rename(renamed)
            run_script("evaluate.py", "-s", renamed, "-m", model, "--skip-lpips", "--save-images")
            out = model / "evaluation/iteration_96"
            result = json.loads((out / "results.json").read_text())
            self.assertGreater(result["PSNR"], 0)
            self.assertEqual(result["test_views"], 2)
            self.assertNotIn("LPIPS", result)
            self.assertEqual(len(list((out / "renders").glob("*.png"))), 2)


if __name__ == "__main__":
    unittest.main()
