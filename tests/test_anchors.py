from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "yolo-cluster-anchors.py"
FIXTURE = ROOT / "examples" / "voc"
tool = runpy.run_path(str(SCRIPT))


class AnchorTests(unittest.TestCase):
    def test_k_one_updates_before_stopping(self):
        for seed in (0, 1, 10):
            centers = tool["kmeans"]([[1, 2], [4, 5]], 1, seed=seed)
            np.testing.assert_array_equal(centers, [[2.5, 3.5]])

    def test_repeated_sizes_keep_their_weight(self):
        boxes = [[1, 2], [1, 2], [10, 20]]
        np.testing.assert_array_equal(tool["kmeans"](boxes, 1), [[1, 2]])
        with self.assertRaisesRegex(ValueError, "distinct"):
            tool["kmeans"](boxes, 3)

    def test_tied_centers_do_not_empty_a_cluster(self):
        scores = np.array([[1, 1, 1], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]])
        np.testing.assert_array_equal(tool["_assign"](scores), [0, 2, 1])

    def test_non_square_image_and_iou(self):
        boxes = tool["load_dataset"](FIXTURE)
        np.testing.assert_allclose(boxes * 400, [[40, 40], [60, 60], [200, 100], [240, 120]])
        centers = tool["kmeans"](boxes, 2, seed=0)
        np.testing.assert_allclose(centers[centers[:, 0].argsort()] * 400,
                                   [[50, 50], [220, 110]])
        expected = (1600/2500 + 2500/3600 + 20000/24200 + 24200/28800) / 4
        self.assertAlmostEqual(tool["avg_iou"](boxes, centers), expected)
        np.testing.assert_allclose(tool["iou"]([2, 3], [[3, 2], [2, 3]]), [0.5, 1])

    def test_invalid_coordinates_are_reported_with_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "no annotated boxes"):
                tool["load_dataset"](folder)
            sample = (FIXTURE / "shapes.xml").read_text()
            for invalid in ("5", "3", "201", "nan"):
                (Path(folder) / "bad.xml").write_text(
                    sample.replace("<xmax>25", "<xmax>" + invalid))
                with self.assertRaisesRegex(ValueError, r"bad.xml: invalid box at object 1"):
                    tool["load_dataset"](folder)

    def test_invalid_input_and_iteration_limit(self):
        for value in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                tool["kmeans"]([[1, value]], 1)
        with self.assertRaisesRegex(RuntimeError, "stabilize"):
            tool["kmeans"]([[1, 1], [2, 2]], 1, max_iter=1)

    def test_reproducible_cli(self):
        command = [sys.executable, SCRIPT, FIXTURE, "-k", "2", "--size", "400", "--seed", "0"]
        output = subprocess.check_output(command, text=True)
        self.assertEqual(output, subprocess.check_output(command, text=True))
        self.assertIn("Mean best IoU: 0.7503", output)


if __name__ == "__main__":
    unittest.main()
