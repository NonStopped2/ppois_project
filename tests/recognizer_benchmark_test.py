"""Model-free tests for fixed-crop recognition scores."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recognizer_benchmark as benchmark
from full_photo_benchmark import match_fragments, norm


class RecognitionTest(unittest.TestCase):
    def test_decimal_precision_and_duplicate_queries(self):
        queries = ["8,2", "8,20", "8,200", "8,200", "8.20", ""]
        target = norm("18,20 + 8,200 + 8.200")
        self.assertEqual(match_fragments(queries, target, set()),
                         [False, False, True, False, False, False])

    def test_full_expression_precedes_its_own_substring(self):
        used = set()
        target = norm("f(x) = y, f(x)")
        self.assertEqual(match_fragments(["f(x)", "f(x)=y"], target, used), [True, True])
        self.assertEqual(match_fragments(["f(x)"], target, used), [False])
        self.assertEqual(match_fragments(["f(x)", "f(x)=y"], "f(x)=y", set()), [False, True])

    def test_scoring_preserves_indices_and_decimal_separator(self):
        self.assertEqual(benchmark.classify(r"a_{i}.", "aᵢ"), "exact")
        self.assertEqual(benchmark.classify(r"a_{i},", "aₙ"), "different")
        self.assertEqual(benchmark.classify("0.125", "0,125"), "different")
        self.assertEqual(benchmark.classify(r"\unknown{x}", "x"), "unparsed")

    def test_input_shape_padding_and_limits(self):
        arr = benchmark.prepare(Image.new("L", (20, 10), 255))
        self.assertEqual(arr.shape, (1, 1, 384, 384))
        self.assertEqual(arr.dtype, np.float32)
        self.assertLess(arr[0, 0, 0, 0], 0)
        self.assertGreater(arr[0, 0, 192, 192], 0)
        with self.assertRaises(ValueError):
            benchmark.prepare(Image.new("L", (1000, 1)))

    def test_reference_values_required(self):
        with self.assertRaises(ValueError):
            benchmark.strategies({"size": [40, 20]}, {"size": [40, 20],
                                 "boxes": [[0, 0, 10, 10]], "values": []})

    def test_shared_boxes_and_one_to_one_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(regions=root, report=root / "report.json",
                                   reference=root / "truth.json", reader="fake")
            Image.new("L", (60, 30), 255).save(root / "1-rectified.png")
            box = [0, 0, 10, 10]
            other = [30, 0, 10, 10]
            args.reference.write_text(json.dumps({"1": {"boxes": [box, other],
                                       "values": ["x", "y"], "size": [60, 30]}}))
            args.report.write_text(json.dumps({"slides": {"1": {"size": [60, 30],
                "predictions": {"geometry": [{"bounds": box}, {"bounds": box}],
                                "mfd": [{"bounds": other}]}}}}))
            reader = Mock(side_effect=["x", "y"])
            totals = benchmark.run(args, reader)["totals"]
            self.assertEqual(reader.call_count, 2)
            self.assertEqual(reader.call_args_list[0].args[0].size, (20, 20))
            self.assertEqual(totals["geometry"], dict(exact=1, missed=1, extra=1,
                                                       unparsed=0, different=0))
            self.assertEqual(totals["geometry_first"]["exact"], 2)
            self.assertEqual(totals["mfd_first"]["exact"], 2)


if __name__ == "__main__":
    unittest.main()
