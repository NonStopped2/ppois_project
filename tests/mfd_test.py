"""No downloads, lecture files or ONNX weights required."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_mfd as mfd


class DetectionTests(unittest.TestCase):
    def test_letterbox_rgb_and_odd_padding(self):
        image = np.full((301, 768, 3), (0, 0, 255), np.uint8)
        tensor, transform = mfd.letterbox(image)
        self.assertEqual(transform, (0, 233, 768, 301))
        self.assertEqual(tensor.shape, (1, 3, 768, 768))
        np.testing.assert_allclose(tensor[0, :, 233, 0], [1, 0, 0])
        np.testing.assert_allclose(tensor[0, :, 232, 0], [114/255] * 3)

    def test_inverse_mapping_nms_and_clipping(self):
        output = np.array([[300, 240, 100, 40, .1, .95],
                           [301, 240, 100, 40, .8, .1],
                           [10, 200, 30, 20, .7, .2],
                           [32, 90, 15, 20, .9, .1],
                           [400, 450, 15, 20, .2, .1],
                           [np.nan, 380, 15, 20, .7, .1],
                           [60, 315, -1, 20, .9, .1]], dtype=np.float32).T[None]
        boxes = mfd.decode(output, (0, 192, 768, 384), (1536, 768), .25)
        self.assertEqual([(b["stage"], b["bounds"]) for b in boxes],
                         [("isolated", [500, 56, 200, 80]), ("embedding", [0, 0, 50, 36])])

    def test_different_raster_scales_round_outward(self):
        self.assertEqual(mfd.rescale([1, 2, 3, 5], [8, 8], [12, 14]), [1, 3, 5, 10])

    def test_connector_word_requires_clear_gaps_and_russian_ocr(self):
        from formula_connectors import split_bounds, split_proposals
        image = np.full((80, 460), 255, np.uint8)
        image[20:55, 10:180] = 0
        image[27:50, 201:247] = 0
        image[20:55, 277:443] = 0
        bounds = [10, 10, 433, 55]
        left, word, right = split_bounds(image, bounds, lambda _: "при")
        self.assertEqual(left, [10, 10, 170, 55])
        self.assertEqual(word, {"text": "при", "bounds": [201, 27, 46, 23]})
        self.assertEqual(right, [277, 10, 166, 55])
        for reading in ("", "x", "или?", "−", "и", "123", "|"):
            self.assertIsNone(split_bounds(image, bounds, lambda _: reading))
        # A disconnected panel edge should not hide the two blank gaps.
        frame = image.copy()
        frame[64, 15:430] = 0
        self.assertEqual(split_bounds(frame, bounds, lambda _: "при"), (left, word, right))
        self.assertEqual(frame[64, 200], 0)
        # A continuous fraction bar or baseline must veto the split.
        image[40, 10:443] = 0
        self.assertIsNone(split_bounds(image, bounds, lambda _: "или"))
        item = {"bounds": bounds, "crop": [5, 5, 443, 65]}
        modes, words = split_proposals(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR),
                                        {"geometry": [item]})
        self.assertEqual(modes["geometry"], [item])
        self.assertFalse(words)

    def test_wrong_export_rejected(self):
        with self.assertRaises(ValueError):
            mfd.decode(np.zeros((1, 100, 6)), (0, 0, 768, 768), (768, 768), .25)
        with self.assertRaises(ValueError):
            mfd.load_model(Path(__file__))

    def test_merge_and_score_do_not_double_count(self):
        first = {"bounds": [10, 5, 30, 20]}
        duplicate = {"bounds": [11, 5, 30, 20]}
        separate = {"bounds": [60, 5, 30, 20]}
        boxes = [first, duplicate, separate]
        self.assertEqual(mfd.deduplicate(boxes, .5), [first, separate])
        score = mfd.evaluate(boxes, [first["bounds"], [100, 5, 30, 20]])
        self.assertEqual(score["extra"], [1, 2])
        self.assertEqual(score["missed"], [1])
        self.assertEqual(mfd.evaluate(boxes, [])["extra"], [0, 1, 2])

    def test_reject_incompatible_reference(self):
        for size, box in [([21, 20], [0, 0, 5, 5]), ([20, 20], [0, 0, 21, 5]),
                          ([20, 20], [0, 0, 10, 0])]:
            with self.assertRaises(ValueError):
                mfd.validate_reference({"size": size, "boxes": [box]}, [20, 20])

    def test_one_inference_and_no_scores_without_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "1.json").write_text('{"rectified":[200,100],"regions":[]}', encoding="utf-8")
            cv2.imwrite(str(root / "1-rectified.png"), np.zeros((100, 200, 3), np.uint8))
            args = SimpleNamespace(regions=root, output=root / "report", model=None,
                                   reference=None, confidence=.25, prefer="geometry")
            model = Mock()
            model.run.return_value = [np.zeros((1, 6, 1))]
            with patch.object(mfd, "load_model", return_value=model):
                mfd.compare(args)
                with self.assertRaises(FileExistsError):
                    mfd.compare(args)
            model.run.assert_called_once()
            report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
            self.assertNotIn("summary", report)
            self.assertEqual(len(list(args.output.glob("*.png"))), 3)


if __name__ == "__main__":
    unittest.main()
