import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from pipeline.sam2_roofs import mask_outline, segment_outlines


class SamOutlineTests(unittest.TestCase):
    @patch("pipeline.sam2_roofs.Sam2Model.from_pretrained")
    @patch("pipeline.sam2_roofs.Sam2Processor.from_pretrained")
    def test_segment_outlines_returns_full_resolution_masks(self, load_processor, load_model):
        image = Image.new("RGB", (40, 24))
        prompts = [[8, 4, 25, 17], [1, 1, 7, 8]]
        logits = torch.zeros(1, 2, 1, 4, 4)
        model = load_model.return_value.to.return_value.eval.return_value
        model.return_value.pred_masks = logits
        masks = torch.zeros(2, 1, 24, 40, dtype=torch.bool)
        masks[0, 0, 4:18, 8:26] = True
        masks[0, 0, 10, 14] = False
        processor = load_processor.return_value
        processor.post_process_masks.return_value = [masks]

        outlines = segment_outlines(image, prompts, "cpu")

        processor.post_process_masks.assert_called_once_with(logits, [[24, 40]])
        self.assertEqual(len(outlines), 2)
        for index, item in enumerate(outlines):
            self.assertIsInstance(item, tuple)
            corners, reason, mask = item
            self.assertEqual(len(corners), 4)
            self.assertEqual(reason, [None, "empty_mask"][index])
            self.assertEqual(mask.dtype, np.bool_)
            np.testing.assert_array_equal(mask, masks[index, 0].numpy())

    def test_rotated_mask_uses_original_image_coordinates(self):
        points = cv2.boxPoints(((130, 65), (50, 24), 32))
        mask = np.zeros((110, 220), np.uint8)
        cv2.fillConvexPoly(mask, points.round().astype(np.int32), 1)
        corners, reason = mask_outline(mask, [95, 40, 165, 90])
        self.assertIsNone(reason)
        # Corner ordering is arbitrary; each original corner should have a nearby match.
        distances = np.linalg.norm(points[:, None] - corners[None, :], axis=2)
        self.assertLess(distances.min(axis=1).max(), 2)

    def test_bad_masks_fall_back_to_unpadded_detector_box(self):
        mask = np.zeros((120, 120), np.uint8)
        prompt = [10, 20, 50, 60]
        expected = [[10, 20], [50, 20], [50, 60], [10, 60]]
        self.assertEqual(mask_outline(mask, prompt), (expected, "empty_mask"))
        mask[30, 15:35] = 1
        self.assertEqual(mask_outline(mask, prompt), (expected, "degenerate_mask"))
        mask[75:110, 70:100] = 1
        self.assertEqual(mask_outline(mask, prompt), (expected, "poor_prompt_overlap"))
