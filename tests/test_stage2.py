from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from pipeline import config
from pipeline.prompts import expand_query
from pipeline.stage2 import detect_region


@pytest.mark.parametrize("distractors", [[], ["a tennis court", "a swimming pool"]])
@pytest.mark.parametrize("expand", [False, True])
def test_owlv2_prompts_and_detections(monkeypatch, distractors, expand):
    monkeypatch.setattr(config, "STAGE2_EXPAND_PROMPTS", expand)
    monkeypatch.setattr(config, "STAGE2_DISTRACTOR_QUERIES", distractors)
    query = "a building"
    targets = expand_query(query) if expand else [query]
    image = Image.new("RGB", (64, 64))
    processor = Mock()
    processor.return_value.to.return_value = {}
    result = {
        "boxes": torch.tensor([[1, 2, 20, 22], [3, 4, 30, 34], [5, 6, 40, 46]]),
        "scores": torch.tensor([0.75, 0.5, 0.25]),
    }
    if distractors:
        result["labels"] = torch.tensor([len(targets) + 1, len(targets) - 1, len(targets)])
    processor.post_process_object_detection.return_value = [result]

    detections = detect_region(image, (0, 0, 64, 64), query, processor, Mock(), "owlv2", 0.2)

    processor.assert_called_once_with(text=[targets + distractors], images=[image], return_tensors="pt")
    expected = list(zip(result["boxes"].tolist(), result["scores"].tolist()))
    assert detections == ([expected[1]] if distractors else expected)
