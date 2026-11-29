"""Measure OWLv2 building detections across Stage 2 tiling settings."""

import argparse
import csv
from itertools import product
from pathlib import Path
import sys
from time import perf_counter

import torch
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from pipeline import config
from pipeline.geometry import nms_and_pad_boxes, suppress_duplicate_outlines
from pipeline.images import find_image
from pipeline.stage2 import CHECKPOINTS, detect_region, detection_regions


def load_segmenter():
    try:
        from pipeline.sam2_roofs import SAM2_CHECKPOINT, segment_with_model
        from transformers import Sam2Model, Sam2Processor

        processor = Sam2Processor.from_pretrained(SAM2_CHECKPOINT, local_files_only=True)
        model = Sam2Model.from_pretrained(SAM2_CHECKPOINT, local_files_only=True).to(config.DEVICE).eval()
    except (ImportError, OSError) as error:
        print(f"SAM unavailable, leaving after_outline_nms blank. {error}", file=sys.stderr)
        return None

    def segment(image, prompts):
        return segment_with_model(image, prompts, config.DEVICE, processor, model)

    return segment


@torch.inference_mode()
def measure(image, tile_size, overlap, threshold, processor, model, segment):
    start = perf_counter()
    regions = list(detection_regions(*image.size, tile_size, overlap))
    boxes, scores = [], []
    for region in regions:
        detections = detect_region(image, region, "an overhead image of a building",
                                   processor, model, "owlv2", threshold)
        for box, score in detections:
            boxes.append(box)
            scores.append(score)
    retained = nms_and_pad_boxes(boxes, scores, *image.size, iou_threshold=config.STAGE2_NMS_IOU_THRESHOLD)
    after_outline = None
    if segment is not None:
        outlines = segment(image, [boxes[i] for i, _ in retained])
        candidates = [
            {"score": round(scores[i], 4),
             "rotated_corners": [[round(float(x), 2), round(float(y), 2)] for x, y in corners]}
            for (i, _), (corners, _, _) in zip(retained, outlines, strict=True)
        ]
        after_outline = len(suppress_duplicate_outlines(candidates, config.STAGE2_OUTLINE_IOU_THRESHOLD))
    return len(regions) - 1, len(boxes), len(retained), after_outline, round(perf_counter() - start, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-sizes", nargs="+", type=int, default=[0, 256, 384, 512, 640, 768, 1024])
    parser.add_argument("--overlaps", nargs="+", type=float, default=[0.10, 0.20, 0.25, 0.30, 0.40, 0.50])
    parser.add_argument("--pairs", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=ROOT / "scripts" / "tiling_results.csv")
    parser.add_argument("--threshold", type=float, default=config.STAGE2_BOX_THRESHOLD)
    args = parser.parse_args()
    if any(size < 0 for size in args.tile_sizes) or any(not 0 <= overlap < 1 for overlap in args.overlaps):
        parser.error("Tile sizes must be nonnegative and overlaps must be in [0, 1).")
    if not 0 <= args.threshold <= 1:
        parser.error("Threshold must be in [0, 1].")

    checkpoint = CHECKPOINTS["owlv2"]
    processor = AutoProcessor.from_pretrained(checkpoint)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(checkpoint).to(config.DEVICE).eval()
    segment = load_segmenter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["tile_size", "overlap", "pair_id", "num_tiles", "raw_proposals",
                         "after_box_nms", "after_outline_nms", "elapsed_seconds"])
        for pair_id in args.pairs:
            with Image.open(find_image(ROOT / config.IMAGE_DIR, "before", pair_id)) as source:
                image = source.convert("RGB")
            for tile_size, overlap in product(args.tile_sizes, args.overlaps):
                counts = measure(image, tile_size, overlap, args.threshold, processor, model, segment)
                writer.writerow([tile_size, overlap, pair_id, *counts])
                handle.flush()


if __name__ == "__main__":
    main()
