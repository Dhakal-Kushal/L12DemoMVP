from pathlib import Path
import argparse
import os
import sys

import torch
from PIL import Image

from pipeline import config
from pipeline.images import available_pair_ids, find_image
from pipeline.stage1 import run_stage1_clip
from pipeline.stage2 import run_stage2_owlv2
from pipeline.stage3 import run_stage3_anomalydino
from pipeline.stage4 import run_damage_grading


def prompt_pair_id(parser: argparse.ArgumentParser) -> int:
    try:
        pair_ids = available_pair_ids(config.IMAGE_DIR)
    except FileNotFoundError:
        pair_ids = []
    if not pair_ids:
        parser.error(f"No complete before/after image pairs found in '{config.IMAGE_DIR}'.")

    choices = ", ".join(map(str, pair_ids))
    default = config.PAIR_ID if config.PAIR_ID in pair_ids else None
    default_hint = f" [default: {default}]" if default is not None else ""
    while True:
        try:
            answer = input(f"Select image pair ({choices}){default_hint}: ").strip()
        except EOFError:
            parser.error("No image pair selected. Pass --pair to select a pair explicitly.")
        if not answer and default is not None:
            return default
        try:
            pair_id = int(answer)
        except ValueError:
            pair_id = None
        if pair_id in pair_ids:
            return pair_id
        print(f"Choose an available pair ID: {choices}.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Detect buildings and grade visible damage in an aligned image pair.")
    parser.add_argument("--pair", type=int, help="Image pair number. Omit to choose in the terminal.")
    parser.add_argument("--skip-anomaly", action="store_true", help="Skip the Stage 3 heatmap and run damage grading")
    parser.add_argument("--shared-bank", action="store_true", help="Fit one normal bank from before-image crops")
    parser.add_argument("--references", type=Path, help="Fit a shared bank from undamaged PNG crops")
    args = parser.parse_args()
    if args.skip_anomaly and (args.references or args.shared_bank):
        parser.error("Reference selection requires Stage 3.")
    if args.pair is not None and args.pair < 0:
        parser.error("--pair must be nonnegative")
    if args.pair is not None:
        config.PAIR_ID = args.pair
    elif sys.stdin.isatty():
        config.PAIR_ID = prompt_pair_id(parser)
    for directory in (config.IMAGE_DIR, config.OUTPUT_DIR, config.STAGE2_OUTPUT_DIR):
        os.makedirs(directory, exist_ok=True)
    if not 0.0 <= config.STAGE2_BOX_THRESHOLD <= 1.0:
        raise ValueError("STAGE2_BOX_THRESHOLD must be between 0.0 and 1.0.")

    device = torch.device(config.DEVICE)
    print(f"Pipeline device: {device}")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Set DEVICE = "cpu" to run locally.')
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {config.DEVICE}")

    before_path = find_image(config.IMAGE_DIR, "before", config.PAIR_ID)
    after_path = find_image(config.IMAGE_DIR, "after", config.PAIR_ID)
    with Image.open(before_path) as image:
        before_img = image.convert("RGB")
    with Image.open(after_path) as image:
        after_img = image.convert("RGB")

    user_query = input("Enter target query for Stage 1 & 2 (e.g., 'an overhead image of a building'): ").strip()
    if not user_query:
        user_query = "an overhead image of a building"

    if not run_stage1_clip(before_img, after_img, before_path, after_path, user_query):
        print("Stage 1 Verdict: NOT USABLE. Stopping pipeline.")
        sys.exit(0)
    print("Stage 1 Verdict: USABLE. Proceeding to Stage 2.")
    boxes_path = run_stage2_owlv2(before_img, after_img, before_path, after_path, user_query)
    if not args.skip_anomaly:
        run_stage3_anomalydino(boxes_path, config.STAGE3_OUTPUT_DIR, config.DEVICE,
                               shared_bank=args.shared_bank, reference_dir=args.references)
    run_damage_grading(boxes_path, config.STAGE4_OUTPUT_DIR, config.DEVICE)


if __name__ == "__main__":
    main()
