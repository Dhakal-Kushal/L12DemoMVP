"""Score each Stage 2 after-building crop against its matching before crop."""

from typing import Sequence

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
import numpy as np
import torch

from . import config
from .heatmaps import project_anomaly, render_heatmap
from .stage2_inputs import ROOT, latest_stage2_export, load_source_images, read_stage2_export


ENCODER = "vit_small_patch14_dinov2"
IMAGE_SIZE = (252, 252)
MIN_FOOTPRINT_FRACTION = 0.25


def crop_bounds(bbox: Sequence[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = bbox
    if not all(math.isfinite(value) for value in bbox) or xmin >= xmax or ymin >= ymax:
        raise ValueError(f"Invalid Stage 2 bounding box: {bbox}")
    width, height = size
    bounds = (
        max(0, math.floor(xmin)), max(0, math.floor(ymin)),
        min(width, math.ceil(xmax)), min(height, math.ceil(ymax)),
    )
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError(f"Stage 2 bounding box lies outside the image: {bbox}")
    return bounds


def square_bounds(bounds: tuple[int, int, int, int], size: tuple[int, int]) -> tuple[int, int, int, int]:
    # The encoder resizes to a fixed square, so square crops avoid distortion.
    xmin, ymin, xmax, ymax = bounds
    width, height = size
    side = max(xmax - xmin, ymax - ymin)
    if side > min(width, height):
        return bounds
    x0 = min(max(0, xmin - (side - (xmax - xmin)) // 2), width - side)
    y0 = min(max(0, ymin - (side - (ymax - ymin)) // 2), height - side)
    return (x0, y0, x0 + side, y0 + side)


def center_square(image: Image.Image) -> Image.Image:
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    return image.crop((left, top, left + side, top + side))


def scoring_region(box: dict) -> tuple[str, list[tuple[float, float]]]:
    xmin, ymin, xmax, ymax = box["bbox_xyxy"]
    corners = np.asarray(box.get("rotated_corners", []), dtype=np.float64)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError(f"Invalid Stage 2 rotated corners for box {box['box_id']}.")
    xs, ys = corners.T
    area = 0.5 * abs(np.dot(xs, np.roll(ys, 1)) - np.dot(ys, np.roll(xs, 1)))
    if area < MIN_FOOTPRINT_FRACTION * (xmax - xmin) * (ymax - ymin):
        return "box", [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]
    return "footprint", [tuple(point) for point in corners.tolist()]


def region_mask(polygon: list[tuple[float, float]], crop_box: Sequence[int], shape: tuple[int, int]) -> np.ndarray:
    x0, y0, x1, y1 = crop_box
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in polygon], fill=255)
    mask = np.asarray(mask.resize(shape[::-1], Image.Resampling.NEAREST)) > 0
    return mask if mask.any() else np.ones(shape, dtype=bool)


def mean_top1p(values: np.ndarray) -> float:
    # Matches AnomalyDINO's image score: the mean of the highest 1% of values.
    count = max(int(values.size * 0.01), 1)
    return float(np.sort(values, axis=None)[-count:].mean())


def run_stage3_anomalydino(
    boxes_path: Path | str, output_dir: Path | str, device: str | torch.device, *,
    shared_bank: bool = False, reference_dir: Path | None = None,
    display_range: Sequence[float] | None = None, mask_roofs: bool = True,
) -> Path:
    if config.STAGE3_MASK_SOURCE not in ("polygon", "sam_mask"):
        raise ValueError("STAGE3_MASK_SOURCE must be 'polygon' or 'sam_mask'.")
    if display_range is not None:
        low, high = map(float, display_range)
        if not np.isfinite([low, high]).all() or not 0 <= low < high:
            raise ValueError("Display range must contain finite values with 0 <= low < high.")
    metadata = read_stage2_export(boxes_path)
    run_id, pair_id = metadata["run_id"], metadata["pair_id"]
    run_dir = Path(output_dir) / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run already exists: {run_dir}. Use --output with a different directory to rerun Stage 3.")
    before, after = metadata["before"], metadata["after"]
    boxes = after["boxes"]
    (before_path, before_img), (after_path, after_img) = load_source_images(metadata)

    print(f"Run: {run_id}")
    print(f"\n--- STAGE 3: ANOMALYDINO (Pair {pair_id}) ---")
    if not boxes:
        print("Stage 2 exported zero boxes. Nothing to score.")
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run with --device cpu.')

    if boxes:
        from anomalib.models.image.anomaly_dino.lightning_model import AnomalyDINO
        from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel

        model = AnomalyDINOModel(
            num_neighbours=1, encoder_name=ENCODER, masking=False, coreset_subsampling=False
        ).to(device)
        preprocess = AnomalyDINO.configure_pre_processor(image_size=IMAGE_SIZE).to(device)

    def tensor(image: Image.Image) -> torch.Tensor:
        rgb = torch.from_numpy(np.array(image.convert("RGB")))
        return preprocess(rgb.permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0)

    shared = shared_bank or reference_dir is not None
    reference_sources = []
    if shared and boxes:
        model.train()
        model.feature_encoder.eval()
        with torch.inference_mode():
            if reference_dir is None:
                if before_path == after_path:
                    raise ValueError("The after image cannot supply normal references.")
                for box in boxes:
                    bounds = crop_bounds(box["bbox_xyxy"], before_img.size)
                    model(tensor(before_img.crop(square_bounds(bounds, before_img.size))))
                    reference_sources.append(f"{before_path.as_posix()}#box_{box['box_id']}")
            else:
                paths = sorted(path for path in Path(reference_dir).iterdir()
                               if path.is_file() and path.suffix.lower() == ".png")
                if not paths:
                    raise ValueError(f"No reference PNGs found in {reference_dir}")
                for path in paths:
                    if path.resolve() == after_path:
                        raise ValueError("The after image cannot supply normal references.")
                    with Image.open(path) as image:
                        model(tensor(center_square(image)))
                    reference_sources.append(path.resolve().as_posix())
            model.fit()
            model.eval()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir()
    results = []
    scene_map = np.zeros((after_img.height, after_img.width), dtype=np.float32)
    coverage = np.zeros(scene_map.shape, dtype=bool)
    with torch.inference_mode():
        for box in boxes:
            box_id = box["box_id"]
            geometry = {"bbox_xyxy": box["bbox_xyxy"], "rotated_corners": box.get("rotated_corners")}
            try:
                crop_box = crop_bounds(box["bbox_xyxy"], after_img.size)
                if shared:
                    crop_box = square_bounds(crop_box, after_img.size)
                    region, polygon = scoring_region(box)
                crop = after_img.crop(crop_box)
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                results.append({**geometry, "box_id": box_id, "status": "failed", "error": str(error)})
                print(f"Box {box_id}: failed crop: {error}")
                continue

            try:
                if not shared:
                    model.embedding_store.clear()
                    model.memory_bank = model.memory_bank.new_empty(0)
                    model.train()
                    model.feature_encoder.eval()
                    model(tensor(before_img.crop(crop_box)))
                    model.fit()
                    model.eval()
                result = model(tensor(crop))
                score = float(result.pred_score.item())
                anomaly_map = result.anomaly_map.cpu().numpy().squeeze()
                if not math.isfinite(score) or not np.isfinite(anomaly_map).all():
                    raise ValueError("AnomalyDINO returned non-finite values.")
            except torch.OutOfMemoryError:
                raise
            except (ValueError, RuntimeError) as error:
                results.append({**geometry, "box_id": box_id, "status": "failed", "error": str(error)})
                print(f"Box {box_id}: failed assessment: {error}")
                continue

            detail = {}
            if shared:
                detail = {"unmasked_anomaly_score": score, "scoring_region": region}
                score = mean_top1p(anomaly_map[region_mask(polygon, crop_box, anomaly_map.shape)])
                crop_name = f"box_{box_id}_after.png"
                overlay_name = f"box_{box_id}_overlay.png"
                crop.save(run_dir / crop_name)
                heat = Image.fromarray((np.clip(anomaly_map, 0, 1) * 255).astype(np.uint8))
                heat = ImageOps.colorize(heat, black="#111126", white="#fff12c", mid="#d04518")
                overlay = Image.blend(crop, heat.resize(crop.size, Image.Resampling.BILINEAR), 0.45)
                ImageDraw.Draw(overlay).polygon([(x - crop_box[0], y - crop_box[1])
                                                  for x, y in polygon], outline="cyan", width=2)
                overlay.save(run_dir / overlay_name)
                detail.update(after_crop=crop_name, anomaly_overlay=overlay_name)

            map_name = f"building_{box_id}_anomaly.npy"
            np.save(run_dir / map_name, anomaly_map)
            mask = None
            if mask_roofs and config.STAGE3_MASK_SOURCE == "sam_mask" and box.get("mask_path"):
                try:
                    mask = np.load(Path(boxes_path).parent / box["mask_path"], allow_pickle=False)
                except FileNotFoundError:
                    pass  # Use this building's polygon when its SAM file is missing.
            display_mask = project_anomaly(
                scene_map, coverage, anomaly_map, crop_box,
                box.get("rotated_corners") if mask_roofs else None,
                mask=mask,
            )
            results.append({
                **geometry, **detail,
                "box_id": box_id,
                "status": "completed",
                "crop_bbox_xyxy": crop_box,
                "anomaly_score": score,
                "anomaly_map": map_name,
                "display_mask": display_mask,
            })
            print(f"Box {box_id}: raw anomaly score {score:.5f}")

    overlay, visualization = render_heatmap(after_img, scene_map, coverage, results, display_range, run_id=run_id)
    overlay_name = f"after{pair_id}_heatmap.png"
    overlay.save(run_dir / overlay_name)

    report_path = run_dir / "anomalies.json"
    succeeded = sum(box["status"] == "completed" for box in results)
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "run_id": run_id,
            "pair_id": pair_id,
            "source_sha256": {"before": before["source_sha256"], "after": after["source_sha256"]},
            "boxed_images": {"before": before["boxed_image"], "after": after["boxed_image"]},
            "status": ("empty" if not boxes else "completed" if succeeded == len(boxes)
                       else "partial" if succeeded else "failed"),
            "num_detections": len(boxes),
            "num_completed": succeeded,
            "num_failed": len(boxes) - succeeded,
            "before_image": before_path.as_posix(),
            "after_image": after_path.as_posix(),
            "stage2_boxes": Path(boxes_path).resolve().as_posix(),
            "encoder": ENCODER,
            "reference_mode": ("external_pngs" if reference_dir is not None else
                               "shared_before_crops" if shared else "matching_before_crop"),
            "reference_images": reference_sources,
            "overlay_display_range": visualization["range"],
            "visualization": visualization,
            "roof_mask_requested": mask_roofs,
            "scene_heatmap": overlay_name,
            "overlap_rule": "maximum",
            "boxes": results,
        }, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Matching Stage 2 scene: {after['boxed_image']}")
    print(f"Matching Stage 3 scene: {(run_dir / overlay_name).resolve()}")
    print(f"Stage 3 results saved: {report_path}")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", type=Path, help="Immutable Stage 2 boxes.json; defaults to latest successful Stage 2 export")
    parser.add_argument("--output", type=Path, default=ROOT / config.STAGE3_OUTPUT_DIR)
    parser.add_argument("--device", default=config.DEVICE)
    parser.add_argument("--display-range", type=float, nargs=2, metavar=("LOW", "HIGH"))
    parser.add_argument("--show-context", action="store_true")
    parser.add_argument("--shared-bank", action="store_true", help="Fit one normal bank from before-image crops")
    parser.add_argument("--references", type=Path, help="Fit a shared bank from undamaged PNG crops")
    args = parser.parse_args()
    if args.boxes is None:
        try:
            args.boxes = latest_stage2_export(config.STAGE2_OUTPUT_DIR)
        except FileNotFoundError as error:
            parser.error(str(error))
    run_stage3_anomalydino(args.boxes, args.output, args.device,
                         shared_bank=args.shared_bank, reference_dir=args.references,
                         display_range=args.display_range, mask_roofs=not args.show_context)


if __name__ == "__main__":
    main()
