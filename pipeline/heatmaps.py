from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def project_anomaly(
    scene_map: np.ndarray, coverage: np.ndarray, anomaly_map: np.ndarray, bounds: tuple[int, int, int, int],
    corners: Sequence[Sequence[float]] | np.ndarray | None = None, mask: np.ndarray | None = None,
) -> str:
    xmin, ymin, xmax, ymax = bounds
    size = (xmax - xmin, ymax - ymin)
    projected = np.asarray(Image.fromarray(anomaly_map.astype(np.float32)).resize(
        size, Image.Resampling.BILINEAR
    ))
    if mask is not None:
        if mask.shape == scene_map.shape:
            mask = mask[ymin:ymax, xmin:xmax]
        display = np.asarray(mask, dtype=bool)
        if display.shape != projected.shape:
            display = np.asarray(Image.fromarray(display).resize(size, Image.Resampling.NEAREST))
        mask_type = "sam_mask"
    else:
        display = np.ones(projected.shape, dtype=bool)
        mask_type = "crop_rectangle"
    if mask is None and corners is not None:
        try:
            points = np.asarray(corners, dtype=float)
        except (TypeError, ValueError):
            points = np.empty((0, 2))
        if points.shape == (4, 2) and np.isfinite(points).all():
            x, y = points[:, 0], points[:, 1]
            area = abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            if area > 1:
                polygon = Image.new("L", size)
                ImageDraw.Draw(polygon).polygon(
                    [(float(x - xmin), float(y - ymin)) for x, y in points], fill=255
                )
                candidate = np.asarray(polygon) > 0
                if candidate.any():
                    display = candidate
                    mask_type = "roof_polygon"
    region = scene_map[ymin:ymax, xmin:xmax]
    np.maximum(region, np.where(display, projected, 0), out=region)
    coverage[ymin:ymax, xmin:xmax] |= display
    return mask_type


def render_heatmap(
    image: Image.Image, scene_map: np.ndarray, coverage: np.ndarray,
    display_range: Sequence[float] | None = None, *, run_id: str | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    values = scene_map[coverage]
    mode = "fixed" if display_range is not None else "scene_relative"
    if display_range is not None:
        low, high = map(float, display_range)
        if not np.isfinite([low, high]).all() or not 0 <= low < high:
            raise ValueError("Display range must contain finite values with 0 <= low < high.")
    elif values.size:
        low, high = map(float, np.percentile(values, [30, 98]))
        if high - low < 1e-6:
            low, high = 0.0, max(1.0, high)
            mode = "flat_scene_fallback"
    else:
        low, high = 0.0, 1.0
        mode = "no_assessments"
    scaled = np.clip((scene_map - low) / (high - low), 0, 1)
    heat = ImageOps.colorize(
        Image.fromarray((scaled * 255).astype(np.uint8)),
        black="#ffe34d", mid="#ff8c1a", white="#ef2020",
    )
    alpha = Image.fromarray((coverage * scaled ** 1.4 * 0.8 * 255).astype(np.uint8))
    overlay = Image.composite(heat, image, alpha)
    if run_id is not None:
        draw = ImageDraw.Draw(overlay)
        text = f"Run: {run_id}"
        run_font = ImageFont.load_default(size=10)
        bounds = (0, 0, min(image.width, int(draw.textlength(text, font=run_font)) + 8), 17)
        draw.rectangle(bounds, fill="#171b24")
        draw.text((4, 2), text, fill="white", font=run_font)
    return overlay, {
        "mode": mode, "range": [low, high], "percentiles": [30, 98] if mode == "scene_relative" else None,
        "max_opacity": 0.8, "opacity_gamma": 1.4, "palette": "yellow-orange-red",
        "labels": [],
    }
