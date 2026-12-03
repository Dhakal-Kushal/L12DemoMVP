# AGENTS.md — L12DemoMVP

> Guidance for AI coding agents (Codex, Copilot, Cursor, etc.) working in this repository.

## Keeping this file current

**Any change to the codebase must include a corresponding update to this file.** If you add, remove, rename, or restructure modules, functions, configuration constants, dependencies, output formats, or invariants, update every affected section of AGENTS.md in the same commit. An outdated AGENTS.md is worse than none — it causes agents to generate code against a stale contract. Treat this file as a living specification, not a one-time snapshot.

## Project summary

This is a **satellite damage assessment pipeline** that processes before/after image pairs through four stages:

1. **Stage 1** — CLIP-based scene screening (relevance + cloud rejection)
2. **Stage 2** — OWLv2 building detection → SAM 2 roof segmentation → NMS filtering
3. **Stage 3** — AnomalyDINO per-building damage scoring + heatmap visualization
4. **Stage 4** - provisional xBD damage grading from after-image footprints

**Language:** Python 3.11
Pipeline function signatures and configuration constants carry Python 3.11 type annotations.
**Framework:** PyTorch + Hugging Face Transformers
**Entry point:** `pipeline_stage1_2.py`

## Repository layout

```
pipeline_stage1_2.py          # CLI entry point — runs Stages 1 through 4
pipeline/
    __init__.py               # Package marker (empty)
    config.py                 # All tunable parameters (thresholds, paths, model names, device)
    images.py                 # Image file discovery: find_image(), available_pair_ids()
    prompts.py                # Overhead prompt variations and case-insensitive concept matching
    runs.py                   # Run ID generation, validation, SHA-256 hashing
    geometry.py               # IoU, NMS, rotated bounding box fitting, containment suppression
    heatmaps.py               # Projects anomaly maps and renders scene overlays with the run ID and no building labels
    sam2_roofs.py              # SAM 2 mask → fitted rectangle conversion
    stage1.py                 # CLIP scene screening (SceneScorer, assess_pair, run_stage1_clip)
    stage2.py                 # OWLv2/DINO detection + SAM2/Otsu outlines (run_stage2)
    stage4.py                 # DINOv2 after-only grading and review flags
    stage2_inputs.py          # Shared export and source validation
    llava_context.py          # Run-specific Ollama chat and offline dry run
    weights/                  # Bundled xBD classifier head
    stage3.py                 # Paired or shared-reference AnomalyDINO scoring
    evaluate_stage1.py        # Stage 1 accuracy evaluation harness
scripts/
    tune_tiling.py            # Manual OWLv2 tiling evaluation on before images
    tiling_results.csv        # [gitignored] Default evaluation output
tests/
    test_device.py            # Automatic CUDA selection and CPU fallback
    test_geometry.py          # Synthetic IoU, NMS, containment, padding, and rotated-roof fitting tests
    test_assessment_chat.py   # Report joins, optional grades and mismatched IDs
    test_heatmaps.py          # SAM display mask alignment and resizing
    test_prompts.py           # Concept expansion and fallback behavior
    test_sam2_roofs.py        # Rectangle fitting, fallback cases, and full-resolution SAM mask returns
    test_stage1.py            # Tests for assess_pair() gate logic with mock scores
    test_stage2.py            # Mock OWLv2 prompt and label filtering tests
inputImages/                  # Tracked sample image pairs (before1-3.png, after1-3.png)
boxedOutput/                  # [gitignored] Stage 2 annotated detection images
stage2json/                   # [gitignored] Stage 2 JSON exports and per-box SAM mask files
stage4grades/                 # [gitignored] Per-run provisional grades
llavaContext/                 # [gitignored] Per-run chat sessions
stage3Heatmaps/               # [gitignored] Stage 3 anomaly heatmaps and reports
documents/                    # [gitignored] Local documents and all nested contents
requirements.txt              # Runtime pins, including matching torch and torchvision versions
```

## Setup

```bash
# Create virtual environment with Python 3.11
py -3.11 -m venv .venv

# For NVIDIA acceleration, install the matching CUDA wheels described in README first.
# Install runtime dependencies
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Model weights (RemoteCLIP, OWLv2, SAM 2, AnomalyDINO/DINOv2) are downloaded from Hugging Face on first run. They are cached in `~/.cache/huggingface/` and are **not** committed to the repository.

## Running

```bash
# Full pipeline (interactive pair selection and target query)
.\.venv\Scripts\python.exe pipeline_stage1_2.py

# Stage 1 evaluation
.\.venv\Scripts\python.exe -m pipeline.evaluate_stage1

# Manual Stage 2 tiling sweep
.\.venv\Scripts\python.exe scripts/tune_tiling.py

# Stage 3 standalone rerun against existing Stage 2 output
.\.venv\Scripts\python.exe -m pipeline.stage3 --boxes stage2json/<run_id>/boxes.json
```

## Testing

The manual tiling evaluator writes one CSV row per pair, tile size, and overlap. `num_tiles` excludes the full-scene pass, which always contributes proposals. `after_outline_nms` counts duplicate-outline survivors before containment suppression and is blank if local SAM weights or dependencies are unavailable. Elapsed time includes detection, segmentation when available, and NMS. It excludes model loading and image file I/O.

```bash
# Install the test runner separately from runtime dependencies
.\.venv\Scripts\python.exe -m pip install pytest

# Run all tests
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

Tests use mocked scorers and synthetic data — they do **not** download models or require GPU.

Git ignores pytest's `.pytest_cache/` and temporary `pytest-cache-files-*/` directories. Use `-p no:cacheprovider` when the test environment cannot write the cache.

## Configuration

All tunable parameters are in `pipeline/config.py` as module-level constants. Key settings:

| Constant | Default | Purpose |
|---|---|---|
| `PAIR_ID` | `2` | Default before/after pair for terminal selection and redirected input |
| `DEVICE` | `detect_device()` | First CUDA device passing a small matrix multiplication, otherwise CPU. See README for CUDA wheel installation. |
| `STAGE1_MODEL` | `"chendelong/RemoteCLIP"` | CLIP checkpoint for scene screening |
| `STAGE1_REJECT_MARGIN` | `2.0` | Logit gap required for hard rejection |
| `STAGE2_DETECTOR` | `"owlv2"` | Detector backend (`"owlv2"` or `"grounding_dino"`) |
| `STAGE2_EXPAND_PROMPTS` | `True` | Expand known concepts into overhead-specific OWLv2 target prompts before appending distractors. |
| `STAGE2_DISTRACTOR_QUERIES` | `["a tennis court", "a swimming pool", "a parking lot", "a road or highway"]` | Competing OWLv2 prompts. An empty list enables target-only detection. |
| `STAGE2_OUTLINE_METHOD` | `"sam2"` | Outline method (`"sam2"` or `"otsu"`) |
| `STAGE2_BOX_THRESHOLD` | `0.22` | OWLv2 detection confidence cutoff |
| `STAGE2_NMS_IOU_THRESHOLD` | `0.50` | Box NMS overlap threshold |
| `STAGE2_OUTLINE_IOU_THRESHOLD` | `0.70` | Polygon NMS threshold |
| `STAGE2_CONTAINMENT_THRESHOLD` | `0.95` | Nested outline suppression |
| `STAGE2_TILE_SIZE` | `512` | Detection tile size in pixels (0 = full image only) |
| `STAGE2_TILE_OVERLAP` | `0.25` | Tile overlap fraction |
| `STAGE3_MASK_SOURCE` | `"polygon"` | Heatmap display mask source (`"polygon"` or `"sam_mask"`). |

## Architecture decisions and invariants

1. **Stages run sequentially.** Stage 1 failure stops the pipeline. Stage 2 failure prevents Stage 3. This is intentional — do not parallelize stages or skip the gate.

2. **Before/after images must have identical dimensions.** Stage 2 validates this and raises `ValueError` if violated. The pipeline assumes spatially aligned tiles.

3. **Source image integrity is enforced.** Stage 2 hashes source files at start and end, and Stage 3 re-verifies hashes before loading models. Do not modify images between stages.

4. **Run IDs are immutable identifiers.** Format: `pair<N>_<YYYYMMDD>_<HHMMSS>_<microseconds>`. They link Stage 2, Stage 3, Stage 4 and chat outputs. Never reuse or fabricate run IDs.

5. **Stage 3 never overwrites existing run directories.** It raises `FileExistsError` if the output directory already exists. Use `--output` to specify an alternate directory for reruns.

6. **The latest.json pointer updates atomically.** It uses write-to-temp-then-replace. It points to the last successful Stage 2 run, not Stage 3.

7. **Anomaly scores are raw model outputs, not calibrated probabilities.** Do not threshold them as damage/no-damage without calibration on labeled data.

8. **Display masking affects visualization only.** Paired mode scores the full crop. Optional shared-bank mode uses square crops and aggregates the top 1% inside the scoring footprint, independent of the display mask. Stage 3 defaults to roof polygons. In SAM mode it uses each building's Stage 2 mask when available and falls back to the polygon when the mask path or file is missing. `--show-context` displays the full crop for either source.

## Module dependency graph

```
pipeline_stage1_2.py
  ├── pipeline.config
  ├── pipeline.images
  ├── pipeline.stage1
  │     └── pipeline.config
  ├── pipeline.stage2
  │     ├── pipeline.prompts
  │     ├── pipeline.config
  │     ├── pipeline.runs
  │     ├── pipeline.geometry
  │     └── pipeline.sam2_roofs (lazy import)
  +-- pipeline.stage3 (config, stage2_inputs, heatmaps)
  +-- pipeline.stage4 (config, stage2_inputs, classifier weights)

pipeline.llava_context reads Stage 2 and the available Stage 3/4 reports.
```

## Key functions by module

### pipeline/prompts.py

- `expand_query(user_query)` returns the prompt list for the first concept matching a case-insensitive substring, or a list containing the original query.

### pipeline/geometry.py
- `box_iou(first, second)` — Axis-aligned box IoU
- `nms_and_pad_boxes(raw_boxes, scores, img_w, img_h, *, iou_threshold, pad_pct)` — Score-ranked NMS with size filtering and padding. Minimum box size: 25px; maximum: 35% of image dimension.
- `suppress_duplicate_outlines(boxes, iou_threshold)` — Polygon IoU-based NMS using `cv2.intersectConvexConvex`
- `suppress_nested_outlines(boxes, containment_threshold)` — Drops group boxes enclosing multiple roofs; resolves nested pairs by score
- `compute_rotated_box_corners(image_np, aabb)` — Otsu-based roof rectangle fitting (fallback method)

### pipeline/stage1.py
- `SceneScorer(checkpoint, device)` — Loads CLIP or RemoteCLIP. Supports only `"openai/clip-vit-base-patch32"` and `"chendelong/RemoteCLIP"`.
- `assess_pair(scorer, images, query, margin)` — Returns list of (pass, reason) tuples for before and after images
- `run_stage1_clip(before_img, after_img, before_path, after_path, user_query)` — Full Stage 1 gate; returns bool

### pipeline/stage2.py
- `detection_regions(width, height, tile_size, overlap)` — Generates full-image + tile regions
- `detect_region(image, region, query, processor, model, detector, threshold)` — Runs the detector on one region, discards OWLv2 distractor labels and filters boxes clipped by tile edges
- `run_stage2(before_img, after_img, before_path, after_path, user_query)` — Full Stage 2; returns `boxes_path`
- `run_stage2_owlv2` — Legacy alias for `run_stage2`

### pipeline/stage3.py
- `crop_bounds(bbox, size)` — Validates and clips bounding box to image dimensions
- `run_stage3_anomalydino(boxes_path, output_dir, device, *, display_range, mask_roofs, shared_bank, reference_dir)` — Full Stage 3; returns `report_path`

### pipeline/sam2_roofs.py
- `segment_with_model(image, prompts, device, processor, model)` shares segmentation logic with the evaluator so it can reuse the loaded SAM model.
- `mask_outline(mask, prompt)` — Fits rectangle to SAM mask; returns (corners, fallback_reason)
- `segment_outlines(image, prompts, device)` processes up to four prompts per batch and returns one `(corners, fallback_reason, mask)` tuple per prompt. Each mask is a full-resolution NumPy boolean array.

## Common pitfalls for agents

1. **Do not run the pipeline in a sandbox.** It downloads ~1-2 GB of model weights on first run and requires network access.

2. **Do not modify binary image files.** The pipeline verifies SHA-256 hashes. Modifying any image invalidates existing Stage 2/3 outputs.

3. **Keep interactive input in the CLI entry point.** It prompts for the target query and offers pair selection on terminal input when `--pair` is omitted. Use argparse for new CLI parameters.

4. **Do not change the run ID format.** `validate_run_id()` enforces the exact regex pattern. Stage 3 will reject non-conforming exports.

5. **Do not add new direct dependencies** without updating `requirements.txt`. Pin exact versions. The environment does not use a lock file.

6. **Be careful with config.py edits.** It is imported at module level by most pipeline files. Changing constant names breaks multiple modules.

7. **Do not use `from pipeline import *`.** The `__init__.py` is empty and exports nothing.

8. **Generated output directories are gitignored.** Do not expect `boxedOutput/`, `stage2json/`, or `stage3Heatmaps/` to persist across clones.

9. **Stage 2 `boxes` are duplicated in `before` and `after` sections of the JSON.** They must remain identical. Stage 3 validates this.

## Output file formats

### stage2json/<run_id>/boxes.json

`query` records the original user query. With OWLv2 expansion enabled, `expanded_queries` lists all prompts in detector order, including distractors. Disabled expansion and Grounding DINO produce `null`.

Each retained SAM 2 box references its before-image mask relative to the run directory. The array has shape `(height, width)`, and `mask_area_px` counts its true pixels even when rectangle fitting falls back to the prompt box. Otsu sets both mask fields to `null`.

```json
{
  "run_id": "pair2_20261119_143021_272225",
  "pair_id": 2,
  "query": "an overhead image of a building",
  "expanded_queries": null,
  "threshold": 0.22,
  "detector": "google/owlv2-base-patch16-ensemble",
  "outline_method": "sam2",
  "before": {
    "source_sha256": "...",
    "source_image": "/absolute/path/to/before2.png",
    "width": 1920, "height": 1080,
    "num_detections": 30,
    "boxes": [
      {
        "label": "...",
        "score": 0.85,
        "bbox_xyxy": [x1, y1, x2, y2],
        "rotated_corners": [[x,y], [x,y], [x,y], [x,y]],
        "mask_path": "mask_0.npy",
        "mask_area_px": 842,
        "box_id": 0
      }
    ]
  },
  "after": { "...same structure as before..." }
}
```

### stage3Heatmaps/<run_id>/anomalies.json

For each completed building, `display_mask` records the applied shape as `sam_mask`, `roof_polygon`, or `crop_rectangle`. The rectangle applies when context is requested or no usable outline is available.

```json
{
  "run_id": "...",
  "status": "completed|partial|failed|empty",
  "num_detections": 30,
  "num_completed": 28,
  "num_failed": 2,
  "boxes": [
    {
      "box_id": 0,
      "status": "completed",
      "anomaly_score": 0.42,
      "anomaly_map": "building_0_anomaly.npy",
      "crop_bbox_xyxy": [x1, y1, x2, y2],
      "display_mask": "roof_polygon"
    }
  ]
}
```

## Models used

| Stage | Model | Checkpoint | Purpose |
|---|---|---|---|
| 1 | RemoteCLIP ViT-B/32 | `chendelong/RemoteCLIP` | Scene relevance screening |
| 1 | CLIP ViT-B/32 | `openai/clip-vit-base-patch32` | Alternative scene screener |
| 2 | OWLv2 | `google/owlv2-base-patch16-ensemble` | Zero-shot building detection |
| 2 | Grounding DINO | `IDEA-Research/grounding-dino-tiny` | Alternative detector |
| 2 | SAM 2.1 Hiera Tiny | `facebook/sam2.1-hiera-tiny` | Roof mask segmentation |
| 3 | AnomalyDINO | DINOv2 ViT-S/14 via anomalib | Paired or shared anomaly scoring |
| 4 | Supervised xBD linear classifier | Bundled head with DINOv2 Small | Provisional four-grade assessment |

## Grading and assessment chat

Stage 4 receives the verified Stage 2 export. The entry point accepts --pair and --skip-anomaly. Without --pair, prompt_pair_id lists complete before/after pairs on terminal input and accepts the configured default if available. Redirected input uses the configured pair by default. All modes enforce the Stage 1 gate. run_damage_grading writes stage4grades/<run_id>/damage_grades.json with provisional grades 0-3, review flags and source hashes. Unassessable roofs receive a null grade. Stage 4 uses the bundled xBD linear classifier on DINOv2 Small after-image features. STAGE4_OUTPUT_DIR controls its destination. python -m pipeline.llava_context --run-id RUN_ID opens assessment chat. --dry-run saves prompts and images offline. OLLAMA_URL and LLAVA_MODEL select the chat service.

Both the entry point and standalone Stage 3 accept --shared-bank (before crops) and --references DIR (external normal PNGs). Default paired behavior is unchanged. Shared reports list reference images, per-building scoring regions, unmasked scores and per-crop visualizations. All scoring modes preserve run identity, source checks, scene overlays and display masks. Chat accepts grades, anomaly results or both from the same run.
