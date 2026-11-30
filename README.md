# Satellite Damage Assessment Pipeline

The current script implements CLIP scene validation followed by before-image OWLv2 building detection, score-ranked non-maximum suppression (NMS), padding, and SAM 2 roof segmentation with an OpenCV rectangle fitted to each mask. Stage 2 filters boxes by size, keeps detections in descending confidence order, and suppresses a candidate if its IoU with any retained box exceeds `STAGE2_NMS_IOU_THRESHOLD` (default 0.50). It compares unpadded boxes, then pads each retained box by 10% per side. Matching polygons are projected onto the after image. Stage 3 scores each after-building crop against its matching before crop with AnomalyDINO and projects their heatmaps onto the full after scene.

## Repository structure

```text
pipeline_stage1_2.py
pipeline/
    __init__.py
    config.py
    images.py
    prompts.py
    runs.py
    geometry.py
    heatmaps.py
    sam2_roofs.py
    stage1.py
    stage2.py
    stage2_inputs.py
    llava_context.py
    stage4.py
    weights/xbd_dinov2_after_only.json
    stage3.py
    evaluate_stage1.py
scripts/
    tune_tiling.py
tests/
inputImages/
```

`pipeline_stage1_2.py` coordinates the stages and remains the command-line entry point. Edit shared settings in `pipeline/config.py`. Image lookup lives in `images.py`, NMS and roof orientation in `geometry.py`, CLIP validation in `stage1.py`, OWLv2 detection and export in `stage2.py`, and paired anomaly assessment in `stage3.py`.

Stages 1 through 4 run in sequence. Pass `--pair N` to select a pair and `--skip-anomaly` for grading without a heatmap. The tiling evaluator has its own command-line entry point.

## Setup after cloning

Git shares source code and dependency declarations. It does not install Python packages or copy another developer's virtual environment. Each collaborator creates their own environment and installs `requirements.txt`.

Use **Python 3.11**. From the cloned repository directory, run the following in PowerShell. These commands call the environment's Python directly, so PowerShell script activation is unnecessary.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

On Linux or macOS with Python 3.11 installed:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

The requirements pin runtime packages, including the Hugging Face Hub client used by RemoteCLIP. The current local environment uses Python 3.13.3. A clean installation with the project's Python 3.11 target remains unverified. Install pytest separately using the instructions under Tests.

For how pip installs requirements files, see the [pip user guide](https://pip.pypa.io/en/stable/user_guide/#requirements-files).

## CPU and GPU setup

The script defaults to `DEVICE = "cpu"`; no GPU is required. Standard PyTorch packages differ by operating system and installation index. For an explicitly CPU-only Windows/Linux setup, install PyTorch first from its CPU index, then install the remaining requirements as above:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an NVIDIA GPU, use the [official PyTorch installer](https://pytorch.org/get-started/locally/) to select a compatible CUDA build inside this same virtual environment. Ensure its base PyTorch version satisfies the requirements pin; if a different release is needed, agree on and validate a dependency update instead of silently mixing versions. A CUDA-enabled build can still run the script on CPU.

Verify GPU availability before setting `DEVICE = "cuda"` in `pipeline/config.py`:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

The second line should print `True` for CUDA operation. Merely changing `DEVICE` does not add CUDA support to a CPU-only PyTorch installation.

## Input data and running

The sample images in `inputImages/` are tracked by Git and included when cloning the repository. Add additional shareable image pairs to this folder as needed; keep private imagery outside the repository.

Name files `before<N>` and `after<N>` with a supported extension such as `.png`, `.jpg`, `.jpeg`, `.tif`, or `.tiff`. Set `PAIR_ID` in `pipeline/config.py` to select the pair. Before/after images must have identical dimensions and represent spatially aligned tiles.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe pipeline_stage1_2.py
```

Enter a target query at the prompt, or press Enter for the default building query. On the first run, Hugging Face downloads the selected Stage 1, detector, segmenter, and Stage 3 checkpoint files as their stages are reached, requiring internet access and local storage. Package installation does not download these weights. Later runs normally reuse the local Hugging Face cache. Weights are not committed to Git.

### Stage 1 scene screening

Stage 1 checks target relevance on the before image and ground visibility on both images. A clear after image can pass even when the building has become rubble. The gate rejects when a competing irrelevant scene beats the requested target on the before image, or when the cloud prompt beats the strongest visible-ground prompt on either image, by at least `STAGE1_REJECT_MARGIN` raw logits. The starting margin of 2.0 is provisional and model dependent. A smaller adverse lead passes with an uncertainty message. The console records the model, each image's verdict and reason. Scene scores do not measure cloud area.

Stage 1 defaults to RemoteCLIP ViT-B/32 with pinned weights and OpenCLIP preprocessing. Run `python -m pipeline.evaluate_stage1` to screen the three example pairs with the configured model. Add `--compare-models` to evaluate both RemoteCLIP and standard CLIP. To select standard CLIP for the pipeline, set `STAGE1_MODEL = "openai/clip-vit-base-patch32"` in `pipeline/config.py`.

For accuracy evaluation, supply `--manifest labels.csv --split development`. The CSV columns are `before,after,query,split,usable,damaged`. Image paths are relative to the CSV; labels use 0 or 1. Use distinct scene pairs in the development and heldout splits. Include damaged but visible buildings, intact buildings, white roofs, partial clouds, severe obstruction, and irrelevant scenes. Tune `--margin` on development pairs, then evaluate the chosen setting with `--split heldout`. The evaluator reports rejected usable pairs (including the damaged subset), admitted unusable pairs, and inference time excluding model loading. Optional `before_cloud_fraction` and `after_cloud_fraction` columns accept independently measured fractions in [0, 1]; coverage of 20% or more gives an evaluation warning only.

### Stage 2 detector and roof outlines

In `pipeline/config.py`, the default detector is `STAGE2_DETECTOR = "owlv2"` with `STAGE2_OUTLINE_METHOD = "sam2"`. Set the outline method to `"otsu"` for the original grayscale baseline. Set the detector to `"grounding_dino"` to try Grounding DINO Tiny with the same tiled detection pipeline. Its box and text cutoffs are configured separately as `STAGE2_DINO_BOX_THRESHOLD` and `STAGE2_DINO_TEXT_THRESHOLD` (initial values 0.25).

SAM 2.1 Hiera Tiny encodes the full before image once and takes unpadded detector boxes as prompts. Stage 2 fits a rectangle to the largest exterior mask contour in source coordinates. Empty, degenerate, out-of-bounds and poorly aligned fits fall back to the detector rectangle; the exported box includes an `outline_fallback` reason. The before and after exports share the same final geometry. Stage 3 scores the padded rectangular crop and uses the outline for heatmap display.

OWLv2 expands recognized building queries into overhead-specific target prompts when `STAGE2_EXPAND_PROMPTS` is enabled. It appends configured distractor prompts and discards proposals classified as distractors. The JSON preserves the original `query` and records the ordered OWLv2 prompts in `expanded_queries` when expansion is enabled.

Stage 2 detects on the full before image and on overlapping tiles (default 512 pixels with at least 25% overlap). It skips tile proposals touching an internal crop edge, translates the remaining boxes into scene coordinates, and runs box NMS across all views. After fitting the rotated roof outlines, a second NMS pass drops lower-confidence outlines whose polygon IoU with a retained outline exceeds `STAGE2_OUTLINE_IOU_THRESHOLD` (default 0.70). The detector confidence cutoff defaults to 0.22. A final containment check flags outlines when at least 95% of the smaller outline lies inside the larger one (`STAGE2_CONTAINMENT_THRESHOLD`). It drops a surrounding box if it encloses two candidates sharing at most 10% of the smaller candidate's area. For other nested pairs it keeps the higher-scoring outline. Building IDs are assigned after filtering. To compare with a full-image pass, set `STAGE2_TILE_SIZE = 0` in `pipeline/config.py`.

Stage 2 runs only if both images pass Stage 1. A successful Stage 2 writes:

- `boxedOutput/<run_id>/before<N>_boxed.png`
- `boxedOutput/<run_id>/after<N>_boxed.png`
- `stage2json/<run_id>/boxes.json`
- `stage2json/<run_id>/mask_<box_id>.npy` for each retained SAM 2 detection. The JSON records the relative `mask_path` and `mask_area_px`. Otsu exports both fields as `null`.
- `stage2json/latest.json` pointing to the latest successful Stage 2 export

Outputs are ignored by Git. Stage 2 generates one shared run ID (`pair<N>_<date>_<time>_<microseconds>`) used by both stages. Repeated pipeline runs preserve earlier results. The latest pointer updates atomically only after Stage 2 writes all its outputs; rejected or failed runs leave it pointing to the previous successful Stage 2 run. This pointer does not indicate Stage 3 success. Both boxed scenes and the heatmap display the run ID and matching `B<id>` building labels. Compare outputs with the same run ID.

### Manual tiling evaluation

`scripts/tune_tiling.py` loads OWLv2 once and sweeps tile sizes and overlaps on the selected before images. It writes a CSV row per combination with tile count, raw proposals, box NMS survivors, outline NMS survivors when local SAM 2 weights are available, and elapsed time excluding model loading and image I/O. Tile counts exclude the full-image pass. Set the tile size to `0` to measure that pass on its own.

```powershell
.\.venv\Scripts\python.exe scripts/tune_tiling.py --tile-sizes 0 384 512 --overlaps 0.20 0.25 --pairs 1 2 3
```

Omit the options for the full sweep. Use `--threshold` to override the configured OWLv2 cutoff and `--output` to choose a CSV path. The default output, `scripts/tiling_results.csv`, is ignored by Git. The results measure proposal counts and runtime. Comparing detection accuracy requires labeled buildings.

## Stage 3: paired building assessment and scene heatmap

After Stage 2 successfully writes its JSON, the entry script passes that exact output path to Stage 3. Stage 1 rejection or Stage 2 failure stops the chain. Stage 3 loads both original images and crops matching rectangles using the rounded, clipped `bbox_xyxy` coordinates. Model inputs retain Stage 2's padding and use original image pixels. Display masking is applied after inference.

By default, for each building, AnomalyDINO builds a reference bank from that building's before crop and scores its after crop. The encoder is loaded once; reference state is cleared for each building. This assumes the before image is undamaged and the source tiles are aligned. Raw anomaly scores are not damage probabilities or severity classifications.

To rerun Stage 3 separately against an existing export:

```powershell
python -m pipeline.stage3 --boxes stage2json/<run_id>/boxes.json --output stage3Heatmaps/review
```

Replace `<run_id>` with the actual folder name. Omitting `--boxes` selects the latest successful Stage 2 export. Existing Stage 3 run folders are never overwritten: to reassess the same export with different visualization settings, use another `--output` directory, as above. Older exports without a run ID or source hashes must be regenerated through Stage 2. Both the main entry point and standalone Stage 3 accept `--shared-bank` for one bank of square before-image roof crops, or `--references DIR` for a bank of known-undamaged PNGs. Shared scoring averages the top 1% of anomaly-map values inside the footprint (box fallback for tiny fits) and records the whole-crop score, reference sources, after crop and local overlay. Paired mode retains its original score and rectangular crop. `--device` and `--output` can override defaults. Anomalib 2.7.0 and timm are included in `requirements.txt`; OpenCV headless supplies `cv2` for both stages.

The configured `STAGE3_OUTPUT_DIR` defaults to `stage3Heatmaps/`. Each invocation uses the exact Stage 2 run ID:

```text
stage3Heatmaps/
    pair3_<timestamp>/
        anomalies.json
        after3_heatmap.png
        building_0_anomaly.npy
```

Each building is cropped and assessed separately in memory. Raw anomaly maps are resized and projected back onto the after scene. Overlaps use the maximum anomaly value and are blended once. In paired mode, individual crop PNGs are not saved; `.npy` files preserve the original maps and JSON preserves each raw score.

`pipeline/heatmaps.py` handles visualization. Heatmap color defaults to Stage 2's rotated roof polygons. Set `STAGE3_MASK_SOURCE = "sam_mask"` to use saved SAM masks, with per-building fallback to the polygon when the mask is missing. Missing or degenerate polygons fall back to crop rectangles. Inference always uses the full padded crop. Use `--show-context` to display that full crop with either mask source.

All displayed buildings share one scale, derived from the 30th and 98th percentiles of the covered scene pixels. Values at or below the lower limit are transparent; higher values progress through yellow, orange, and red with opacity rising to 80%. A flat scene uses a conservative 0-to-at-least-1 fallback to avoid exaggerating tiny numerical differences. This is scene-relative contrast, not calibrated damage severity, and default colors are not directly comparable across scenes.

The image includes the run ID and a dark-backed `B<id> | Anomaly: <raw score>` label for each assessed building. Labels are placed near their building with leader lines, kept within image bounds, and positioned to reduce collisions. In very crowded scenes some overlap may remain. The label is the model's building-level score; the heatmap shows local map values, so they need not have the same numerical maximum. Annotations intentionally occupy some background pixels.

For consistent cross-scene displays, explicitly choose the same range for each run:

```powershell
python -m pipeline.stage3 --display-range 0.15 0.65 --show-context --output stage3Heatmaps/fixedScale
```

These example limits are visualization settings, not validated intact/damaged thresholds. Choose production thresholds using known-intact and known-damaged examples. Low anomaly must not be interpreted as proof that a building is intact.

`anomalies.json` records the shared run ID, matching boxed-image paths, source SHA-256 hashes, and a snapshot of each building's original `bbox_xyxy` and `rotated_corners`, alongside scores, integer crop bounds, raw-map paths, display mask type, and success/failure status. Stage 3 verifies the exact source-file bytes against Stage 2 hashes before loading the model, so replacing imagery under the same filename stops assessment instead of silently mixing runs. It also records the full-scene image path, overlap rule, selected range, scale mode, opacity settings and label positions. Crop or assessment errors are recorded while remaining buildings continue. Missing source images, mismatched dimensions/IDs, model initialization failures, out-of-memory errors, and output-write failures stop execution. Zero detections produce an empty report and annotated scene without loading AnomalyDINO.


A report has status `completed`, `partial`, `failed`, or `empty`, with success/failure counts. Generated outputs are ignored by Git. Old run directories are retained, and the exact new report path is printed and returned by Stage 3.

For a tracked integration fixture, place a small image pair and its example JSON under `examples/`, with source paths adjusted to that fixture. There is no blanket ignore rule for image or JSON extensions, so those examples can be committed. Do not use the ignored runtime output folders for fixtures you intend to share.

## Stage 4 damage grading

The grader uses DINOv2 Small image features from the after image, pooled over each Stage 2 footprint. It applies a four-class linear classifier trained on 1,259 labeled buildings from the local [xBD dataset](https://arxiv.org/abs/1911.09296). Damage grading uses the existing Python dependencies and can run on CPU. The DINOv2 weights are checked against the encoder fingerprint stored with the bundled classifier.

The run writes `stage4grades/<run_id>/damage_grades.json`. Each building has a `box_id`, its original geometry, and a grade of **0 No visible damage**, **1 Minor damage**, **2 Major damage**, or **3 Destroyed**. Unusable crops receive `null` and a reason. All predictions are provisional and marked for review. The class scores are uncalibrated. The initial after-only model scored 0.367 macro-F1 on 407 xBD buildings from three held-out events with annotated footprints. OWLv2 detections have yet to be evaluated against labeled grade data.

To rerun grading on the latest successful Stage 2 export:

```powershell
.\.venv\Scripts\python.exe -m pipeline.stage4 --output stage4grades/review
```

Use `--boxes` to select a specific Stage 2 `boxes.json` and `--device` to override the configured device. Use a new `--output` directory when regrading an existing run. Stage 4 checks the source image hashes and dimensions before scoring.

## LLaVA chat for an assessment run

Run the pipeline first and copy the run ID printed during the run. In a separate terminal command, start chat with that ID. For live answers, start Ollama locally and run `ollama pull llava` once if the model is missing.

```powershell
.\.venv\Scripts\python.exe -m pipeline.llava_context --run-id '<run_id>'
```

Chat reads the matching Stage 2 boxes and at least one assessment report. Runs with only Stage 3 results support anomaly-ranked questions. Stage 4 grades take precedence for severity questions when available. It also includes anomaly scores when the matching Stage 3 report is available. It checks run IDs, building IDs, and source image hashes before opening a session. An assessment made with `--skip-anomaly` still supports chat with grades and images. Anomaly scores are shown as unavailable for that run.

General questions send the labeled after-image overview and a list ordered by recorded grade. Questions naming one building, such as `What changed at building 9?`, send that building's before and after crops side by side. For focused questions, the terminal prints the recorded grade and review status before LLaVA's answer. LLaVA generates an explanation from the supplied evidence. The assessment reports remain the source for the grade and review status.

Add `--dry-run` to inspect the prompt and image without accessing Ollama, or `-q "What changed at building 9?"` to ask a fixed question. Each chat saves its images, prompts, and answers in a separate session under `llavaContext/<run_id>/`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

The tests use mocks and synthetic data. Pytest uses `.pytest_cache/` to remember information between runs, including which tests failed for `--lf`. Leftover `pytest-cache-files-*/` directories are temporary staging directories from cache setup. Both are ignored by Git and safe to delete when pytest is idle. To run without the cache, add `-p no:cacheprovider`.

The local `documents/` folder is ignored by Git. Virtual environments, private imagery, generated results, cached models, credentials, and editor preferences stay local. `.env.example` files can be committed with placeholder values.
