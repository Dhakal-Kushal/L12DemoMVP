# Satellite Damage Assessment Pipeline

The pipeline validates an aligned image pair with CLIP and uses OWLv2 to detect buildings in the before image. It projects building geometry onto the after image, generates an AnomalyDINO heatmap, and assigns provisional 0–3 damage grades using a supervised DINOv2 classifier.

See [designReport.md](designReport.md) for the current architecture and proposed production deployment.

## Repository structure

```text
pipeline_stage1_2.py
pipeline/
    __init__.py
    config.py
    images.py
    runs.py
    geometry.py
    heatmaps.py
    llava_context.py
    stage1.py
    stage2.py
    stage2_inputs.py
    stage3.py
    stage4.py
    weights/xbd_dinov2_after_only.json
```

`pipeline_stage1_2.py` coordinates the stages and remains the command-line entry point. Edit shared settings in `pipeline/config.py`. Image lookup lives in `images.py`, box merging and roof orientation in `geometry.py`, CLIP validation in `stage1.py`, OWLv2 detection and export in `stage2.py`, and paired anomaly assessment in `stage3.py`.

Stages 1 through 4 run in sequence from `main`. Stage 3 and Stage 4 use the same Stage 2 export. Use `--skip-anomaly` to run grading without the heatmap.

## Setup after cloning

Git shares source code and dependency declarations. It does not install Python packages or copy another developer's virtual environment. Each collaborator creates their own environment and installs `requirements.txt`.

Use **Python 3.11**, matching the development environment. From the cloned repository directory, run the following in PowerShell. These commands call the environment's Python directly, so PowerShell script activation is unnecessary.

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

The requirements pin the direct dependencies to versions observed in the current development environment. They are not a complete lock of transitive dependencies, and a fresh installation on every platform has not been validated. Record and review dependency changes together when Stage 3 introduces additional packages; avoid replacing this list with a freeze of an unrelated global environment.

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

Name files `before<N>` and `after<N>` with a supported extension: `.png`, `.jpg`, `.jpeg`, `.tif`, or `.tiff`. Pass `--pair N` or set `PAIR_ID` in `pipeline/config.py`. Before/after images must have identical dimensions and represent spatially aligned tiles.

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe pipeline_stage1_2.py
```

To try damage grading on the included Pair 3 without generating the heatmap:

```powershell
.\.venv\Scripts\python.exe pipeline_stage1_2.py --pair 3 --skip-anomaly
```

Enter a target query at the prompt, or press Enter for the default building query. On a fresh machine, Hugging Face downloads the CLIP, OWLv2, and DINOv2 encoder weights as the pipeline reaches each model. Later runs reuse the local cache. The small trained severity classifier ships with the pipeline source.

Stage 2 runs only if both images pass Stage 1. A successful Stage 2 writes:

- `boxedOutput/<run_id>/before<N>_boxed.png`
- `boxedOutput/<run_id>/after<N>_boxed.png`
- `stage2json/<run_id>/boxes.json`
- `stage2json/latest.json` pointing to the latest successful Stage 2 export

Outputs are ignored by Git. Stage 2 generates a shared run ID (`pair<N>_<date>_<time>_<microseconds>`) for downstream outputs. The latest pointer tracks the most recent successful Stage 2 export. Use the run ID and `box_id` to join boxed scenes, anomaly results, and damage grades.

## Stage 4 damage grading

The grader uses DINOv2 Small image features from the after image, pooled over each Stage 2 footprint. It applies a four-class linear classifier trained on 1,259 labeled buildings from the local [xBD dataset](https://arxiv.org/abs/1911.09296). Damage grading uses the existing Python dependencies and can run on CPU. The DINOv2 weights are checked against the encoder fingerprint stored with the bundled classifier.

The run writes `stage4grades/<run_id>/damage_grades.json`. Each building has a `box_id`, its original geometry, and a grade of **0 No visible damage**, **1 Minor damage**, **2 Major damage**, or **3 Destroyed**. Unusable crops receive `null` and a reason. All predictions are provisional and marked for review. The class scores are uncalibrated. The initial after-only model scored 0.367 macro-F1 on 407 xBD buildings from three held-out events with annotated footprints. OWLv2 detections have yet to be evaluated against labeled grade data.

To rerun grading on the latest successful Stage 2 export:

```powershell
.\.venv\Scripts\python.exe -m pipeline.stage4 --output stage4grades/review
```

Use `--boxes` to select a specific Stage 2 `boxes.json` and `--device` to override the configured device. Use a new `--output` directory when regrading an existing run. Stage 4 checks the source image hashes and dimensions before scoring.

## Stage 3: paired building assessment and scene heatmap

After Stage 2 successfully writes its JSON, the entry script passes that exact output path to Stage 3. Stage 1 rejection or Stage 2 failure stops the chain. Stage 3 loads both original images and crops matching rectangles using the rounded, clipped `bbox_xyxy` coordinates. Model inputs retain Stage 2's padding and use original image pixels. Display masking is applied after inference.

For each building, AnomalyDINO builds a reference bank from that building's before crop and scores its after crop. The encoder is loaded once; reference state is cleared for each building. This assumes the before image is undamaged and the source tiles are aligned. Raw anomaly scores are not damage probabilities or severity classifications.

To rerun Stage 3 separately against an existing export:

```powershell
python -m pipeline.stage3 --boxes stage2json/<run_id>/boxes.json --output stage3Heatmaps/review
```

Replace `<run_id>` with the actual folder name. Omitting `--boxes` selects the latest successful Stage 2 export. Existing Stage 3 run folders are never overwritten: to reassess the same export with different visualization settings, use another `--output` directory, as above. Older exports without a run ID or source hashes must be regenerated through Stage 2. The separate reference-directory argument is no longer needed. `--device` and `--output` can override defaults. Anomalib 2.7.0 and timm are included in `requirements.txt`; OpenCV headless supplies `cv2` for both stages.

The configured `STAGE3_OUTPUT_DIR` defaults to `stage3Heatmaps/`. Each invocation uses the exact Stage 2 run ID:

```text
stage3Heatmaps/
    pair3_<timestamp>/
        anomalies.json
        after3_heatmap.png
        building_0_anomaly.npy
```

Each building is cropped and assessed separately in memory. Raw anomaly maps are resized and projected back onto the after scene. Overlaps use the maximum anomaly value and are blended once. Individual crop PNGs are not saved; `.npy` files preserve the original maps and JSON preserves each raw score.

`pipeline/heatmaps.py` handles visualization. By default, heatmap color is restricted to Stage 2's rotated roof polygons; missing or degenerate polygons fall back to crop rectangles. This only affects display, not inference or scores. Use `--show-context` to include the original padded rectangles, including possible rubble around the building.

All displayed buildings share one scale, derived from the 30th and 98th percentiles of the covered scene pixels. Values at or below the lower limit are transparent; higher values progress through yellow, orange, and red with opacity rising to 80%. A flat scene uses a conservative 0-to-at-least-1 fallback to avoid exaggerating tiny numerical differences. This is scene-relative contrast, not calibrated damage severity, and default colors are not directly comparable across scenes.

The image includes the run ID and a dark-backed `B<id> | Anomaly: <raw score>` label for each assessed building. Labels are placed near their building with leader lines, kept within image bounds, and positioned to reduce collisions. In very crowded scenes some overlap may remain. The label is the model's building-level score; the heatmap shows local map values, so they need not have the same numerical maximum. Annotations intentionally occupy some background pixels.

For consistent cross-scene displays, explicitly choose the same range for each run:

```powershell
python -m pipeline.stage3 --display-range 0.15 0.65 --show-context --output stage3Heatmaps/fixedScale
```

These example limits are visualization settings, not validated intact/damaged thresholds. Choose production thresholds using known-intact and known-damaged examples. Low anomaly must not be interpreted as proof that a building is intact.

`anomalies.json` records the shared run ID, matching boxed-image paths, source SHA-256 hashes, and a snapshot of each building's original `bbox_xyxy` and `rotated_corners`, alongside scores, integer crop bounds, raw-map paths, display mask type, and success/failure status. Stage 3 verifies the exact source-file bytes against Stage 2 hashes before loading the model, so replacing imagery under the same filename stops assessment instead of silently mixing runs. It also records the full-scene image path, overlap rule, selected range, scale mode, opacity settings and label positions. Crop or assessment errors are recorded while remaining buildings continue. Missing source images, mismatched dimensions/IDs, model initialization failures, out-of-memory errors, and output-write failures stop execution. Zero detections produce an empty report and annotated scene without loading AnomalyDINO.


A report has status `completed`, `partial`, `failed`, or `empty`, with success/failure counts. Generated outputs are ignored by Git. Old run directories are retained, and the exact new report path is printed and returned by Stage 3.

## LLaVA chat for an assessment run

Run the pipeline first and copy the run ID printed during the run. In a separate terminal command, start chat with that ID. For live answers, start Ollama locally and run `ollama pull llava` once if the model is missing.

```powershell
.\.venv\Scripts\python.exe -m pipeline.llava_context --run-id '<run_id>'
```

Chat uses the matching Stage 2 boxes and Stage 4 grades. It also includes anomaly scores when the matching Stage 3 report is available. It checks run IDs, building IDs, and source image hashes before opening a session. An assessment made with `--skip-anomaly` still supports chat with grades and images. Anomaly scores are shown as unavailable for that run.

General questions send the labeled after-image overview and a list ordered by recorded grade. Questions naming one building, such as `What changed at building 9?`, send that building's before and after crops side by side. For focused questions, the terminal prints the recorded grade and review status before LLaVA's answer. LLaVA generates an explanation from the supplied evidence. The assessment reports remain the source for the grade and review status.

Add `--dry-run` to inspect the prompt and image without accessing Ollama, or `-q "What changed at building 9?"` to ask a fixed question. Each chat saves its images, prompts, and answers in a separate session under `llavaContext/<run_id>/`.

Run the [DeepEval regression suite](evals/README.md) to check LLaVA's answers about an existing assessment run. It covers grades, anomaly scores, review briefs, before/after observations, and questions that exceed what the evidence supports.

For a tracked integration fixture, place a small image pair and its example JSON under `examples/`, with source paths adjusted to that fixture. There is no blanket ignore rule for image or JSON extensions, so those examples can be committed. Do not use the ignored runtime output folders for fixtures you intend to share.

Virtual environments, private imagery, generated results, cached models, credentials, and editor preferences stay local. `.env.example` files can be committed with placeholder values. Docker containers and the React/backend stack described in the design report are future work and are not required to run this script.
