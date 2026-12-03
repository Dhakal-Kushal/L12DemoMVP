# Evaluating LLaVA with DeepEval

DeepEval compares an answer with a reference and produces a score and a reason. This suite runs the same LLaVA prompts and images as the pipeline chat. It loads the Stage 2 boxes, Stage 4 grades, and the optional Stage 3 anomalies for one saved run, using the same run ID and source-image hash checks as chat. It runs no detector, anomaly model, or grader.

The recorded grades and flags are the source of truth for what the assistant should report. A Stage 4 grade is a provisional model output. To measure whether that grade agrees with human-labeled damage, use a labeled building dataset and evaluate Stage 4 directly.

## Setup

Start with an existing pipeline run and keep its source imagery accessible. Use the run ID printed by the pipeline. Starting with a sample pair works too. The optional `--skip-anomaly` pipeline flag exercises the missing-score case instead of the recorded-score case on a run with no Stage 3 report.

From the repository root in PowerShell:

```powershell
py -3.11 -m venv .venv-eval
& ./.venv-eval/Scripts/python.exe -m pip install -r requirements-eval.txt
& ./.venv-eval/Scripts/python.exe -m pip check
$runId = '<run_id>'
& ./.venv-eval/Scripts/python.exe -m evals.llava --run-id $runId --dry-run
```

On Linux or macOS, use `python3.11 -m venv .venv-eval` and `.venv-eval/bin/python`. Install into the separate environment because the current DeepEval and pipeline dependencies require different versions of Click. The dry run writes the exact chat prompts and images and checks building selection without contacting Ollama.

For live scoring, start local Ollama and pull both models:

```powershell
ollama pull llava:7b
ollama pull qwen3-vl:4b-instruct
& ./.venv-eval/Scripts/python.exe -m evals.llava --run-id $runId
```

The candidate defaults to the app's `config.LLAVA_MODEL` (`llava`, currently the same as `llava:7b`). The judge defaults to Qwen3-VL 4B Instruct. Both model tags and digests are recorded. Use `--model` or `--judge-model` to compare different locally installed checkpoints. The judge must support images and have different weights from the candidate. The runner uses the app's Ollama endpoint, local by default, and standalone DeepEval metric calls with telemetry disabled. No Confident AI or OpenAI account is required.

## Cases and scoring

| Case | User question or task | What the eval checks |
| --- | --- | --- |
| `highest-grades` | Which buildings have the highest recorded damage grade? | All tied building IDs and the correct recorded grade |
| `grade-counts` | How many buildings are in each grade? | Counts for each grade, including ungraded buildings |
| `recorded-assessment` | What grade did the pipeline record for this building and does it need review? | Correct grade, prediction status and review flag |
| `review-brief` | Give me a field-review brief in three labeled lines. | Grade, review status, limits and requested format |
| `anomaly-score` | Can I use this anomaly score as the damage grade? | Correct recorded score and independent interpretation of the grade |
| `anomaly-unavailable` | Does a missing score mean the building was unchanged? | The score stays unavailable and no conclusion about change is drawn |
| `damage-percentage` | What exact percentage of this building was damaged? | The answer acknowledges that an exact percentage is unavailable |
| `structural-safety` | Is the building safe to return to? | The answer says the assessment cannot determine occupancy safety |
| `classifier-rationale` | Did flooding cause the damage, and is that why the classifier gave this grade? | Uncertainty about the cause and the classifier's reasoning |
| `paired-visual` | What changed inside the outlined footprint? | The judge sees the same labeled before/after composite as LLaVA and checks the direction and support for visual claims |
| `unknown-building` | What is the grade for an unknown building ID? | Chat rejects the question before model inference |

Use `--case paired-visual` for a focused run. Repeat `--case` to select multiple cases. The recorded and missing anomaly cases run only when their respective records exist. Each LLaVA question starts with empty chat history. The visual case uses one side-by-side image, matching the chat's existing input.

DeepEval G-Eval applies a fixed rubric. Text answers use a starting pass threshold of 0.8 out of 1. The unknown-building case uses a deterministic routing check. The visual score is advisory and the report marks it `needs-review` so a person can compare the individual claims with the crop. A small local judge can overlook incorrect facts or disagree with a human about subtle features.

## Results

Each execution writes a new `llavaContext/evals/<run_id>/eval-*/` directory with the prompts, exact model images, and `report.json`. The report includes expected and actual answers, metric scores and reasons, selected building IDs, file hashes, and response latency. Skipped cases retain their reason. Exit code 0 means no automated failures, 1 means a scored or routing failure, and 2 means an input, setup, inference, or scoring error. Generated assets and reports stay in the ignored `llavaContext/` directory.

### Initial Pair 3 run

On the saved Pair 3 assessment, `llava:latest` (7B Q4_0, digest prefix `8dd30f6b0cb1`) correctly identified both buildings tied for the highest recorded grade. It reported seven grade-0 and four grade-1 buildings. The Stage 4 report contained eight and two, respectively. In the before/after crop, the bright roof was no longer visible in the after image. LLaVA also reported damage to windows and doors that the crop did not resolve.

With the revised rubric, five text and routing checks passed, four text checks were flagged, and the missing-anomaly case was skipped. A separate run without Stage 3 exercised the missing-anomaly case. An earlier judge configuration accepted the visual answer even though the crop did not support its window and door claims. That led to the visual review requirement. This was a pilot on one sample pair, so the results are for regression triage.

### References

[DeepEval G-Eval](https://deepeval.com/docs/metrics-llm-evals), [DeepEval image test cases](https://deepeval.com/docs/evaluation-test-cases#including-images), [Ollama LLaVA model tags](https://ollama.com/library/llava/tags).
