import torch


def detect_device() -> str:
    """Select the first CUDA device that can execute a tensor operation."""
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            device = f"cuda:{index}"
            try:
                probe = torch.ones((2, 2), device=device)
                if (probe @ probe)[0, 0].item() == 2:
                    return device
            except RuntimeError:
                continue
    return "cpu"


# Configuration
PAIR_ID: int = 2
IMAGE_DIR: str = "inputImages"
OUTPUT_DIR: str = "boxedOutput"
STAGE2_OUTPUT_DIR: str = "stage2json"
STAGE3_OUTPUT_DIR: str = "stage3Heatmaps"
STAGE4_OUTPUT_DIR: str = "stage4grades"
OLLAMA_URL: str = "http://localhost:11434"
LLAVA_MODEL: str = "llava"
STAGE3_MASK_SOURCE: str = "polygon"  # or "sam_mask"


NEGATIVE_QUERIES: list[str] = [
    "dense white clouds obscuring the ground",
    "open ocean or empty water with no structures",
    "empty forest or undeveloped wilderness",
    "a grass sports field"
]

STAGE1_MODEL: str = "chendelong/RemoteCLIP"
# Minimum logit lead for a rejection. Provisional until calibrated on labeled pairs.
STAGE1_REJECT_MARGIN: float = 2.0

STAGE2_DETECTOR: str = "owlv2"  # or "grounding_dino"
STAGE2_EXPAND_PROMPTS: bool = True
STAGE2_DISTRACTOR_QUERIES: list[str] = [
    "a tennis court",
    "a swimming pool",
    "a parking lot",
    "a road or highway",
]
STAGE2_OUTLINE_METHOD: str = "sam2"  # or "otsu" for the baseline
STAGE2_DINO_BOX_THRESHOLD: float = 0.25
STAGE2_DINO_TEXT_THRESHOLD: float = 0.25
STAGE2_BOX_THRESHOLD: float = 0.22
STAGE2_NMS_IOU_THRESHOLD: float = 0.50
STAGE2_OUTLINE_IOU_THRESHOLD: float = 0.70
STAGE2_CONTAINMENT_THRESHOLD: float = 0.95
STAGE2_TILE_SIZE: int = 512  # Pixels. Set to 0 for full-image detection only.
STAGE2_TILE_OVERLAP: float = 0.25
DEVICE: str = detect_device()
