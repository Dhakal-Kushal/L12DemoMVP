# Configuration
PAIR_ID = 1
IMAGE_DIR = "inputImages"
OUTPUT_DIR = "boxedOutput"
STAGE2_OUTPUT_DIR = "stage2json"
STAGE3_OUTPUT_DIR = "stage3Heatmaps"
STAGE4_OUTPUT_DIR = "stage4grades"

# Ordered by Stage 4 grade index.
LABELS = ("no-damage", "minor-damage", "major-damage", "destroyed")
DISPLAY_LABELS = ("No visible damage", "Minor damage", "Major damage", "Destroyed")


NEGATIVE_QUERIES = [
    "dense white clouds obscuring the ground",
    "open ocean or empty water with no structures",
    "empty forest or undeveloped wilderness",
    "a grass sports field"
]

STAGE2_BOX_THRESHOLD = 0.15
DEVICE = "cpu"

# LLaVA chat is served by Ollama.
OLLAMA_URL = "http://localhost:11434"
LLAVA_MODEL = "llava"
