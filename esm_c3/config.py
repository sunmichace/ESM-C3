"""Default model, training, and inference hyperparameters for ESM-C3."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_HARD_GATE_CONFIG = REPO_ROOT / "configs" / "calibrated_hard_gate_v1.json"

# Dataset splitting
RANDOM_SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Frozen ESM-2 encoder
ESM_MODEL_NAME = "esm2_t30_150M_UR50D"
ESM_EMBED_DIM = 640
ESM_MAX_LENGTH = 1022
ESM_CHUNK_OVERLAP = 256
DEVICE = "cpu"  # Automatically upgraded to CUDA when available and requested

# MLP classification head & training
BATCH_SIZE = 32
EMBED_BATCH_SIZE = 16
LR = 2e-4
WEIGHT_DECAY = 1e-2
EPOCHS = 50
EARLY_STOP_PATIENCE = 10
WARMUP_STEPS = 100
DROPOUT = 0.2
HIDDEN_DIM = 1024
HIDDEN_DIM_2 = 256

# Sequence-only inference thresholds
DECISION_THRESHOLD = 0.5
C3_LIKELY_THRESHOLD = 0.8
NON_C3_LIKELY_THRESHOLD = 0.2
