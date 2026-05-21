# config.py
import os

# ── Paths ──────────────────────────────────────────────
BASE_DIR  = r"C:\Users\Dell\Downloads\Diagnosis of Diabetic Retinopathy"
TRAIN_DIR   = os.path.join(BASE_DIR, "train")
VALID_DIR   = os.path.join(BASE_DIR, "valid")
TEST_DIR    = os.path.join(BASE_DIR, "test")

MODEL_PATH  = "models/dr_model_best.keras"
PLOT_DIR    = "outputs/plots"
REPORT_DIR  = "outputs/reports"

# ── Model ──────────────────────────────────────────────
IMG_SIZE    = 128       
BATCH_SIZE  = 8
EPOCHS      = 30
LR          = 1e-4

# ── Classes ────────────────────────────────────────────
CLASS_NAMES  = ["No_DR", "DR"]
NUM_CLASSES  = 2