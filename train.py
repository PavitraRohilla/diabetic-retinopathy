# ── CPU throttle — must be FIRST before any other import ──
import os
os.environ["TF_NUM_INTEROP_THREADS"] = "2"
os.environ["TF_NUM_INTRAOP_THREADS"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"]  = "0"

import tensorflow as tf
tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(2)

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                         ModelCheckpoint)
from preprocess import build_dataset
from model import build_model, unfreeze_for_finetuning
from dr_config import (TRAIN_DIR, VALID_DIR, TEST_DIR,
                       MODEL_PATH, PLOT_DIR, REPORT_DIR)

# ── 0. Check dataset exists ────────────────────────────
if not os.path.exists(TRAIN_DIR):
    raise FileNotFoundError(
        f"Dataset not found at: {TRAIN_DIR}\n"
        f"Please make sure the path in dr_config.py is correct."
    )
else:
    print(f"✓ Dataset found at: {TRAIN_DIR}")

# ── Create output folders ──────────────────────────────
os.makedirs("models",   exist_ok=True)
os.makedirs(PLOT_DIR,   exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ── 1. Build datasets ──────────────────────────────────
print("\nLoading datasets...")
train_ds, n_train = build_dataset(TRAIN_DIR, augment_data=True)
valid_ds, n_valid = build_dataset(VALID_DIR, augment_data=False)
test_ds,  n_test  = build_dataset(TEST_DIR,  augment_data=False)

print(f"\n  Train : {n_train} images")
print(f"  Valid : {n_valid} images")
print(f"  Test  : {n_test}  images")

# ── 2. Class weights ───────────────────────────────────
n_no_dr = len(os.listdir(os.path.join(TRAIN_DIR, "No_DR")))
n_dr    = len(os.listdir(os.path.join(TRAIN_DIR, "DR")))
total   = n_no_dr + n_dr
w_no_dr = total / (2 * n_no_dr) if n_no_dr > 0 else 1.0
w_dr    = total / (2 * n_dr)    if n_dr    > 0 else 1.0
class_weight = {0: w_no_dr, 1: w_dr}
print(f"\n  Class weights → No_DR: {w_no_dr:.3f} | DR: {w_dr:.3f}")

# ══════════════════════════════════════════════════════
#   PHASE 1 — Train classification head (base frozen)
# ══════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PHASE 1: Training classification head (base frozen)")
print("="*55)

if os.path.exists(MODEL_PATH):
    # ── Skip Phase 1 if model already saved ───────────
    print(f"\n  Saved model found → {MODEL_PATH}")
    print("  Skipping Phase 1 — loading best model directly...\n")
    model    = tf.keras.models.load_model(MODEL_PATH)
    base     = model.layers[1]   # MobileNetV2 is the 2nd layer
    history1 = None              # no history to plot for phase 1

else:
    # ── Run Phase 1 from scratch ───────────────────────
    model, base = build_model()
    model.summary()

    callbacks_p1 = [
        EarlyStopping(
            monitor="val_auc",
            patience=5,
            restore_best_weights=True,
            mode="max",
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor="val_auc",
            save_best_only=True,
            mode="max",
            verbose=1
        )
    ]

    history1 = model.fit(
        train_ds,
        validation_data=valid_ds,
        epochs=15,
        callbacks=callbacks_p1,
        class_weight=class_weight,
        verbose=1
    )

    print(f"\n✓ Phase 1 complete.")
    print(f"  Best val_accuracy : {max(history1.history['val_accuracy']):.4f}")
    print(f"  Best val_auc      : {max(history1.history['val_auc']):.4f}")

# ══════════════════════════════════════════════════════
#   PHASE 2 — Fine-tune top 20 MobileNetV2 layers
# ══════════════════════════════════════════════════════
print("\n" + "="*55)
print("  PHASE 2: Fine-tuning top 20 MobileNetV2 layers")
print("="*55)

model = unfreeze_for_finetuning(model, base, fine_tune_layers=20)

callbacks_p2 = [
    EarlyStopping(
        monitor="val_auc",
        patience=5,
        restore_best_weights=True,
        mode="max",
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-8,
        verbose=1
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_auc",
        save_best_only=True,
        mode="max",
        verbose=1
    )
]

history2 = model.fit(
    train_ds,
    validation_data=valid_ds,
    epochs=10,                   # reduced from 20 → faster, less heat
    callbacks=callbacks_p2,
    class_weight=class_weight,
    verbose=1
)

print(f"\n✓ Phase 2 complete.")
print(f"  Best val_accuracy : {max(history2.history['val_accuracy']):.4f}")
print(f"  Best val_auc      : {max(history2.history['val_auc']):.4f}")

# ══════════════════════════════════════════════════════
#   PLOT TRAINING CURVES
# ══════════════════════════════════════════════════════
def plot_phase2_only(history, metric, title):
    plt.plot(history.history[metric],
             label="Train", color="royalblue", linewidth=2)
    plt.plot(history.history[f"val_{metric}"],
             label="Validation", color="orange", linewidth=2)
    plt.title(title, fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.grid(True, alpha=0.3)

def plot_both_phases(h1, h2, metric, title):
    train_vals = h1.history[metric]          + h2.history[metric]
    val_vals   = h1.history[f"val_{metric}"] + h2.history[f"val_{metric}"]
    epochs_p1  = len(h1.history[metric])
    plt.plot(train_vals, label="Train",      color="royalblue", linewidth=2)
    plt.plot(val_vals,   label="Validation", color="orange",    linewidth=2)
    plt.axvline(x=epochs_p1 - 1, color="gray", linestyle="--",
                linewidth=1, label="Fine-tune start")
    plt.title(title, fontsize=13)
    plt.xlabel("Epoch")
    plt.ylabel(metric.capitalize())
    plt.legend()
    plt.grid(True, alpha=0.3)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Diabetic Retinopathy CNN — Training History", fontsize=14)

plt.sca(axes[0])
if history1 is not None:
    plot_both_phases(history1, history2, "accuracy", "Model Accuracy")
else:
    plot_phase2_only(history2, "accuracy", "Model Accuracy (Phase 2)")

plt.sca(axes[1])
if history1 is not None:
    plot_both_phases(history1, history2, "auc", "Model AUC-ROC")
else:
    plot_phase2_only(history2, "auc", "Model AUC-ROC (Phase 2)")

plt.tight_layout()
save_path = os.path.join(PLOT_DIR, "training_curves.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"\n✓ Training curves saved → {save_path}")

# ══════════════════════════════════════════════════════
#   QUICK TEST SET EVALUATION
# ══════════════════════════════════════════════════════
print("\n" + "="*55)
print("  QUICK TEST SET EVALUATION")
print("="*55)

best_model = tf.keras.models.load_model(MODEL_PATH)
results    = best_model.evaluate(test_ds, verbose=1)
metrics    = ["loss", "accuracy", "auc", "precision", "recall"]

print("\n  ── Test Results ──")
for name, val in zip(metrics, results):
    print(f"  {name:<12}: {val:.4f}")

print(f"\n  Test Accuracy : {results[1]*100:.2f}%")
print(f"  Test AUC      : {results[2]:.4f}")
print(f"\n✓ Best model saved → {MODEL_PATH}")
print("✓ Training complete! Run evaluate.py for full confusion matrix.")