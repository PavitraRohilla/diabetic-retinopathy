# evaluate.py
import numpy as np, matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, f1_score)
from preprocess import build_dataset
from dr_config import *

# Load best model
model = tf.keras.models.load_model(MODEL_PATH)
test_ds, _ = build_dataset(TEST_DIR, augment_data=False)

# Collect predictions
y_true, y_pred_prob = [], []
for imgs, labels in test_ds:
    probs = model.predict(imgs, verbose=0).flatten()
    y_pred_prob.extend(probs.tolist())
    y_true.extend(labels.numpy().tolist())

y_true      = np.array(y_true)
y_pred_prob = np.array(y_pred_prob)
y_pred      = (y_pred_prob >= 0.5).astype(int)

# ── Metrics ────────────────────────────────────────────
print("\n========== TEST RESULTS ==========")
print(classification_report(y_true, y_pred,
                             target_names=CLASS_NAMES, digits=4))
auc = roc_auc_score(y_true, y_pred_prob)
f1  = f1_score(y_true, y_pred)
acc = (y_true == y_pred).mean()
print(f"Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
print(f"AUC-ROC  : {auc:.4f}")
print(f"F1-Score : {f1:.4f}")

# ── Confusion Matrix ───────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, linecolor="gray")
plt.title("Confusion Matrix — Diabetic Retinopathy CNN", fontsize=14)
plt.ylabel("True Label"); plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/confusion_matrix.png", dpi=150)
plt.show()

# ── ROC Curve ─────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="royalblue", lw=2,
         label=f"ROC Curve (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curve — DR Detection")
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/roc_curve.png", dpi=150)
plt.show()
print(f"\nPlots saved to {PLOT_DIR}/")