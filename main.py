# main.py  ← Single entry point for your project demo
import zipfile, os, tensorflow as tf, numpy as np, cv2
from preprocess import build_dataset, ben_graham_preprocess
from evaluate import *          # prints full metrics
from gradcam import visualize_prediction
from nlp_report import generate_medical_report
from dr_config import *

# Extract zip if not already done
if not os.path.exists(BASE_DIR):
    with zipfile.ZipFile("Diagnosis_of_Diabetic_Retinopathy.zip", "r") as z:
        z.extractall(".")

# Load best saved model
model = tf.keras.models.load_model(MODEL_PATH)

# Pick a test image and run full pipeline
test_img_path = os.path.join(TEST_DIR, "DR",
                  os.listdir(os.path.join(TEST_DIR, "DR"))[0])
img_raw  = cv2.cvtColor(cv2.imread(test_img_path), cv2.COLOR_BGR2RGB)
img_res  = cv2.resize(img_raw, (IMG_SIZE, IMG_SIZE))
img_proc = ben_graham_preprocess(tf.constant(img_res.astype("float32")))
img_in   = tf.expand_dims(img_proc, 0)

pred_label, conf = visualize_prediction(
    model, img_in, img_res / 255.0, true_label="DR"
)

# Generate LLM medical report
patient = {"name": "Demo Patient", "age": 52,
           "diabetes_type": "Type 2", "years": 8, "hba1c": 8.1}
report = generate_medical_report(pred_label, conf, patient)
print("\n" + "="*60)
print("GENERATED MEDICAL REPORT")
print("="*60)
print(report)