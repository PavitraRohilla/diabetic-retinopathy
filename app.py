import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import anthropic
from PIL import Image

# ── Config ─────────────────────────────────────────────
MODEL_PATH  = "models/dr_model_best.keras"
IMG_SIZE    = 128

st.set_page_config(page_title="DR Detection", page_icon="👁️", layout="wide")
st.title("👁️ Diabetic Retinopathy Detection")
st.caption("Upload a retinal fundus image for AI-powered screening")

# ── Load model ─────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

model = load_model()
if model is None:
    st.error("Model not found. Run `train.py` first.")
    st.stop()

# ── Helpers ────────────────────────────────────────────
def preprocess(pil_img):
    img  = np.array(pil_img.convert("RGB"))
    img  = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    lab  = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:,:,0] = cv2.createCLAHE(2.0, (8,8)).apply(lab[:,:,0])
    img  = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    img  = cv2.addWeighted(img, 4, cv2.GaussianBlur(img,(0,0),IMG_SIZE//10), -4, 128)
    return img.astype(np.float32) / 255.0

def gradcam(model, img_arr):
    try:
        last_conv = next(l.name for l in reversed(model.layers)
                         if isinstance(l, tf.keras.layers.Conv2D))
        gm = tf.keras.Model(model.inputs,
                            [model.get_layer(last_conv).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, pred = gm(img_arr)
            loss = pred[:, 0]
        grads   = tape.gradient(loss, conv_out)
        heatmap = (conv_out[0] @ tf.reduce_mean(grads,(0,1,2))[...,tf.newaxis])
        heatmap = tf.squeeze(tf.nn.relu(heatmap))
        heatmap = (heatmap / (tf.reduce_max(heatmap)+1e-8)).numpy()
        heatmap = cv2.applyColorMap(np.uint8(255*cv2.resize(heatmap,(IMG_SIZE,IMG_SIZE))),
                                    cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        return cv2.addWeighted(np.uint8(img_arr[0]*255), 0.6, heatmap, 0.4, 0)
    except Exception:
        return None

def llm_report(prediction, confidence, patient, api_key):
    try:
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-haiku-4-5-20251001", max_tokens=500,
            messages=[{"role":"user","content":
                f"You are an ophthalmologist AI. Write a short clinical report.\n"
                f"Result: {prediction} (Confidence: {confidence:.1%})\n"
                f"Patient: {patient}\n"
                f"Include: Findings, Risk, Next Steps, Follow-up. Under 300 words."}])
        return msg.content[0].text
    except Exception as e:
        return f"Error: {e}"

# ── Sidebar ────────────────────────────────────────────
with st.sidebar:
    st.header("Patient Info")
    name   = st.text_input("Name",  "Anonymous")
    age    = st.number_input("Age", 1, 120, 45)
    dtype  = st.selectbox("Diabetes Type", ["Type 1","Type 2","Unknown"])
    hba1c  = st.number_input("HbA1c (%)", 3.0, 20.0, 7.5, 0.1)
    st.divider()
    api_key = st.text_input("Anthropic API Key", type="password",
                             placeholder="sk-ant-...")

# ── Upload & Predict ───────────────────────────────────
uploaded = st.file_uploader("Upload retinal image", type=["jpg","jpeg","png"])
if not uploaded:
    st.info("Please upload a retinal fundus image to begin.")
    st.stop()

pil_img   = Image.open(uploaded)
img_proc  = preprocess(pil_img)
img_input = np.expand_dims(img_proc, 0)

with st.spinner("Analysing..."):
    prob   = float(model.predict(img_input, verbose=0)[0][0])
    is_dr  = prob >= 0.5
    label  = "DR Detected" if is_dr else "No DR"
    conf   = prob if is_dr else 1 - prob

# ── Display results ────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    st.subheader("Original Image")
    st.image(pil_img, use_container_width=True)

with col2:
    st.subheader("Grad-CAM Heatmap")
    hm = gradcam(model, img_input)
    st.image(hm if hm is not None else pil_img, use_container_width=True)

# Result banner
if is_dr:
    st.error(f"⚠️ **{label}** — Confidence: {conf:.1%} | Please consult an ophthalmologist immediately.")
else:
    st.success(f"✅ **{label}** — Confidence: {conf:.1%} | Continue annual screening.")

# Probability bars
c1, c2 = st.columns(2)
c1.metric("No DR Probability",   f"{(1-prob):.1%}")
c2.metric("DR Probability",      f"{prob:.1%}")
st.progress(prob, text=f"DR risk: {prob:.1%}")

# ── LLM Report ─────────────────────────────────────────
st.divider()
st.subheader("📋 AI Medical Report")
if not api_key:
    st.info("Add your Anthropic API key in the sidebar to generate a medical report.")
elif st.button("Generate Report"):
    patient_str = f"Name:{name}, Age:{age}, Diabetes:{dtype}, HbA1c:{hba1c}%"
    with st.spinner("Claude is writing the report..."):
        report = llm_report(label, conf, patient_str, api_key)
    st.session_state["report"] = report

if "report" in st.session_state:
    st.text_area("Medical Report", st.session_state["report"], height=280)
    st.download_button("⬇️ Download Report", st.session_state["report"],
                       f"DR_Report_{name}.txt")

# ── Q&A ────────────────────────────────────────────────
if api_key and "report" in st.session_state:
    st.divider()
    st.subheader("💬 Ask About Your Result")
    q = st.chat_input("Ask a question...")
    if q:
        ans = llm_report(f"Q&A — Result:{label}. Question:{q}",
                         conf, "", api_key)
        st.write(f"**You:** {q}")
        st.write(f"**AI:** {ans}")