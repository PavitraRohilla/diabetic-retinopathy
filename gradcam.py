import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
def get_gradcam_heatmap(model, img_array, last_conv_layer="top_conv"):
    """Grad-CAM for EfficientNet (FIXED VERSION)"""

    # 👉 Get EfficientNet base model
    base_model = model.get_layer("efficientnetb4")

    # 👉 Get last conv layer
    last_conv_layer = base_model.get_layer(last_conv_layer)

    # 👉 Create a model that maps input → conv output
    grad_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[last_conv_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, base_preds = grad_model(img_array)
        
        # Pass through top layers manually
        x = base_preds
        for layer in model.layers[2:]:   # skip input + base_model
            x = layer(x)

        loss = x[:, 0]

    grads = tape.gradient(loss, conv_out)
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = conv_out @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

def overlay_gradcam(original_img_rgb, heatmap, alpha=0.45):
    """Overlay Grad-CAM heatmap on original image"""
    h, w = original_img_rgb.shape[:2]
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_uint8   = np.uint8(255 * heatmap_resized)
    heatmap_color   = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    img_bgr  = cv2.cvtColor(
        (original_img_rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR
    )
    overlay  = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_color, alpha, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def visualize_prediction(model, img_array, orig_img, true_label=None):
    """Show original + Grad-CAM side by side"""
    pred_prob  = model.predict(img_array, verbose=0)[0][0]
    pred_label = "DR" if pred_prob >= 0.5 else "No_DR"
    confidence = pred_prob if pred_prob >= 0.5 else 1 - pred_prob

    heatmap    = get_gradcam_heatmap(model, img_array)
    overlay    = overlay_gradcam(orig_img, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(orig_img); axes[0].set_title("Original Retinal Image")
    axes[1].imshow(overlay);  axes[1].set_title(f"Grad-CAM Heatmap")
    axes[2].imshow(
        cv2.resize(heatmap, (224, 224)), cmap="jet"
    );                        axes[2].set_title("Raw Heatmap")

    for ax in axes: ax.axis("off")
    title = f"Prediction: {pred_label}  |  Confidence: {confidence:.1%}"
    if true_label is not None:
        title += f"  |  True: {true_label}"
    fig.suptitle(title, fontsize=13, fontweight="bold",
                 color="green" if pred_label == true_label else "red")
    plt.tight_layout()
    plt.savefig("outputs/plots/gradcam_sample.png", dpi=150)
    plt.show()
    return pred_label, confidence