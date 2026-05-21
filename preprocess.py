# preprocess.py
import tensorflow as tf
import numpy as np
import cv2, os
from dr_config import IMG_SIZE, BATCH_SIZE, TRAIN_DIR, VALID_DIR, TEST_DIR

def ben_graham_preprocess(image):
    """
    Ben Graham preprocessing: CLAHE + Gaussian subtraction.
    Enhances blood vessels and microaneurysms — key DR features.
    Works on a decoded uint8 tensor.
    """
    def _process(img_tensor):
        img = img_tensor.numpy().astype(np.uint8)

        # CLAHE on L channel
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

        # Gaussian subtraction to highlight fine structures
        img = cv2.addWeighted(
            img, 4,
            cv2.GaussianBlur(img, (0, 0), IMG_SIZE // 10), -4,
            128
        )
        return img.astype(np.float32) / 255.0

    processed = tf.py_function(_process, [image], tf.float32)
    processed.set_shape([IMG_SIZE, IMG_SIZE, 3])
    return processed


def load_and_preprocess(path, label):
    """Read image → resize → Ben Graham → return (img, label)"""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = ben_graham_preprocess(img)
    return img, label


def augment(image, label):
    """Training-time augmentation using only tf.image ops (no Keras layers)"""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.random_brightness(image, 0.15)
    image = tf.image.random_contrast(image, 0.85, 1.15)

    # Rotation using tf.raw_ops — safe inside tf.data.map()
    angle = tf.random.uniform([], minval=-0.2, maxval=0.2)
    image = tf.expand_dims(image, 0)
    image = tf.keras.ops.image.affine_transform(
        image,
        transform=tf.stack([
            tf.math.cos(angle), -tf.math.sin(angle), 0.0,
            tf.math.sin(angle),  tf.math.cos(angle), 0.0,
            0.0, 0.0
        ]),
        interpolation="bilinear"
    )
    image = tf.squeeze(image, 0)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def build_dataset(directory, augment_data=False):
    """
    Build a tf.data.Dataset from a folder structured as:
        directory/
            DR/      (label = 1)
            No_DR/   (label = 0)
    """
    paths, labels = [], []
    class_map = {"No_DR": 0, "DR": 1}

    for cls_name, cls_idx in class_map.items():
        folder = os.path.join(directory, cls_name)
        for fname in os.listdir(folder):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                paths.append(os.path.join(folder, fname))
                labels.append(cls_idx)

    print(f"  {directory}: {labels.count(0)} No_DR | {labels.count(1)} DR")

    ds = tf.data.Dataset.from_tensor_slices(
        (paths, tf.cast(labels, tf.int32))
    )
    ds = ds.shuffle(len(paths), seed=42)
    ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if augment_data:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds, len(paths)