from pathlib import Path
import numpy as np
import tensorflow as tf
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CLASS_NAMES = ["COVID19", "NORMAL", "PNEUMONIA"]

MODEL_PATHS = {
    "MobileNetV2": MODEL_DIR / "mobilenetv2_finetuned_best.keras",
    "DenseNet121": MODEL_DIR / "densenet121_finetuned_best.keras",
    "ResNet50": MODEL_DIR / "resnet50_finetuned_best.keras",
}

TEMPERATURE = 0.5413856
ENTROPY_THRESHOLD = 0.3307488

MODEL_CONFIG = {
    "MobileNetV2": {"backbone": "mobilenetv2_1.00_224", "target": "Conv_1"},
    "DenseNet121": {"backbone": "densenet121", "target": "conv5_block16_2_conv"},
    "ResNet50": {"backbone": "resnet50", "target": "conv5_block3_3_conv"},
}

from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

def load_models():
    missing = [str(p) for p in MODEL_PATHS.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s):\n" + "\n".join(missing) +
            "\n\nPlace all three .keras files in the project's models/ folder. "
            "See README.md."
        )

    loaded = {
        "MobileNetV2": tf.keras.models.load_model(
            MODEL_PATHS["MobileNetV2"], compile=False
        ),
        "DenseNet121": tf.keras.models.load_model(
            MODEL_PATHS["DenseNet121"],
            custom_objects={"preprocess_input": densenet_preprocess},
            compile=False,
            safe_mode=False,
        ),
        "ResNet50": tf.keras.models.load_model(
            MODEL_PATHS["ResNet50"],
            custom_objects={"preprocess_input": resnet_preprocess},
            compile=False,
            safe_mode=False,
        ),
    }
    return loaded

print("Loading the three trained models...")
models = load_models()
print("All models loaded.")

def predict_ensemble(image):
    image = image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)[None, ...]

    individual = {
        name: model.predict(arr, verbose=0)[0]
        for name, model in models.items()
    }
    raw = np.mean(list(individual.values()), axis=0)

    calibrated = np.power(np.clip(raw, 1e-12, 1.0), 1.0 / TEMPERATURE)
    calibrated /= np.sum(calibrated)

    entropy = -np.sum(raw * np.log(np.clip(raw, 1e-12, 1.0)))
    pred_idx = int(np.argmax(raw))

    return {
        "individual": individual,
        "raw": raw,
        "calibrated": calibrated,
        "predicted_class": CLASS_NAMES[pred_idx],
        "entropy": float(entropy),
        "accepted": bool(entropy <= ENTROPY_THRESHOLD),
        "predicted_index": pred_idx,
    }

def generate_gradcam(image, model_name, class_index):
    model = models[model_name]
    cfg = MODEL_CONFIG[model_name]
    image = image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)[None, ...]
    tensor = tf.convert_to_tensor(arr)

    backbone = model.get_layer(cfg["backbone"])
    target_layer = backbone.get_layer(cfg["target"])
    feature_extractor = tf.keras.Model(
        inputs=backbone.inputs,
        outputs=[target_layer.output, backbone.output],
    )

    with tf.GradientTape() as tape:
        x = tensor
        conv_features = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            if layer is backbone:
                conv_features, x = feature_extractor(x, training=False)
            else:
                x = layer(x, training=False)
        class_score = x[:, class_index]

    gradients = tape.gradient(class_score, conv_features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.reduce_sum(weights * conv_features, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap[0]
    heatmap /= tf.reduce_max(heatmap) + 1e-10
    return heatmap.numpy()

def make_gradcam_image(image, model_name, class_index):
    heatmap = generate_gradcam(image, model_name, class_index)
    original = image.convert("RGB").resize((224, 224))
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(original)
    ax.imshow(np.asarray(heatmap_img), cmap="jet", alpha=0.45, vmin=0, vmax=255)
    ax.set_title(f"{model_name} Grad-CAM")
    ax.axis("off")
    fig.tight_layout()
    fig.canvas.draw()
    output = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    return Image.fromarray(output)

def run_demo(image):
    if image is None:
        return ({}, {}, {}, {}, {}, None, None, None, "Please upload a chest X-ray.")

    result = predict_ensemble(image)
    to_dict = lambda values: {
        label: float(value) for label, value in zip(CLASS_NAMES, values)
    }

    mobile = to_dict(result["individual"]["MobileNetV2"])
    dense = to_dict(result["individual"]["DenseNet121"])
    resnet = to_dict(result["individual"]["ResNet50"])
    raw = to_dict(result["raw"])
    calibrated = to_dict(result["calibrated"])

    cams = [
        make_gradcam_image(image, name, result["predicted_index"])
        for name in ["MobileNetV2", "DenseNet121", "ResNet50"]
    ]

    if result["accepted"]:
        decision = (
            "ACCEPTED by the research selective-prediction rule\n"
            f"Predicted class: {result['predicted_class']}\n"
            f"Raw ensemble entropy: {result['entropy']:.5f}\n"
            f"Threshold: {ENTROPY_THRESHOLD:.7f}"
        )
    else:
        decision = (
            "ABSTAINED — UNCERTAIN PREDICTION\n"
            f"Highest-probability class: {result['predicted_class']}\n"
            f"Raw ensemble entropy: {result['entropy']:.5f}\n"
            f"Threshold: {ENTROPY_THRESHOLD:.7f}\n"
            "Do not treat this output as a diagnosis."
        )

    return mobile, dense, resnet, raw, calibrated, cams[0], cams[1], cams[2], decision

with gr.Blocks(theme=gr.themes.Soft(), title="Chest X-ray Research Demonstration") as demo:
    gr.Markdown(
        "# Chest X-ray Diagnosis — Research Demonstration\n"
        "### Uncertainty-Aware Deep Ensemble\n"
        "**MobileNetV2 + DenseNet121 + ResNet50**  \n"
        "Equal-weight soft voting · Probability-level temperature scaling · "
        "Entropy-based selective prediction · Grad-CAM\n\n"
        "> **Research use only.** This is not a clinically validated diagnostic "
        "tool and must not be used to make medical decisions."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload chest X-ray")
            predict_button = gr.Button("Analyse X-ray", variant="primary")
        with gr.Column():
            decision_output = gr.Textbox(label="Selective prediction decision", lines=5)

    gr.Markdown("## Individual model probabilities")
    with gr.Row():
        mobile_output = gr.Label(label="MobileNetV2")
        dense_output = gr.Label(label="DenseNet121")
        resnet_output = gr.Label(label="ResNet50")

    gr.Markdown("## Ensemble probabilities")
    with gr.Row():
        raw_output = gr.Label(label="Raw ensemble")
        calibrated_output = gr.Label(label="Temperature-calibrated probabilities")

    gr.Markdown("## Grad-CAM visualisations")
    gr.Markdown(
        "Heatmaps visualise regions contributing to the ensemble's selected "
        "class score in each model. They are not proof of clinically meaningful focus."
    )
    with gr.Row():
        mobile_cam = gr.Image(label="MobileNetV2 Grad-CAM")
        dense_cam = gr.Image(label="DenseNet121 Grad-CAM")
        resnet_cam = gr.Image(label="ResNet50 Grad-CAM")

    predict_button.click(
        fn=run_demo,
        inputs=image_input,
        outputs=[
            mobile_output, dense_output, resnet_output,
            raw_output, calibrated_output,
            mobile_cam, dense_cam, resnet_cam, decision_output,
        ],
    )

    gr.Markdown(
        "---\n"
        "### Research configuration\n"
        f"- Probability temperature: `{TEMPERATURE}`\n"
        f"- Raw-entropy abstention threshold: `{ENTROPY_THRESHOLD}`\n"
        "- Selective decision is based on **raw** ensemble probabilities.\n"
        "- Calibrated probabilities are displayed separately.\n"
        "- Grad-CAM target is the highest-probability raw ensemble class.\n\n"
        "**Classes:** COVID19, NORMAL, PNEUMONIA."
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
